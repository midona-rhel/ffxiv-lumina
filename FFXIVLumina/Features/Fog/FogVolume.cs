using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.InteropServices;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Environment;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;

namespace FFXIVLumina.Features.Fog;

/// <summary>
/// The Fog feature's volumetric light (Shaders/Fog/volume.hlsl, where the technique and its sources are): a froxel grid
/// of <see cref="GridX"/> × (by the aspect) × <see cref="GridZ"/> cells out to where the game's sun shadow cascades end,
/// lit by the game's directional light through its cascade atlas and by the nearby local lights (Core/SceneLights.cs),
/// blended over frames and integrated per column, in one callback at <see cref="RunKey"/> (stage A: after the water
/// and its Z, before the game's fog draw at 0xCA200000). The fog pass (fog.hlsl, our replacement of Fog_GU.shcd) reads
/// the result (TextureSlots.Volume*), bound from <see cref="BindKey"/> to <see cref="UnbindKey"/>.
/// Inputs read on the main thread at Record, after the main view (and its cascade subviews 0..4) is recorded, so the
/// cascade cameras are the ones the atlas of this frame is drawn with: Render::Manager+0x2F08 + i·0x18 (View 0x1E
/// SubView[i].Camera; SubView[12] is the main camera at +0x3028), view +0x10, projection +0x50; the atlas RTM+0x128
/// (D16, standard Z, tiles stacked in y, so the count is its height over its width); the main camera's view /
/// projection and last frame's (+0xA0 / +0xE0); the light's direction (EnvManager+0x4F0, the way it travels); the scene
/// colour's encoding scale k (RendererUtility+0x8DD8, as Rain).
/// Owned by FogFeature: Record only while ours replaces the game's fog shader.
/// </summary>
internal sealed unsafe class FogVolume : IDisposable
{
    public const uint RunKey = 0xCA1FFFF0, BindKey = 0xCA1FFFFE, UnbindKey = 0xCA200001;
    private const uint ParamsBindKey = 0xCA1FFFEF, ParamsUnbindKey = 0xCA1FFFF1;
    private const string ShaderFile = "Fog/volume.hlsl";
    public const int GridX = 240, GridZ = 64;
    private const uint BlockDepth = 4;  // VOL_BLOCK_DEPTH in volume.hlsl
    private const float LightFadeMilliseconds = 250f, LightReachFeather = 6f;
    private const long LightFadeRetentionMilliseconds = 500;
    private const float Magic = 7919f;   // VOL_MAGIC in volume.hlsli
    private const float HistoryRetentionAt60Fps = 0.95f;
    private const int ReleaseFrames = 8;

    private const int RtmAtlas = 0x128, RtmSunMask = 0x48, TextureSrv = 0x70;
    private const int ManagerSubViews = 0x2F08, SubViewStride = 0x18;
    private const int CamView = 0x10, CamProj = 0x50, CamPrevView = 0xA0, CamPrevProj = 0xE0;
    private const int EnvSunDirection = 0x4F0;
    private const int RuCommonScale = 0x8DD8;
    private const string SigRendererUtility = "48 8B 05 ?? ?? ?? ?? F3 0F 11 44 24 44 F3 0F 10 80 D4 8D 00 00";

    /// <summary>cbuffer VolumeFrame (volume.hlsli).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Frame
    {
        public Vector4 Grid, Camera, Ray0, RayU, RayV, Forward, SunDir, Prev;
        public Matrix4x4 PrevClip, Shadow0, Shadow1, Shadow2, Shadow3, Shadow4, Cloud;
        public Vector4 Height0, Height1, Height2;
        public Vector4 Counts;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct GpuLight
    {
        public Vector4 PositionRange, ColourExponent, Spot, Falloff;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct RunArg
    {
        public nint CsLight, CsIntegrate, Buffer, Linear, Compare;
        public nint HistorySrv, LightUav, LightSrv, IntegratedUav;
        public nint LocalLightBuffer, LocalLightSrv;
        public GpuLight* LocalLights;
        public KernelTexture* Atlas;
        public uint X, Y, Z, Pad;
        public Frame Frame;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct BindArg
    {
        public nint Buffer, IntegratedSrv, Linear, Compare;   // Buffer 0: unbind
        public KernelTexture* Atlas, Mask;                     // debug view 2 only
    }

    /// <summary>The GPU objects of one grid size; released together, some frames after they are last recorded.</summary>
    private sealed class Volumes
    {
        public uint X, Y, Z;
        public nint[] Light = new nint[2], LightSrv = new nint[2], LightUav = new nint[2];
        public nint Integrated, IntegratedSrv, IntegratedUav;

        public IEnumerable<nint> Objects()
        {
            for (var i = 0; i < 2; i++)
            {
                yield return LightUav[i];
                yield return LightSrv[i];
                yield return Light[i];
            }
            yield return IntegratedUav;
            yield return IntegratedSrv;
            yield return Integrated;
        }
    }

    private readonly FeatureManager manager;
    private readonly IPluginLog log;
    private readonly List<(nint Object, int Frames)> releases = new();
    private readonly System.Threading.Tasks.Task<nint> rendererUtilitySearch;
    private nint rendererUtility;
    private nint csLight, csIntegrate, buffer, linear, compare;
    private Volumes? volumes;
    private int current;            // the light volume written this frame (the other is last frame's)
    private bool historyValid;
    private long lastHistoryTimestamp;
    private Vector3 lastCamera;
    private float lastFar;
    private string? compileError;
    private string? compiledKey;   // volume.hlsl and the defines it mentions, as csLight/csIntegrate were built
    private string state = "not started";
    private int lightCount, inventoryCount, cascades;
    private nint localLightBuffer, localLightSrv;
    private uint lightCapacity;
    private readonly Dictionary<int, (long Started, long LastSeen)> lightFades = new();
#if DEBUG
    private readonly List<(SceneLights.Light Light, float Weight)> selectedLights = new();
#endif
    private float far, scale = 1f;
    private long frameNumber;

    // scratch matrices (row-vector convention, as the engine's)
    private readonly double[] view = new double[16], proj = new double[16], prevView = new double[16],
                              prevProj = new double[16], vp = new double[16], inv = new double[16], tmp = new double[16],
                              tmp2 = new double[16];
    private readonly Matrix4x4[] shadow = new Matrix4x4[5];

    public FogVolume(FeatureManager manager, IPluginLog log)
    {
        this.manager = manager;
        this.log = log;
        manager.Profiler.Add("fog", "C/A Lumina volumetric light", RunKey - 2, RunKey + 2);
        rendererUtilitySearch = System.Threading.Tasks.Task.Run(FindRendererUtility);
    }

    public string State => compileError ?? state;

    public object DebugState => new
    {
#if DEBUG
        selectedLights = DescribeLights(),
#endif
        state,
        compileError,
        grid = volumes == null ? null : $"{volumes.X}×{volumes.Y}×{volumes.Z}",
        far,
        cascades,
        lights = lightCount,
        sceneLights = $"{inventoryCount} active in range, {SceneLights.Hidden} hidden, {SceneLights.Known} light slots",
        imageScale = scale,
        keys = $"run 0x{RunKey:X8}, bind 0x{BindKey:X8}..0x{UnbindKey:X8}",
    };

#if DEBUG
    private object[] DescribeLights()
    {
        var result = new object[selectedLights.Count];
        for (var i = 0; i < result.Length; i++)
        {
            var (light, weight) = selectedLights[i];
            result[i] = new
            {
                slot = light.Slot, type = light.Type.ToString(), range = light.Range, weight,
                position = new[] { light.Position.X, light.Position.Y, light.Position.Z },
                colour = new[] { light.Colour.X * weight, light.Colour.Y * weight, light.Colour.Z * weight },
            };
        }
        return result;
    }
#endif

    private nint FindRendererUtility()
    {
        try
        {
            var site = Plugin.SigScanner.ScanText(SigRendererUtility);   // Dalamud's scanner: the module is already mapped
            return site + 7 + *(int*)(site + 3);
        }
        catch (Exception e)
        {
            log.Warning($"fog volume: RendererUtility not found ({e.Message}); the image scale is taken as 1");
            return 0;
        }
    }

    // ---- main thread ----

    /// <summary>Compiles both passes; on failure the old ones stay. Null when done, else why not.</summary>
    public string? Compile()
    {
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            return "device not ready";
        var dev = (nint)device->D3D11Forwarder;
        var path = manager.ShaderPath(ShaderFile);
        string source;
        try
        {
            source = ShaderSource.Load(path, manager.Values, manager.ParamLayout);
        }
        catch (Exception e)
        {
            return compileError = $"cannot read {path}: {e.Message}";
        }
        var defines = manager.Defines;
        var key = ShaderSource.Key(source, defines);
        if (csLight != 0 && csIntegrate != 0 && key == compiledKey)
            return null;   // unchanged: no rebuild
        var light = Create(dev, source, path, "CSLight", defines, out var e1);
        var integrate = light == 0 ? 0 : Create(dev, source, path, "CSIntegrate", defines, out e1);
        if (light == 0 || integrate == 0)
        {
            D3DCompiler.Release(light);
            compileError = $"volume.hlsl failed: {e1}";
            log.Error($"fog: {compileError}");
            return compileError;
        }
        Retire(csLight);
        Retire(csIntegrate);
        csLight = light;
        csIntegrate = integrate;
        compiledKey = key;
        compileError = null;
        historyValid = false;
        return null;
    }

    private static nint Create(nint dev, string source, string path, string entry,
                               IReadOnlyList<(string Name, string Value)> defines, out string error)
    {
        var code = D3DCompiler.Compile(source, path, entry, "cs_5_0", defines, out error);
        if (code == null)
            return 0;
        var shader = D3D11.CreateShader(dev, D3D11.CreateComputeShaderIndex, code, out var hr);
        if (shader == 0)
            error = $"{entry}: CreateComputeShader hr 0x{hr:X8}";
        return shader;
    }

    /// <summary>Every frame (Update): releases what is due.</summary>
    public void Tick()
    {
        for (var i = releases.Count - 1; i >= 0; i--)
        {
            var (obj, frames) = releases[i];
            if (frames > 1)
            {
                releases[i] = (obj, frames - 1);
                continue;
            }
            D3DCompiler.Release(obj);
            releases.RemoveAt(i);
        }
    }

    private void Retire(nint obj)
    {
        if (obj != 0)
            releases.Add((obj, ReleaseFrames));
    }

    /// <summary>The volumes go (some frames later); the shaders stay. When the fog stops replacing the game's.</summary>
    public void Stop(string why)
    {
        state = why;
        if (volumes != null)
            foreach (var o in volumes.Objects())
                Retire(o);
        volumes = null;
        SceneLights.StopFullCapture(SceneLights.Consumer.Fog);
        Retire(localLightSrv);
        Retire(localLightBuffer);
        localLightSrv = localLightBuffer = 0;
        lightCapacity = 0;
        lightFades.Clear();
#if DEBUG
        selectedLights.Clear();
#endif
        lightCount = inventoryCount = 0;
        historyValid = false;
    }

    /// <summary>Records this frame's passes and the composite's binds; <paramref name="height"/> = the game fog's
    /// cExpHeightFogParam[0..2] (last frame).</summary>
    public void Record(nint context, ReadOnlySpan<Vector4> height)
    {
        frameNumber++;
        if (csLight == 0 || csIntegrate == 0)
        {
            state = compileError ?? "not compiled";
            return;
        }
        var device = Device.Instance();
        var rtm = (byte*)RenderTargetManager.Instance();
        var m = Manager.Instance();
        var camera = m == null ? null : m->MainCamera;
        if (device == null || device->D3D11Forwarder == null || rtm == null || camera == null || camera->IsOrtho)
        {
            state = "no device, targets or perspective camera";
            return;
        }
        var cam = (byte*)camera;
        if ((byte*)&camera->ViewMatrix - cam != CamView || (byte*)&camera->ProjectionMatrix2 - cam != CamProj)
        {
            state = "Render::Camera layout differs from the notes: off";
            return;
        }
        var atlas = *(KernelTexture**)(rtm + RtmAtlas);
        if (atlas == null || *(nint*)((byte*)atlas + TextureSrv) == 0 || atlas->AllocatedWidth == 0)
        {
            state = "no cascade atlas (shadows off?)";
            return;
        }
        var tiles = (int)Math.Clamp(atlas->AllocatedHeight / atlas->AllocatedWidth, 1, 5);

        var aspect = camera->AspectRatio;
        var gy = (uint)Math.Clamp(MathF.Round(GridX / (aspect is > 0.3f and < 6f ? aspect : 16f / 9f)), 40, 200);
        if (!Ensure((nint)device->D3D11Forwarder, GridX, gy, GridZ))
            return;

        // main camera: view (no fourth column kept), jittered projection, last frame's
        Load(cam + CamView, view, affine: true);
        Load(cam + CamProj, proj, affine: false);
        Load(cam + CamPrevView, prevView, affine: true);
        Load(cam + CamPrevProj, prevProj, affine: false);
        var camPos = Position(view);
        Mul(view, proj, vp);
        if (!Invert(vp, inv))
        {
            state = "singular view-projection";
            return;
        }
        var fwd = Vector3.Normalize(Unproject(0, 0) - camPos);
        Vector3 RayAt(double x, double y)
        {
            var r = Unproject(x, y) - camPos;
            return r / Vector3.Dot(r, fwd);
        }
        var ray0 = RayAt(-1, 1);
        var rayU = RayAt(1, 1) - ray0;
        var rayV = RayAt(-1, -1) - ray0;
        if (!float.IsFinite(ray0.X + ray0.Y + ray0.Z + rayU.X + rayV.Y + fwd.X))
        {
            state = "camera rays not finite";
            return;
        }

        // cascades: camera-relative world → cascade clip; stops at the first missing camera
        cascades = 0;
        for (var i = 0; i < tiles; i++)
        {
            var sc = *(byte**)((byte*)m + ManagerSubViews + i * SubViewStride);
            if (sc == null || !Readable(sc))
                break;
            Load(sc + CamView, tmp, affine: true);
            Load(sc + CamProj, tmp2, affine: false);
            Mul(tmp, tmp2, tmp);
            shadow[i] = Relative(tmp, camPos);
            cascades++;
        }
        if (cascades == 0)
        {
            state = "no cascade cameras";
            return;
        }
        far = CascadeFar(shadow, cascades, ray0, rayU, rayV);

        // last frame's clip of this frame's camera-relative points, and the sign of its w in front of the camera
        Mul(prevView, prevProj, tmp);
        var prevClip = Relative(tmp, camPos);
        var ahead = Vector4.Transform(new Vector4(fwd * 10f, 1f), prevClip);
        var wSign = ahead.W >= 0 ? 1f : -1f;

        // reset the history on a jump, a large change of range, or new volumes
        var reset = !historyValid || Vector3.Distance(camPos, lastCamera) > 20f || MathF.Abs(far - lastFar) > 0.2f * far;
        long historyTimestamp = System.Diagnostics.Stopwatch.GetTimestamp();
        float elapsedSeconds = (float)System.Diagnostics.Stopwatch.GetElapsedTime(lastHistoryTimestamp, historyTimestamp).TotalSeconds;
        float historyShare = reset ? 1f : 1f - MathF.Pow(HistoryRetentionAt60Fps, elapsedSeconds * 60f);
        var prevFar = reset ? far : lastFar;
        lastCamera = camPos;
        lastFar = far;

        ReadScale();
        var env = (byte*)EnvManager.Instance();
        var travel = env == null ? -Vector3.UnitY : *(Vector3*)(env + EnvSunDirection);
        if (!(MathF.Abs(travel.Length() - 1f) < 0.05f))
            travel = -Vector3.UnitY;

        var f = new Frame
        {
            Grid = new Vector4(volumes!.X, volumes.Y, volumes.Z, far),
            Camera = new Vector4(camPos, frameNumber & 0xFFFF),
            Ray0 = new Vector4(ray0, 1f),
            RayU = new Vector4(rayU, scale),
            RayV = new Vector4(rayV, historyShare),
            Forward = new Vector4(fwd, wSign),
            SunDir = new Vector4(-Vector3.Normalize(travel), cascades),
            Prev = new Vector4(prevFar, 0, tiles, 0),   // z: tiles in the atlas (cascades with a camera may be fewer)
            PrevClip = prevClip,
            Shadow0 = shadow[0], Shadow1 = shadow[1], Shadow2 = shadow[2], Shadow3 = shadow[3], Shadow4 = shadow[4],
            Height0 = height.Length > 0 ? height[0] : default,
            Height1 = height.Length > 1 ? height[1] : default,
            Height2 = height.Length > 2 ? height[2] : default,
        };

        var source = SceneLights.GetAll(camPos, SceneLights.Consumer.Fog);
        inventoryCount = source.Length;
        if (!EnsureLightBuffer((nint)device->D3D11Forwarder, (uint)source.Length))
        {
            state = "could not allocate the local light buffer";
            historyValid = false;
            return;
        }
        var gpuLights = source.IsEmpty ? null : (GpuLight*)((Context*)context)->AllocateCommand((ulong)(source.Length * sizeof(GpuLight)));
        if (!source.IsEmpty && gpuLights == null)
        {
            state = "command memory full";
            historyValid = false;
            return;
        }

#if DEBUG
        selectedLights.Clear();
#endif
        lightCount = 0;
        long now = System.Environment.TickCount64;
        // Brief gaps in the game light list should preserve a returning light's fade progress.
        foreach (var (slot, fade) in lightFades)
            if (now - fade.LastSeen > LightFadeRetentionMilliseconds)
                lightFades.Remove(slot);
        foreach (var l in source)
        {
            var rel = l.Position - camPos;
            long started = lightFades.TryGetValue(l.Slot, out var fade) ? fade.Started : now;
            lightFades[l.Slot] = (started, now);
            float centerDepth = Vector3.Dot(rel, fwd);
            if (centerDepth + l.Range <= 0f || centerDepth - l.Range >= far)
                continue;
            float weight = SmoothUnit((now - started) / LightFadeMilliseconds)
                * SmoothUnit((SceneLights.Reach - l.Distance) / LightReachFeather);
            gpuLights[lightCount++] = new GpuLight
            {
                PositionRange = new Vector4(rel, l.Range),
                ColourExponent = new Vector4(l.Colour * weight, l.Exponent),
                Spot = new Vector4(l.Axis, l.CosOuter),
                Falloff = new Vector4(l.InvFalloff, l.CosInner, 0, 0),
            };
#if DEBUG
            selectedLights.Add((l, weight));
#endif
        }
        f.Counts = new Vector4(lightCount, 0, 0, Magic);

        var prev = current;
        current ^= 1;
        var run = new RunArg
        {
            CsLight = csLight, CsIntegrate = csIntegrate, Buffer = buffer, Linear = linear, Compare = compare,
            HistorySrv = volumes.LightSrv[prev], LightUav = volumes.LightUav[current], LightSrv = volumes.LightSrv[current],
            LocalLightBuffer = localLightBuffer, LocalLightSrv = localLightSrv, LocalLights = gpuLights,
            IntegratedUav = volumes.IntegratedUav, Atlas = atlas,
            X = volumes.X, Y = volumes.Y, Z = volumes.Z, Frame = f,
        };
        var debug = manager.Values.TryGetValue("VOL_DEBUG", out var d) ? (int)d : 0;
        var bind = new BindArg
        {
            Buffer = buffer, IntegratedSrv = volumes.IntegratedSrv, Linear = linear, Compare = compare,
            Atlas = debug == 2 ? atlas : null, Mask = debug == 2 ? *(KernelTexture**)(rtm + RtmSunMask) : null,
        };
        var paramsBound = manager.Params.PushBindCompute(context, ParamsBindKey);
        var ran = paramsBound && RenderHook.PushCallback(context, RunKey, &Run, run);
        if (paramsBound)
            manager.Params.PushUnbindCompute(context, ParamsUnbindKey);   // also when the run could not be pushed
        if (!ran)
        {
            state = "command memory full";
            historyValid = false;
            return;
        }
        if (RenderHook.PushCallback(context, BindKey, &Bind, bind))
            RenderHook.PushCallback(context, UnbindKey, &Bind, new BindArg());
        historyValid = true;
        lastHistoryTimestamp = historyTimestamp;
        state = $"on: {volumes.X}×{volumes.Y}×{volumes.Z} to {far:0} m, {cascades} cascades, {lightCount} lights" +
                (debug != 0 ? $", debug view {debug}" : "");
    }

    private bool EnsureLightBuffer(nint device, uint count)
    {
        if (lightCapacity >= count)
            return true;
        uint capacity = BitOperations.RoundUpToPowerOf2(count);
        var next = D3D11.CreateStructuredBuffer(device, capacity, (uint)sizeof(GpuLight), D3D11.BindShaderResource, out _);
        var srv = next == 0 ? 0 : D3D11.CreateShaderResourceView(device, next, out _);
        if (srv == 0)
        {
            D3DCompiler.Release(next);
            return false;
        }
        Retire(localLightSrv);
        Retire(localLightBuffer);
        (localLightBuffer, localLightSrv, lightCapacity) = (next, srv, capacity);
        return true;
    }

    private static float SmoothUnit(float value)
    {
        float t = Math.Clamp(value, 0f, 1f);
        return t * t * (3f - 2f * t);
    }

    // cascade camera objects found readable (they live as long as the ShadowManager; VirtualQuery once per pointer)
    private readonly HashSet<nint> readable = new();

    private bool Readable(byte* camera)
    {
        if (readable.Contains((nint)camera))
            return true;
        var probe = stackalloc byte[CamProj + 64];
        if (!ModuleInfo.TryRead((nint)camera, CamProj + 64, probe))
            return false;
        if (readable.Count > 64)
            readable.Clear();
        readable.Add((nint)camera);
        return true;
    }

    private bool Ensure(nint dev, uint x, uint y, uint z)
    {
        if (buffer == 0)
            buffer = D3D11.CreateConstantBuffer(dev, (uint)sizeof(Frame), out _);
        if (linear == 0)
            linear = D3D11Views.CreateLinearClampSampler(dev);
        if (compare == 0)
            compare = CreateCompareSampler(dev);
        if (buffer == 0 || linear == 0 || compare == 0)
        {
            state = "could not create the constant buffer or samplers";
            return false;
        }
        if (volumes != null && volumes.X == x && volumes.Y == y && volumes.Z == z)
            return true;
        Stop("creating the volumes");
        var v = new Volumes { X = x, Y = y, Z = z };
        var ok = true;
        for (var i = 0; i < 2; i++)
            ok &= CreateVolume(dev, x, y, z, out v.Light[i], out v.LightSrv[i], out v.LightUav[i]);
        ok &= CreateVolume(dev, x, y, z, out v.Integrated, out v.IntegratedSrv, out v.IntegratedUav);
        if (!ok)
        {
            foreach (var o in v.Objects())
                D3DCompiler.Release(o);
            state = "could not create the volumes";
            return false;
        }
        volumes = v;
        historyValid = false;
        return true;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Texture3DDesc
    {
        public uint Width, Height, Depth, MipLevels, Format, Usage, BindFlags, CpuAccessFlags, MiscFlags;
    }

    /// <summary>RGBA16F Texture3D with an SRV and a UAV (ID3D11Device::CreateTexture3D, 6).</summary>
    private static bool CreateVolume(nint dev, uint x, uint y, uint z, out nint texture, out nint srv, out nint uav)
    {
        var desc = new Texture3DDesc
        {
            Width = x, Height = y, Depth = z, MipLevels = 1, Format = D3D11.FormatR16G16B16A16Float,
            BindFlags = D3D11.BindShaderResource | D3D11.BindUnorderedAccess,
        };
        nint t = 0;
        var hr = ((delegate* unmanaged<nint, Texture3DDesc*, void*, nint*, int>)(*(void***)dev)[6])(dev, &desc, null, &t);
        texture = hr < 0 ? 0 : t;
        srv = texture == 0 ? 0 : D3D11.CreateShaderResourceView(dev, texture, out _);
        uav = texture == 0 ? 0 : D3D11.CreateUnorderedAccessView(dev, texture, out _);
        return texture != 0 && srv != 0 && uav != 0;
    }

    /// <summary>Bilinear comparison, LESS_EQUAL, clamped (the cascade maps use standard Z: lit when not further than
    /// the stored depth).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct SamplerDesc
    {
        public uint Filter, AddressU, AddressV, AddressW;
        public float MipLodBias;
        public uint MaxAnisotropy, ComparisonFunc;
        public float B0, B1, B2, B3, MinLod, MaxLod;
    }

    private static nint CreateCompareSampler(nint dev)
    {
        var desc = new SamplerDesc
        {
            Filter = 0x94 /* COMPARISON_MIN_MAG_LINEAR_MIP_POINT */, AddressU = 3, AddressV = 3, AddressW = 3,
            MaxAnisotropy = 1, ComparisonFunc = 4 /* LESS_EQUAL */, MinLod = 0, MaxLod = float.MaxValue,
        };
        nint sampler = 0;
        var hr = ((delegate* unmanaged<nint, SamplerDesc*, nint*, int>)(*(void***)dev)[23])(dev, &desc, &sampler);
        return hr < 0 ? 0 : sampler;
    }

    private void ReadScale()
    {
        if (rendererUtility == 0 && rendererUtilitySearch.IsCompletedSuccessfully)
            rendererUtility = rendererUtilitySearch.Result;
        if (rendererUtility == 0)
            return;
        var ru = *(byte**)rendererUtility;
        if (ru == null)
            return;
        var v = *(float*)(ru + RuCommonScale);
        if (v is >= 0.05f and <= 4f)
            scale = v;
    }

    /// <summary>The largest view depth (30..300 m) at which the screen's four corner rays are still inside a cascade's
    /// box: where the cascades end.</summary>
    private static float CascadeFar(Matrix4x4[] boxes, int count, Vector3 ray0, Vector3 rayU, Vector3 rayV)
    {
        bool InBox(Vector3 r, Matrix4x4 m)
        {
            var p = Vector4.Transform(new Vector4(r, 1f), m);
            if (!(p.W > 0))
                return false;
            p /= p.W;
            return MathF.Abs(p.X) <= 1f && MathF.Abs(p.Y) <= 1f && p.Z >= 0f && p.Z <= 1f;
        }
        bool Inside(float depth)
        {
            for (var c = 0; c < 4; c++)
            {
                var r = depth * (ray0 + (c & 1) * rayU + (c >> 1) * rayV);
                var any = false;
                for (var i = 0; i < count && !any; i++)
                    any = InBox(r, boxes[i]);
                if (!any)
                    return false;
            }
            return true;
        }
        float lo = 1f, hi = 1000f;
        if (!Inside(lo))
            return 100f;
        for (var i = 0; i < 24; i++)
        {
            var mid = 0.5f * (lo + hi);
            if (Inside(mid))
                lo = mid;
            else
                hi = mid;
        }
        return Math.Clamp(lo, 30f, 300f);
    }

    // ---- matrices (row vectors: clip = (world, 1) · View · Proj) ----

    private static void Load(byte* p, double[] m, bool affine)
    {
        var f = (float*)p;
        for (var i = 0; i < 16; i++)
            m[i] = f[i];
        if (affine)
        {
            m[3] = m[7] = m[11] = 0;
            m[15] = 1;
        }
    }

    /// <summary>World position of a row-vector view matrix's camera.</summary>
    private static Vector3 Position(double[] v)
    {
        double tx = v[12], ty = v[13], tz = v[14];
        return new Vector3((float)-(tx * v[0] + ty * v[1] + tz * v[2]), (float)-(tx * v[4] + ty * v[5] + tz * v[6]),
                           (float)-(tx * v[8] + ty * v[9] + tz * v[10]));
    }

    /// <summary>r = a · b (r may be a or b).</summary>
    private static void Mul(double[] a, double[] b, double[] r)
    {
        var s = stackalloc double[16];
        for (var i = 0; i < 4; i++)
        for (var j = 0; j < 4; j++)
        {
            double sum = 0;
            for (var k = 0; k < 4; k++)
                sum += a[i * 4 + k] * b[k * 4 + j];
            s[i * 4 + j] = sum;
        }
        for (var i = 0; i < 16; i++)
            r[i] = s[i];
    }

    /// <summary>The matrix that takes camera-relative points (world − camera) where m takes world points:
    /// Translate(camera) · m, in double, then to float.</summary>
    private static Matrix4x4 Relative(double[] m, Vector3 camera)
    {
        float T(int j) => (float)(camera.X * m[j] + camera.Y * m[4 + j] + camera.Z * m[8 + j] + m[12 + j]);
        return new Matrix4x4((float)m[0], (float)m[1], (float)m[2], (float)m[3], (float)m[4], (float)m[5], (float)m[6],
                             (float)m[7], (float)m[8], (float)m[9], (float)m[10], (float)m[11], T(0), T(1), T(2), T(3));
    }

    private Vector3 Unproject(double x, double y)
    {
        double z = 0.5, w = 1;
        var r = stackalloc double[4];
        for (var j = 0; j < 4; j++)
            r[j] = x * inv[j] + y * inv[4 + j] + z * inv[8 + j] + w * inv[12 + j];
        return new Vector3((float)(r[0] / r[3]), (float)(r[1] / r[3]), (float)(r[2] / r[3]));
    }

    /// <summary>Gauss-Jordan with partial pivoting; false if singular.</summary>
    private static bool Invert(double[] a, double[] inv)
    {
        var m = stackalloc double[16];
        for (var i = 0; i < 16; i++)
        {
            m[i] = a[i];
            inv[i] = i % 5 == 0 ? 1 : 0;
        }
        for (var c = 0; c < 4; c++)
        {
            var pivot = c;
            for (var r = c + 1; r < 4; r++)
                if (Math.Abs(m[r * 4 + c]) > Math.Abs(m[pivot * 4 + c]))
                    pivot = r;
            if (Math.Abs(m[pivot * 4 + c]) < 1e-12)
                return false;
            if (pivot != c)
                for (var k = 0; k < 4; k++)
                {
                    (m[c * 4 + k], m[pivot * 4 + k]) = (m[pivot * 4 + k], m[c * 4 + k]);
                    (inv[c * 4 + k], inv[pivot * 4 + k]) = (inv[pivot * 4 + k], inv[c * 4 + k]);
                }
            var d = m[c * 4 + c];
            for (var k = 0; k < 4; k++)
            {
                m[c * 4 + k] /= d;
                inv[c * 4 + k] /= d;
            }
            for (var r = 0; r < 4; r++)
            {
                if (r == c)
                    continue;
                var factor = m[r * 4 + c];
                if (factor == 0)
                    continue;
                for (var k = 0; k < 4; k++)
                {
                    m[r * 4 + k] -= factor * m[c * 4 + k];
                    inv[r * 4 + k] -= factor * inv[c * 4 + k];
                }
            }
        }
        return true;
    }

    // ---- render thread ----

    [UnmanagedCallersOnly]
    private static void Run(void* argument)
    {
        try
        {
            var a = (RunArg*)argument;
            var ctx = RenderHook.D3DContext();
            var atlas = a->Atlas == null ? 0 : *(nint*)((byte*)a->Atlas + TextureSrv);
            if (ctx == 0 || atlas == 0)
                return;
            D3D11State saved;
            D3D11State.Capture(&saved, ctx);
            try
            {
                D3D11.UpdateSubresource(ctx, a->Buffer, &a->Frame);
                uint lightCount = (uint)a->Frame.Counts.X;
                if (lightCount != 0)
                    D3D11.UpdateBufferPrefix(ctx, a->LocalLightBuffer, a->LocalLights, lightCount * (uint)sizeof(GpuLight));
                var b = a->Buffer;
                ((delegate* unmanaged<nint, uint, uint, nint*, void>)(*(void***)ctx)[71])(ctx, TextureSlots.VolumeFrame, 1, &b);
                D3D11Views.CsSetSampler(ctx, 0, a->Linear);
                D3D11Views.CsSetSampler(ctx, 1, a->Compare);

                // light + temporal
                D3D11Views.CsSetShaderResource(ctx, 0, a->HistorySrv);
                D3D11Views.CsSetShaderResource(ctx, 1, atlas);
                D3D11Views.CsSetShaderResource(ctx, 3, a->LocalLightSrv);
                D3D11Views.CsSetUnorderedAccessView(ctx, 0, a->LightUav);
                D3D11State.CsSetShader(ctx, a->CsLight);
                D3D11.Dispatch(ctx, (a->X + 7) / 8, (a->Y + 7) / 8, (a->Z + BlockDepth - 1) / BlockDepth);
                D3D11Views.CsSetUnorderedAccessView(ctx, 0, 0);
                D3D11Views.CsSetShaderResource(ctx, 0, 0);
                D3D11Views.CsSetShaderResource(ctx, 1, 0);
                D3D11Views.CsSetShaderResource(ctx, 3, 0);

                // integrate
                D3D11Views.CsSetShaderResource(ctx, 2, a->LightSrv);
                D3D11Views.CsSetUnorderedAccessView(ctx, 0, a->IntegratedUav);
                D3D11State.CsSetShader(ctx, a->CsIntegrate);
                D3D11.Dispatch(ctx, (a->X + 7) / 8, (a->Y + 7) / 8, 1);
                D3D11Views.CsSetUnorderedAccessView(ctx, 0, 0);
                D3D11Views.CsSetShaderResource(ctx, 2, 0);
                D3D11State.CsSetShader(ctx, 0);
                b = 0;
                ((delegate* unmanaged<nint, uint, uint, nint*, void>)(*(void***)ctx)[71])(ctx, TextureSlots.VolumeFrame, 1, &b);
            }
            finally
            {
                D3D11State.Restore(&saved, ctx);
            }
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("fog", nameof(Run), e);   // nothing may leave a render-thread callback
        }
    }

    [UnmanagedCallersOnly]
    private static void Bind(void* argument)
    {
        try
        {
            var a = (BindArg*)argument;
            var ctx = RenderHook.D3DContext();
            if (ctx == 0)
                return;
            if (a->Buffer == 0)
            {
                RestoreGameSlots(ctx);
                return;
            }
            SaveGameSlots(ctx);
            D3D11Views.PsSetConstantBuffer(ctx, TextureSlots.VolumeFrame, a->Buffer);
            D3D11Views.PsSetShaderResource(ctx, TextureSlots.Volume, a->IntegratedSrv);
            D3D11Views.PsSetSampler(ctx, TextureSlots.VolumeSampler, a->Linear);
            var atlas = a->Atlas == null ? 0 : *(nint*)((byte*)a->Atlas + TextureSrv);
            var mask = a->Mask == null ? 0 : *(nint*)((byte*)a->Mask + TextureSrv);
            if (atlas != 0)
            {
                D3D11Views.PsSetShaderResource(ctx, TextureSlots.VolumeAtlas, atlas);
                D3D11Views.PsSetShaderResource(ctx, TextureSlots.VolumeMask, mask);
                D3D11Views.PsSetSampler(ctx, TextureSlots.VolumeCompare, a->Compare);
            }
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("fog", nameof(Bind), e);   // nothing may leave a render-thread callback
        }
    }

    /// <summary>
    /// What the game had in our PS slots (b8, t4..t6, s4, s5) when the bind ran, put back at the unbind. The callbacks
    /// run with flags 0 (no state reset around them), so the engine's state cache still holds these: a later draw that
    /// wants the same view in one of the slots skips the set and must find it there, not null. Render thread only.
    /// </summary>
    private struct GameSlots
    {
        public nint Frame, Volume, Atlas, Mask, Sampler, Compare;   // AddRef'd by the Get calls
        public int Held;
    }

    private static GameSlots gameSlots;

    private static void SaveGameSlots(nint ctx)
    {
        if (gameSlots.Held != 0)
            ReleaseGameSlots();   // an unbind that never ran (its command was not recorded)
        var v = *(void***)ctx;
        fixed (GameSlots* g = &gameSlots)
        {
            ((delegate* unmanaged<nint, uint, uint, nint*, void>)v[77])(ctx, TextureSlots.VolumeFrame, 1, &g->Frame);    // PSGetConstantBuffers
            ((delegate* unmanaged<nint, uint, uint, nint*, void>)v[73])(ctx, TextureSlots.Volume, 1, &g->Volume);        // PSGetShaderResources
            ((delegate* unmanaged<nint, uint, uint, nint*, void>)v[73])(ctx, TextureSlots.VolumeAtlas, 1, &g->Atlas);
            ((delegate* unmanaged<nint, uint, uint, nint*, void>)v[73])(ctx, TextureSlots.VolumeMask, 1, &g->Mask);
            ((delegate* unmanaged<nint, uint, uint, nint*, void>)v[75])(ctx, TextureSlots.VolumeSampler, 1, &g->Sampler); // PSGetSamplers
            ((delegate* unmanaged<nint, uint, uint, nint*, void>)v[75])(ctx, TextureSlots.VolumeCompare, 1, &g->Compare);
        }
        gameSlots.Held = 1;
    }

    private static void RestoreGameSlots(nint ctx)
    {
        // without a saved set (cannot happen: the unbind is recorded only after the bind) the slots are cleared
        D3D11Views.PsSetConstantBuffer(ctx, TextureSlots.VolumeFrame, gameSlots.Frame);
        D3D11Views.PsSetShaderResource(ctx, TextureSlots.Volume, gameSlots.Volume);
        D3D11Views.PsSetShaderResource(ctx, TextureSlots.VolumeAtlas, gameSlots.Atlas);
        D3D11Views.PsSetShaderResource(ctx, TextureSlots.VolumeMask, gameSlots.Mask);
        D3D11Views.PsSetSampler(ctx, TextureSlots.VolumeSampler, gameSlots.Sampler);
        D3D11Views.PsSetSampler(ctx, TextureSlots.VolumeCompare, gameSlots.Compare);
        ReleaseGameSlots();
    }

    private static void ReleaseGameSlots()
    {
        D3DCompiler.Release(gameSlots.Frame);
        D3DCompiler.Release(gameSlots.Volume);
        D3DCompiler.Release(gameSlots.Atlas);
        D3DCompiler.Release(gameSlots.Mask);
        D3DCompiler.Release(gameSlots.Sampler);
        D3DCompiler.Release(gameSlots.Compare);
        gameSlots = default;
    }

    public void Dispose()
    {
        // the caller waits out recorded commands first (FogFeature.Dispose)
        foreach (var (obj, _) in releases)
            D3DCompiler.Release(obj);
        releases.Clear();
        if (volumes != null)
            foreach (var o in volumes.Objects())
                D3DCompiler.Release(o);
        volumes = null;
        SceneLights.StopFullCapture(SceneLights.Consumer.Fog);
        D3DCompiler.Release(localLightSrv);
        D3DCompiler.Release(localLightBuffer);
        localLightSrv = localLightBuffer = 0;
        foreach (var o in new[] { csLight, csIntegrate, buffer, linear, compare })
            D3DCompiler.Release(o);
        csLight = csIntegrate = buffer = linear = compare = 0;
    }
}
