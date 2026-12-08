using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;

namespace FFXIVLumina.Features.EnvProbe;

/// <summary>
/// The env cube, shared by the features that read it (the Water feature, through its envprobe part): one instance,
/// running while at least one user holds it (<see cref="Acquire"/>, <see cref="Release"/>); <see cref="Update"/> and
/// <see cref="Record"/> are called from each user's Update and Record and run once per frame however many call them.
/// A cube map around the camera of the basic static scenery, rasterized by the game
/// (<see cref="CaptureViews"/>: terrain and the BG objects <see cref="StaticFilter"/> keeps, a face only when it is due:
/// missing, the camera moved <see cref="CubeMove"/> from where it was drawn, the weather or Eorzea hour changed, or
/// CUBE_NEAR changed), so the water reflects what is behind and beside the camera where its SSR finds nothing.
/// Each frame one type-0xE callback at stage 9 order 0x40310 turns this frame's captured face into the cube's surfaces
/// (two face arrays) and relights that face plus one more, round robin, into the radiance cube (Water/EnvProbe/
/// capture.hlsl) as the game lights its BG pixels: its directional light and its BG ambient (the light probes and the BG
/// ambient), from the constants of the last published frame's lighting and composite draws (<see cref="ReadLighting"/>).
/// The radiance cube is bound to the PS (t<see cref="TextureSlots.ProbeColor"/>, b<see cref="TextureSlots.ProbeFrame"/>)
/// between the sort keys a caller asks for (<see cref="RecordBind"/>; the water: from 0x403EE to the end of stage 9).
/// A face drawn from more than <see cref="StaleDistance"/> away from the camera is ignored (teleports, zone changes).
/// CUBE_NEAR is the Water feature's tunable (Water/water_surface.hlsl). A render-thread or culling-worker fault stops the
/// cube for this session (owner "envprobe"); a start that fails is retried every <see cref="RetryFrames"/> frames.
/// </summary>
internal sealed unsafe partial class EnvProbeService : IDisposable
{
    private static EnvProbeService? shared;
    private static int registered;
    private static int faultFlag;   // set by a callback that threw (any thread)
    private static string? faultSite;   // the first one

    /// <summary>A user's handle, from its constructor; pair with <see cref="Unregister"/> in its Dispose (the last one
    /// disposes the cube).</summary>
    public static EnvProbeService Register(FeatureManager manager)
    {
        shared ??= new EnvProbeService(manager);
        registered++;
        return shared;
    }

    public static void Unregister()
    {
        if (--registered > 0 || shared == null)
            return;
        shared.Dispose();
        shared = null;
    }

    /// <summary>A render-thread callback or culling-worker detour threw: reported, and the cube stops on the next
    /// Update for this session.</summary>
    public static void Fault(string site, Exception e)
    {
        Interlocked.CompareExchange(ref faultSite, site, null);
        Volatile.Write(ref faultFlag, 1);
        NativeGuard.Fault("envprobe", site, e);
    }

    private const int RetryFrames = 120;   // as FeatureManager's retry of a feature that could not start
    private readonly HashSet<object> users = new();
    private int retryFrame;
    private long updatedFrame = -1, recordedFrame = -1, boundFrame = -1;
    private bool recordedOk;
    private string? startError;

    /// <summary>On: the capture, pipeline and cube are being made and kept.</summary>
    public bool Running { get; private set; }

    /// <summary>Holds the cube for <paramref name="user"/>, starting it if it is the first; null when running, else why
    /// not (still held: retried every <see cref="RetryFrames"/> frames unless it faulted).</summary>
    public string? Acquire(object user)
    {
        users.Add(user);
        return Running ? null : Start();
    }

    public void Release(object user)
    {
        if (users.Remove(user) && users.Count == 0)
            StopRunning();
    }

    private readonly HashSet<object> lightingUsers = new();

    /// <summary>Only the game's BG lighting constants (<see cref="AmbientBytes"/>, <see cref="LightingView"/>,
    /// <see cref="SceneScale"/>) for <paramref name="user"/>: read in <see cref="Update"/> even while no one holds the
    /// cube (no capture; the read alone costs a few µs).</summary>
    public void AcquireLighting(object user) => lightingUsers.Add(user);

    public void ReleaseLighting(object user) => lightingUsers.Remove(user);

    private string? Start()
    {
        if (Volatile.Read(ref faultFlag) != 0)
            return FaultText;
        if (Running)
            return null;
        var error = OnEnable();
        Running = error == null;
        startError = error;
        retryFrame = 0;
        return error;
    }

    private void StopRunning()
    {
        if (!Running)
            return;
        Running = false;
        OnDisable();
    }

    private static long FrameId()
    {
        var f = FFXIVClientStructs.FFXIV.Client.System.Framework.Framework.Instance();
        return f == null ? 0 : f->FrameCounter;
    }

    private const string ShaderFile = "Water/EnvProbe/capture.hlsl";
    private const string LevelFile = "Water/EnvProbe/water_level.hlsl";
    // Fixed settings: texels per face edge, faces drawn per frame at most while faces are due (each costs about
    // 0.5-0.9 ms main-thread CPU; the third capture view is Skylighting's), how far (units) the faces see, and how far
    // (units) the camera moves before a face is drawn again.
    // CubeResolution and CubeFar must match probe.hlsli's CUBE_RESOLUTION and CUBE_FAR.
    private const uint CubeResolution = 256;
    private const int CubeFaces = 1;
    private const float CubeFar = 700f;
    private const float CubeMove = 6f;
    private const float DefaultNear = 25f;   // CUBE_NEAR when the tunable is missing
    private const uint LevelKey = 0xCA000200;   // after the water Z draws (0xCA000000) and their depth copy (0xCA000001)
    // the sun's cascades as Features/Fog/FogVolume.cs reads them: the atlas RTM+0x128 (D16, standard Z, one W × W tile per
    // cascade stacked in y), the cascade cameras at Render::Manager+0x2F08 + i·0x18 (view +0x10, projection +0x50)
    private const uint ResolveKey = 0xC9040310;
    private const float StaleDistance = 30f;
    private const float Near = 0.25f;
    private const long RetireMilliseconds = 500;
    private const int GTargets = 6;   // per captured face: G0..G4 and depth
    // the game's BG lighting the cube is lit with (ReadLighting), from the main view's last published frame:
    // bg_composite/ps0 (a Draw in stage 6 from 0xC6000000: g_AmbientParamArray at b2, g_BGAmbientParameter at b3) and
    // directionallighting/ps11 (a DrawIndexed at 0xC3000032: g_LightParam at b2, g_DirectionalShadowParameter at b5)
    private const uint CompositeFrom = 0xC6000000, CompositeTo = 0xC6010000;
    private const uint LightingFrom = 0xC3000032, LightingTo = 0xC3000033;
    private const int AmbientArrayVec4 = 772, LightParamVec4 = 25, ShadowParamVec4 = 6;

    [StructLayout(LayoutKind.Sequential)]
    private struct Pipeline
    {
        public nint Resolve, Relight, Constants, RelightConstants, AmbientConstants, ProbeConstants, Level, LevelConstants;
        public nint Compare;    // the cascade atlas's comparison sampler (s0)
    }

    /// <summary>
    /// The cube: per face its surfaces (albedo: RGBA8 √albedo, baked visibility; geometry: RGBA16F octahedral normal,
    /// emissive / albedo, distance), written by the resolve, and the lit radiance cube (RGBA16F: rgb, distance) the water
    /// reads. The distance lives in the geometry array too: the relight cannot read the radiance cube it writes (no typed
    /// UAV loads of RGBA16F in D3D11).
    /// </summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Cube
    {
        public uint Resolution;
        public int Cleared;   // set by the render thread after the first clear
        public nint Albedo, AlbedoSrv, AlbedoUav;
        public nint Geometry, GeometrySrv, GeometryUav;
        public nint Radiance, RadianceCube, RadianceUav;
        public nint Level, LevelSrv, LevelUav;          // 1×1 RGBA32F: the water height (water_level.hlsl)
    }

    /// <summary>cbuffer Resolve (capture.hlsl).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct ResolveConstants
    {
        public Vector4 Right, Up, Forward, DepthTerms, Centre;
        public uint Face, Size, Pad0, Pad1;
    }

    /// <summary>cbuffer Relight (capture.hlsl).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct RelightConstants
    {
        public uint F0, F1, F2, F3;
        public uint Count, Size, Pad0, Pad1;
        public Vector4 View0, View1, View2;   // world → view rows (w: translation) of the frame the lighting was read from
        public Vector4 Face0, Face1, Face2, Face3, Face4, Face5;   // where each face was drawn from (world)
        public Vector4 BgAmbient;              // g_BGAmbientParameter
        public Vector4 LightDirection, LightColour, LightAttenuation;   // g_LightParam m_Direction (view), m_DiffuseColor, m_Attenuation
        public Vector4 ShadowDistance, ShadowMap;                      // g_DirectionalShadowParameter m_ShadowDistance, m_ShadowMapParameter
        public Matrix4x4 Cascade0, Cascade1, Cascade2, Cascade3, Cascade4;   // world → cascade clip (row vectors)
        public Vector4 CascadeInfo;            // x: cascades found, y: tiles in the atlas
    }

    /// <summary>cbuffer AmbientParamArray (capture.hlsl, CS b2): the game's g_AmbientParamArray as bg_composite read it.</summary>
    private struct AmbientArray
    {
        public fixed byte Bytes[AmbientArrayVec4 * 16];
    }

    /// <summary>cbuffer ProbeFrame (probe.hlsli).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct ProbeConstants
    {
        public Vector4 Face0, Face1, Face2, Face3, Face4, Face5;
    }

    // up to KernelOffsets.Views.CaptureCount faces: their G0..G4 and depth (Kernel textures) and constants; then the relight
#pragma warning disable CS0649   // written through pointers
    private struct FrameArg
    {
        public Pipeline* Pipeline;
        public Cube* Cube;
        public Readback* Readback;
        public int Count;
        public fixed long Textures[KernelOffsets.Views.CaptureCount * GTargets];
        public ResolveConstants Ca, Cb, Cc;
        public RelightConstants Relight;
        public AmbientArray Ambient;
        public KernelTexture* Atlas;   // the cascade atlas (null: no shadows, the relight's mask is 1)
    }
#pragma warning restore CS0649

    /// <summary>cbuffer Level (water_level.hlsl).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct LevelConstants
    {
        public Vector4 Proj, DepthTerms, WorldY;
        public Vector2 RenderSize, Pad;
    }

    private struct LevelArg
    {
        public Pipeline* Pipeline;
        public Cube* Cube;
        public KernelTexture* Depth, Position;
        public LevelConstants Constants;
    }

    private struct BindArg
    {
        public Pipeline* Pipeline;   // null: unbind
        public Cube* Cube;
        public ProbeConstants Constants;
    }

    private readonly FeatureManager manager;
    private readonly List<(nint Block, bool IsCube, long Tick)> retired = new();
    private CaptureViews? capture;
    private string? captureError;
    private StaticFilter? filter;
    private string? filterError;
    private long captureStoppedTick;   // the capture's cameras and targets wait this long before release
    private bool captureRetired;
    private readonly PipelineBuild build = new();   // compiles and creates on a worker (Core/PipelineBuild.cs)
    private Pipeline* pipeline;
    private Cube* cube;
    private string? compiledSource;   // the sources the pipeline was built, or is being built, from
    private string state = "";
    private int resolved;
    private float startedFar;
    private float near = -1;
    private readonly int[] chosenFaces = new int[6];
    private readonly long[] drawnFrame = new long[6];   // capture frame each face was last drawn in
    private readonly bool[] refresh = new bool[6];      // drawn again regardless of the camera (weather, hour, CUBE_NEAR)
    private byte lastWeather;
    private int lastHour = -1;
    private int drawnLast;                              // faces aimed this frame
    private long drawnTotal, framesTotal;
    private long lastTick;
    private readonly Bin[] stats = [new(), new(), new()];
    private long lastRecordTick;
    private Vector3 cameraPos;
    private readonly Vector4[] faces = new Vector4[6];
    private bool createFailed;
    private int relightNext;                            // the round-robin face
    // the game's BG lighting as last read (ReadLighting), and the view it is in
    private readonly byte[] ambientArray = new byte[AmbientArrayVec4 * 16];
    private Vector4 bgAmbient;
    private float sceneScale;   // g_CommonParameter[3].x (bg_composite cb0): the scene colour's encoding scale k; 0 unread
    private string cascadeState = "none read";
    private readonly Vector4[] lightParam = new Vector4[LightParamVec4];
    private readonly Vector4[] shadowParam = new Vector4[ShadowParamVec4];
    // g_CameraParameter.m_ViewMatrix rows (world → view, w: translation) of the composite draw these were read from
    private readonly Vector4[] lightingView = new Vector4[3];
    private Matrix4x4 lastView;
    private double lightingReadMs;   // main thread: ReadLighting, smoothed
    private readonly DrawConstants constants = new();   // the composite's and the directional light's constants
    private long compositeFrame = -1, lightFrame = -1, frameCount;
    private long filterTicksLast, filterTicksTimed, filterFacesTimed;
    private bool filterWarm;   // the first face after a load pays the JIT of the filter's code: not counted

    private EnvProbeService(FeatureManager manager)
    {
        this.manager = manager;
        manager.Profiler.Add("water", "C/9 Lumina cube resolve", ResolveKey - 1, ResolveKey + 1);
    }

    /// <summary>CUBE_NEAR as set in the Water feature's tunables (water_surface.hlsl), else <see cref="DefaultNear"/>.</summary>
    private float NearTunable()
    {
        if (manager.Find("water") is not { } water)
            return DefaultNear;
        var t = manager.Tunables(water).FirstOrDefault(x => x.Name == "CUBE_NEAR");
        return t == null ? DefaultNear : manager.Value(water, t);
    }

    public string Status => Volatile.Read(ref faultFlag) != 0 ? FaultText
        : Running ? state
        : users.Count > 0 ? $"cube off: {startError ?? state}" : "off (the game's baked environment)";

    private static string FaultText => $"cube off for this session: {faultSite} threw (log has the exception)";

    public object DebugState
    {
        get
        {
            var f = filter?.Data;
            return new
            {
                state,
                captureError,
                filter = filter == null ? $"off: {filterError}" : "on",
                filterRejected = f == null ? "" : string.Join(", ", Enumerable.Range(1, 5).Select(i => $"{StaticFilter.Reasons[i]} {f->Rejected[i]}")),
                filterRefines = f == null ? 0 : f->Calls,
                filterWorkerMsPerFace = filterFacesTimed == 0 ? -1
                    : Math.Round(filterTicksTimed * 1000.0 / System.Diagnostics.Stopwatch.Frequency / filterFacesTimed, 4),
                filterFacesTimed,
                filterSamples = f == null ? [] : Samples(f),
                near,
                views = capture == null ? 0 : capture.Active,
                resolution = cube == null ? 0 : (int)cube->Resolution,
                facesResolved = resolved,
                faces = faces.Select((v, i) => $"{i}: {(v.W > 0 ? "ok" : "-")} {v.X:0.0} {v.Y:0.0} {v.Z:0.0}").ToArray(),
                camera = $"{cameraPos.X:0.0} {cameraPos.Y:0.0} {cameraPos.Z:0.0}",
                cpuManagerRenderMs = capture == null ? 0 : Math.Round(capture.RenderMs, 3),
                cpuCaptureRecordMs = capture == null ? 0 : Math.Round(capture.CaptureRecordMs, 3),
                facesPerFrame = framesTotal == 0 ? 0 : Math.Round((double)drawnTotal / framesTotal, 4),
                refreshOn = $"weather {lastWeather}, Eorzea hour {lastHour}",
                due = string.Join(" ", Enumerable.Range(0, 6).Where(i => refresh[i]).Select(i => $"refresh:{i}")),
                frames0 = stats[0].Summary(),
                frames1 = stats[1].Summary(),
                frames2 = stats[2].Summary(),
                composite = compositeFrame < 0 ? "not found yet" : $"read {frameCount - compositeFrame} frames ago",
                lighting = lightFrame < 0 ? "not found yet" : $"read {frameCount - lightFrame} frames ago",
                lightingReadMs = Math.Round(lightingReadMs, 4),
                probes = BitConverter.ToUInt32(ambientArray, 0),
                bgAmbient = V(bgAmbient),
                cascades = cascadeState,
                lightDirection = V(lightParam[1]),
                lightColour = V(lightParam[2]),
                lightAttenuation = V(lightParam[4]),
                shadowDistance = V(shadowParam[4]),
                shadowMap = V(shadowParam[5]),
                lightingView = lightingView.Select(V).ToArray(),
                cameraView = new[] { V(new Vector4(lastView.M11, lastView.M21, lastView.M31, lastView.M41)),
                    V(new Vector4(lastView.M12, lastView.M22, lastView.M32, lastView.M42)),
                    V(new Vector4(lastView.M13, lastView.M23, lastView.M33, lastView.M43)) },
                luminaSun = GameEnvironment.ReadSunLight().ToString(),
            };
        }
    }

    private static string V(Vector4 v) => $"{v.X:G4} {v.Y:G4} {v.Z:G4} {v.W:G4}";

    private static string[] Samples(StaticFilter.State* f)
    {
        var n = Math.Min(f->SampleCount, 8);
        var result = new string[n];
        for (var k = 0; k < n; k++)
        {
            var o = &f->Sample[k * 12];
            result[k] = $"0x{*(nint*)o:X} A {o[4]:G5} {o[5]:G5} {o[6]:G5} {o[7]:G5} B {o[8]:G5} {o[9]:G5} {o[10]:G5} {o[11]:G5}";
        }
        return result;
    }

    // ---- for other users (main thread) ----

    /// <summary>g_AmbientParamArray as the last read bg_composite draw had it (772 float4, view space of
    /// <see cref="LightingView"/>); [0].x (uint) 0 when none was read.</summary>
    public ReadOnlySpan<byte> AmbientBytes => ambientArray;

    /// <summary>World → view rows (w: translation) of the frame <see cref="AmbientBytes"/> was read from.</summary>
    public ReadOnlySpan<Vector4> LightingView => lightingView;

    /// <summary>Frames since the bg_composite constants were last read (long.MaxValue: never).</summary>
    public long CompositeAge => compositeFrame < 0 ? long.MaxValue : frameCount - compositeFrame;

    /// <summary>The scene colour's encoding scale k (stored = √linear · k), 0 until read.</summary>
    public float SceneScale => sceneScale;

    /// <summary>Per face of the radiance cube: where it was drawn from (world), w &gt; 0 when it holds this place.</summary>
    public ReadOnlySpan<Vector4> Faces => faces;

    /// <summary>The radiance cube (TextureCube RGBA16F: rgb lit radiance, a distance: 0 nothing seen, &lt; 0 the water
    /// plane) for a callback recorded this frame after <see cref="Record"/> (released no sooner than 500 ms after it is
    /// retired); 0 when the cube's frame was not recorded this frame.</summary>
    public nint RadianceForRecord => recordedOk && recordedFrame == FrameId() && cube != null ? cube->RadianceCube : 0;

    private string? OnEnable()
    {
        compiledSource = null;
        state = "waiting for the first frame";
        if (capture == null)
        {
            if (captureError != null && createFailed)
                return captureError;   // the game code is not there: do not scan again on every retry
            var tc = System.Diagnostics.Stopwatch.GetTimestamp();
            capture = CaptureViews.Create(out var error);
            LogSlowStep("capture views", tc);
            createFailed = capture == null;
            if (capture == null)
            {
                captureError = error;
                Plugin.Log.Error($"envprobe: {error}");
                return error;
            }
        }
        if (filter == null && filterError == null)
        {
            var tf = System.Diagnostics.Stopwatch.GetTimestamp();
            filter = StaticFilter.Create(out var error);
            LogSlowStep("static filter", tf);
            if (filter == null)
            {
                filterError = error;
                Plugin.Log.Error($"envprobe: static filter off: {error}");
            }
        }
        try
        {
            var tb = System.Diagnostics.Stopwatch.GetTimestamp();
            StartBuild();
            LogSlowStep("shader start", tb);
            state = "compiling the shaders";
            return null;
        }
        catch (Exception e)
        {
            Plugin.Log.Error($"envprobe: {e.Message}");
            return e.Message.Split('\n')[0];
        }
    }

    // logs a start step that took over 20 ms of the main thread (turning the feature on should not stall a frame)
    private static void LogSlowStep(string step, long start)
    {
        var ms = System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        if (ms > 20)
            Plugin.Log.Warning($"slow on: envprobe {step} took {ms:0} ms");
    }

    private void OnDisable()
    {
        build.Cancel();
        filter?.Aim(StaticFilter.NoView, default, 0);
        StopCapture();
        Retire(ref pipeline);
        RetireCube();
        compiledSource = null;
        Array.Clear(faces);
        Array.Clear(refresh);
        drawnLast = 0;
        lastTick = 0;
    }

    private void StopCapture()
    {
        if (capture == null || capture.Active == 0)
            return;
        capture.Stop();
        captureStoppedTick = Environment.TickCount64;
        captureRetired = true;
    }

    public void ShadersChanged()
    {
        if (!Running)
            return;
        try
        {
            StartBuild();
        }
        catch (Exception e)
        {
            state = $"cannot read the shaders (old ones kept): {e.Message.Split('\n')[0]}";
            Plugin.Log.Error($"envprobe: {e.Message}");
        }
    }

    // compiles on a worker (PipelineBuild); the old pipeline, or none, is used until TakeBuild swaps the new one in
    private void StartBuild()
    {
        var capturePath = manager.ShaderPath(ShaderFile);
        var levelPath = manager.ShaderPath(LevelFile);
        var captureSource = ShaderSource.Load(capturePath, manager.Values, manager.ParamLayout);
        var levelSource = ShaderSource.Load(levelPath, manager.Values);
        var source = captureSource + levelSource;   // either file changing rebuilds both
        if (source == compiledSource)
            return;
        compiledSource = source;
        var defines = manager.Defines.ToList();
        var device = Device3D();
        build.Start(device, () => (nint)Build(device, captureSource, capturePath, levelSource, levelPath, defines),
                    b => Release(b, false));
    }

    private void TakeBuild()
    {
        if (!build.TryTake(out var built, out var error))
            return;
        if (error != null)
        {
            state = pipeline == null ? $"shaders failed: {error.Split('\n')[0]}"
                                     : $"recompile failed (old shaders kept): {error.Split('\n')[0]}";
            Plugin.Log.Error($"envprobe: {error}");
            return;
        }
        if (!Running)
        {
            Release(built, false);
            return;
        }
        Retire(ref pipeline);
        pipeline = (Pipeline*)built;
    }

    /// <summary>Main thread, before the game's render update: starts/stops the capture views and aims them (once per
    /// frame; later calls in the same frame do nothing).</summary>
    public void Update()
    {
        var id = FrameId();
        if (id == updatedFrame)
            return;
        updatedFrame = id;
        TakeBuild();
        if (Volatile.Read(ref faultFlag) != 0)
            StopRunning();
        else if (users.Count > 0 && !Running && ++retryFrame >= RetryFrames)
            Start();
        var now = Environment.TickCount64;
        for (var i = retired.Count - 1; i >= 0; i--)
        {
            if (now - retired[i].Tick < RetireMilliseconds)
                continue;
            Release(retired[i].Block, retired[i].IsCube);
            retired.RemoveAt(i);
        }
        if (captureRetired && now - captureStoppedTick >= RetireMilliseconds)
        {
            capture!.Release();
            captureRetired = false;
        }
        if (!Running || capture == null || pipeline == null)
        {
            if (!Running && lightingUsers.Count > 0)
            {
                frameCount++;
                ReadLightingTimed();
            }
            return;
        }
        frameCount++;
        Measure();
        var m = Manager.Instance();
        var camera = m == null ? null : m->MainCamera;
        if (camera == null || camera->IsOrtho)
        {
            filter?.Aim(StaticFilter.NoView, default, 0);
            if (capture.Active != 0)
                capture.SetFaces(cameraPos, default);   // draw nothing
            return;
        }

        const uint resolution = CubeResolution;
        const int count = CubeFaces;
        const float far = CubeFar;
        if (capture.Active != 0 && (capture.Active != count || capture.Size != resolution || far != startedFar))
            StopCapture();
        if (capture.Active == 0)
        {
            filter?.Aim(StaticFilter.NoView, default, 0);
            if (captureRetired)
                return;   // the previous cameras and targets are still in flight
            var error = capture.Start(count, resolution, Near, far);
            if (error != null)
            {
                captureError = error;
                state = $"capture off: {error}";
                Plugin.Log.Error($"envprobe: {error}");
                StopRunning();   // retried every RetryFrames frames while held
                return;
            }
            captureError = null;
            startedFar = far;
            Array.Fill(refresh, true);   // drawn with the new far plane / slots, even where the camera has not moved
        }
        if (cube == null || cube->Resolution != resolution)
        {
            RetireCube();
            try
            {
                cube = CreateCube(resolution);
                Array.Clear(faces);
            }
            catch (Exception e)
            {
                state = $"could not create the cube: {e.Message}";
                return;
            }
        }
        var wantNear = Math.Max(NearTunable(), 0f);
        if (wantNear != near)
        {
            if (near >= 0)
                Array.Fill(refresh, true);   // other objects pass the filter now
            near = wantNear;
        }

        // the game's BG lighting of the last published frame (in that frame's view space)
        ReadLightingTimed();
        // row vectors: view = world · R + T. Only the 3×4 part is meaningful (the last column is not (0,0,0,1)), so
        // the camera position is -T · Rᵀ rather than a 4×4 inverse.
        var view = *(Matrix4x4*)&camera->ViewMatrix;
        lastView = view;
        cameraPos = -new Vector3(
            view.M41 * view.M11 + view.M42 * view.M12 + view.M43 * view.M13,
            view.M41 * view.M21 + view.M42 * view.M22 + view.M43 * view.M23,
            view.M41 * view.M31 + view.M42 * view.M32 + view.M43 * view.M33);
        var chosen = ChooseFaces(CubeMove, capture.Active, out var n);
        capture.SetFaces(cameraPos, chosen[..n]);
        filter?.Aim(n > 0 && FilterOn ? KernelOffsets.Views.CaptureIds[0] : StaticFilter.NoView, cameraPos, near);
        drawnLast = n;
    }

    private void ReadLightingTimed()
    {
        var lightingStart = System.Diagnostics.Stopwatch.GetTimestamp();
        ModuleInfo.BeginReadScope();   // its guarded reads share VirtualQuery results (tens of µs each otherwise)
        try
        {
            ReadLighting();
        }
        finally
        {
            ModuleInfo.EndReadScope();
        }
        var lightingMs = (System.Diagnostics.Stopwatch.GetTimestamp() - lightingStart) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        lightingReadMs = lightingReadMs == 0 ? lightingMs : lightingReadMs * 0.95 + lightingMs * 0.05;
    }

    /// <summary>
    /// The game's BG lighting constants of the last published frame, as its own passes read them: from the first
    /// bg_composite draw of stage 6 (a pixel shader with a 772-float4 cbuffer at b2) g_AmbientParamArray (b2) and
    /// g_BGAmbientParameter (b3) and the view they are in (g_CameraParameter.m_ViewMatrix, b1); from the directional light draw at 0xC3000032 (a pixel shader with a 25-float4 cbuffer at
    /// b2) g_LightParam (b2) and g_DirectionalShadowParameter (b5). Each draw's PS constant snapshot {src, size, id}
    /// (KernelOffsets.DrawStatePsConstants) points at the CPU copy the render thread uploaded. Not found: the last values
    /// stay.
    /// Cost: <see cref="DrawConstants"/> (a shader's reads go through ModuleInfo's VirtualQuery guard only the first time
    /// it is seen; guarding them on every frame would cost about 3 ms of the main thread).
    /// </summary>
    private void ReadLighting()
    {
        if (!constants.BeginFrame())
            return;
        var v = stackalloc Vector4[LightParamVec4];
        // bg_composite: the probes and the BG ambient
        if (constants.Find(CompositeFrom, CompositeTo, 2, AmbientArrayVec4, out var draw))
        {
            fixed (byte* array = ambientArray)
            {
                if (constants.Read(draw, 3, 1, v) && Finite(v, 1)
                    && constants.Read(draw, 2, AmbientArrayVec4, array)
                    && *(uint*)array <= 64)
                {
                    bgAmbient = v[0];
                    compositeFrame = frameCount;
                    if (constants.Read(draw, 0, 4, v) && v[3].X is >= 0.05f and <= 4f)
                        sceneScale = v[3].X;
                    if (constants.Read(draw, 1, 3, v) && Finite(v, 3))   // the view they are in
                        for (var j = 0; j < 3; j++)
                            lightingView[j] = v[j];
                }
                else
                    *(uint*)array = 0;   // a partial read: no probes rather than garbage
            }
        }
        // the directional light
        if (constants.Find(LightingFrom, LightingTo, 2, LightParamVec4, out draw)
            && constants.Read(draw, 2, LightParamVec4, v) && Finite(v, LightParamVec4))
        {
            for (var j = 0; j < LightParamVec4; j++)
                lightParam[j] = v[j];
            if (constants.Read(draw, 5, ShadowParamVec4, v) && Finite(v, ShadowParamVec4))
                for (var j = 0; j < ShadowParamVec4; j++)
                    shadowParam[j] = v[j];
            lightFrame = frameCount;
        }
    }

    private static bool Finite(Vector4* v, int n)
    {
        for (var i = 0; i < n; i++)
            if (!float.IsFinite(v[i].X + v[i].Y + v[i].Z + v[i].W))
                return false;
        return true;
    }

    /// <summary>
    /// The faces to draw this frame, at most <paramref name="max"/>: a face is due when it holds nothing for here, the
    /// camera is more than <paramref name="move"/> from where it was drawn (0: always), or a refresh (weather, Eorzea
    /// hour, CUBE_NEAR) marked it; the longest-undrawn due faces go first. None due: nothing is drawn.
    /// </summary>
    private Span<int> ChooseFaces(float move, int max, out int n)
    {
        // the cube keeps surfaces (albedo, normal, emissive, distance) and is relit every frame, so a light change needs
        // no new faces; what the weather or hour may switch is the scenery itself
        var weather = GameEnvironment.Weather();
        var fw = FFXIVClientStructs.FFXIV.Client.System.Framework.Framework.Instance();
        var hour = fw == null ? -1 : (int)(fw->ClientTime.EorzeaTime / 3600 % 24);
        if (weather != lastWeather || hour != lastHour)
        {
            if (lastHour >= 0)
                Array.Fill(refresh, true);
            lastWeather = weather;
            lastHour = hour;
        }
        n = 0;
        Span<int> due = stackalloc int[6];
        var dueCount = 0;
        for (var f = 0; f < 6; f++)
        {
            var at = new Vector3(faces[f].X, faces[f].Y, faces[f].Z);
            if (faces[f].W <= 0 || refresh[f] || move <= 0 || Vector3.Distance(at, cameraPos) > move)
                due[dueCount++] = f;
        }
        // missing faces first, then the longest undrawn
        for (var k = 0; k < max && k < dueCount; k++)
        {
            var best = k;
            for (var j = k + 1; j < dueCount; j++)
                if (Older(due[j], due[best]))
                    best = j;
            (due[k], due[best]) = (due[best], due[k]);
            chosenFaces[n++] = due[k];
        }
        return chosenFaces;
    }

    private bool Older(int a, int b) =>
        (faces[a].W <= 0) != (faces[b].W <= 0) ? faces[a].W <= 0 : drawnFrame[a] < drawnFrame[b];

    /// <summary>
    /// Main-thread cost per frame by faces drawn in it: the interval from this Update to the next (Manager::Render of
    /// the frame and the wait for the render thread are in it) and Manager::Render alone; and the culling workers' time
    /// in the static filter per drawn face.
    /// </summary>
    private void Measure()
    {
        var now = System.Diagnostics.Stopwatch.GetTimestamp();
        if (lastTick != 0 && capture != null)
        {
            var interval = (now - lastTick) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
            var b = Math.Clamp(drawnLast, 0, 2);
            stats[b].Add(interval, capture.LastRenderMs);
        }
        var f = filter?.Data;
        if (f != null && drawnLast > 0)
        {
            if (filterWarm)
            {
                filterTicksTimed += f->Ticks - filterTicksLast;
                filterFacesTimed += drawnLast;
            }
            filterWarm = true;
        }
        if (f != null)
            filterTicksLast = f->Ticks;
        lastTick = now;
        drawnTotal += drawnLast;
        framesTotal++;
        drawnLast = 0;
    }

    private sealed class Bin
    {
        private readonly double[] intervals = new double[2000], renders = new double[2000];
        private int count;
        public void Add(double interval, double render)
        {
            intervals[count % intervals.Length] = interval;
            renders[count % renders.Length] = render;
            count++;
        }
        public object Summary()
        {
            var k = Math.Min(count, intervals.Length);
            if (k == 0)
                return "none";
            var iv = intervals[..k].OrderBy(x => x).ToArray();
            var rv = renders[..k].OrderBy(x => x).ToArray();
            return $"n {count}, interval median {iv[k / 2]:0.00} p90 {iv[k * 9 / 10]:0.00} max {iv[k - 1]:0.00}, " +
                   $"Manager::Render median {rv[k / 2]:0.000} p90 {rv[k * 9 / 10]:0.000}";
        }
    }

    /// <summary>Debug (bridge /cubefilter): the static filter applied to the cube's faces; switching redraws them.</summary>
    public bool FilterOn
    {
        get => filterOn;
        set
        {
            if (filterOn != value)
                Array.Fill(refresh, true);
            filterOn = value;
        }
    }
    private bool filterOn = true;

    /// <summary>After the main view is recorded (the capture views were recorded before it, this frame); once per frame,
    /// later calls in the same frame do nothing.</summary>
    public void Record(nint context)
    {
        var id = FrameId();
        if (id == recordedFrame)
            return;
        recordedFrame = id;
        recordedOk = false;
        if (!Running || pipeline == null || cube == null || capture == null || capture.Active == 0)
            return;
        var arg = new FrameArg { Pipeline = pipeline, Cube = cube };
        var g = (KernelTexture**)arg.Textures;
        var cs = &arg.Ca;
        var relit = stackalloc uint[4];
        var relitCount = 0;
        for (var i = 0; i < capture.Active; i++)
        {
            var s = &capture.Slots[i];
            if (s->RecordedFrame != capture.Frame)
                continue;   // not drawn this frame: its G-buffer holds another face
            var k = arg.Count++;
            for (var t = 0; t < KernelOffsets.Views.GBufferTargets; t++)
                g[k * GTargets + t] = (KernelTexture*)s->Gbuffer[t];
            g[k * GTargets + 5] = s->Depth;
            cs[k] = new ResolveConstants
            {
                Right = new Vector4(s->Right, 0), Up = new Vector4(s->Up, 0), Forward = new Vector4(s->Forward, 0),
                DepthTerms = s->DepthTerms, Centre = new Vector4(s->Centre, 1), Face = (uint)s->Face, Size = cube->Resolution,
            };
            faces[s->Face] = new Vector4(s->Centre, 1);
            drawnFrame[s->Face] = capture.Frame;
            refresh[s->Face] = false;
            if (relitCount < 3)
                relit[relitCount++] = (uint)s->Face;
        }
        resolved = arg.Count;
        // plus one more face, round robin, so every face follows the light within six frames
        for (var tries = 0; tries < 6 && relitCount < 4; tries++)
        {
            var f = (uint)(relightNext++ % 6);
            var taken = false;
            for (var j = 0; j < relitCount; j++)
                taken |= relit[j] == f;
            if (!taken)
            {
                relit[relitCount++] = f;
                break;
            }
        }
        // faces drawn far from here (teleport, zone change) no longer describe the surroundings
        for (var f = 0; f < 6; f++)
            if (faces[f].W > 0 && Vector3.Distance(new Vector3(faces[f].X, faces[f].Y, faces[f].Z), cameraPos) > StaleDistance)
                faces[f].W = 0;
        arg.Relight = new RelightConstants
        {
            F0 = relit[0], F1 = relit[1], F2 = relit[2], F3 = relit[3], Count = (uint)relitCount, Size = cube->Resolution,
            View0 = lightingView[0], View1 = lightingView[1], View2 = lightingView[2],
            Face0 = faces[0], Face1 = faces[1], Face2 = faces[2], Face3 = faces[3], Face4 = faces[4], Face5 = faces[5],
            BgAmbient = bgAmbient,
            LightDirection = lightParam[1], LightColour = lightParam[2], LightAttenuation = lightParam[4],
            ShadowDistance = shadowParam[4], ShadowMap = shadowParam[5],
        };
        arg.Atlas = ReadCascades(&arg.Relight);
        fixed (byte* array = ambientArray)
            Buffer.MemoryCopy(array, arg.Ambient.Bytes, AmbientArrayVec4 * 16, AmbientArrayVec4 * 16);
        if (readback != null && !readbackAttached)
            arg.Readback = readback;
        if (!RenderHook.PushCallback(context, ResolveKey, &OnFrame, arg))
            return;   // never runs: the request goes to a later frame
        readbackAttached |= arg.Readback != null;
        recordedOk = true;
        RecordLevel(context);
        lastRecordTick = Environment.TickCount64;
        var ready = faces.Count(f => f.W > 0);
        state = $"on: {cube->Resolution}² per face, up to {capture.Active} per frame when due, {ready}/6 faces ready" +
                (filter == null ? $"; static filter off ({filterError})" : "");
    }

    /// <summary>
    /// Binds the radiance cube to the PS (t<see cref="TextureSlots.ProbeColor"/>, b<see cref="TextureSlots.ProbeFrame"/>
    /// cbuffer ProbeFrame of probe.hlsli) from <paramref name="bindKey"/> and unbinds it at <paramref name="unbindKey"/>;
    /// after <see cref="Record"/> in the same frame, only when it recorded the cube's frame.
    /// </summary>
    public void RecordBind(nint context, uint bindKey, uint unbindKey)
    {
        var id = FrameId();
        if (!recordedOk || id != recordedFrame || id == boundFrame)
            return;
        boundFrame = id;
        var bind = new BindArg
        {
            Pipeline = pipeline, Cube = cube,
            Constants = new ProbeConstants
            {
                Face0 = faces[0], Face1 = faces[1], Face2 = faces[2], Face3 = faces[3], Face4 = faces[4], Face5 = faces[5],
            },
        };
        RenderHook.PushCallback(context, bindKey, &OnBind, bind);
        RenderHook.PushCallback(context, unbindKey, &OnBind, new BindArg());
    }

    /// <summary>The water-height measurement for the next frame's water plane (water_level.hlsl).</summary>
    private void RecordLevel(nint context)
    {
        var rtm = (byte*)RenderTargetManager.Instance();
        var m = Manager.Instance();
        var camera = m == null ? null : m->MainCamera;
        if (rtm == null || camera == null)
            return;
        var depth = *(KernelTexture**)(rtm + KernelOffsets.RenderTargets.DepthCopy);
        var position = *(KernelTexture**)(rtm + KernelOffsets.RenderTargets.ViewPosition);
        if (depth == null || position == null)
            return;
        uint rw = *(uint*)(rtm + KernelOffsets.RenderTargets.RenderSize), rh = *(uint*)(rtm + KernelOffsets.RenderTargets.RenderSize + 4);
        if (rw == 0 || rh == 0 || rw > position->AllocatedWidth || rh > position->AllocatedHeight)
            (rw, rh) = (position->AllocatedWidth, position->AllocatedHeight);
        var p = (float*)&camera->ProjectionMatrix2;
        var v = *(Matrix4x4*)&camera->ViewMatrix;
        // world = (view - T) · Rᵀ, so world y = dot(view - T, R's second row)
        var row = new Vector3(v.M21, v.M22, v.M23);
        var arg = new LevelArg
        {
            Pipeline = pipeline, Cube = cube, Depth = depth, Position = position,
            Constants = new LevelConstants
            {
                Proj = new Vector4(p[0], p[5], p[8], p[9]),
                DepthTerms = new Vector4(p[10], p[14], p[11], p[15]),
                WorldY = new Vector4(row, -Vector3.Dot(new Vector3(v.M41, v.M42, v.M43), row)),
                RenderSize = new Vector2(rw, rh),
            },
        };
        RenderHook.PushCallback(context, LevelKey, &OnLevel, arg);
    }

    /// <summary>This frame's sun cascades into the relight's constants (as Features/Fog/FogVolume.cs reads them): world →
    /// cascade clip per cascade camera, up to the atlas's tile count; the atlas, or null with none found.</summary>
    private KernelTexture* ReadCascades(RelightConstants* c)
    {
        var rtm = (byte*)RenderTargetManager.Instance();
        var m = (byte*)Manager.Instance();
        if (rtm == null || m == null)
            return null;
        var atlas = *(KernelTexture**)(rtm + KernelOffsets.RenderTargets.ShadowAtlas);
        if (atlas == null || *(nint*)((byte*)atlas + KernelOffsets.Texture.Srv) == 0 || atlas->AllocatedWidth == 0)
        {
            cascadeState = "no atlas";
            return null;
        }
        var tiles = (int)Math.Clamp(atlas->AllocatedHeight / atlas->AllocatedWidth, 1, 5);
        var cascades = &c->Cascade0;
        var found = 0;
        for (var i = 0; i < tiles; i++)
        {
            var sc = *(byte**)(m + KernelOffsets.Views.MainSubViewCameras + i * KernelOffsets.Views.SubViewStride);
            if (sc == null || !CameraReadable(sc))
                break;
            var view = *(Matrix4x4*)(sc + KernelOffsets.Camera.View);
            view.M14 = view.M24 = view.M34 = 0;
            view.M44 = 1;
            var vp = view * *(Matrix4x4*)(sc + KernelOffsets.Camera.Projection);
            if (!float.IsFinite(vp.M11 + vp.M22 + vp.M33 + vp.M41 + vp.M42 + vp.M43 + vp.M44))
                break;
            cascades[i] = vp;
            found++;
        }
        c->CascadeInfo = new Vector4(found, tiles, 0, 0);
        cascadeState = $"{found} of {tiles} tiles, atlas {atlas->AllocatedWidth}×{atlas->AllocatedHeight}";
        return found > 0 ? atlas : null;
    }

    // cascade camera objects found readable (they live as long as the ShadowManager; VirtualQuery once per pointer)
    private readonly HashSet<nint> readableCameras = new();

    private bool CameraReadable(byte* camera)
    {
        if (readableCameras.Contains((nint)camera))
            return true;
        var probe = stackalloc byte[KernelOffsets.Camera.Projection + 64];
        if (!ModuleInfo.TryRead((nint)camera, KernelOffsets.Camera.Projection + 64, probe))
            return false;
        if (readableCameras.Count > 64)
            readableCameras.Clear();
        readableCameras.Add((nint)camera);
        return true;
    }

    private const uint AtlasSlot = 19;

    // before the constants are uploaded: an atlas whose view is gone (graphics settings changed) means no cascades
    private static void AtlasCheck(FrameArg* a)
    {
        if (a->Atlas == null || *(nint*)((byte*)a->Atlas + KernelOffsets.Texture.Srv) == 0)
        {
            a->Atlas = null;
            a->Relight.CascadeInfo.X = 0;
        }
    }

    // the cascade atlas (t19) and its comparison sampler (s0) for CSRelight (AtlasCheck first)
    private static void BindAtlas(nint ctx, FrameArg* a)
    {
        D3D11Views.CsSetShaderResource(ctx, AtlasSlot, a->Atlas == null ? 0 : *(nint*)((byte*)a->Atlas + KernelOffsets.Texture.Srv));
        D3D11Views.CsSetSampler(ctx, 0, a->Pipeline->Compare);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct SamplerDesc
    {
        public uint Filter, AddressU, AddressV, AddressW;
        public float MipLodBias;
        public uint MaxAnisotropy, ComparisonFunc;
        public float B0, B1, B2, B3, MinLod, MaxLod;
    }

    /// <summary>Bilinear comparison, LESS_EQUAL, clamped (as Features/Fog/FogVolume.cs: the cascade maps use standard Z).</summary>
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

    // ---- render thread ----

    [UnmanagedCallersOnly]
    private static void OnLevel(void* argument)
    {
        try
        {
            OnLevelBody(argument);
        }
        catch (Exception e)
        {
            Fault("envprobe OnLevel", e);
        }
    }

    private static void OnLevelBody(void* argument)
    {
        var a = (LevelArg*)argument;
        var ctx = RenderHook.D3DContext();
        var depth = *(nint*)((byte*)a->Depth + KernelOffsets.Texture.Srv);
        var position = *(nint*)((byte*)a->Position + KernelOffsets.Texture.Srv);
        if (ctx == 0 || depth == 0 || position == 0 || a->Cube->Cleared == 0)
            return;
        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            D3D11.UpdateSubresource(ctx, a->Pipeline->LevelConstants, &a->Constants);
            D3D11State.CsSetConstantBuffer(ctx, a->Pipeline->LevelConstants);
            D3D11Views.CsSetShaderResource(ctx, 0, depth);
            D3D11Views.CsSetShaderResource(ctx, 1, position);
            D3D11Views.CsSetUnorderedAccessView(ctx, 0, a->Cube->LevelUav);
            D3D11State.CsSetShader(ctx, a->Pipeline->Level);
            D3D11.Dispatch(ctx, 1, 1, 1);
            D3D11Views.CsSetUnorderedAccessView(ctx, 0, 0);
            D3D11Views.CsSetShaderResource(ctx, 0, 0);
            D3D11Views.CsSetShaderResource(ctx, 1, 0);
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);
        }
    }

    [UnmanagedCallersOnly]
    private static void OnFrame(void* argument)
    {
        try
        {
            OnFrameBody(argument);
        }
        catch (Exception e)
        {
            Fault("envprobe OnFrame", e);
        }
    }

    // this frame's faces → surfaces (CSResolve), then the listed faces → radiance (CSRelight), then a pending readback
    private static void OnFrameBody(void* argument)
    {
        var a = (FrameArg*)argument;
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
        {
            if (a->Readback != null)
                Volatile.Write(ref a->Readback->Done, -1);   // this frame was its one chance
            return;
        }
        var t = a->Cube;
        var p = a->Pipeline;
        AtlasCheck(a);
        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            D3D11State.SetRenderTarget(ctx, 0);
            if (t->Cleared == 0)
            {
                D3D11Views.ClearUnorderedAccessViewFloat(ctx, t->AlbedoUav, 0);
                D3D11Views.ClearUnorderedAccessViewFloat(ctx, t->GeometryUav, 0);
                D3D11Views.ClearUnorderedAccessViewFloat(ctx, t->RadianceUav, 0);
                D3D11Views.ClearUnorderedAccessViewFloat(ctx, t->LevelUav, 0);
                t->Cleared = 1;
            }
            var groups = (t->Resolution + 7) / 8;
            if (a->Count > 0)
            {
                D3D11State.CsSetConstantBuffer(ctx, p->Constants);
                D3D11Views.CsSetUnorderedAccessView(ctx, 0, t->AlbedoUav);
                D3D11Views.CsSetUnorderedAccessView(ctx, 1, t->GeometryUav);
                D3D11Views.CsSetShaderResource(ctx, 6, t->LevelSrv);
                D3D11State.CsSetShader(ctx, p->Resolve);
                var textures = (KernelTexture**)a->Textures;
                var constants = &a->Ca;
                for (var k = 0; k < a->Count; k++)
                {
                    // the views are read now, from the Kernel textures: a graphics-settings change re-creates them
                    var ok = true;
                    for (uint i = 0; i < GTargets; i++)
                    {
                        var tex = textures[k * GTargets + i];
                        var srv = tex == null ? 0 : *(nint*)((byte*)tex + KernelOffsets.Texture.Srv);
                        ok &= srv != 0;
                        D3D11Views.CsSetShaderResource(ctx, i, srv);
                    }
                    if (!ok)
                        continue;
                    D3D11.UpdateSubresource(ctx, p->Constants, &constants[k]);
                    D3D11.Dispatch(ctx, groups, groups, 1);
                }
                for (uint s = 0; s < 7; s++)
                    D3D11Views.CsSetShaderResource(ctx, s, 0);
                D3D11Views.CsSetUnorderedAccessView(ctx, 0, 0);
                D3D11Views.CsSetUnorderedAccessView(ctx, 1, 0);
            }
            if (a->Relight.Count > 0)
            {
                D3D11.UpdateSubresource(ctx, p->RelightConstants, &a->Relight);
                D3D11.UpdateSubresource(ctx, p->AmbientConstants, &a->Ambient);
                var cb = stackalloc nint[2] { p->RelightConstants, p->AmbientConstants };
                ((delegate* unmanaged<nint, uint, uint, nint*, void>)(*(void***)ctx)[71])(ctx, 1, 2, cb);   // CSSetConstantBuffers b1, b2
                D3D11Views.CsSetShaderResource(ctx, 7, t->AlbedoSrv);
                D3D11Views.CsSetShaderResource(ctx, 8, t->GeometrySrv);
                BindAtlas(ctx, a);
                D3D11Views.CsSetUnorderedAccessView(ctx, 2, t->RadianceUav);
                D3D11State.CsSetShader(ctx, p->Relight);
                D3D11.Dispatch(ctx, groups, groups, a->Relight.Count);
                D3D11Views.CsSetUnorderedAccessView(ctx, 2, 0);
                D3D11Views.CsSetShaderResource(ctx, 7, 0);
                D3D11Views.CsSetShaderResource(ctx, 8, 0);
                D3D11Views.CsSetShaderResource(ctx, AtlasSlot, 0);
                D3D11Views.CsSetSampler(ctx, 0, 0);
                cb[0] = cb[1] = 0;
                ((delegate* unmanaged<nint, uint, uint, nint*, void>)(*(void***)ctx)[71])(ctx, 1, 2, cb);
            }
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);
        }
        if (a->Readback != null)
            CopyOut(ctx, t, a->Readback);
    }

    [UnmanagedCallersOnly]
    private static void OnBind(void* argument)
    {
        try
        {
            OnBindBody(argument);
        }
        catch (Exception e)
        {
            Fault("envprobe OnBind", e);
        }
    }

    private static void OnBindBody(void* argument)
    {
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        var a = (BindArg*)argument;
        if (a->Pipeline == null)
        {
            D3D11Views.PsSetShaderResource(ctx, TextureSlots.ProbeColor, 0);
            D3D11Views.PsSetConstantBuffer(ctx, TextureSlots.ProbeFrame, 0);
            return;
        }
        D3D11.UpdateSubresource(ctx, a->Pipeline->ProbeConstants, &a->Constants);
        D3D11Views.PsSetShaderResource(ctx, TextureSlots.ProbeColor, a->Cube->RadianceCube);
        D3D11Views.PsSetConstantBuffer(ctx, TextureSlots.ProbeFrame, a->Pipeline->ProbeConstants);
    }

    // ---- main thread: creating and releasing ----

    private static nint Device3D()
    {
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            throw new InvalidOperationException("no D3D11 device");
        return (nint)device->D3D11Forwarder;
    }

    // worker thread (PipelineBuild): touches no service or manager state
    private static Pipeline* Build(nint device, string captureSource, string capturePath, string levelSource,
                                   string levelPath, List<(string Name, string Value)> defines)
    {
        var p = (Pipeline*)NativeMemory.AllocZeroed((nuint)sizeof(Pipeline));
        try
        {
            p->Resolve = Shader(device, captureSource, capturePath, defines, "CSResolve");
            p->Relight = Shader(device, captureSource, capturePath, defines, "CSRelight");
            p->Compare = CreateCompareSampler(device);
            if (p->Compare == 0)
                throw new InvalidOperationException("comparison sampler");
            p->Constants = D3D11.CreateConstantBuffer(device, (uint)sizeof(ResolveConstants), out var hr);
            p->RelightConstants = D3D11.CreateConstantBuffer(device, (uint)sizeof(RelightConstants), out hr);
            p->AmbientConstants = D3D11.CreateConstantBuffer(device, (uint)sizeof(AmbientArray), out hr);
            p->ProbeConstants = D3D11.CreateConstantBuffer(device, (uint)sizeof(ProbeConstants), out hr);
            p->LevelConstants = D3D11.CreateConstantBuffer(device, (uint)sizeof(LevelConstants), out hr);
            p->Level = Shader(device, levelSource, levelPath, defines, "CSLevel");
            if (p->Constants == 0 || p->RelightConstants == 0 || p->AmbientConstants == 0 || p->ProbeConstants == 0
                || p->LevelConstants == 0)
                throw new InvalidOperationException($"CreateBuffer hr 0x{hr:X8}");
            return p;
        }
        catch
        {
            Release((nint)p, false);
            throw;
        }
    }

    private static nint Shader(nint device, string source, string path, List<(string Name, string Value)> defines,
                               string entry)
    {
        var code = D3DCompiler.Compile(source, path, entry, "cs_5_0", defines, out var messages)
                   ?? throw new InvalidOperationException($"{entry}: {messages}");
        var shader = D3D11.CreateShader(device, D3D11.CreateComputeShaderIndex, code, out var hr);
        return shader != 0 ? shader : throw new InvalidOperationException($"create {entry}: hr 0x{hr:X8}");
    }

    private static Cube* CreateCube(uint n)
    {
        var device = Device3D();
        var t = (Cube*)NativeMemory.AllocZeroed((nuint)sizeof(Cube));
        t->Resolution = n;
        try
        {
            const uint bind = D3D11.BindShaderResource | D3D11.BindUnorderedAccess;
            const uint half4 = D3D11Views.FormatR16G16B16A16Float;
            t->Albedo = D3D11Views.CreateTexture(device, n, n, 1, 6, FormatRgba8, bind, 0, out var hr1);
            t->Geometry = D3D11Views.CreateTexture(device, n, n, 1, 6, half4, bind, 0, out var hr2);
            t->Radiance = D3D11Views.CreateTexture(device, n, n, 1, 6, half4, bind, D3D11Views.MiscTextureCube, out var hr3);
            if (t->Albedo == 0 || t->Geometry == 0 || t->Radiance == 0)
                throw new InvalidOperationException($"cube textures {n}²: hr 0x{hr1:X8} / 0x{hr2:X8} / 0x{hr3:X8}");
            t->AlbedoSrv = D3D11Views.CreateSrv(device, t->Albedo, FormatRgba8, D3D11Views.SrvTexture2DArray, 0, 1, 0, 6);
            t->AlbedoUav = D3D11Views.CreateUav(device, t->Albedo, FormatRgba8, D3D11Views.UavTexture2DArray, 0, 0, 6);
            t->GeometrySrv = D3D11Views.CreateSrv(device, t->Geometry, half4, D3D11Views.SrvTexture2DArray, 0, 1, 0, 6);
            t->GeometryUav = D3D11Views.CreateUav(device, t->Geometry, half4, D3D11Views.UavTexture2DArray, 0, 0, 6);
            t->RadianceCube = D3D11Views.CreateSrv(device, t->Radiance, half4, SrvTextureCube, 0, 1);
            t->RadianceUav = D3D11Views.CreateUav(device, t->Radiance, half4, D3D11Views.UavTexture2DArray, 0, 0, 6);
            if (t->AlbedoSrv == 0 || t->AlbedoUav == 0 || t->GeometrySrv == 0 || t->GeometryUav == 0
                || t->RadianceCube == 0 || t->RadianceUav == 0)
                throw new InvalidOperationException("cube views");
            t->Level = D3D11Views.CreateTexture(device, 1, 1, 1, 1, FormatRgba32F, bind, 0, out var hr4);
            t->LevelSrv = t->Level == 0 ? 0 : D3D11Views.CreateSrv(device, t->Level, FormatRgba32F, D3D11Views.SrvTexture2D, 0, 1);
            t->LevelUav = t->Level == 0 ? 0 : D3D11Views.CreateUav(device, t->Level, FormatRgba32F, D3D11Views.UavTexture2D, 0);
            if (t->LevelSrv == 0 || t->LevelUav == 0)
                throw new InvalidOperationException($"water level texture: hr 0x{hr4:X8}");
            return t;
        }
        catch
        {
            Release((nint)t, true);
            throw;
        }
    }

    private const uint SrvTextureCube = 9;   // D3D11_SRV_DIMENSION_TEXTURECUBE: {MostDetailedMip, MipLevels}
    private const uint FormatRgba32F = 2;    // DXGI_FORMAT_R32G32B32A32_FLOAT: typed UAV store on every D3D11 GPU
    private const uint FormatRgba8 = 28;     // DXGI_FORMAT_R8G8B8A8_UNORM: typed UAV store on every D3D11 GPU

    private void Retire(ref Pipeline* p)
    {
        if (p != null)
            retired.Add(((nint)p, false, Environment.TickCount64));
        p = null;
    }

    private void RetireCube()
    {
        if (cube != null)
            retired.Add(((nint)cube, true, Environment.TickCount64));
        cube = null;
    }

    private static void Release(nint block, bool isCube)
    {
        if (block == 0)
            return;
        if (isCube)
        {
            var t = (Cube*)block;
            D3DCompiler.Release(t->AlbedoSrv);
            D3DCompiler.Release(t->AlbedoUav);
            D3DCompiler.Release(t->Albedo);
            D3DCompiler.Release(t->GeometrySrv);
            D3DCompiler.Release(t->GeometryUav);
            D3DCompiler.Release(t->Geometry);
            D3DCompiler.Release(t->RadianceCube);
            D3DCompiler.Release(t->RadianceUav);
            D3DCompiler.Release(t->Radiance);
            D3DCompiler.Release(t->LevelSrv);
            D3DCompiler.Release(t->LevelUav);
            D3DCompiler.Release(t->Level);
        }
        else
        {
            var p = (Pipeline*)block;
            D3DCompiler.Release(p->Resolve);
            D3DCompiler.Release(p->Relight);
            D3DCompiler.Release(p->Compare);
            D3DCompiler.Release(p->Constants);
            D3DCompiler.Release(p->RelightConstants);
            D3DCompiler.Release(p->AmbientConstants);
            D3DCompiler.Release(p->ProbeConstants);
            D3DCompiler.Release(p->Level);
            D3DCompiler.Release(p->LevelConstants);
        }
        NativeMemory.Free((void*)block);
    }

    /// <summary>
    /// The last user unregistered (plugin unload): the views off, the game's refine back in its slot, then waits until
    /// the commands recorded last (and the culling jobs in flight) have run, then releases everything and removes the
    /// hooks.
    /// </summary>
    public void Dispose()
    {
        build.Dispose();
        if (Running)
        {
            Running = false;
            OnDisable();
        }
        filter?.Restore();
        StopCapture();
        Retire(ref pipeline);
        RetireCube();
        // at least 100 ms for culling jobs still inside the filter's thunk
        var since = Environment.TickCount64 - Math.Max(lastRecordTick, captureStoppedTick);
        Thread.Sleep((int)Math.Max(RetireMilliseconds - since, 100));
        if (captureRetired)
            capture!.Release();
        capture?.Dispose();
        filter?.Dispose();
        foreach (var r in retired)
            Release(r.Block, r.IsCube);
        retired.Clear();
        if (readback != null)
        {
            NativeMemory.Free(readback->Pixels);
            NativeMemory.Free(readback);
            readback = null;
        }
    }
}
