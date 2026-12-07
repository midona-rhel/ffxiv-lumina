using System;
using System.Collections.Generic;
using System.Numerics;
using System.Threading;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;

namespace FFXIVLumina.Features.Fog;

/// <summary>
/// Aerial perspective: replaces the pixel shader of the game's fog (Fog_GU.shcd, PostEffectManager+0x3E0, one
/// full-screen alpha-blended draw at 0xCA200000, after the water) with Shaders/Fog/fog.hlsl. Draw, targets, blend,
/// constants and textures stay the game's, so this adds no pass: the cost is the difference between the two shaders.
/// The in-scatter colour is the sky at the horizon-clamped view direction from the Sky feature's map (bound at
/// t<see cref="TextureSlots.SkyMap"/> around the fog draw; without it the weather fog's colour), never a screen lookup.
/// Indoors: when the last checked frame (every 30th) had no sky draw (Sky.shcd / Sky2.shcd / Clear.shcd at stage 7)
/// the game's own fog shader is put back, so places without a sky keep the game's handling.
/// Reflections: the water draws at stage 9, before the fog, so the reflected segment (water → reflected object) gets
/// its atmosphere in the water shader (Shaders/Fog/atmosphere.hlsli ApplyAtmosphere, the same functions as the pass);
/// its constants (the last read fog draw's) are bound at PS b<see cref="TextureSlots.FogFrame"/> around the water
/// surface draws.
/// Mechanism and references as the Tonemap feature: the Kernel::PixelShader (+0x60) slot holds one reference to ours;
/// while ours is in the slot we own the game's original; an unloaded .shcd is forgotten without touching its memory.
/// </summary>
internal sealed unsafe class FogFeature : Feature
{
    private const string SourceFile = "Fog/fog.hlsl";
    private const string TunableFile = "Fog/atmosphere.hlsli";
    private const string ShaderName = "Fog_GU.shcd";
    private const uint FogKey = 0xCA200000;
    private const uint ParamsBindKey = 0xCA1FFFFF;
    private const uint ParamsUnbindKey = 0xCA200001;
    private const uint FrameBindKey = 0xC90403EE;   // after the water's LuminaParams bind (0x403EC), before its surface
    private const uint FrameUnbindKey = 0xC9FFFFFF;
    private const int CheckFrames = 30;
    private const int ReleaseDelay = 8;
    private static readonly string[] SkyShaders = ["Sky.shcd", "Sky2.shcd", "Clear.shcd"];   // Clear: a flat sky colour (fog weathers)
    private const string FogSuffix = "/" + ShaderName;
    private static readonly string[] CheckShaders = [.. SkyShaders, ShaderName];   // one resource-graph walk per Check

    private readonly FeatureManager manager;
    private readonly IPluginLog log;
    private readonly List<(nint Object, int Frames)> releases = new();
    private nint kernel, original, mine;   // the swapped Kernel shader, the game's object, ours in the slot
    private nint compiled;
    private string? compiledKey;   // fog.hlsl and the defines it mentions, as `compiled` was built (ShaderSource.Key)
    private int frame;
    private uint dxbcSize;
    private bool skyDrawn, fogDrawn;
    private readonly Vector4[] fogParam = new Vector4[8];
    private readonly Vector4[] heightParam = new Vector4[3];
    private readonly Vector4[] clipToWorld = new Vector4[4];
    private bool haveParams;
    private nint frameBuffer;   // cbuffer FogFrame
    private bool frameFailed;

    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
    private struct FrameArg
    {
        public nint Buffer;   // 0: unbind
        public fixed float Values[FrameFloats];
    }

    private const int FrameFloats = 40;   // FogParam[6], FogHeight[3], FogValid

    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
    private struct SkyArg
    {
        public nint Srv;   // the sky map (AddRef'd, in releases), or 0: an empty slot
    }
    private string state = "off";
    private readonly FogVolume volume;   // volumetric light, composited in fog.hlsl

    public FogFeature(FeatureManager manager, IPluginLog log, MapLights mapLights)
    {
        this.manager = manager;
        this.log = log;
        volume = new FogVolume(manager, log, mapLights);
    }

    public override string Id => "fog";
    public override string Title => "Atmosphere";
    // Distant terrain fades into the sky colour behind it, more toward the horizon and in low air than looking up,
    // with a glow toward the sun. Shafts of sun and moon light where the air is lit between shadows, and a glow in the
    // air around lamps. Replaces the game's fog shader; the weather's own fog stays. Indoors (no sky) the game's fog
    // is used.
    public override string Summary => "Adds distance haze, sun shafts and a glow around lamps.";
    public override IReadOnlyList<string> TunableFiles => [TunableFile];
    public override bool DefaultOn => true;
    public override string Status => Enabled ? $"{state}; volumetric light {volume.State}" : "off (the game's fog)";

    public override object DebugState => new
    {
        state,
        kernel = $"0x{kernel:X}",
        replaced = mine != 0,
        dxbcSize,
        skyDrawn,
        fogDrawn,
        cFogParam = haveParams ? Format(fogParam) : null,
        cExpHeightFogParam = haveParams ? Format(heightParam) : null,
        cC2W = haveParams ? Format(clipToWorld) : null,
        volume = volume.DebugState,
    };

    private static string[] Format(Vector4[] v) =>
        System.Array.ConvertAll(v, p => $"{p.X:G5} {p.Y:G5} {p.Z:G5} {p.W:G5}");

    protected override string? OnEnable()
    {
        if (!Compile(out var error))
            return error;
        volume.Compile();   // on failure the fog runs without it (its state says why)
        frame = CheckFrames - 1;   // Check (game state) on the next Update, on the main thread: this can run on the load worker
        return null;
    }

    protected override void OnDisable()
    {
        volume.Stop("off");
        Restore();
        state = "off";
    }

    public override void ShadersChanged()
    {
        var before = compiled;
        if (!Enabled || !Compile(out _))
            return;
        volume.Compile();
        if (compiled == before)
            return;   // its source and the defines it reads are unchanged: nothing was rebuilt
        if (mine != 0 && StillLoaded(ShcdShaders.Find([ShaderName])))
            Swap(compiled);
        else
            Check();
    }

    public override void Update()
    {
        TickReleases();
        volume.Tick();
        if (!Enabled || ++frame < CheckFrames)
            return;
        frame = 0;
        Check();
    }

    public override void Record(nint context)
    {
        PushFrame(context);
        // the volumetric light only where ours replaces the game's fog and the game draws it (not under water)
        if (mine != 0 && fogDrawn && haveParams)
            volume.Record(context, heightParam);
        else
            volume.Stop(mine == 0 ? "off with the game's fog" : !fogDrawn ? "off: the game drew no fog last check" : "waiting for the fog's constants");
        if (mine == 0)
            return;
        manager.Params.PushBind(context, ParamsBindKey);
        manager.Params.PushUnbind(context, ParamsUnbindKey);
        PushSkyMap(context);
    }

    /// <summary>The Sky feature's map for fog.hlsl's horizon colour, at t<see cref="TextureSlots.SkyMap"/> around the fog
    /// draw; the slot is emptied when there is none, so the shader falls back to the weather fog's colour.</summary>
    private void PushSkyMap(nint context)
    {
        var sky = (manager.Find("sky") as Sky.SkyMapFeature)?.SkyMapSrvForRecord() ?? 0;
        if (sky != 0)
            releases.Add((sky, ReleaseDelay));   // our reference, released after the frames that may draw with it
        if (RenderHook.PushCallback(context, ParamsBindKey, &OnSkyMap, new SkyArg { Srv = sky }))
            RenderHook.PushCallback(context, ParamsUnbindKey, &OnSkyMap, new SkyArg());
    }

    [System.Runtime.InteropServices.UnmanagedCallersOnly]
    private static void OnSkyMap(void* argument)
    {
        try
        {
            var ctx = RenderHook.D3DContext();
            if (ctx != 0)
                D3D11Views.PsSetShaderResource(ctx, TextureSlots.SkyMap, ((SkyArg*)argument)->Srv);
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("fog", nameof(OnSkyMap), e);   // nothing may leave a render-thread callback
        }
    }

    /// <summary>For another feature's Record (main thread): cbuffer FogFrame (Shaders/Fog/atmosphere.hlsli; its FogValid
    /// says whether it holds fog), AddRef'd, so the caller Releases it; 0 while the feature is off or before it exists.</summary>
    internal nint FogFrameForRecord()
    {
        if (!Enabled || frameBuffer == 0)
            return 0;
        D3DCompiler.AddRef(frameBuffer);
        return frameBuffer;
    }

    /// <summary>cbuffer FogFrame for the water's reflections: the fog constants, valid only while ours replaces the game's.</summary>
    private void PushFrame(nint context)
    {
        if (frameBuffer == 0 && !frameFailed)
        {
            var device = Device.Instance();
            if (device == null || device->D3D11Forwarder == null)
                return;
            frameBuffer = D3D11.CreateConstantBuffer((nint)device->D3D11Forwarder, FrameFloats * 4, out var hr);
            if (frameBuffer == 0)
            {
                frameFailed = true;
                log.Error($"fog: FogFrame CreateBuffer hr 0x{hr:X8}");
                return;
            }
        }
        if (frameBuffer == 0)
            return;
        var arg = new FrameArg { Buffer = frameBuffer };
        for (var i = 0; i < 6; i++)
            Put(arg.Values, i, fogParam[i]);
        for (var i = 0; i < 3; i++)
            Put(arg.Values, 6 + i, heightParam[i]);
        arg.Values[36] = mine != 0 && haveParams ? 1f : 0f;
        if (RenderHook.PushCallback(context, FrameBindKey, &OnFrame, arg))
            RenderHook.PushCallback(context, FrameUnbindKey, &OnFrame, new FrameArg());
    }

    private static void Put(float* values, int row, Vector4 v)
    {
        values[row * 4] = v.X;
        values[row * 4 + 1] = v.Y;
        values[row * 4 + 2] = v.Z;
        values[row * 4 + 3] = v.W;
    }

    [System.Runtime.InteropServices.UnmanagedCallersOnly]
    private static void OnFrame(void* argument)
    {
        try
        {
            OnFrameBody(argument);
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("fog", nameof(OnFrame), e);
        }
    }

    private static void OnFrameBody(void* argument)
    {
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        var a = (FrameArg*)argument;
        if (a->Buffer != 0)
            D3D11.UpdateSubresource(ctx, a->Buffer, a->Values);
        D3D11Views.PsSetConstantBuffer(ctx, TextureSlots.FogFrame, a->Buffer);
    }

    /// <summary>Reads the last frame (sky drawn? fog constants), then puts ours in or the game's back.</summary>
    private void Check()
    {
        var found = ShcdShaders.Find(CheckShaders);
        ReadFrame(found);
        if (mine != 0 && !StillLoaded(found))
            ForgetUnloaded();
        else if (mine != 0 && *(nint*)(kernel + KernelOffsets.PixelShaderDirectXObject) != mine)
            ForgetUnloaded();   // recreated at the same address
        if (!skyDrawn)
        {
            if (mine != 0)
                Restore(found);
            state = "no sky this frame (indoors?): the game's fog";
            return;
        }
        if (mine == 0)
            Apply(found);
    }

    /// <summary>The stage-7 draws (a sky shader drawn?) and the fog draw at <see cref="FogKey"/> (its constants), by
    /// binary search in the published main-view list.</summary>
    private void ReadFrame(List<(string Path, nint Shader)> found)
    {
        nint fogShader = 0;
        Span<nint> sky = stackalloc nint[8];
        var skyCount = 0;
        foreach (var (path, shader) in found)
        {
            if (path.EndsWith(FogSuffix, StringComparison.Ordinal))
                fogShader = shader;
            else if (skyCount < sky.Length)
                sky[skyCount++] = shader;
        }
        skyDrawn = fogDrawn = false;
        if (CommandLists.Range(KernelOffsets.MainView, 0xC7000000, 0xC8000000, out var list, out var first, out var end))
            for (var i = first; i < end && !skyDrawn; i++)
            {
                var ps = PixelShaderOfDraw(CommandLists.Command(list, i));
                for (var k = 0; k < skyCount && ps != 0; k++)
                    skyDrawn |= ps == sky[k];
            }
        if (fogShader == 0 || !CommandLists.Range(KernelOffsets.MainView, FogKey, FogKey + 1, out list, out first, out end))
            return;
        for (var i = first; i < end; i++)
        {
            var cmd = CommandLists.Command(list, i);
            if (PixelShaderOfDraw(cmd) != fogShader)
                continue;
            fogDrawn = true;
            ModuleInfo.BeginReadScope();   // its guarded reads share VirtualQuery results
            try
            {
                ReadConstants(CommandLists.DrawState(cmd));
            }
            finally
            {
                ModuleInfo.EndReadScope();
            }
        }
    }

    // the pixel shader of a Draw (type 5) command; 0 for anything else
    private static nint PixelShaderOfDraw(nint cmd) =>
        cmd == 0 || *(int*)cmd != 5 ? 0 : *(nint*)(CommandLists.DrawState(cmd) + KernelOffsets.DrawStatePs);

    private void ReadConstants(byte* s)
    {
        var entries = CommandLists.PsConstants(s);
        if (entries == null)
            return;
        foreach (var e in entries)
        {
            if (e.Source == 0 || e.RecordedId != e.Id)
                continue;
            var target = e.Slot == 1 ? fogParam : e.Slot == 2 ? heightParam : e.Slot == 3 ? clipToWorld : null;
            if (target == null)
                continue;
            fixed (Vector4* t = target)
                haveParams = ModuleInfo.TryRead(e.Source, sizeof(Vector4) * target.Length, t);
        }
    }

    private bool Compile(out string? error)
    {
        error = null;
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
        {
            error = "device not ready";
            return false;
        }
        var path = manager.ShaderPath(SourceFile);
        string source;
        try
        {
            source = ShaderSource.Load(path, manager.Values, manager.ParamLayout);
        }
        catch (System.Exception e)
        {
            error = $"cannot read {path}: {e.Message}";
            return false;
        }
        var key = ShaderSource.Key(source, manager.Defines);
        if (compiled != 0 && key == compiledKey)
            return true;
        var code = D3DCompiler.Compile(source, path, "main", "ps_5_0", manager.Defines, out var messages);
        var created = code == null ? 0 : D3DCompiler.CreatePixelShader((nint)device->D3D11Forwarder, code, out _);
        if (created == 0)
        {
            error = $"fog.hlsl failed: {messages}";
            log.Error($"fog: {error}");
            state = error;
            return false;
        }
        if (compiled != 0)
            releases.Add((compiled, ReleaseDelay));
        compiled = created;
        compiledKey = key;
        return true;
    }

    /// <summary>Finds the loaded Fog_GU.shcd and puts ours in its slot.</summary>
    private void Apply(List<(string Path, nint Shader)> found)
    {
        if (compiled == 0)
            return;
        var index = found.FindIndex(f => f.Path.EndsWith(FogSuffix, StringComparison.Ordinal));
        if (index < 0)
        {
            state = "Fog_GU.shcd not loaded yet";
            return;
        }
        var (path, shader) = found[index];
        dxbcSize = *(uint*)(shader + KernelOffsets.PixelShaderDxbcSize);
        var slot = (nint*)(shader + KernelOffsets.PixelShaderDirectXObject);
        var current = *slot;
        nint vtable = 0;
        if (current == 0 || !ModuleInfo.TryRead(current, 8, &vtable) || vtable != *(nint*)compiled)
        {
            state = $"{path}: unexpected object at +0x60, left alone";
            return;
        }
        kernel = shader;
        original = current;
        mine = 0;
        Swap(compiled);
        state = fogDrawn ? "on: the game's fog shader replaced" : "on (the game drew no fog last frame)";
    }

    private void Swap(nint shader)
    {
        D3DCompiler.AddRef(shader);   // the slot's reference
        Interlocked.Exchange(ref *(nint*)(kernel + KernelOffsets.PixelShaderDirectXObject), shader);
        if (mine != 0 && mine != shader)
            releases.Add((mine, ReleaseDelay));
        else if (mine == shader)
            releases.Add((shader, ReleaseDelay));
        mine = shader;
    }

    /// <summary>Whether our Kernel shader is still in <paramref name="found"/> (a <see cref="ShcdShaders.Find"/> result
    /// that includes Fog_GU.shcd).</summary>
    private bool StillLoaded(List<(string Path, nint Shader)> found)
    {
        foreach (var (_, shader) in found)
            if (shader == kernel)
                return true;
        return false;
    }

    private void ForgetUnloaded()
    {
        D3DCompiler.Release(original);
        kernel = original = mine = 0;
        state = "Fog_GU.shcd was reloaded by the game; replacing again";
    }

    private void Restore() => Restore(ShcdShaders.Find([ShaderName]));

    private void Restore(List<(string Path, nint Shader)> found)
    {
        if (mine == 0)
            return;
        if (StillLoaded(found) && *(nint*)(kernel + KernelOffsets.PixelShaderDirectXObject) == mine)
        {
            Interlocked.Exchange(ref *(nint*)(kernel + KernelOffsets.PixelShaderDirectXObject), original);
            releases.Add((mine, ReleaseDelay));
        }
        else
            D3DCompiler.Release(original);
        kernel = original = mine = 0;
    }

    private void TickReleases()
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

    public override void Dispose()
    {
        Restore();
        Thread.Sleep(500);   // the render thread may still bind ours (shader, FogFrame) for a frame or two
        foreach (var (obj, _) in releases)
            D3DCompiler.Release(obj);
        releases.Clear();
        D3DCompiler.Release(compiled);
        compiled = 0;
        D3DCompiler.Release(frameBuffer);
        frameBuffer = 0;
        volume.Dispose();
    }
}
