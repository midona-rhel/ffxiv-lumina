using System;
using System.Collections.Generic;
using System.Numerics;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVLumina.Core;
using FFXIVLumina.Native;

namespace FFXIVLumina.Features.Fog;

/// <summary>
/// Aerial perspective: replaces the pixel shader of the game's fog (Fog_GU.shcd, PostEffectManager+0x3E0, one
/// full-screen alpha-blended draw at 0xCA200000, after the water) with Shaders/Fog/fog.hlsl. Draw, targets, blend,
/// constants and textures stay the game's, so this adds no pass: the cost is the difference between the two shaders.
/// Order: while ours is in, the fog's SetTarget and Draw are re-keyed in the frame's recorded commands from
/// <see cref="GameDrawKey"/> to <see cref="AfterVfxDrawKey"/>, after the character transparents and the VFX (B/0x80…,
/// which write no depth), so those get the haze of the depth behind them; the game's dispatches at its key stay. The
/// draw keeps its own state and constant snapshot, so moving it adds no pass. When it is not found (or the game's own
/// fog is in) it stays where the game put it, and our binds go around it there.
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
    // where the game draws its fog, and our binds (params, sky map, volume) around it there
    private const uint GameBindKey = 0xCA1FFFFF, GameDrawKey = 0xCA200000, GameUnbindKey = 0xCA200001;
    // where the draw is moved: after the last VFX layer, before the game's stage-B tail (0xCBFFFFFF: view depth, DoF)
    private const uint AfterVfxBindKey = 0xCBFFFFF8, AfterVfxTargetKey = 0xCBFFFFF9, AfterVfxDrawKey = 0xCBFFFFFA,
                       AfterVfxUnbindKey = 0xCBFFFFFB;
    private const uint FrameBindKey = 0xC90403EE;   // after the water's LuminaParams bind (0x403EC), before its surface
    private const uint FrameUnbindKey = 0xC9FFFFFF;
    private const int CheckFrames = 30;
    private static readonly string[] SkyShaders = ["Sky.shcd", "Sky2.shcd", "Clear.shcd"];   // Clear: a flat sky colour (fog weathers)
    private const string FogSuffix = "/" + ShaderName;
    private static readonly string[] CheckShaders = [.. SkyShaders, ShaderName];   // one resource-graph walk per Check

    private ShaderProgram<nint> program = null!;
    private GameShaderSwap swap = null!;
    private int frame;
    private bool skyDrawn, fogDrawn, drawAfterVfx;
    private nint fogShader;   // the game's Kernel::PixelShader of Fog_GU (compared, never dereferenced)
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
        public nint Srv;   // the sky map (AddRef'd, retired), or 0: an empty slot
    }
    private string state = "off";
    private FogVolume volume = null!;   // volumetric light, composited in fog.hlsl

    protected override void Setup()
    {
        program = AddPixelShader(SourceFile);
        swap = SwapGameShaders([ShaderName]);
        volume = new FogVolume(Host, Log);
    }

    private bool Replaced => swap.Count > 0;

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
        replaced = Replaced,
        drawAfterVfx,
        compileError = program.Error,
        skyDrawn,
        fogDrawn,
        cFogParam = haveParams ? Format(fogParam) : null,
        cExpHeightFogParam = haveParams ? Format(heightParam) : null,
        cC2W = haveParams ? Format(clipToWorld) : null,
        volume = volume.DebugState,
    };

    private static string[] Format(Vector4[] v) =>
        System.Array.ConvertAll(v, p => $"{p.X:G5} {p.Y:G5} {p.Z:G5} {p.W:G5}");

    // fog.hlsl is built on a worker thread, and the game's fog stays until it is ready. Check swaps it in later on the
    // main thread, because this can run on Dalamud's load thread.
    protected override string? OnEnable()
    {
        volume.Compile();   // on failure the fog runs without it (its state says why)
        frame = CheckFrames - 1;
        return null;
    }

    protected override void OnDisable()
    {
        volume.Stop("off");
        swap.Restore();
        state = "off";
    }

    public override void ShadersChanged()
    {
        if (Enabled)
            volume.Compile();
    }

    protected override void OnReady() => Check();

    public override void Update()
    {
        volume.Tick();
        if (!Enabled || ++frame < CheckFrames)
            return;
        frame = 0;
        Check();
    }

    public override void Record(nint context)
    {
        PushFrame(context);
        drawAfterVfx = Replaced && MoveDrawAfterVfx(context);
        var (bindKey, unbindKey) = drawAfterVfx ? (AfterVfxBindKey, AfterVfxUnbindKey) : (GameBindKey, GameUnbindKey);
        // the volumetric light only where ours replaces the game's fog and the game draws it (not under water)
        if (Replaced && fogDrawn && haveParams)
            volume.Record(context, heightParam, bindKey, unbindKey);
        else
            volume.Stop(!Replaced ? "off with the game's fog" : !fogDrawn ? "off: the game drew no fog last check" : "waiting for the fog's constants");
        if (!Replaced)
            return;
        Host.Params.PushBind(context, bindKey);
        Host.Params.PushUnbind(context, unbindKey);
        PushSkyMap(context, bindKey, unbindKey);
    }

    /// <summary>Re-keys the game's fog SetTarget + Draw from <see cref="GameDrawKey"/> to after the VFX, in this frame's
    /// recorded main-view commands (unsorted chunks of {u32 key, cmd*}, sorted at PostTick, so a new key is all it takes).
    /// False when the draw is not there.</summary>
    private bool MoveDrawAfterVfx(nint context)
    {
        if (fogShader == 0)
            return false;
        var header = (byte*)context + KernelOffsets.MainView * KernelOffsets.ViewCommands.ViewStride;
        var chunk = *(byte**)(header + KernelOffsets.ViewCommands.First);
        var write = *(byte**)(header + KernelOffsets.ViewCommands.Write);
        var chunks = *(int*)(header + KernelOffsets.ViewCommands.ChunkCount);
        if (chunk == null || write == null || chunks <= 0 || chunks > 4096)
            return false;
        uint* setTargetKey = null;
        for (var c = 0; c < chunks && chunk != null; c++)
        {
            var last = write >= chunk && write < chunk + KernelOffsets.ViewCommands.ChunkBytes;
            var end = last ? (int)((write - chunk) / KernelOffsets.ViewCommands.EntrySize) : KernelOffsets.ViewCommands.EntriesPerChunk;
            for (var i = 0; i < end; i++)
            {
                var key = (uint*)(chunk + i * KernelOffsets.ViewCommands.EntrySize);
                var cmd = *(nint*)(key + 2);
                if (*key != GameDrawKey || cmd == 0)
                    continue;
                if (*(RenderCommandType*)cmd == RenderCommandType.SetTarget)   // the fog's, recorded just before it
                    setTargetKey = key;
                else if (setTargetKey != null && PixelShaderOfDraw(cmd) == fogShader)
                {
                    *setTargetKey = AfterVfxTargetKey;
                    *key = AfterVfxDrawKey;
                    return true;
                }
            }
            if (last)
                break;
            chunk = *(byte**)(chunk + KernelOffsets.ViewCommands.NextChunk);
        }
        return false;
    }

    /// <summary>The Sky feature's map for fog.hlsl's horizon colour, at t<see cref="TextureSlots.SkyMap"/> around the fog
    /// draw; the slot is emptied when there is none, so the shader falls back to the weather fog's colour.</summary>
    private void PushSkyMap(nint context, uint bindKey, uint unbindKey)
    {
        var sky = (Host.Find("sky") as Sky.SkyMapFeature)?.SkyMapSrvForRecord() ?? 0;
        RetireObject(sky);   // our reference, released after the frames that may draw with it
        if (RenderHook.PushCallback(context, bindKey, &OnSkyMap, new SkyArg { Srv = sky }))
            RenderHook.PushCallback(context, unbindKey, &OnSkyMap, new SkyArg());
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
            if (!Gpu.Ready)
                return;
            frameBuffer = D3D11.CreateConstantBuffer(Gpu.Device(), FrameFloats * 4, out var hr);
            if (frameBuffer == 0)
            {
                frameFailed = true;
                Log.Error($"fog: FogFrame CreateBuffer hr 0x{hr:X8}");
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
        arg.Values[36] = Replaced && haveParams ? 1f : 0f;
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
        ReadFrame(ShcdShaders.Find(CheckShaders));
        if (!skyDrawn)
        {
            swap.Restore();
            state = "no sky this frame (indoors?): the game's fog";
            return;
        }
        if (program.Handle() == 0)
        {
            state = program.Error is { } error ? $"fog.hlsl failed: {error}" : "compiling the shader (the game's fog until then)";
            return;
        }
        var ps = program.Handle();
        state = swap.Apply(_ => ps) == 0 ? swap.Problem ?? $"{ShaderName} not loaded yet"
              : fogDrawn ? "on: the game's fog shader replaced" : "on (the game drew no fog last frame)";
    }

    /// <summary>The stage-7 draws (a sky shader drawn?) and the fog draw at <see cref="GameDrawKey"/> or
    /// <see cref="AfterVfxDrawKey"/> (its constants), by binary search in the published main-view list.</summary>
    private void ReadFrame(List<(string Path, nint Shader)> found)
    {
        fogShader = 0;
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
        if (fogShader == 0)
            return;
        foreach (var key in (ReadOnlySpan<uint>)[GameDrawKey, AfterVfxDrawKey])
        {
            if (!CommandLists.Range(KernelOffsets.MainView, key, key + 1, out list, out first, out end))
                continue;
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

    public override void Dispose()
    {
        RetireObject(frameBuffer);
        frameBuffer = 0;
        volume.Dispose();
    }
}
