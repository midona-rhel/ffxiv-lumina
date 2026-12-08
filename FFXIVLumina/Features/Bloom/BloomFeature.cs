using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using Dalamud.Bindings.ImGui;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;

namespace FFXIVLumina.Features.Bloom;

/// <summary>
/// Replaces the game's bloom with a lens-like one on the linear HDR image (Shaders/Bloom/bloom.hlsl, composite.hlsli).
/// The game's (disassembly of the installed .shcd files and a frame dump): GlareSource at C/7/2 (half size, a
/// 2x2 box of the sqrt-encoded scene squared, times the scene's .a "glare share" later, blended with a reprojected
/// history), then in stage D BrightPassFilterUpdate (back to sqrt, x glare share x a depth/geometry factor, a hard
/// cut at mean >= 0.0098), GaussBlur5x5 at 1/4, DownScale2x2 + GaussBlur5x5 + 2 x BloomBlur (7 taps, gain ~3 each)
/// at 1/8, GlareMerge (greys the dim glow), MergeTextures1 into the godrays target, GlareComposite onto the scene.
/// Here: GameBloomSwitch zeroes the bloom-only passes; at 0xCDFFFFF8 (after VFX layer 0, before the game's stage-D
/// post) compute passes build a 6-level pyramid of the whole image (no threshold) and bind its top at PS SLOT_BLOOM;
/// the ToneMapping.shcd replacement mixes it in linear (composite.hlsli). That swap is the tonemap feature's: with
/// tonemap on, Lumina's curve; with tonemap off and bloom on, the game's exact curve. LuminaParams (PS b13) is bound
/// here around stage D, since the tonemap feature binds it only while on.
/// </summary>
internal sealed unsafe class BloomFeature : Feature
{
    private const string ShaderFile = "Bloom/bloom.hlsl";
    private const string TunableFile = "Bloom/composite.hlsli";
    private const int Levels = 6;

    private const uint ParamsBindKey = 0xCDFFFFF7, BloomKey = 0xCDFFFFF8, ParamsUnbindKey = 0xCDFFFFF9;
    // PS LuminaParams (BLOOM_STRENGTH in the tone map's composite): the tonemap feature binds it only while it is on
    private const uint PsParamsBindKey = 0xCDFFFFFA, SlotUnbindKey = 0xCE000001;

    // RenderTargetManager: scene colour, stage-D entry, render size

    private const int RetireFrames = 4;
    private const long RetireMilliseconds = 500;

    public enum BloomMode { Lumina, Game, None }

    [StructLayout(LayoutKind.Sequential)]
    private struct Pipeline
    {
        public nint DownFirst, Down, Up, Constants, Sampler;
    }

    private const int PipelineObjects = 5;

    /// <summary>D1..D6 and U1..U5 (U6 = D6): texture, SRV, UAV each.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Targets
    {
        public uint Width, Height, Pad0, Pad1;
        public fixed long Objects[(Levels + Levels - 1) * 3];
    }

    private const int TargetObjects = (Levels + Levels - 1) * 3;

    [StructLayout(LayoutKind.Sequential)]
    private struct PassConstants
    {
        public float SrcTexelX, SrcTexelY, SrcRegionX, SrcRegionY;
        public uint DstW, DstH, HereMaxX, HereMaxY;
        public uint SplitX, Pad0, Pad1, Pad2;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Arg
    {
        public Pipeline* Pipeline;
        public Targets* Targets;
        public KernelTexture* Color;
        public uint Width, Height;   // render region
        public int Run, Isolate, Split;
    }

    private readonly record struct Retired(nint Block, int Offset, int Count, long Frame, long Tick);

    private readonly FeatureManager manager;
    private readonly IPluginLog log;
    private readonly GameBloomSwitch gameSwitch = new();
    private readonly List<Retired> retired = new();
    private readonly PipelineBuild build = new();
    private Pipeline* pipeline;
    private Targets* targets;
    private string? compiledSource;   // the source the pipeline was built, or is being built, from
    private string? compileError;
    private string state = "";
    private long frame;
    private long lastRecordTick;
    private bool tonemapOn;
    private long diagnosticUntil;
    private const long DiagnosticMilliseconds = 60_000;

    public BloomFeature(FeatureManager manager, IPluginLog log)
    {
        this.manager = manager;
        this.log = log;
        manager.Profiler.Add("bloom", "C/D Lumina bloom", BloomKey - 2, BloomKey + 2);
    }

    public BloomMode Mode { get; private set; } = BloomMode.Lumina;
    public bool Isolate { get; private set; }
    public bool Split { get; private set; }
    public GameBloomSwitch.Probe Probe { get; private set; } = GameBloomSwitch.Probe.Off;

    public override string Id => "bloom";
    public override string Title => "Bloom";
    // Replaces the game's bloom (a hard-cut, sqrt-space glow of selected pixels, amplified and added after encoding)
    // with a lens glow of the whole linear HDR image: a 6-level pyramid with a firefly-safe first step, mixed in
    // before the tone map so total light is kept.
    public override string Summary => "Adds a soft glow around bright lights.";
    public override IReadOnlyList<string> TunableFiles => [TunableFile];
    public override bool DefaultOn => true;

    public override string Status
    {
        get
        {
            if (!Enabled)
                return "off (the game's bloom)";
            if (pipeline == null)
                return compileError == null ? "on; compiling the shaders (the game's bloom until then)"
                                            : $"on; shaders failed (the game's bloom): {compileError}";
            var text = $"{Mode}{(Isolate ? ", isolated" : "")}; {state}";
            text += $"; {gameSwitch.State}";
            if (Isolate || Split || Probe != GameBloomSwitch.Probe.Off)
                text += "; DIAGNOSTIC VIEW ON";
            return compileError == null ? text : $"{text}; last recompile failed (old shaders kept): {compileError}";
        }
    }

    public override object? DebugState => new
    {
        state,
        mode = Mode.ToString(),
        effective = Mode.ToString(),
        isolate = Isolate,
        split = Split,
        probe = Probe.ToString(),
        tonemapOn,
        game = gameSwitch.State,
        compileError,
        targets = targets == null ? null : $"{targets->Width}×{targets->Height}",
        keys = $"0x{BloomKey:X8}, slot unbind 0x{SlotUnbindKey:X8}",
        gameTargets = GameTargets(),
        gamePasses = GamePasses(),
    };

    // ---- settings (diagnostics) ----

    public override IReadOnlyDictionary<string, string>? Settings => new Dictionary<string, string>
    {
        ["mode"] = Mode.ToString(),
        ["isolate"] = Isolate ? "1" : "0",
        ["split"] = Split ? "1" : "0",
        ["probe"] = Probe.ToString(),
    };

    public override bool IsDebugSetting(string name) => name is "isolate" or "split" or "probe";

    public override string? SetSetting(string name, string value)
    {
        switch (name)
        {
            case "mode":
                if (!Enum.TryParse<BloomMode>(value, true, out var mode) || !Enum.IsDefined(mode))
                    return $"mode: {string.Join(", ", Enum.GetNames<BloomMode>())}";
                Mode = mode;
                return null;
            // diagnostics: never restored from the saved config (applied before the first frame), off after a minute
            case "isolate":
                Isolate = frame > 0 && value is "1" or "on" or "true";
                diagnosticUntil = Environment.TickCount64 + DiagnosticMilliseconds;
                return null;
            case "split":
                Split = frame > 0 && value is "1" or "on" or "true";
                diagnosticUntil = Environment.TickCount64 + DiagnosticMilliseconds;
                return null;
            case "probe":
                if (!Enum.TryParse<GameBloomSwitch.Probe>(value, true, out var probe) || !Enum.IsDefined(probe))
                    return $"probe: {string.Join(", ", Enum.GetNames<GameBloomSwitch.Probe>())}";
                Probe = frame > 0 ? probe : GameBloomSwitch.Probe.Off;
                diagnosticUntil = Environment.TickCount64 + DiagnosticMilliseconds;
                return null;
        }
        return $"{Id} has no setting {name}";
    }

    public override void DrawSettings(Action<string, string> set)
    {
        ImGui.SetNextItemWidth(220);
        if (ImGui.BeginCombo("Bloom", Mode.ToString()))
        {
            foreach (var v in Enum.GetValues<BloomMode>())
                if (ImGui.Selectable(v.ToString(), v == Mode))
                    set("mode", v.ToString());
            ImGui.EndCombo();
        }
        if (ImGui.IsItemHovered())
            ImGui.SetTooltip("Picks which glow is drawn around bright lights.");   // Lumina: the lens glow; Game: the game's bloom; None: none (for comparing)
    }

    // ---- lifecycle ----

    protected override string? OnEnable()
    {
        compiledSource = null;
        compileError = null;
        state = "waiting for the first frame";
        try
        {
            StartBuild();
        }
        catch (Exception e)
        {
            log.Error($"bloom: {e.Message}");
            return FirstLine(e.Message);
        }
        return null;
    }

    protected override void OnDisable()
    {
        build.Cancel();
        gameSwitch.Restore("game's bloom untouched");
        Retire(ref pipeline);
        Retire(ref targets);
        compiledSource = null;
        compileError = null;
    }

    public override void ShadersChanged()
    {
        if (!Enabled)
            return;
        try
        {
            StartBuild();
        }
        catch (Exception e)
        {
            compileError = FirstLine(e.Message);
            log.Error($"bloom: cannot read the shaders, keeping the previous ones: {e.Message}");
        }
    }

    // compiles on a worker (PipelineBuild); the old pipeline, or none, is used until TakeBuild swaps the new one in
    private void StartBuild()
    {
        var path = manager.ShaderPath(ShaderFile);
        var source = ShaderSource.Load(path, manager.Values, manager.ParamLayout);
        if (source == compiledSource)
            return;
        compiledSource = source;
        var defines = manager.Defines.ToList();
        var device = Device3D();
        build.Start(device, () => (nint)Build(device, source, path, defines), b => ReleaseBlock(b, 0, PipelineObjects));
    }

    private void TakeBuild()
    {
        if (!build.TryTake(out var built, out var error))
            return;
        if (error != null)
        {
            compileError = FirstLine(error);
            log.Error(pipeline == null ? $"bloom: shaders failed: {error}" : $"bloom: recompile failed, keeping the previous shaders: {error}");
            return;
        }
        if (!Enabled)
        {
            ReleaseBlock(built, 0, PipelineObjects);
            return;
        }
        Retire(ref pipeline);
        pipeline = (Pipeline*)built;
        compileError = null;
    }

    public override void Update()
    {
        frame++;
        TakeBuild();
        tonemapOn = manager.Find("tonemap")?.Enabled == true;
        if ((Isolate || Split || Probe != GameBloomSwitch.Probe.Off) && Environment.TickCount64 > diagnosticUntil)
        {
            Isolate = Split = false;
            Probe = GameBloomSwitch.Probe.Off;
        }
        if (Enabled)
            gameSwitch.Update(Mode != BloomMode.Game && pipeline != null, Probe);
        var now = Environment.TickCount64;
        for (var i = retired.Count - 1; i >= 0; i--)
        {
            var r = retired[i];
            if (frame - r.Frame < RetireFrames || now - r.Tick < RetireMilliseconds)
                continue;
            ReleaseBlock(r.Block, r.Offset, r.Count);
            retired.RemoveAt(i);
        }
    }

    // ---- main thread: recording ----

    public override void Record(nint context)
    {
        if (pipeline == null)
            return;
        var run = Mode == BloomMode.Lumina;
        var arg = new Arg { Pipeline = pipeline, Isolate = Isolate ? 1 : 0, Split = Split ? 1 : 0 };
        if (run && Prepare(ref arg))
            arg.Run = 1;
        // always recorded: binds the pyramid (or null) at SLOT_BLOOM, so the tone map never reads a stale one
        var ok = manager.Params.PushBindCompute(context, ParamsBindKey)
                 && RenderHook.PushCallback(context, BloomKey, &RunBloom, arg);
        manager.Params.PushUnbindCompute(context, ParamsUnbindKey);
        manager.Params.PushBind(context, PsParamsBindKey);
        RenderHook.PushCallback(context, SlotUnbindKey, &UnbindSlot, 0);
        if (!ok)
            state = "could not record (tunables buffer or command memory)";
        else
            lastRecordTick = Environment.TickCount64;
    }

    private bool Prepare(ref Arg arg)
    {
        var rtm = (byte*)RenderTargetManager.Instance();
        if (rtm == null)
        {
            state = "waiting for the render targets";
            return false;
        }
        var color = *(KernelTexture**)(rtm + KernelOffsets.RenderTargets.StageD);
        if (color == null)
            color = *(KernelTexture**)(rtm + KernelOffsets.RenderTargets.SceneColor);
        if (color == null || *(nint*)((byte*)color + KernelOffsets.Texture.Srv) == 0 || *(nint*)((byte*)color + KernelOffsets.Texture.Resource) == 0)
        {
            state = "waiting for the render targets";
            return false;
        }
        var format = *(uint*)((byte*)color + KernelOffsets.Texture.Format);
        if (format != KernelOffsets.Texture.Rgba16Float)
        {
            state = $"scene colour format 0x{format:X}, expected 0x{KernelOffsets.Texture.Rgba16Float:X}: not drawing";
            return false;
        }
        uint allocW = color->AllocatedWidth, allocH = color->AllocatedHeight;
        uint w = *(uint*)(rtm + KernelOffsets.RenderTargets.RenderSize), h = *(uint*)(rtm + KernelOffsets.RenderTargets.RenderSize + 4);
        if (w == 0 || h == 0 || w > allocW || h > allocH)
            (w, h) = (Math.Min(color->ActualWidth, allocW), Math.Min(color->ActualHeight, allocH));
        if (w < 64 || h < 64)
            return false;
        if (targets == null || targets->Width != allocW || targets->Height != allocH)
        {
            Retire(ref targets);
            try
            {
                targets = CreateTargets(allocW, allocH);
            }
            catch (Exception e)
            {
                state = $"could not create the targets: {e.Message}";
                return false;
            }
        }
        arg.Targets = targets;
        arg.Color = color;
        arg.Width = w;
        arg.Height = h;
        state = $"{w}×{h}, {Levels} levels from {(w + 1) / 2}×{(h + 1) / 2}";
        return true;
    }

    // ---- render thread ----

    private static uint Half(uint v) => (v + 1) / 2;

    // object indices in Targets.Objects: D level i (1..6) at (i-1)*3, U level i (1..5) at (Levels + i-1)*3; +0 texture,
    // +1 SRV, +2 UAV
    private static nint DSrv(Targets* t, int i) => (nint)t->Objects[(i - 1) * 3 + 1];
    private static nint DUav(Targets* t, int i) => (nint)t->Objects[(i - 1) * 3 + 2];
    private static nint USrv(Targets* t, int i) => i == Levels ? DSrv(t, i) : (nint)t->Objects[(Levels + i - 1) * 3 + 1];
    private static nint UUav(Targets* t, int i) => (nint)t->Objects[(Levels + i - 1) * 3 + 2];

    [UnmanagedCallersOnly]
    private static void RunBloom(void* argument)
    {
        try
        {
            RunBloomBody(argument);
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("bloom", nameof(RunBloom), e);
        }
    }

    private static void RunBloomBody(void* argument)
    {
        var a = (Arg*)argument;
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        nint top = 0;
        if (a->Run != 0)
        {
            var color = *(nint*)((byte*)a->Color + KernelOffsets.Texture.Srv);
            if (color != 0)
            {
                Pyramid(ctx, a, color);
                top = USrv(a->Targets, 1);
            }
        }
        D3D11Views.PsSetShaderResource(ctx, TextureSlots.Bloom, top);
        D3D11Views.PsSetSampler(ctx, TextureSlots.BloomSampler, a->Pipeline->Sampler);
        if (a->Isolate != 0)
            ClearBoundTarget(ctx);
    }

    private static void Pyramid(nint ctx, Arg* a, nint color)
    {
        var p = a->Pipeline;
        var t = a->Targets;
        var regionW = stackalloc uint[Levels + 1];
        var regionH = stackalloc uint[Levels + 1];
        var allocW = stackalloc uint[Levels + 1];
        var allocH = stackalloc uint[Levels + 1];
        regionW[0] = a->Width; regionH[0] = a->Height; allocW[0] = t->Width; allocH[0] = t->Height;
        for (var i = 1; i <= Levels; i++)
        {
            regionW[i] = Half(regionW[i - 1]); regionH[i] = Half(regionH[i - 1]);
            allocW[i] = Half(allocW[i - 1]); allocH[i] = Half(allocH[i - 1]);
        }
        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            // stage D binds the image as the render target; D3D would null it as a CS input
            D3D11State.SetRenderTarget(ctx, 0);
            D3D11State.CsSetConstantBuffer(ctx, p->Constants);
            D3D11Views.CsSetSampler(ctx, 0, p->Sampler);
            PassConstants c;
            for (var i = 1; i <= Levels; i++)
            {
                c = new PassConstants
                {
                    SrcTexelX = 1f / allocW[i - 1], SrcTexelY = 1f / allocH[i - 1],
                    SrcRegionX = regionW[i - 1], SrcRegionY = regionH[i - 1],
                    DstW = regionW[i], DstH = regionH[i],
                };
                Dispatch(ctx, i == 1 ? p->DownFirst : p->Down, &c, p->Constants,
                         i == 1 ? color : DSrv(t, i - 1), 0, DUav(t, i), regionW[i], regionH[i]);
            }
            for (var i = Levels - 1; i >= 1; i--)
            {
                // the top level also writes one pixel past the region (bilinear reads at the image's last pixels)
                uint dw = i == 1 ? Math.Min(regionW[i] + 1, allocW[i]) : regionW[i];
                uint dh = i == 1 ? Math.Min(regionH[i] + 1, allocH[i]) : regionH[i];
                c = new PassConstants
                {
                    SrcTexelX = 1f / allocW[i + 1], SrcTexelY = 1f / allocH[i + 1],
                    SrcRegionX = regionW[i + 1], SrcRegionY = regionH[i + 1],
                    DstW = dw, DstH = dh, HereMaxX = regionW[i] - 1, HereMaxY = regionH[i] - 1,
                    // diagnostic split: the left half of the image without bloom
                    SplitX = i == 1 && a->Split != 0 ? regionW[1] / 2 : 0,
                };
                Dispatch(ctx, p->Up, &c, p->Constants, DSrv(t, i), USrv(t, i + 1), UUav(t, i), dw, dh);
            }
            D3D11Views.CsSetUnorderedAccessView(ctx, 0, 0);
            D3D11Views.CsSetShaderResource(ctx, 0, 0);
            D3D11Views.CsSetShaderResource(ctx, 1, 0);
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);
        }
    }

    private static void Dispatch(nint ctx, nint shader, PassConstants* c, nint constants, nint src, nint low, nint dst,
                                 uint w, uint h)
    {
        D3D11.UpdateSubresource(ctx, constants, c);
        // outputs off first (the previous pass's output is this one's input), then outputs, then inputs
        D3D11Views.CsSetShaderResource(ctx, 0, 0);
        D3D11Views.CsSetShaderResource(ctx, 1, 0);
        D3D11Views.CsSetUnorderedAccessView(ctx, 0, dst);
        D3D11Views.CsSetShaderResource(ctx, 0, src);
        D3D11Views.CsSetShaderResource(ctx, 1, low);
        D3D11State.CsSetShader(ctx, shader);
        D3D11.Dispatch(ctx, (w + 7) / 8, (h + 7) / 8, 1);
        D3D11Views.CsSetUnorderedAccessView(ctx, 0, 0);
    }

    /// <summary>Diagnostic: clears render target 0 (the stage-D image) to black after the pyramid, so only the bloom
    /// added after this point (ours in the tone map, or the game's GlareComposite) is seen.
    /// OMGetRenderTargets 89, ClearRenderTargetView 50.</summary>
    private static void ClearBoundTarget(nint ctx)
    {
        var v = *(void***)ctx;
        nint rtv = 0, dsv = 0;
        ((delegate* unmanaged<nint, uint, nint*, nint*, void>)v[89])(ctx, 1, &rtv, &dsv);
        if (rtv != 0)
        {
            var black = stackalloc float[4];
            ((delegate* unmanaged<nint, nint, float*, void>)v[50])(ctx, rtv, black);
        }
        D3DCompiler.Release(rtv);
        D3DCompiler.Release(dsv);
    }

    [UnmanagedCallersOnly]
    private static void UnbindSlot(void* argument)
    {
        try
        {
            UnbindSlotBody(argument);
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("bloom", nameof(UnbindSlot), e);
        }
    }

    private static void UnbindSlotBody(void* argument)
    {
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        D3D11Views.PsSetShaderResource(ctx, TextureSlots.Bloom, 0);
        D3D11Views.PsSetSampler(ctx, TextureSlots.BloomSampler, 0);
        D3D11Views.PsSetConstantBuffer(ctx, TextureSlots.Params, 0);
    }

    // ---- diagnostics (main thread, on request) ----

    private static object? GameTargets()
    {
        var rtm = (byte*)RenderTargetManager.Instance();
        if (rtm == null)
            return null;
        var result = new Dictionary<string, string>();
        foreach (var off in new[] { 0x68, 0x660, 0x658, 0x280, 0x288, 0x290, 0x298, 0x2A0, 0x2A8, 0x2B0, 0x260 })
        {
            var t = *(KernelTexture**)(rtm + off);
            result[$"RTM+0x{off:X}"] = t == null ? "-" :
                $"{t->ActualWidth}×{t->ActualHeight} (alloc {t->AllocatedWidth}×{t->AllocatedHeight}) fmt 0x{*(uint*)((byte*)t + KernelOffsets.Texture.Format):X}";
        }
        return result;
    }

    private static readonly string[] PassNames =
    [
        "GlareSource.shcd", "BrightPassFilterUpdate.shcd", "BrightPassFilter.shcd", "GaussBlur5x5_Linear.shcd",
        "DownScale2x2_Linear.shcd", "BloomBlur_Linear.shcd", "StarBlur.shcd", "GlareMerge.shcd", "GodraysMerge.shcd",
        "MergeTextures1.shcd", "GlareComposite.shcd", "ToneMapping.shcd", "Saturate.shcd",
    ];

    /// <summary>The bloom-related draws of the last published main view: key, shader, the first 8 dwords of the draw
    /// state block (copied from Ctx+0x858: depth-stencil, blend words, raster) and the PS constants.</summary>
    private static object? GamePasses()
    {
        var names = new Dictionary<nint, string>();
        foreach (var (path, shader) in ShcdShaders.Find(PassNames))
            names[shader] = path[(path.LastIndexOf('/') + 1)..];
        var list = new List<string>();
        foreach (var (key, cmd) in CommandLists.View(KernelOffsets.MainView))
        {
            var state = CommandLists.DrawState(cmd);
            if (state == null)
                continue;
            var ps = *(nint*)(state + KernelOffsets.DrawStatePs);
            if (!names.TryGetValue(ps, out var name))
                continue;
            var words = new uint[8];
            fixed (uint* w = words)
                if (!ModuleInfo.TryRead((nint)state, 32, w))
                    continue;
            var text = $"{key:X8} {name} state {string.Join(" ", words.Select(x => x.ToString("X8")))}";
            foreach (var e in CommandLists.PsConstants(state) ?? [])
            {
                var n = Math.Min(Math.Min(e.DeclaredVec4, e.RecordedVec4), 8);
                var v = new float[n * 4];
                fixed (float* f = v)
                    if (n > 0 && ModuleInfo.TryRead(e.Source, n * 16, f))
                        text += $" | cb{e.Slot}: {string.Join(", ", v.Select(x => x.ToString("G5", System.Globalization.CultureInfo.InvariantCulture)))}";
            }
            list.Add(text);
        }
        return list;
    }

    // ---- main thread: creating and releasing ----

    private static nint Device3D()
    {
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            throw new InvalidOperationException("no D3D11 device");
        return (nint)device->D3D11Forwarder;
    }

    // worker thread (PipelineBuild): touches no feature or manager state
    private static Pipeline* Build(nint device, string source, string path, List<(string Name, string Value)> defines)
    {
        var p = (Pipeline*)NativeMemory.AllocZeroed((nuint)sizeof(Pipeline));
        try
        {
            p->DownFirst = Shader(device, source, path, defines, 1);
            p->Down = Shader(device, source, path, defines, 2);
            p->Up = Shader(device, source, path, defines, 3);
            p->Constants = Check(D3D11.CreateConstantBuffer(device, (uint)sizeof(PassConstants), out var hr), hr, "CreateBuffer");
            p->Sampler = D3D11Views.CreateLinearClampSampler(device);
            if (p->Sampler == 0)
                throw new InvalidOperationException("CreateSamplerState failed");
            return p;
        }
        catch
        {
            ReleaseBlock((nint)p, 0, PipelineObjects);
            throw;
        }
    }

    private static nint Shader(nint device, string source, string path, List<(string Name, string Value)> features, int pass)
    {
        var defines = features.Append(("BLOOM_PASS", pass.ToString())).ToList();
        var code = D3DCompiler.Compile(source, path, "CSMain", "cs_5_0", defines, out var messages)
                   ?? throw new InvalidOperationException($"bloom pass {pass}: {messages}");
        return Check(D3D11.CreateShader(device, D3D11.CreateComputeShaderIndex, code, out var hr), hr, $"create pass {pass}");
    }

    private static nint Check(nint created, int hr, string what) =>
        created != 0 ? created : throw new InvalidOperationException($"{what}: hr 0x{hr:X8}");

    private static Targets* CreateTargets(uint width, uint height)
    {
        var device = Device3D();
        var t = (Targets*)NativeMemory.AllocZeroed((nuint)sizeof(Targets));
        t->Width = width;
        t->Height = height;
        try
        {
            uint w = width, h = height;
            for (var i = 1; i <= Levels; i++)
            {
                w = Half(w);
                h = Half(h);
                Make(device, t, (i - 1) * 3, w, h, D3D11.FormatR11G11B10Float);
                if (i < Levels)
                    // U1 is what the tone map reads: RGBA16F, .a = 1 where written
                    Make(device, t, (Levels + i - 1) * 3, w, h, i == 1 ? D3D11.FormatR16G16B16A16Float : D3D11.FormatR11G11B10Float);
            }
            return t;
        }
        catch
        {
            ReleaseBlock((nint)t, 16, TargetObjects);
            throw;
        }
    }

    private static void Make(nint device, Targets* t, int at, uint width, uint height, uint format)
    {
        var texture = D3D11.CreateTexture2D(device, width, height, format,
                                            D3D11.BindShaderResource | D3D11.BindUnorderedAccess, out var hr);
        if (texture == 0)
            throw new InvalidOperationException($"CreateTexture2D {width}×{height} format {format}: hr 0x{hr:X8}");
        t->Objects[at] = texture;
        var srv = D3D11.CreateShaderResourceView(device, texture, out hr);
        var uav = srv == 0 ? 0 : D3D11.CreateUnorderedAccessView(device, texture, out hr);
        t->Objects[at + 1] = srv;
        t->Objects[at + 2] = uav;
        if (srv == 0 || uav == 0)
            throw new InvalidOperationException($"views of a {width}×{height} format {format} texture: hr 0x{hr:X8}");
    }

    private void Retire(ref Pipeline* p)
    {
        if (p != null)
            retired.Add(new Retired((nint)p, 0, PipelineObjects, frame, Environment.TickCount64));
        p = null;
    }

    private void Retire(ref Targets* t)
    {
        if (t != null)
            retired.Add(new Retired((nint)t, 16, TargetObjects, frame, Environment.TickCount64));
        t = null;
    }

    private static void ReleaseBlock(nint block, int offset, int count)
    {
        var objects = (nint*)(block + offset);
        for (var i = 0; i < count; i++)
            D3DCompiler.Release(objects[i]);
        NativeMemory.Free((void*)block);
    }

    private static string FirstLine(string text)
    {
        var lines = text.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        return lines.FirstOrDefault(l => l.Contains("error", StringComparison.OrdinalIgnoreCase)) ?? lines.FirstOrDefault() ?? text;
    }

    public override void Dispose()
    {
        build.Dispose();
        gameSwitch.Dispose();
        Retire(ref pipeline);
        Retire(ref targets);
        var since = Environment.TickCount64 - lastRecordTick;
        if (lastRecordTick != 0 && since < RetireMilliseconds)
            Thread.Sleep((int)(RetireMilliseconds - since));
        foreach (var r in retired)
            ReleaseBlock(r.Block, r.Offset, r.Count);
        retired.Clear();
    }
}
