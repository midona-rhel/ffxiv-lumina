using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using Dalamud.Bindings.ImGui;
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
/// GameBloomSwitch keeps the material glare source and zeroes the later bloom-only passes. At 0xCDFFFFF8 (after VFX layer 0, before the game's stage-D
/// post) compute passes build a 6-level pyramid of the whole image (no threshold) and bind its top at PS SLOT_BLOOM;
/// the ToneMapping.shcd replacement mixes it in linear (composite.hlsli). That swap is the tonemap feature's: with
/// tonemap on, Lumina's curve; with tonemap off and bloom on, the game's exact curve. LuminaParams (PS b13) is bound
/// here around stage D, since the tonemap feature binds it only while on.
/// </summary>
internal sealed unsafe class BloomFeature : Feature
{
    private const string ShaderFile = "Bloom/bloom.hlsl";
    private const string TunableFile = "Bloom/composite.hlsli";
    private const int ReferenceLevels = 6;
    private const float ReferenceHeight = 1440f;
    private const int MaxLevels = 8;
    private const int PyramidTargets = 2 * MaxLevels - 1;
    private const uint GlareDrawKey = 0xC7000002;

    private const uint ParamsBindKey = 0xCDFFFFF7, BloomKey = 0xCDFFFFF8, ParamsUnbindKey = 0xCDFFFFF9;
    // PS LuminaParams (BLOOM_STRENGTH in the tone map's composite): the tonemap feature binds it only while it is on
    private const uint PsParamsBindKey = 0xCDFFFFFA, SlotUnbindKey = 0xCE000001;
    // Display-res HDR mode (#70): runs in stage E, queued through HdrPostPipeline after motion blur and before RunFinal
    private const uint HdrBloomKey = HdrPostPipeline.StageEKey;


    [StructLayout(LayoutKind.Sequential)]
    private struct Pipeline
    {
        public nint DownFirst, Down, Up, Constants, Sampler;
    }

    /// <summary>Two pyramids of downsample and upsample textures. The last upsample combines them.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Targets
    {
        public uint Width, Height, Pad0, Pad1;
        public fixed long Objects[2 * PyramidTargets * 3];
    }

    private const int TargetHeader = 16;

    [StructLayout(LayoutKind.Sequential)]
    private struct PassConstants
    {
        public float SrcTexelX, SrcTexelY, SrcRegionX, SrcRegionY;
        public uint DstW, DstH, HereMaxX, HereMaxY;
        public uint SplitX, Level;
        public float LevelShift, MaxLevelFloat;
        public float GlareRegionX, GlareRegionY, InvScale;
        public uint Pad0;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Arg
    {
        public Pipeline* Pipeline;
        public Targets* Targets;
        public KernelTexture* Color;
        public nint HdrSrv;          // non-zero in display-res linear HDR mode (Host.HdrPost)
        public nint* Glare;
        public uint Width, Height;   // active region (display size in HDR mode, render size in fallback)
        public int ActiveLevels;
        public float LevelShift, MaxLevelFloat;
        public float GlareRegionX, GlareRegionY, InvScale;
        public int Run, Isolate, Split;
    }

    private struct GlareCapture
    {
        public KernelTexture* A;
        public KernelTexture* B;
        public nint* Source;
    }

    private GameBloomSwitch gameSwitch = null!;
    private ShaderProgram<Pipeline> program = null!;
    private Targets* targets;
    private string state = "";
    private (uint W, uint H, int Levels) stateKey;
    private Arg hdrArg;
    private Action<nint> pushHdrBloom = null!;
    private Feature? tonemapFeature;
    private long frame;
    private bool tonemapOn;
    private static volatile bool materialGlareBound;
    private long diagnosticUntil;
    private const long DiagnosticMilliseconds = 60_000;

    protected override void Setup()
    {
        program = AddShaders<Pipeline>(ShaderFile, Build);
        gameSwitch = new GameBloomSwitch(this);
        pushHdrBloom = PushHdrBloom;
        Host.Profiler.Add("bloom", "C/D Lumina bloom", BloomKey - 2, BloomKey + 2);
        Host.Profiler.Add("bloom", "C/E Lumina bloom (HDR)", HdrPostPipeline.StageEKey, HdrPostPipeline.StageEKey);
    }

    public enum BloomPreset { Vanilla, Cinematic, Custom }

    public BloomPreset Preset { get; private set; } = BloomPreset.Cinematic;
    public bool Isolate { get; private set; }
    public bool Split { get; private set; }
    public GameBloomSwitch.Probe Probe { get; private set; } = GameBloomSwitch.Probe.Off;

    public override bool TunablesEditable => Preset == BloomPreset.Custom;

    public override void OnReset() => Preset = BloomPreset.Cinematic;

    public override string Id => "bloom";
    public override string Title => "Bloom";
    // Replaces the game's bloom (a hard-cut, sqrt-space glow of selected pixels, amplified and added after encoding)
    // with a lens glow of the whole linear HDR image (a 6-level pyramid with a firefly-safe first step, mixed in
    // before the tone map so its light is kept) plus the emissive glare as added light, filtered on its own.
    public override string Summary => "Adds a soft glow around bright lights.";
    public override bool ChangesGameDraws => true;   // replaces the game's bloom passes
    public override IReadOnlyList<string> TunableFiles => [TunableFile];
    public override bool DefaultOn => true;

    public override string Status
    {
        get
        {
            if (!Enabled)
                return "off (the game's bloom)";
            if (program.Current == null)
                return program.Error == null ? "on; compiling the shaders (the game's bloom until then)"
                                             : $"on; shaders failed (the game's bloom): {program.Error}";
            var text = $"on{(Isolate ? ", isolated" : "")}; {state}";
            text += $"; {gameSwitch.State}";
            if (Isolate || Split || Probe != GameBloomSwitch.Probe.Off)
                text += "; DIAGNOSTIC VIEW ON";
            return program.Error == null ? text : $"{text}; last recompile failed (old shaders kept): {program.Error}";
        }
    }

    public override object? DebugState => new
    {
        state,
        preset = Preset.ToString(),
        isolate = Isolate,
        split = Split,
        probe = Probe.ToString(),
        tonemapOn,
        materialGlareBound,
        game = gameSwitch.State,
        compileError = program.Error,
        targets = targets == null ? null : $"{targets->Width}×{targets->Height}",
        keys = $"0x{BloomKey:X8}, slot unbind 0x{SlotUnbindKey:X8}",
        gameTargets = GameTargets(),
        gamePasses = GamePasses(),
    };

    // ---- settings & presets ----

    private const string PresetSetting = "preset";

    public override IReadOnlyDictionary<string, string>? Settings => new Dictionary<string, string>
    {
        [PresetSetting] = Preset.ToString(),
        ["isolate"] = Isolate ? "1" : "0",
        ["split"] = Split ? "1" : "0",
        ["probe"] = Probe.ToString(),
    };

    public override bool IsDebugSetting(string name) => name is "isolate" or "split" or "probe";

    private static (string Name, float Value)[] PresetValues(BloomPreset preset) =>
    [
        ("BLOOM_STRENGTH", preset == BloomPreset.Cinematic ? 0.15f : 0f),
        ("BLOOM_RADIUS", 0.6f),
        ("BLOOM_GLARE_STRENGTH", 15f),
        ("BLOOM_GLARE_RADIUS", 0.9f),
        ("BLOOM_GLARE_THRESHOLD", 0.015f),
    ];

    private void ApplyPreset(BloomPreset preset)
    {
        if (preset == BloomPreset.Custom)
            return;
        if (Host.SetValues(PresetValues(preset), $"{preset} preset") is { Count: > 0 } unknown)
            Log.Warning($"bloom: {preset} preset names unknown tunables: {string.Join(", ", unknown)}");
    }

    public override void DrawSettings(Action<string, string> set)
    {
        ImGui.SetNextItemWidth(220);
        if (ImGui.BeginCombo("Preset", Preset.ToString()))
        {
            foreach (var p in Enum.GetValues<BloomPreset>())
                if (ImGui.Selectable(p.ToString(), p == Preset))
                    set(PresetSetting, p.ToString());
            ImGui.EndCombo();
        }
        if (ImGui.IsItemHovered())
            ImGui.SetTooltip("Chooses between Vanilla glare, Cinematic lens glow, or Custom sliders.");
    }

    public override string? SetSetting(string name, string value)
    {
        switch (name)
        {
            case PresetSetting:
                if (!Enum.TryParse<BloomPreset>(value, true, out var preset) || !Enum.IsDefined(preset))
                    return $"preset: {string.Join(", ", Enum.GetNames<BloomPreset>())}";
                Preset = preset;
                ApplyPreset(preset);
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

    // ---- lifecycle ----

    protected override string? OnEnable()
    {
        Fail("waiting for the first frame");
        ApplyPreset(Preset);
        return null;
    }

    protected override void OnDisable()
    {
        gameSwitch.Restore("game's bloom untouched");
        Retire(ref targets, TargetHeader);
    }

    public override void Update()
    {
        frame++;
        tonemapFeature ??= Host.Find("tonemap");
        tonemapOn = tonemapFeature?.Enabled == true;
        if ((Isolate || Split || Probe != GameBloomSwitch.Probe.Off) && Environment.TickCount64 > diagnosticUntil)
        {
            Isolate = Split = false;
            Probe = GameBloomSwitch.Probe.Off;
        }
        if (Enabled)
            gameSwitch.Update(program.Current != null, Probe);
    }

    // ---- main thread: recording ----

    public override void Record(nint context)
    {
        var pipeline = program.Current;
        if (pipeline == null)
            return;
        var arg = new Arg { Pipeline = pipeline, Isolate = Isolate ? 1 : 0, Split = Split ? 1 : 0 };
        var hdrMode = Host.HdrPost.Active && Host.HdrPost.HdrSrv != 0;
        if (Prepare(ref arg, hdrMode))
        {
            arg.Run = 1;
            arg.Glare = RecordGlareSource(context);
        }
        if (hdrMode)
        {
            if (arg.Run == 0 || arg.Targets == null)
                return;
            hdrArg = arg;
            Host.HdrPost.QueueStageE(HdrPostPipeline.StageEPass.Bloom, pushHdrBloom);
            return;
        }
        // Fallback (when HdrPost is inactive): binds the pyramid at SLOT_BLOOM for Stage D ToneMapping.shcd
        var legacyOk = Host.Params.PushBindCompute(context, ParamsBindKey)
                       && RenderHook.PushCallback(context, BloomKey, &RunBloom, arg);
        Host.Params.PushUnbindCompute(context, ParamsUnbindKey);
        Host.Params.PushBind(context, PsParamsBindKey);
        RenderHook.PushCallback(context, SlotUnbindKey, &UnbindSlot, 0);
        if (!legacyOk)
            Fail("could not record (tunables buffer or command memory)");
    }

    /// <summary>Pushes the HDR bloom pass. HdrPostPipeline.Finish calls this, after motion blur and before RunFinal.</summary>
    private void PushHdrBloom(nint context)
    {
        var ok = Host.Params.PushBindCompute(context, HdrBloomKey)
                 && RenderHook.PushCallback(context, HdrBloomKey, &RunBloom, hdrArg);
        Host.Params.PushUnbindCompute(context, HdrBloomKey);
        if (!ok)
        {
            Fail("could not record (tunables buffer or command memory)");
            return;
        }
        var top = (nint)hdrArg.Targets->Objects[UpIndex(1, hdrArg.ActiveLevels) + 1];
        var glareTop = (nint)hdrArg.Targets->Objects[UpIndex(1, hdrArg.ActiveLevels, glare: true) + 1];
        Host.HdrPost.SetBloom(top, glareTop, Isolate);
    }

    /// <summary>Shows a problem in the status and forgets the last good status.</summary>
    /// <remarks>The good status is only rewritten when the size changes, so without this the problem text would
    /// stay in the window after bloom runs again.</remarks>
    private void Fail(string text)
    {
        state = text;
        stateKey = default;
    }

    private bool Prepare(ref Arg arg, bool hdrMode)
    {
        var rt = Host.Targets;
        if (!rt.Ready)
        {
            Fail("waiting for the render targets");
            return false;
        }
        uint allocW, allocH, w, h;
        KernelTexture* color = null;
        if (hdrMode)
        {
            w = allocW = Host.HdrPost.Width;
            h = allocH = Host.HdrPost.Height;
            var (rw, rh) = Host.Geometry.RenderSize;
            var glareRef = rt.GlareSourceA != null ? rt.GlareSourceA : rt.GlareSourceB;
            arg.HdrSrv = Host.HdrPost.HdrSrv;
            arg.InvScale = Host.HdrPost.InvScale;
            arg.GlareRegionX = glareRef != null && glareRef->AllocatedWidth > 0 ? (rw * 0.5f) / glareRef->AllocatedWidth : 1f;
            arg.GlareRegionY = glareRef != null && glareRef->AllocatedHeight > 0 ? (rh * 0.5f) / glareRef->AllocatedHeight : 1f;
        }
        else
        {
            color = rt.StageDOrSceneColor;
            if (color == null || color->D3D11ShaderResourceView == null || color->D3D11Texture2D == null)
            {
                Fail("waiting for the render targets");
                return false;
            }
            var format = color->TextureFormat;
            if (format != TextureFormat.R16G16B16A16_FLOAT)
            {
                Fail($"scene colour format 0x{(uint)format:X}, expected 0x{(uint)TextureFormat.R16G16B16A16_FLOAT:X}: not drawing");
                return false;
            }
            allocW = color->AllocatedWidth;
            allocH = color->AllocatedHeight;
            (w, h) = Host.Geometry.RenderSizeFor(color);
        }
        if (w < 64 || h < 64)
            return false;
        if (targets == null || targets->Width != allocW || targets->Height != allocH)
        {
            Retire(ref targets, TargetHeader);
            try
            {
                targets = CreateTargets(allocW, allocH);
            }
            catch (Exception e)
            {
                Fail($"could not create the targets: {e.Message}");
                return false;
            }
        }
        // Scale the pyramid depth and band boundaries with log2(renderHeight / 1440) so bloom and emissive glare
        // cover the same fraction of the screen at every render resolution (480p through 4K).
        var levelShift = MathF.Log2(h / ReferenceHeight);
        var maxLevelFloat = Math.Clamp(ReferenceLevels + levelShift, 2f, MaxLevels);
        var activeLevels = Math.Clamp((int)MathF.Ceiling(maxLevelFloat - 1e-4f), 2, MaxLevels);
        arg.Targets = targets;
        arg.Color = color;
        arg.Width = w;
        arg.Height = h;
        arg.ActiveLevels = activeLevels;
        arg.LevelShift = levelShift;
        arg.MaxLevelFloat = maxLevelFloat;
        var nextState = (w, h, activeLevels);
        if (nextState != stateKey)
        {
            stateKey = nextState;
            state = $"{w}×{h}, {activeLevels} levels ({maxLevelFloat.ToString("0.00", System.Globalization.CultureInfo.InvariantCulture)}) from {(w + 1) / 2}×{(h + 1) / 2}";
        }
        return true;
    }

    private nint* RecordGlareSource(nint context)
    {
        var rt = Host.Targets;
        var a = rt.GlareSourceA;
        var b = rt.GlareSourceB;
        var kernel = (Context*)context;
        kernel->SortKey = GlareDrawKey;
        var source = (nint*)kernel->AllocateCommand((ulong)sizeof(nint));
        if (source == null)
            return null;
        *source = 0;
        // The native glare draw is already recorded at this key. Read its current target before the game changes it.
        return RenderHook.PushCallback(context, GlareDrawKey, &CaptureGlare,
            new GlareCapture { A = a, B = b, Source = source }) ? source : null;
    }

    [UnmanagedCallersOnly]
    private static void CaptureGlare(void* argument)
    {
        try
        {
            var ctx = RenderHook.D3DContext();
            if (ctx == 0)
                return;
            var draw = (GlareCapture*)argument;
            var v = *(void***)ctx;
            nint view = 0;
            ((delegate* unmanaged<nint, uint, nint*, nint*, void>)v[89])(ctx, 1, &view, null);
            if (view == 0)
                return;
            nint resource = 0;
            try
            {
                ((delegate* unmanaged<nint, nint*, void>)(*(void***)view)[7])(view, &resource);
                if (resource != 0 && draw->A != null && resource == (nint)draw->A->D3D11Texture2D)
                    *draw->Source = (nint)draw->A->D3D11ShaderResourceView;
                else if (resource != 0 && draw->B != null && resource == (nint)draw->B->D3D11Texture2D)
                    *draw->Source = (nint)draw->B->D3D11ShaderResourceView;
            }
            finally
            {
                D3DCompiler.Release(resource);
                D3DCompiler.Release(view);
            }
        }
        catch (Exception e)
        {
            NativeGuard.Fault("bloom", nameof(CaptureGlare), e);
        }
    }

    // ---- render thread ----

    private static uint Half(uint v) => (v + 1) / 2;

    // Each level stores a texture, SRV and UAV. The coarsest active upsample reads that level's downsample directly.
    private static int DownIndex(int level, bool glare = false) => (level - 1 + (glare ? PyramidTargets : 0)) * 3;
    private static int UpIndex(int level, int activeLevels, bool glare = false) => level >= activeLevels
        ? DownIndex(level, glare) : DownIndex(MaxLevels + level, glare);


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
        nint top = 0, glareTop = 0;
        var glare = a->Glare == null ? 0 : *a->Glare;
        materialGlareBound = glare != 0;
        if (a->Run != 0)
        {
            var color = a->HdrSrv != 0 ? a->HdrSrv : (a->Color == null ? 0 : (nint)a->Color->D3D11ShaderResourceView);
            if (color != 0)
            {
                Pyramid(ctx, a, color, glare);
                top = (nint)a->Targets->Objects[UpIndex(1, a->ActiveLevels) + 1];
                glareTop = (nint)a->Targets->Objects[UpIndex(1, a->ActiveLevels, glare: true) + 1];
            }
        }
        if (a->HdrSrv != 0)
            return;
        D3D11Views.PsSetShaderResource(ctx, TextureSlots.Bloom, top);
        D3D11Views.PsSetShaderResource(ctx, TextureSlots.BloomGlare, glareTop);
        D3D11Views.PsSetSampler(ctx, TextureSlots.BloomSampler, a->Pipeline->Sampler);
        if (a->Isolate != 0)
            ClearBoundTarget(ctx);
    }

    private static void Pyramid(nint ctx, Arg* a, nint color, nint glare)
    {
        var p = a->Pipeline;
        var t = a->Targets;
        var levels = a->ActiveLevels;
        var regionW = stackalloc uint[MaxLevels + 1];
        var regionH = stackalloc uint[MaxLevels + 1];
        var allocW = stackalloc uint[MaxLevels + 1];
        var allocH = stackalloc uint[MaxLevels + 1];
        regionW[0] = a->Width; regionH[0] = a->Height; allocW[0] = t->Width; allocH[0] = t->Height;
        for (var i = 1; i <= levels; i++)
        {
            regionW[i] = Half(regionW[i - 1]); regionH[i] = Half(regionH[i - 1]);
            allocW[i] = Half(allocW[i - 1]); allocH[i] = Half(allocH[i - 1]);
        }
        D3D11State saved;
        D3D11State.CaptureCompute(&saved, ctx);
        try
        {
            // stage D binds the image as the render target; D3D would null it as a CS input
            D3D11State.SetRenderTarget(ctx, 0);
            D3D11State.CsSetConstantBuffer(ctx, p->Constants);
            D3D11Views.CsSetSampler(ctx, 0, p->Sampler);
            var inputs = stackalloc nint[4];
            var outputs = stackalloc nint[2];
            var empty = stackalloc nint[4] { 0, 0, 0, 0 };
            PassConstants c;
            for (var i = 1; i <= levels; i++)
            {
                c = new PassConstants
                {
                    SrcTexelX = 1f / allocW[i - 1], SrcTexelY = 1f / allocH[i - 1],
                    SrcRegionX = regionW[i - 1], SrcRegionY = regionH[i - 1],
                    DstW = regionW[i], DstH = regionH[i],
                    GlareRegionX = a->GlareRegionX, GlareRegionY = a->GlareRegionY,
                    InvScale = a->InvScale,
                };
                inputs[0] = i == 1 ? color : (nint)t->Objects[DownIndex(i - 1) + 1];
                inputs[1] = i == 1 ? glare : 0;
                inputs[2] = i == 1 ? 0 : (nint)t->Objects[DownIndex(i - 1, glare: true) + 1];
                inputs[3] = 0;
                outputs[0] = (nint)t->Objects[DownIndex(i) + 2];
                outputs[1] = (nint)t->Objects[DownIndex(i, glare: true) + 2];
                Dispatch(ctx, i == 1 ? p->DownFirst : p->Down, &c, p->Constants, inputs, outputs, empty);
            }
            for (var i = levels - 1; i >= 1; i--)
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
                    Level = (uint)i,
                    LevelShift = a->LevelShift,
                    MaxLevelFloat = a->MaxLevelFloat,
                };
                inputs[0] = (nint)t->Objects[DownIndex(i) + 1];
                inputs[1] = (nint)t->Objects[UpIndex(i + 1, levels) + 1];
                inputs[2] = (nint)t->Objects[DownIndex(i, glare: true) + 1];
                inputs[3] = (nint)t->Objects[UpIndex(i + 1, levels, glare: true) + 1];
                outputs[0] = (nint)t->Objects[UpIndex(i, levels) + 2];
                outputs[1] = (nint)t->Objects[UpIndex(i, levels, glare: true) + 2];
                Dispatch(ctx, p->Up, &c, p->Constants, inputs, outputs, empty);
            }
            D3D11State.CsSetShaderResources(ctx, 4, empty);
        }
        finally
        {
            D3D11State.RestoreCompute(&saved, ctx);
        }
    }

    private static void Dispatch(nint ctx, nint shader, PassConstants* c, nint constants, nint* inputs, nint* outputs, nint* empty)
    {
        D3D11.UpdateSubresource(ctx, constants, c);
        D3D11State.DispatchCompute(ctx, shader, inputs, 4, outputs, 2, (c->DstW + 7) / 8, (c->DstH + 7) / 8);
        D3D11State.CsSetUnorderedAccessViews(ctx, 2, empty);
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
        D3D11Views.PsSetShaderResource(ctx, TextureSlots.BloomGlare, 0);
        D3D11Views.PsSetSampler(ctx, TextureSlots.BloomSampler, 0);
        D3D11Views.PsSetConstantBuffer(ctx, TextureSlots.Params, 0);
    }

    // ---- diagnostics (main thread, on request) ----

    private static object? GameTargets()
    {
        var rtm = RenderTargetManager.Instance();
        if (rtm == null)
            return null;
        var result = new Dictionary<string, string>();
        foreach (var off in new[] { 0x68, 0x660, 0x658, 0x280, 0x288, 0x290, 0x298, 0x2A0, 0x2A8, 0x2B0, 0x260 })
        {
            var t = *(KernelTexture**)((byte*)rtm + off);
            result[$"RTM+0x{off:X}"] = t == null ? "-" :
                $"{t->ActualWidth}×{t->ActualHeight} (alloc {t->AllocatedWidth}×{t->AllocatedHeight}) fmt 0x{(uint)t->TextureFormat:X}";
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

    // runs on a build worker: touches no feature or manager state
    private static void Build(ShaderBuilder s, Pipeline* p)
    {
        p->DownFirst = s.Compute("CSMain", ("BLOOM_PASS", "1"));
        p->Down = s.Compute("CSMain", ("BLOOM_PASS", "2"));
        p->Up = s.Compute("CSMain", ("BLOOM_PASS", "3"));
        p->Constants = s.ConstantBuffer((uint)sizeof(PassConstants));
        p->Sampler = s.LinearClampSampler();
    }

    private static Targets* CreateTargets(uint width, uint height)
    {
        var t = (Targets*)NativeMemory.AllocZeroed((nuint)sizeof(Targets));
        t->Width = width;
        t->Height = height;
        try
        {
            uint w = width, h = height;
            for (var i = 1; i <= MaxLevels; i++)
            {
                w = Half(w);
                h = Half(h);
                Make(t, DownIndex(i), w, h, D3D11.FormatR11G11B10Float);
                Make(t, DownIndex(i, glare: true), w, h, D3D11.FormatR11G11B10Float);
                if (i < MaxLevels)
                {
                    // U1 is what the tone map reads: RGBA16F, .a = 1 where written
                    Make(t, UpIndex(i, MaxLevels), w, h, i == 1 ? D3D11.FormatR16G16B16A16Float : D3D11.FormatR11G11B10Float);
                    Make(t, UpIndex(i, MaxLevels, glare: true), w, h, D3D11.FormatR11G11B10Float);
                }
            }
            return t;
        }
        catch
        {
            GpuRetirement.ReleaseBlock((nint)t, GpuRetirement.Objects<Targets>(TargetHeader), TargetHeader);
            throw;
        }
    }

    private static void Make(Targets* t, int at, uint width, uint height, uint format) =>
        (t->Objects[at], t->Objects[at + 1], t->Objects[at + 2]) = Gpu.Texture(width, height, format);

    public override void Dispose()
    {
        gameSwitch.Dispose();
        Retire(ref targets, TargetHeader);
    }
}
