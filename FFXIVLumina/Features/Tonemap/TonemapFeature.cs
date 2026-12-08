using System.Collections.Generic;
using FFXIVLumina.Core;
using FFXIVLumina.Native;

namespace FFXIVLumina.Features.Tonemap;

/// <summary>
/// Replaces the game's tone curve (ToneMapping.shcd, stage D at 0xCDFFFFFF, after bloom, before Saturate, the colour
/// filter, TSCMAA/FXAA, the upscaler and the UI) with Shaders/Tonemap/tonemap.hlsl: the game's auto exposure, then
/// a per-channel roll-off (PBR Neutral's shoulder) on the linear HDR scene colour, output sqrt-encoded like the game's.
/// The game's curve is one luminance gain for all channels with a white point of 1.43 (details in the shader), so
/// bright colours stay fully saturated until a channel is clamped at 1.
/// ToneMapping.shcd points at our shader; draw, targets, constants and textures stay the game's. The runtime
/// tunables (LuminaParams) are bound around stage D.
/// References: the slot holds one reference to ours (AddRef'd when put in); while ours is in the slot we own the game's
/// original. A graphics setting change can reload the .shcd: an unloaded shader is forgotten without touching its memory
/// (the game released the slot's reference), and the new one is replaced on the next check.
/// </summary>
internal sealed unsafe class TonemapFeature : Feature
{
    private const string SourceFile = "Tonemap/tonemap.hlsl";
    private const string ShaderName = "ToneMapping.shcd";
    private const uint DxbcSize = 1512;          // this build's ToneMapping.shcd PS (shader dump index.tsv)
    private const uint ParamsBindKey = 0xCDFFFFFE;   // before all of stage D (0xCDFFFFFF)
    private const uint ParamsUnbindKey = 0xCE000000;
    private const int CheckFrames = 30;

    private struct Pipeline
    {
        public nint Ps;
    }

    // The variant is the mode. 1 is the game's curve, used for Bloom. 2 is Lumina's curve.
    private ShaderProgram<Pipeline> shader = null!;
    private GameShaderSwap swap = null!;
    private int frame;
    private string state = "off";
    private int mode;                      // in the slot: 0 nothing (the game's shader), 1 the game's curve, 2 Lumina's

    public override string Id => "tonemap";
    public override string Title => "Tone map";
    // Replaces the game's tone curve, which clips every colour channel hard just above white (flat highlight blobs),
    // with a soft per-channel shoulder: below the knee the image is exactly the game's, above it highlights roll off
    // smoothly and never clip, and bright fire still goes orange -> yellow -> white. Keeps the game's auto exposure
    // and works with Lumina's bloom; the UI is not touched.
    public override string Summary => "Makes bright highlights fade softly instead of clipping to white.";
    public override bool DefaultOn => true;
    public override string Status => Enabled ? state
        : mode == 1 ? "off (the game's tone curve, run in Lumina's shader so Bloom can mix in linear)"
        : "off (the game's tone curve)";
    public override object DebugState => new { state, mode, replaced = swap.Count > 0 };

    /// <summary>
    /// The swap is shared with the Bloom feature, whose glow is mixed in linear inside this shader
    /// (Shaders/Bloom/composite.hlsli): with the tone map off and Bloom on, the slot holds the game's exact curve.
    /// </summary>
    private bool BloomOn => Host.Find("bloom")?.Enabled == true;

    private int Wanted => Enabled ? 2 : BloomOn ? 1 : 0;

    // Built on request rather than on switch-on, because Bloom needs the game's curve even while the tone map is off.
    protected override void Setup()
    {
        shader = AddShaders<Pipeline>(SourceFile, (s, p) => p->Ps = s.Pixel("main"), autoBuild: false,
                                      variantDefines: want => [("TM_LUMINA_CURVE", want == 2 ? "1" : "0")]);
        swap = SwapGameShaders([ShaderName], DxbcSize);
    }

    /// <summary>Only starts the build. The shader is swapped in later on the main thread, because this can run on
    /// Dalamud's load thread. The game's curve stays until then.</summary>
    protected override string? OnEnable()
    {
        if (shader.Request(2) == BuildState.Failed)
            return shader.Error ?? "shader failed";
        if (shader.CurrentVariant != 2)
            state = "compiling the shader (the game's tone curve until then)";
        frame = CheckFrames - 1;
        return null;
    }

    protected override void OnDisable()
    {
        if (Sync(Wanted) != null)
            Sync(0);
    }

    // The source, the tunables or the Bloom switch may have changed. It is rebuilt only if something it uses did.
    public override void ShadersChanged()
    {
        if (Wanted != 0)
            shader.Request(Wanted);
        Sync(Wanted);
    }

    protected override void OnReady() => Sync(Wanted);

    public override void Update()
    {
        if (++frame < CheckFrames)
            return;
        frame = 0;
        Sync(Wanted);
    }

    /// <summary>Puts the shader for <paramref name="want"/> in the slot (0: the game's own); null, or why not.</summary>
    private string? Sync(int want)
    {
        if (want == 0)
        {
            shader.Cancel();
            swap.Restore();
            mode = 0;
            state = "off";
            return null;
        }
        if (shader.CurrentVariant != want)
        {
            // Still building. The game keeps the shader it has until OnReady swaps in the new one.
            var build = shader.Request(want);
            if (build == BuildState.Failed)
                return state = $"shader failed: {shader.Error}";
            if (build == BuildState.Building)
                return shader.Current == null ? state = "compiling the shader (the game's tone curve until then)" : null;
        }
        var compiled = shader.Current->Ps;
        if (swap.Apply(_ => compiled) == 0)
            return state = swap.Problem ?? $"{ShaderName} not loaded yet";
        mode = want;
        state = want == 2 ? "on: game's tone curve replaced" : "game's curve in Lumina's shader (for Bloom)";
        return null;
    }

    public override void Record(nint context)
    {
        if (swap.Count == 0)
            return;
        Host.Params.PushBind(context, ParamsBindKey);
        Host.Params.PushUnbind(context, ParamsUnbindKey);
    }
}
