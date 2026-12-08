using System.Collections.Generic;
using System.Threading;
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

    // variant = mode: 1 the game's curve (for Bloom), 2 Lumina's (TM_LUMINA_CURVE)
    private ShaderProgram<Pipeline> shader = null!;
    private nint kernel, original, mine;   // the swapped Kernel shader, the game's object, ours in the slot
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
    public override object DebugState => new { state, mode, kernel = $"0x{kernel:X}", replaced = mine != 0 };

    /// <summary>
    /// The swap is shared with the Bloom feature, whose glow is mixed in linear inside this shader
    /// (Shaders/Bloom/composite.hlsli): with the tone map off and Bloom on, the slot holds the game's exact curve.
    /// </summary>
    private bool BloomOn => Host.Find("bloom")?.Enabled == true;

    private int Wanted => Enabled ? 2 : BloomOn ? 1 : 0;

    // built on request, not on/off: Bloom needs the game-curve variant while the tone map itself is off
    protected override void Setup() =>
        shader = AddShaders<Pipeline>(SourceFile, (s, p) => p->Ps = s.Pixel("main"), autoBuild: false,
                                      variantDefines: want => [("TM_LUMINA_CURVE", want == 2 ? "1" : "0")]);

    /// <summary>Starts the compile only; the swap (game state) is done by Update on the main thread, since this can run
    /// on Dalamud's load worker. The game's curve (or the Bloom mode's shader) stays until it is ready.</summary>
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

    // the source, the tunable layout or FEATURE_BLOOM may have changed: rebuilt only if the key differs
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
            Restore();
            mode = 0;
            state = "off";
            return null;
        }
        if (shader.CurrentVariant != want)
        {
            // compiling on a worker; the slot keeps what it has (the game's, or the other mode's) until OnReady
            var build = shader.Request(want);
            if (build == BuildState.Failed)
                return state = $"shader failed: {shader.Error}";
            if (build == BuildState.Building)
                return shader.Current == null ? state = "compiling the shader (the game's tone curve until then)" : null;
        }
        var compiled = shader.Current->Ps;
        if (mine != 0 && !(StillLoaded() && *(nint*)(kernel + KernelOffsets.PixelShaderDirectXObject) == mine))
            ForgetUnloaded();   // unloaded, or recreated at the same address
        if (mine == 0)
        {
            if (!Apply(compiled))
                return state;
        }
        else if (mine != compiled)
            Swap(compiled);
        mode = want;
        state = want == 2 ? "on: game's tone curve replaced" : "game's curve in Lumina's shader (for Bloom)";
        return null;
    }

    public override void Record(nint context)
    {
        if (mine == 0)
            return;
        Host.Params.PushBind(context, ParamsBindKey);
        Host.Params.PushUnbind(context, ParamsUnbindKey);
    }

    /// <summary>Finds the loaded ToneMapping.shcd and puts ours in its slot.</summary>
    private bool Apply(nint compiled)
    {
        var found = ShcdShaders.Find([ShaderName]);
        if (found.Count == 0)
        {
            state = "ToneMapping.shcd not loaded yet";
            return false;
        }
        var (path, kernelShader) = found[0];
        var size = *(uint*)(kernelShader + KernelOffsets.PixelShaderDxbcSize);
        if (size != DxbcSize)
        {
            state = $"{path}: DXBC size {size}, expected {DxbcSize} (modded or a new build?): left alone";
            return false;
        }
        var slot = (nint*)(kernelShader + KernelOffsets.PixelShaderDirectXObject);
        var current = *slot;
        nint vtable = 0;
        if (current == 0 || !ModuleInfo.TryRead(current, 8, &vtable) || vtable != *(nint*)compiled)
        {
            state = $"{path}: unexpected object at +0x60, left alone";
            return false;
        }
        kernel = kernelShader;
        original = current;
        mine = 0;
        Swap(compiled);
        state = "on: game's tone curve replaced";
        return true;
    }

    private void Swap(nint compiled)
    {
        D3DCompiler.AddRef(compiled);   // the slot's reference
        Interlocked.Exchange(ref *(nint*)(kernel + KernelOffsets.PixelShaderDirectXObject), compiled);
        RetireObject(mine);   // the slot's reference of the previous one (or of this one, put in again)
        mine = compiled;
    }

    private bool StillLoaded()
    {
        foreach (var (_, found) in ShcdShaders.Find([ShaderName]))
            if (found == kernel)
                return true;
        return false;
    }

    /// <summary>Unloaded or recreated: the game released the slot's reference; the original's is ours to drop.</summary>
    private void ForgetUnloaded()
    {
        D3DCompiler.Release(original);
        kernel = original = mine = 0;
        state = "ToneMapping.shcd was reloaded by the game; replacing again";
    }

    private void Restore()
    {
        if (mine == 0)
            return;
        if (StillLoaded() && *(nint*)(kernel + KernelOffsets.PixelShaderDirectXObject) == mine)
        {
            Interlocked.Exchange(ref *(nint*)(kernel + KernelOffsets.PixelShaderDirectXObject), original);
            RetireObject(mine);   // the slot's reference
        }
        else
            D3DCompiler.Release(original);
        kernel = original = mine = 0;
    }

    public override void Dispose() => Restore();
}
