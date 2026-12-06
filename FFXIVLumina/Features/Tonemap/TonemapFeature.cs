using System.Collections.Generic;
using System.Threading;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;

namespace FFXIVLumina.Features.Tonemap;

/// <summary>
/// Replaces the game's tone curve (ToneMapping.shcd, stage D at 0xCDFFFFFF, after bloom, before Saturate, the colour
/// filter, TSCMAA/FXAA, the upscaler and the UI) with Shaders/Tonemap/tonemap.hlsl: the game's auto exposure, then
/// a per-channel roll-off (PBR Neutral's shoulder) on the linear HDR scene colour, output sqrt-encoded like the game's.
/// The game's curve is one luminance gain for all channels with a white point of 1.43 (details in the shader), so
/// bright colours stay fully saturated until a channel is clamped at 1.
/// Mechanism: like Water/Reflections/GameWaterReflection.cs: the Kernel::PixelShader (+0x60) of the loaded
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
    private const int ReleaseDelay = 8;

    private readonly FeatureManager manager;
    private readonly IPluginLog log;
    private readonly List<(nint Object, int Frames)> releases = new();
    private readonly PipelineBuild build = new();   // compiles and creates on a worker (Core/PipelineBuild.cs)
    private nint kernel, original, mine;   // the swapped Kernel shader, the game's object, ours in the slot
    private nint compiled;                 // our current shader (own reference)
    private int frame;
    private string state = "off";
    private int mode;                      // in the slot: 0 nothing (the game's shader), 1 the game's curve, 2 Lumina's
    private int compiledMode = -1;         // the mode `compiled` was built for
    private int failedMode = -1;           // a mode that failed to compile: not retried until the shaders change
    private string? compiledKey;           // defines and source `compiled` was built from (the mode is a define)
    private string? pendingKey;            // the build in flight, for pendingMode
    private int pendingMode;
    private string? failedKey;             // a build that failed: not retried until source, layout or defines change

    public TonemapFeature(FeatureManager manager, IPluginLog log)
    {
        this.manager = manager;
        this.log = log;
    }

    public override string Id => "tonemap";
    public override string Title => "Tone map";
    // Replaces the game's tone curve, which clips every colour channel hard just above white (flat highlight blobs),
    // with a soft per-channel shoulder: below the knee the image is exactly the game's, above it highlights roll off
    // smoothly and never clip, and bright fire still goes orange -> yellow -> white. Keeps the game's auto exposure
    // and works with Lumina's bloom; the UI is not touched.
    public override string Summary => "Makes bright highlights fade softly instead of clipping to white.";
    public override IReadOnlyList<string> TunableFiles => [SourceFile];
    public override bool DefaultOn => true;
    public override string Status => Enabled ? state
        : mode == 1 ? "off (the game's tone curve, run in Lumina's shader so Bloom can mix in linear)"
        : "off (the game's tone curve)";
    public override object DebugState => new { state, mode, kernel = $"0x{kernel:X}", replaced = mine != 0 };

    /// <summary>
    /// The swap is shared with the Bloom feature, whose glow is mixed in linear inside this shader
    /// (Shaders/Bloom/composite.hlsli): with the tone map off and Bloom on, the slot holds the game's exact curve.
    /// </summary>
    private bool BloomOn => manager.Find("bloom")?.Enabled == true;

    private int Wanted => Enabled ? 2 : BloomOn ? 1 : 0;

    /// <summary>Starts the compile only (on a worker); the swap (game state) is done by Update on the main thread, since
    /// this can run on Dalamud's load worker. The game's curve (or the Bloom mode's shader) stays until it is ready.</summary>
    protected override string? OnEnable()
    {
        if (Request(2) is { } error)
            return error;
        if (compiled == 0 || compiledMode != 2)
            state = "compiling the shader (the game's tone curve until then)";
        frame = CheckFrames - 1;
        return null;
    }

    protected override void OnDisable()
    {
        if (Sync(Wanted) != null)
            Sync(0);
    }

    public override void ShadersChanged()
    {
        // the source, the tunable layout or FEATURE_BLOOM may have changed: rebuilt only if the key differs
        failedMode = -1;
        if (Wanted != 0)
            Request(Wanted);
        Sync(Wanted);
    }

    public override void Update()
    {
        TakeBuild();
        TickReleases();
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
            build.Cancel();
            pendingKey = null;
            Restore();
            mode = 0;
            state = "off";
            return null;
        }
        if (compiled == 0 || compiledMode != want)
        {
            // compiling on a worker; the slot keeps what it has (the game's, or the other mode's) until TakeBuild
            if (failedMode == want)
                return state;
            if ((pendingKey == null || pendingMode != want) && Request(want) is { } error)
                return error;
            if (failedMode == want)
                return state;
            if (compiled == 0)
                return state = "compiling the shader (the game's tone curve until then)";
            return null;
        }
        if (mine != 0 && !(StillLoaded() && *(nint*)(kernel + KernelOffsets.PixelShaderDirectXObject) == mine))
            ForgetUnloaded();   // unloaded, or recreated at the same address
        if (mine == 0)
        {
            if (!Apply())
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
        manager.Params.PushBind(context, ParamsBindKey);
        manager.Params.PushUnbind(context, ParamsUnbindKey);
    }

    /// <summary>Starts compiling the shader for <paramref name="want"/> with the current source, tunable layout and
    /// defines on a worker, unless exactly that is already compiled, in flight or failed; null, or why not.</summary>
    private string? Request(int want)
    {
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            return "device not ready";
        var path = manager.ShaderPath(SourceFile);
        string source;
        try
        {
            source = ShaderSource.Load(path, manager.Values, manager.ParamLayout);
        }
        catch (System.Exception e)
        {
            return $"cannot read {path}: {e.Message}";
        }
        var defines = new List<(string Name, string Value)>(manager.Defines) { ("TM_LUMINA_CURVE", want == 2 ? "1" : "0") };
        var key = ShaderSource.Key(source, defines);   // only the defines tonemap.hlsl mentions (TM_LUMINA_CURVE, FEATURE_BLOOM)
        if (key == compiledKey)
        {
            build.Cancel();   // back to what is compiled: a build in flight for something else is not wanted
            pendingKey = null;
            return null;
        }
        if (key == failedKey)
        {
            failedMode = want;
            return null;
        }
        if (key == pendingKey)
            return null;
        pendingKey = key;
        pendingMode = want;
        var d3d = (nint)device->D3D11Forwarder;
        build.Start(d3d, () => Create(d3d, source, path, defines), D3DCompiler.Release);
        return null;
    }

    /// <summary>Worker (PipelineBuild): compiles and creates; touches no feature state.</summary>
    private static nint Create(nint device, string source, string path, List<(string Name, string Value)> defines)
    {
        var code = D3DCompiler.Compile(source, path, "main", "ps_5_0", defines, out var messages)
                   ?? throw new System.InvalidOperationException($"tonemap.hlsl failed: {messages}");
        var created = D3DCompiler.CreatePixelShader(device, code, out var hr);
        return created != 0 ? created : throw new System.InvalidOperationException($"tonemap.hlsl: CreatePixelShader hr 0x{hr:X8}");
    }

    /// <summary>Main thread: a finished build becomes <see cref="compiled"/> and goes in the slot.</summary>
    private void TakeBuild()
    {
        if (!build.TryTake(out var created, out var error))
            return;
        var key = pendingKey;
        var want = pendingMode;
        pendingKey = null;
        if (error != null)
        {
            failedKey = key;
            failedMode = want;
            state = error;
            log.Error($"tonemap: {error}");
            return;
        }
        if (compiled != 0)
            releases.Add((compiled, ReleaseDelay));
        compiled = created;
        compiledMode = want;
        compiledKey = key;
        Sync(Wanted);
    }

    /// <summary>Finds the loaded ToneMapping.shcd and puts ours in its slot.</summary>
    private bool Apply()
    {
        if (compiled == 0)
            return false;
        var found = ShcdShaders.Find([ShaderName]);
        if (found.Count == 0)
        {
            state = "ToneMapping.shcd not loaded yet";
            return false;
        }
        var (path, shader) = found[0];
        var size = *(uint*)(shader + KernelOffsets.PixelShaderDxbcSize);
        if (size != DxbcSize)
        {
            state = $"{path}: DXBC size {size}, expected {DxbcSize} (modded or a new build?): left alone";
            return false;
        }
        var slot = (nint*)(shader + KernelOffsets.PixelShaderDirectXObject);
        var current = *slot;
        nint vtable = 0;
        if (current == 0 || !ModuleInfo.TryRead(current, 8, &vtable) || vtable != *(nint*)compiled)
        {
            state = $"{path}: unexpected object at +0x60, left alone";
            return false;
        }
        kernel = shader;
        original = current;
        mine = 0;
        Swap(compiled);
        state = "on: game's tone curve replaced";
        return true;
    }

    private void Swap(nint shader)
    {
        D3DCompiler.AddRef(shader);   // the slot's reference
        Interlocked.Exchange(ref *(nint*)(kernel + KernelOffsets.PixelShaderDirectXObject), shader);
        if (mine != 0 && mine != shader)
            releases.Add((mine, ReleaseDelay));   // the slot's reference of the previous one
        else if (mine == shader)
            releases.Add((shader, ReleaseDelay)); // same object again: drop the extra reference
        mine = shader;
    }

    private bool StillLoaded()
    {
        foreach (var (_, shader) in ShcdShaders.Find([ShaderName]))
            if (shader == kernel)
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
        if (mine != 0)
        {
            if (StillLoaded() && *(nint*)(kernel + KernelOffsets.PixelShaderDirectXObject) == mine)
            {
                Interlocked.Exchange(ref *(nint*)(kernel + KernelOffsets.PixelShaderDirectXObject), original);
                releases.Add((mine, ReleaseDelay));   // the slot's reference
            }
            else
                D3DCompiler.Release(original);
            kernel = original = mine = 0;
        }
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
        build.Dispose();
        Restore();
        Thread.Sleep(150);   // the render thread may still bind ours for a frame or two
        foreach (var (obj, _) in releases)
            D3DCompiler.Release(obj);
        releases.Clear();
        D3DCompiler.Release(compiled);
        compiled = 0;
    }
}
