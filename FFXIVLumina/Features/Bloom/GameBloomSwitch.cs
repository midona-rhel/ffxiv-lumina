using System;
using FFXIVLumina.Core;

namespace FFXIVLumina.Features.Bloom;

/// <summary>
/// Takes the game's bloom out while Lumina's replaces it, by the mechanism of DepthOfField/GameDofSwitch.cs: the
/// Kernel::PixelShader (+0x60) of a .shcd points at our shader; the game's draws, targets and states stay.
/// Zeroed (bloom-only shaders, by name and by a frame dump): GlareSource (C/7/2, the half-size glare
/// source with its history), BrightPassFilter(Update) and GlareMerge (stage D). Every later bloom pass then blurs
/// zeros and MergeTextures1 adds zero to the godrays target; the shared shaders (GaussBlur5x5_Linear,
/// DownScale2x2_Linear, BloomBlur_Linear, MergeTextures1, GlareComposite) are left alone, so godrays, lens flare and
/// the luminance adaptation keep working.
/// Probe (diagnostic): GlareComposite outputs a constant (0.5, 0, 0, A) to show the composite's blend state.
/// </summary>
internal sealed unsafe class GameBloomSwitch(Feature owner)
{
    private const int ScanFrames = 30;

    public static readonly string[] ZeroNames =
        ["GlareSource.shcd", "BrightPassFilterUpdate.shcd", "BrightPassFilter.shcd", "GlareMerge.shcd"];

    private const string CompositeName = "GlareComposite.shcd";
    private static readonly string[] AllNames = [.. ZeroNames, CompositeName];

    public enum Probe { Off, Add, Alpha }

    private readonly GameShaderSwap swap = owner.SwapGameShaders(AllNames);
    private nint zeroShader, probeAdd, probeAlpha;
    private bool failed;
    private int frame = ScanFrames - 1;
    private (bool, Probe) last;

    public string State { get; private set; } = "game's bloom untouched";

    /// <summary>Every frame (main thread). <paramref name="neutralize"/>: zero the game's bloom passes.</summary>
    public void Update(bool neutralize, Probe probe)
    {
        if (!neutralize && probe == Probe.Off)
        {
            if (swap.Count > 0)
                Restore("game's bloom untouched");
            last = (false, Probe.Off);
            return;
        }
        if (++frame < ScanFrames && last == (neutralize, probe))
            return;
        frame = 0;
        last = (neutralize, probe);
        if (failed || !EnsureShaders())
            return;
        var zeroed = 0;
        swap.Apply(name =>
        {
            var want = name == CompositeName
                ? probe switch { Probe.Add => probeAdd, Probe.Alpha => probeAlpha, _ => 0 }
                : neutralize ? zeroShader : 0;
            zeroed += want == zeroShader ? 1 : 0;
            return want;
        });
        State = (neutralize ? $"game's bloom off ({zeroed} of {ZeroNames.Length} passes loaded and zeroed)" : "game's bloom on")
                + (probe != Probe.Off ? $"; GlareComposite probe {probe}" : "");
    }

    public void Restore(string state)
    {
        swap.Restore();
        State = state;
    }

    private bool EnsureShaders()
    {
        if (zeroShader != 0 && probeAdd != 0 && probeAlpha != 0)
            return true;
        if (!Gpu.Ready)
            return false;
        try
        {
            zeroShader = Gpu.PixelShader("lumina_bloom_zero.hlsl", "float4 main() : SV_Target0 { return 0; }");
            probeAdd = Gpu.PixelShader("lumina_bloom_probe_add.hlsl", "float4 main() : SV_Target0 { return float4(0.5, 0, 0, 0); }");
            probeAlpha = Gpu.PixelShader("lumina_bloom_probe_alpha.hlsl", "float4 main() : SV_Target0 { return float4(0.5, 0, 0, 1); }");
            return true;
        }
        catch (Exception e)
        {
            failed = true;
            State = $"could not create the replacement shaders: {e.Message}";
            owner.Log.Error($"bloom: {State}");
            return false;
        }
    }

    public void Dispose()
    {
        Restore("disposed");
        owner.RetireObject(zeroShader);
        owner.RetireObject(probeAdd);
        owner.RetireObject(probeAlpha);
        zeroShader = probeAdd = probeAlpha = 0;
    }
}
