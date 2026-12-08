using System;
using FFXIVLumina.Core;

namespace FFXIVLumina.Features.DepthOfField;

/// <summary>
/// Takes the game's own depth of field out while Lumina's replaces it, by the same mechanism as the water and the
/// water-reflection switch: the Kernel::PixelShader (+0x60) of the DepthOfField*.shcd shaders points at our shader.
/// The game's commands, targets and states stay; only the per-pixel work changes.
/// - Weight* (full-res, sInput t0 = the image → the image with its CoC in .a) and Merge* (sInput t0 = the Weight
///   output → the image) become a copy of t0 at the same pixel with .a = 0, so the chain's result is the unblurred
///   image (unclamped; the game's Weight clamps it to 10).
/// - Every other DoF pass (CoC table, downscales, disc blurs, upscale) writes 0; nothing reads them once Merge copies.
/// Every shader's sInput is t0 (disassembly of the installed .shcd files). That Merge's sInput is Weight's output and
/// that Merge writes the image the next stage uses is inferred from the shader names, not observed in a frame dump:
/// the game's DoF does not run in normal play (it runs while an owner claims effect 7: GPose, cutscenes).
/// </summary>
internal sealed unsafe class GameDofSwitch(Feature owner)
{
    private const int ScanFrames = 30;

    private static readonly string[] CopyNames =
    [
        "DepthOfFieldWeight_Update.shcd", "DepthOfFieldWeightManual_Update.shcd", "DepthOfFieldWeight2.shcd",
        "DepthOfFieldMerge2.shcd", "DepthOfFieldMergeFar.shcd", "DepthOfFieldMergeFar_Update.shcd",
        "DepthOfFieldMergeNearFar_Update.shcd",
    ];

    private static readonly string[] ZeroNames =
    [
        "DepthOfFieldCocLut_Update.shcd", "DepthOfFieldDownScale4x4.shcd", "DepthOfFieldDownScale_Update.shcd",
        "DepthOfFieldDownScaleFar_Update.shcd", "DepthOfFieldDownScaleNearFar_Update.shcd",
        "DepthOfFieldDiscBlur_Update.shcd", "DepthOfFieldDiscBlurNear.shcd", "DepthOfFieldBlurUpscale_Update.shcd",
    ];

    private static readonly string[] AllNames = [.. CopyNames, .. ZeroNames];

    private readonly GameShaderSwap swap = owner.SwapGameShaders(AllNames);
    private nint copyShader, zeroShader;
    private bool failed;
    private bool replacing;
    private int frame = ScanFrames - 1;

    public string State { get; private set; } = "game's DoF untouched";
    public int Swapped => swap.Count;

    /// <summary>Every frame (main thread). <paramref name="want"/>: Lumina's DoF was recorded for the last frame. The
    /// game's comes back on the first frame ours did not run and goes out again on the first frame it does; while it
    /// stays out, newly loaded DoF shaders are picked up every <see cref="ScanFrames"/> frames.</summary>
    public void Update(bool want)
    {
        if (!want)
        {
            if (replacing)
                Restore("game's DoF untouched (Lumina's did not run last frame)");
            return;
        }
        if (replacing && ++frame < ScanFrames)
            return;
        frame = 0;
        replacing = true;
        if (failed || !EnsureShaders())
            return;
        var count = swap.Apply(name => Array.IndexOf(CopyNames, name) >= 0 ? copyShader : zeroShader);
        State = $"game's DoF replaced ({count} of {AllNames.Length} shaders loaded and swapped)";
    }

    public void Restore(string state)
    {
        replacing = false;
        swap.Restore();
        State = state;
    }

    private bool EnsureShaders()
    {
        if (copyShader != 0 && zeroShader != 0)
            return true;
        if (!Gpu.Ready)
            return false;
        try
        {
            copyShader = Gpu.PixelShader("lumina_dof_copy.hlsl",
                "Texture2D<float4> t0 : register(t0);\n" +
                "float4 main(float4 pos : SV_Position) : SV_Target0 { return float4(t0.Load(int3(pos.xy, 0)).rgb, 0); }");
            zeroShader = Gpu.PixelShader("lumina_dof_zero.hlsl", "float4 main() : SV_Target0 { return 0; }");
            return true;
        }
        catch (Exception e)
        {
            failed = true;
            State = $"could not create the replacement shaders: {e.Message}";
            owner.Log.Error($"dof: {State}");
            return false;
        }
    }

    public void Dispose()
    {
        Restore("disposed");
        owner.RetireObject(copyShader);
        owner.RetireObject(zeroShader);
        copyShader = zeroShader = 0;
    }
}
