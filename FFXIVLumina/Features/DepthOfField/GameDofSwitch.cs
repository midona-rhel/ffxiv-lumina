using System.Collections.Generic;
using System.Threading;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVLumina.Native;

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
/// References: each slot holding one of ours owns one reference to it (AddRef'd when put in, because the game releases
/// what a slot holds when it frees the shader); while it does, we own the game original's reference.
/// </summary>
internal sealed unsafe class GameDofSwitch
{
    private const int ScanFrames = 30;
    private const int ReleaseDelayMs = 500;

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

    private readonly Dictionary<nint, (nint Original, nint Ours)> swapped = new(); // Kernel::PixelShader → originals
    private nint copyShader, zeroShader;
    private bool failed;
    private bool replacing;
    private int frame = ScanFrames - 1;
    private long lastRestoreTick;

    public string State { get; private set; } = "game's DoF untouched";
    public int Swapped => swapped.Count;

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
        Apply();
    }

    private void Apply()
    {
        if (failed || !EnsureShaders())
            return;
        var vtable = *(nint*)copyShader;
        var found = ShcdShaders.Find(AllNames);
        ForgetUnloaded(found);
        foreach (var (path, shader) in found)
        {
            var slot = (nint*)(shader + KernelOffsets.PixelShaderDirectXObject);
            var current = *slot;
            if (current == copyShader || current == zeroShader || current == 0)
                continue;
            if (swapped.Remove(shader, out var stale))
                D3DCompiler.Release(stale.Original);
            nint vt = 0;
            if (!ModuleInfo.TryRead(current, 8, &vt) || vt != vtable)
            {
                State = $"{path}: unexpected object at +0x60, left alone";
                continue;
            }
            var name = path[(path.LastIndexOf('/') + 1)..];
            var ours = System.Array.IndexOf(CopyNames, name) >= 0 ? copyShader : zeroShader;
            swapped[shader] = (current, ours);
            D3DCompiler.AddRef(ours);
            Interlocked.Exchange(ref *slot, ours);
        }
        State = $"game's DoF replaced ({swapped.Count} of {AllNames.Length} shaders loaded and swapped)";
    }

    public void Restore(string state)
    {
        replacing = false;
        if (swapped.Count > 0)
        {
            var live = new HashSet<nint>();
            foreach (var (_, shader) in ShcdShaders.Find(AllNames))
                live.Add(shader);
            foreach (var (shader, (original, ours)) in swapped)
            {
                var slot = (nint*)(shader + KernelOffsets.PixelShaderDirectXObject);
                if (live.Contains(shader) && *slot == ours)
                {
                    Interlocked.Exchange(ref *slot, original);
                    D3DCompiler.Release(ours);
                }
                else
                    D3DCompiler.Release(original);
            }
            swapped.Clear();
            lastRestoreTick = System.Environment.TickCount64;
        }
        State = state;
    }

    private void ForgetUnloaded(List<(string Path, nint Shader)> found)
    {
        if (swapped.Count == 0)
            return;
        var live = new HashSet<nint>();
        foreach (var (_, shader) in found)
            live.Add(shader);
        foreach (var shader in new List<nint>(swapped.Keys))
            if (!live.Contains(shader))
            {
                D3DCompiler.Release(swapped[shader].Original);
                swapped.Remove(shader);
            }
    }

    private bool EnsureShaders()
    {
        if (copyShader != 0 && zeroShader != 0)
            return true;
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            return false;
        copyShader = Create((nint)device->D3D11Forwarder, "lumina_dof_copy.hlsl",
            "Texture2D<float4> t0 : register(t0);\n" +
            "float4 main(float4 pos : SV_Position) : SV_Target0 { return float4(t0.Load(int3(pos.xy, 0)).rgb, 0); }");
        zeroShader = Create((nint)device->D3D11Forwarder, "lumina_dof_zero.hlsl",
            "float4 main() : SV_Target0 { return 0; }");
        if (copyShader == 0 || zeroShader == 0)
        {
            failed = true;
            Plugin.Log.Error($"dof: {State}");
        }
        return !failed;
    }

    private nint Create(nint device, string name, string source)
    {
        var code = D3DCompiler.Compile(source, name, "main", "ps_5_0", [], out var messages);
        var shader = code == null ? 0 : D3DCompiler.CreatePixelShader(device, code, out _);
        if (shader == 0)
            State = $"could not create {name}: {messages}";
        return shader;
    }

    public void Dispose()
    {
        Restore("disposed");
        var since = System.Environment.TickCount64 - lastRestoreTick;
        if ((copyShader != 0 || zeroShader != 0) && since < ReleaseDelayMs)
            Thread.Sleep((int)(ReleaseDelayMs - since));
        D3DCompiler.Release(copyShader);
        D3DCompiler.Release(zeroShader);
        copyShader = zeroShader = 0;
    }
}
