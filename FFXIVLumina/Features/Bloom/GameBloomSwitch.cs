using System.Collections.Generic;
using System.Threading;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVLumina.Native;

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
/// References as in GameDofSwitch: a slot holding one of ours owns one reference to it; while it does, we own the
/// game original's reference.
/// </summary>
internal sealed unsafe class GameBloomSwitch
{
    private const int ScanFrames = 30;
    private const int ReleaseDelayMs = 500;

    public static readonly string[] ZeroNames =
        ["GlareSource.shcd", "BrightPassFilterUpdate.shcd", "BrightPassFilter.shcd", "GlareMerge.shcd"];

    private const string CompositeName = "GlareComposite.shcd";
    private static readonly string[] AllNames = [.. ZeroNames, CompositeName];

    public enum Probe { Off, Add, Alpha }

    private readonly Dictionary<nint, (nint Original, nint Ours)> swapped = new(); // Kernel::PixelShader → (game's, ours)
    private nint zeroShader, probeAdd, probeAlpha;
    private bool failed;
    private int frame = ScanFrames - 1;
    private long lastRestoreTick;
    private (bool, Probe) last;

    public string State { get; private set; } = "game's bloom untouched";

    /// <summary>Every frame (main thread). <paramref name="neutralize"/>: zero the game's bloom passes.</summary>
    public void Update(bool neutralize, Probe probe)
    {
        if (!neutralize && probe == Probe.Off)
        {
            if (swapped.Count > 0)
                Restore("game's bloom untouched");
            last = (false, Probe.Off);
            return;
        }
        if (++frame < ScanFrames && last == (neutralize, probe))
            return;
        frame = 0;
        last = (neutralize, probe);
        Apply(neutralize, probe);
    }

    private void Apply(bool neutralize, Probe probe)
    {
        if (failed || !EnsureShaders())
            return;
        var vtable = *(nint*)zeroShader;
        var found = ShcdShaders.Find(AllNames);
        ForgetUnloaded(found);
        var zeroed = 0;
        foreach (var (path, shader) in found)
        {
            var name = path[(path.LastIndexOf('/') + 1)..];
            var want = name == CompositeName
                ? probe switch { Probe.Add => probeAdd, Probe.Alpha => probeAlpha, _ => 0 }
                : neutralize ? zeroShader : 0;
            var slot = (nint*)(shader + KernelOffsets.PixelShaderDirectXObject);
            if (swapped.TryGetValue(shader, out var s))
            {
                if (*slot != s.Ours)
                {
                    // the game put something else there (reloaded at the same address): its reference, not ours
                    D3DCompiler.Release(s.Original);
                    swapped.Remove(shader);
                }
                else if (want == s.Ours)
                {
                    zeroed += want == zeroShader ? 1 : 0;
                    continue;
                }
                else
                {
                    if (want != 0)
                        D3DCompiler.AddRef(want);
                    Interlocked.Exchange(ref *slot, want != 0 ? want : s.Original);
                    D3DCompiler.Release(s.Ours);
                    if (want == 0)
                    {
                        swapped.Remove(shader);
                        lastRestoreTick = System.Environment.TickCount64;
                    }
                    else
                        swapped[shader] = (s.Original, want);
                    zeroed += want == zeroShader ? 1 : 0;
                    continue;
                }
            }
            if (want == 0)
                continue;
            var current = *slot;
            nint vt = 0;
            if (current == 0 || !ModuleInfo.TryRead(current, 8, &vt) || vt != vtable)
            {
                State = $"{path}: unexpected object at +0x60, left alone";
                continue;
            }
            swapped[shader] = (current, want);
            D3DCompiler.AddRef(want);
            Interlocked.Exchange(ref *slot, want);
            zeroed += want == zeroShader ? 1 : 0;
        }
        State = (neutralize ? $"game's bloom off ({zeroed} of {ZeroNames.Length} passes loaded and zeroed)" : "game's bloom on")
                + (probe != Probe.Off ? $"; GlareComposite probe {probe}" : "");
    }

    public void Restore(string state)
    {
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
        if (zeroShader != 0 && probeAdd != 0 && probeAlpha != 0)
            return true;
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            return false;
        var dev = (nint)device->D3D11Forwarder;
        zeroShader = Create(dev, "lumina_bloom_zero.hlsl", "float4 main() : SV_Target0 { return 0; }");
        probeAdd = Create(dev, "lumina_bloom_probe_add.hlsl", "float4 main() : SV_Target0 { return float4(0.5, 0, 0, 0); }");
        probeAlpha = Create(dev, "lumina_bloom_probe_alpha.hlsl", "float4 main() : SV_Target0 { return float4(0.5, 0, 0, 1); }");
        if (zeroShader == 0 || probeAdd == 0 || probeAlpha == 0)
        {
            failed = true;
            Plugin.Log.Error($"bloom: {State}");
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
        if ((zeroShader != 0 || probeAdd != 0) && since < ReleaseDelayMs)
            Thread.Sleep((int)(ReleaseDelayMs - since));
        D3DCompiler.Release(zeroShader);
        D3DCompiler.Release(probeAdd);
        D3DCompiler.Release(probeAlpha);
        zeroShader = probeAdd = probeAlpha = 0;
    }
}
