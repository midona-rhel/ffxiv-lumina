using System.Collections.Generic;
using System.Threading;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Native;

namespace FFXIVLumina.Features.Rain;

/// <summary>
/// Hides the game's own falling rain while ours draws: the pixel shaders of weather.shpk that the weather view (0x56,
/// WeatherRenderer, spliced at C/B/0xFFFFFF) draws with get a shader that discards
/// (Kernel::PixelShader +0x60 swapped, as the Fog feature does with Fog_GU). Only the variants seen drawn in view 0x56
/// while it rains are swapped; the draws stay (their vertex work remains, their pixels are dropped).
/// References: the slot holds one reference to ours; while ours is in a slot we own the game's original. Before a slot
/// is touched, the kernel shader must still be in the resident weather.shpk's PS vector (a graphics setting change
/// reloads packages; a reloaded one's shaders are forgotten without touching their memory). Main thread only.
/// </summary>
internal sealed unsafe class GameRainSwitch
{
    private const string PackageName = "weather.shpk";
    private const int WeatherView = 0x56;
    private const int ReleaseDelay = 8;

    private readonly Dictionary<nint, nint> swapped = new();   // kernel PS → the game's original object
    private readonly List<(nint Object, int Frames)> releases = new();
    private nint discard;

    /// <summary>True while something is swapped or a deferred release is pending (Update must keep being called).</summary>
    public bool Busy => swapped.Count > 0 || releases.Count > 0;
    public string State { get; private set; } = "off";

    /// <summary>Our discard shader (one reference taken here; released in <see cref="Dispose"/>).</summary>
    public void SetShader(nint shader)
    {
        if (shader == discard)
            return;
        RestoreAll();
        D3DCompiler.Release(discard);
        discard = shader;
        if (shader != 0)
            D3DCompiler.AddRef(shader);
    }

    /// <summary>The resident weather.shpk's PS vector, or an empty set.</summary>
    private static HashSet<nint> ResidentShaders()
    {
        var set = new HashSet<nint>();
        var m = Manager.Instance();
        if (m == null)
            return set;
        var handles = m->ShaderManager.ShaderPackageResourceHandles;
        for (var i = 0; i < handles.Length; i++)
        {
            var handle = handles[i].Value;
            if (handle == null || handle->ShaderPackage == null || !handle->FileName.ToString().EndsWith("/" + PackageName))
                continue;
            var vector = (byte*)handle->ShaderPackage + KernelOffsets.PackagePs;
            var begin = *(nint**)(vector + 8);
            var end = *(nint**)(vector + 0x10);
            var count = (int)(end - begin);
            if (begin == null || count <= 0 || count > 256)
                return set;
            for (var p = 0; p < count; p++)
                if (begin[p] != 0)
                    set.Add(begin[p]);
            return set;
        }
        return set;
    }

    /// <summary>Hide (or show again) the game's rain; call every few frames.</summary>
    public void Update(bool hide)
    {
        TickReleases();
        var resident = ResidentShaders();
        // forget swaps of a package that is gone
        foreach (var kernel in new List<nint>(swapped.Keys))
        {
            if (resident.Contains(kernel))
                continue;
            D3DCompiler.Release(swapped[kernel]);
            swapped.Remove(kernel);
        }
        if (!hide || discard == 0)
        {
            RestoreAll(resident);
            State = hide ? "no discard shader" : "the game's rain shown";
            return;
        }
        foreach (var (_, cmd) in CommandLists.View(WeatherView))
        {
            var s = CommandLists.DrawState(cmd);
            if (s == null)
                continue;
            var ps = *(nint*)(s + KernelOffsets.DrawStatePs);
            if (ps == 0 || swapped.ContainsKey(ps) || !resident.Contains(ps))
                continue;
            var slot = (nint*)(ps + KernelOffsets.PixelShaderDirectXObject);
            var original = *slot;
            if (original == 0 || original == discard)
                continue;
            D3DCompiler.AddRef(discard);   // the slot's reference
            Interlocked.Exchange(ref *slot, discard);
            swapped[ps] = original;        // its reference is ours now
        }
        State = $"the game's rain hidden ({swapped.Count} weather.shpk shaders swapped)";
    }

    private void RestoreAll(HashSet<nint>? resident = null)
    {
        resident ??= ResidentShaders();
        foreach (var (kernel, original) in swapped)
        {
            var slot = (nint*)(kernel + KernelOffsets.PixelShaderDirectXObject);
            if (resident.Contains(kernel) && *slot == discard)
            {
                Interlocked.Exchange(ref *slot, original);
                releases.Add((discard, ReleaseDelay));   // the slot's reference to ours
            }
            else
                D3DCompiler.Release(original);
        }
        swapped.Clear();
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

    /// <summary>Puts the game's shaders back; waits out frames that may still bind ours.</summary>
    public void Dispose()
    {
        RestoreAll();
        Thread.Sleep(300);
        foreach (var (obj, _) in releases)
            D3DCompiler.Release(obj);
        releases.Clear();
        D3DCompiler.Release(discard);
        discard = 0;
    }
}
