using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using FFXIVLumina.Native;

namespace FFXIVLumina.Core;

/// <summary>Runs our shaders in place of some of the game's, without changing anything else the game draws.</summary>
/// <remarks>
/// Create one with Feature.SwapGameShaders. Main thread only.
/// <list type="bullet">
/// <item>Each game shader holds a pointer to its D3D object. We point it at ours instead. The game's draws, targets,
/// states and constants stay the same.</item>
/// <item>While ours is in place, we hold an extra reference to it, because the game releases that object when it frees
/// the shader. We also keep the game's original alive.</item>
/// <item>The game can unload or reload its shaders, for example after a graphics setting change. Such a shader is
/// forgotten without touching its memory.</item>
/// <item>The game's shaders are put back when the feature is disposed.</item>
/// </list>
/// </remarks>
internal sealed unsafe class GameShaderSwap
{
    private readonly Feature owner;
    private readonly string[] names;                 // the .shcd files, or none when `loaded` finds the shaders
    private readonly Func<HashSet<nint>>? loaded;
    private readonly uint dxbcSize;                  // the expected original's DXBC size, or 0 for any
    private readonly Dictionary<nint, (nint Original, nint Ours)> swapped = new();   // Kernel shader → (game's, ours)

    internal GameShaderSwap(Feature owner, string[] names, Func<HashSet<nint>>? loaded, uint dxbcSize)
    {
        this.owner = owner;
        this.names = names;
        this.loaded = loaded;
        this.dxbcSize = dxbcSize;
    }

    /// <summary>How many game shaders run ours right now.</summary>
    public int Count => swapped.Count;

    /// <summary>Why the last <see cref="Put"/> left a shader alone, or null if it did not.</summary>
    public string? Problem { get; private set; }

    /// <summary>Swaps each loaded .shcd shader for the shader <paramref name="pick"/> returns for its file name.</summary>
    /// <remarks>When <paramref name="pick"/> returns 0, the game's own shader goes back. Returns how many run ours.</remarks>
    public int Apply(Func<string, nint> pick)
    {
        Problem = null;
        var found = ShcdShaders.Find(names);
        Forget(found.Select(f => f.Shader).ToHashSet());
        foreach (var (path, kernel) in found)
            Put(kernel, pick(path[(path.LastIndexOf('/') + 1)..]), path);
        return swapped.Count;
    }

    /// <summary>Forgets shaders the game has unloaded or reloaded, and returns the ones that are loaded.</summary>
    public HashSet<nint> Refresh()
    {
        var live = Loaded();
        Forget(live);
        return live;
    }

    /// <summary>Runs <paramref name="ours"/> in place of one loaded game shader. Pass 0 to put the game's own back.</summary>
    /// <remarks>Returns false if the game shader was left alone, because it is not the one we expect.</remarks>
    public bool Put(nint kernel, nint ours, string? what = null)
    {
        var slot = (nint*)(kernel + KernelOffsets.PixelShaderDirectXObject);
        if (swapped.TryGetValue(kernel, out var s))
        {
            if (ours == s.Ours)
                return true;
            if (ours != 0)
                D3DCompiler.AddRef(ours);   // the slot's reference
            Interlocked.Exchange(ref *slot, ours != 0 ? ours : s.Original);
            owner.RetireObject(s.Ours);
            if (ours == 0)
                swapped.Remove(kernel);
            else
                swapped[kernel] = (s.Original, ours);
            return true;
        }
        if (ours == 0)
            return true;
        var current = *slot;
        nint vtable = 0;
        what ??= $"shader 0x{kernel:X}";
        if (current == 0 || current == ours || !ModuleInfo.TryRead(current, 8, &vtable) || vtable != *(nint*)ours)
        {
            Problem = $"{what}: unexpected object at +0x60, left alone";
            return false;
        }
        var size = *(uint*)(kernel + KernelOffsets.PixelShaderDxbcSize);
        if (dxbcSize != 0 && size != dxbcSize)
        {
            Problem = $"{what}: DXBC size {size}, expected {dxbcSize} (modded or a new build?): left alone";
            return false;
        }
        D3DCompiler.AddRef(ours);   // the slot's reference
        Interlocked.Exchange(ref *slot, ours);
        swapped[kernel] = (current, ours);
        return true;
    }

    /// <summary>Puts the game's own shaders back everywhere.</summary>
    public void Restore()
    {
        if (swapped.Count == 0)
            return;
        var live = Loaded();
        foreach (var (kernel, (original, ours)) in swapped)
        {
            var slot = (nint*)(kernel + KernelOffsets.PixelShaderDirectXObject);
            if (live.Contains(kernel) && *slot == ours)
            {
                Interlocked.Exchange(ref *slot, original);
                owner.RetireObject(ours);
            }
            else
                D3DCompiler.Release(original);
        }
        swapped.Clear();
    }

    private HashSet<nint> Loaded() =>
        loaded != null ? loaded() : ShcdShaders.Find(names).Select(f => f.Shader).ToHashSet();

    // A shader that is no longer loaded, or no longer points at ours, was freed or reloaded by the game. The game has
    // already released its reference to ours. We still hold one to the original, so we release that.
    private void Forget(HashSet<nint> live)
    {
        foreach (var kernel in swapped.Keys.ToList())
        {
            var (original, ours) = swapped[kernel];
            if (live.Contains(kernel) && *(nint*)(kernel + KernelOffsets.PixelShaderDirectXObject) == ours)
                continue;
            D3DCompiler.Release(original);
            swapped.Remove(kernel);
        }
    }
}
