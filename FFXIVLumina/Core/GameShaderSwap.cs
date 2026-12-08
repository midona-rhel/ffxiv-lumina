using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using FFXIVLumina.Native;

namespace FFXIVLumina.Core;

/// <summary>
/// Puts our shaders in place of some of the game's: the D3D object slot (+0x60) of a game Kernel shader points at ours,
/// so the game's draws, targets, states and constants stay and only the per-pixel work changes. Made with
/// Feature.SwapGameShaders, which puts everything back when the feature is disposed. Main thread only.
/// References: a slot holding ours owns one reference to it (taken when put in, retired when taken out), because the
/// game releases what a slot holds when it frees the shader; while ours is in, we own the game original's reference.
/// The game can unload and reload shaders (a graphics setting change): such a shader is forgotten without touching its
/// memory (<see cref="Refresh"/>, also done by <see cref="Apply"/> and <see cref="Restore"/>).
/// </summary>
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

    /// <summary>How many game shaders hold ours.</summary>
    public int Count => swapped.Count;

    /// <summary>Why the last <see cref="Put"/> left a shader alone, or null.</summary>
    public string? Problem { get; private set; }

    /// <summary>For .shcd files: puts <paramref name="pick"/>(file name) in every loaded one (0: the game's own back).
    /// Returns how many hold ours.</summary>
    public int Apply(Func<string, nint> pick)
    {
        Problem = null;
        var found = ShcdShaders.Find(names);
        Forget(found.Select(f => f.Shader).ToHashSet());
        foreach (var (path, kernel) in found)
            Put(kernel, pick(path[(path.LastIndexOf('/') + 1)..]), path);
        return swapped.Count;
    }

    /// <summary>Forgets the shaders the game has unloaded or reloaded since; returns the loaded ones.</summary>
    public HashSet<nint> Refresh()
    {
        var live = Loaded();
        Forget(live);
        return live;
    }

    /// <summary>Puts <paramref name="ours"/> in a loaded game shader (0: the game's own back); false when left alone
    /// (the slot holds something unexpected, or a different build of the shader).</summary>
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

    // unloaded (its memory is not touched), or reloaded at the same address (the slot holds the game's again): the
    // game released the slot's reference to ours; the original's is ours to drop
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
