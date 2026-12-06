using System;
using System.Collections.Generic;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVLumina.Native;

namespace FFXIVLumina.Core;

/// <summary>
/// The game's own shader constants as a draw of the last published frame used them, read on the main thread: the main
/// view's sorted command list (Kernel::DeviceDX11, <see cref="KernelOffsets.DeviceSortedArrays"/>), the first Draw or
/// DrawIndexed in a sort-key range, and its pixel shader's constant snapshot {src, size, id}
/// (<see cref="KernelOffsets.DrawStatePsConstants"/>): the CPU copy the render thread uploaded. Shared reader.
/// Cost: a shader's cbuffer layout is read through ModuleInfo's VirtualQuery guard once, the first time it is seen
/// (call inside a ModuleInfo read scope so those reads share their VirtualQuery results), and so are that first draw's
/// snapshot reads; after that everything is read directly: the shader and the snapshot belong to a draw of the frame
/// being read, so they are alive (the sky's pattern, SkyMapFeature). A shader at a known address whose descriptor list
/// moved or changed length is another shader: read guarded again. One instance per user (main thread only).
/// </summary>
internal sealed unsafe class DrawConstants
{
    private const int MaxCached = 1024;   // forget everything past this many (shader, slot) pairs: addresses get reused

    /// <summary>A draw found by <see cref="Find"/>: its pixel shader, its constant snapshot list, and whether reads of it
    /// go through the guard.</summary>
    public readonly struct Draw
    {
        public readonly nint Ps, Entries;
        public readonly bool Guarded;

        public Draw(nint ps, nint entries, bool guarded)
        {
            Ps = ps;
            Entries = entries;
            Guarded = guarded;
        }
    }

    // (pixel shader, cbuffer slot) → its descriptor index (-1: none), declared float4 count and name id, and the
    // shader's descriptor list and count it was found in (another shader at the same address has its own)
    private readonly Dictionary<(nint, int), (int Index, int Size, uint Name, nint Descriptors, ushort Count)> cbIndex = new();
    private byte* list;
    private int total;

    /// <summary>Takes this frame's main-view list; false when there is none (device not in its normal state).</summary>
    public bool BeginFrame()
    {
        list = null;
        total = 0;
        var device = (byte*)Device.Instance();
        if (device == null || *(int*)(device + KernelOffsets.DeviceRenderState) != 1)
            return false;
        var half = *(device + KernelOffsets.DeviceSortedHalf) & 1;
        var slot = half * KernelOffsets.ViewCount + KernelOffsets.MainView;
        var l = *(byte**)(device + KernelOffsets.DeviceSortedArrays + slot * 8);
        var n = *(int*)(device + KernelOffsets.DeviceSortedCounts + slot * 4);
        if (l == null || n <= 0 || n > 1_000_000)
            return false;
        list = l;
        total = n;
        if (cbIndex.Count > MaxCached)
            cbIndex.Clear();
        return true;
    }

    /// <summary>The first draw (Draw or DrawIndexed) with a sort key in [from, to) whose pixel shader has a cbuffer of at
    /// least <paramref name="vec4"/> float4 at <paramref name="slot"/>; with <paramref name="name"/> ≠ 0, only that
    /// cbuffer: its runtime name id as the shader's descriptor carries it (ShaderPackage.Constants[].Id for its name
    /// CRC), since the same slot holds other cbuffers in some shaders.</summary>
    public bool Find(uint from, uint to, int slot, int vec4, out Draw draw, uint name = 0)
    {
        draw = default;
        if (list == null)
            return false;
        int lo = 0, hi = total;
        while (lo < hi)
        {
            var mid = (lo + hi) >> 1;
            if (*(uint*)(list + mid * 16) < from)
                lo = mid + 1;
            else
                hi = mid;
        }
        var limit = name == 0 ? 64 : 512;
        for (var i = lo; i < total && i < lo + limit; i++)
        {
            if (*(uint*)(list + i * 16) >= to)
                break;
            var cmd = *(nint*)(list + i * 16 + 8);
            var type = cmd == 0 ? 0 : *(int*)cmd;
            if (type != 5 && type != 6 && type != 7)
                continue;
            var stateBlock = (byte*)cmd + (type == 5 ? KernelOffsets.DrawState : KernelOffsets.DrawIndexedState);
            var ps = *(nint*)(stateBlock + KernelOffsets.DrawStatePs);
            var entries = *(nint*)(stateBlock + KernelOffsets.DrawStatePsConstants);
            if (ps == 0 || entries == 0)
                continue;
            var guarded = !Known(ps, slot);   // a new shader: its first reads go through the guard
            var cb = Cb(ps, slot);
            if (cb.Size >= vec4 && (name == 0 || cb.Name == name))
            {
                draw = new Draw(ps, entries, guarded);
                return true;
            }
        }
        return false;
    }

    /// <summary>The draw's PS cbuffer at <paramref name="slot"/>, its first <paramref name="vec4"/> float4.</summary>
    public bool Read(in Draw draw, int slot, int vec4, void* output)
    {
        var (index, size, _, _, _) = Cb(draw.Ps, slot);
        if (index < 0 || size < vec4)
            return false;
        var entry = stackalloc ulong[2];
        return Copy(draw.Entries + index * 16, 16, entry, draw.Guarded) && (int)(entry[1] & 0xFFFFFFFF) >= vec4
            && Copy((nint)entry[0], vec4 * 16, output, draw.Guarded);
    }

    /// <summary>The name id of the draw's PS cbuffer at <paramref name="slot"/> (0 if none): for diagnostics.</summary>
    public uint NameAt(in Draw draw, int slot) => Cb(draw.Ps, slot).Name;

    /// <summary>Is (shader, slot) cached and the shader still the one it was found in? The shader is read directly: it is
    /// bound by a draw of the frame being read. A moved or resized descriptor list drops the entry.</summary>
    private bool Known(nint ps, int slot)
    {
        if (!cbIndex.TryGetValue((ps, slot), out var known))
            return false;
        if (*(ushort*)(ps + KernelOffsets.ShaderConstantBufferCount) == known.Count
            && *(nint*)(ps + KernelOffsets.ShaderConstantBuffers) == known.Descriptors)
            return true;
        cbIndex.Remove((ps, slot));
        return false;
    }

    /// <summary>Which of the pixel shader's cbuffers is bound at <paramref name="slot"/>: its index into the shader's
    /// descriptors {u16 slot, u16 float4 count, u32 name} (-1 if none) and its declared size; cached per shader.</summary>
    private (int Index, int Size, uint Name, nint Descriptors, ushort Count) Cb(nint ps, int slot)
    {
        if (cbIndex.TryGetValue((ps, slot), out var known))
            return known;
        ushort count = 0;
        nint descriptors = 0;
        (int, int, uint) found = (-1, 0, 0);
        var desc = stackalloc ulong[16];
        // the descriptor list in one read (each guarded read is a VirtualQuery unless a read scope knows the region)
        if (ModuleInfo.TryRead(ps + KernelOffsets.ShaderConstantBufferCount, 2, &count)
            && ModuleInfo.TryRead(ps + KernelOffsets.ShaderConstantBuffers, 8, &descriptors) && count is > 0 and <= 16
            && ModuleInfo.TryRead(descriptors, count * 8, desc))
        {
            for (var k = 0; k < count; k++)
                if ((int)(desc[k] & 0xFFFF) == slot)
                {
                    found = (k, (int)((desc[k] >> 16) & 0xFFFF), (uint)(desc[k] >> 32));
                    break;
                }
        }
        var entry = (found.Item1, found.Item2, found.Item3, descriptors, count);
        cbIndex[(ps, slot)] = entry;
        return entry;
    }

    /// <summary>Guarded (ModuleInfo.TryRead) or a direct copy of a plausible address.</summary>
    private static bool Copy(nint address, int bytes, void* output, bool guarded)
    {
        if (guarded)
            return ModuleInfo.TryRead(address, bytes, output);
        if (address < 0x10000 || (address & 3) != 0)
            return false;
        Buffer.MemoryCopy((void*)address, output, bytes, bytes);
        return true;
    }
}
