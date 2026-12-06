using System.Collections.Generic;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;

namespace FFXIVLumina.Native;

/// <summary>Read-only access to the sorted command lists the last PostTick published. Main thread only.</summary>
internal static unsafe class CommandLists
{
    public readonly record struct ConstantEntry(int Slot, int DeclaredVec4, uint Id, nint Source, int RecordedVec4, uint RecordedId);

    /// <summary>
    /// The commands of one view in execution order (no recursion into sub lists), read in place: no copy. The list is
    /// written only by DeviceDX11::PostTick on the main thread, into the other half, and lives in the command ring until
    /// the PostTick after next, so it holds still while the main thread walks it; the render thread only reads it. Main
    /// thread only, within one frame.
    /// </summary>
    public static Entries Walk(int view) => Published(view, out var list, out var count) ? new Entries(list, count) : default;

    /// <summary>The view's key-sorted list as the last PostTick published it: entry i is {u32 key, u32 pad, cmd*} at
    /// list + i·16. False when the device is not in its normal state or the list is empty or implausible.</summary>
    private static bool Published(int view, out nint list, out int count)
    {
        list = 0;
        count = 0;
        var device = (byte*)Device.Instance();
        if (device == null || *(int*)(device + KernelOffsets.DeviceRenderState) != 1)
            return false;
        var half = *(device + KernelOffsets.DeviceSortedHalf) & 1;
        list = *(nint*)(device + KernelOffsets.DeviceSortedArrays + (half * KernelOffsets.ViewCount + view) * 8);
        count = *(int*)(device + KernelOffsets.DeviceSortedCounts + (half * KernelOffsets.ViewCount + view) * 4);
        return list != 0 && count > 0 && count <= 1_000_000;
    }

    /// <summary>A view's published list, walked in place by foreach ((key, command) of each non-null command).</summary>
    public readonly ref struct Entries
    {
        private readonly nint list;
        private readonly int count;

        public Entries(nint list, int count)
        {
            this.list = list;
            this.count = count;
        }

        public Enumerator GetEnumerator() => new(list, count);
    }

    public ref struct Enumerator
    {
        private readonly nint list;
        private readonly int count;
        private int i;

        public Enumerator(nint list, int count)
        {
            this.list = list;
            this.count = count;
            i = -1;
        }

        public bool MoveNext()
        {
            while (++i < count)
                if (*(nint*)(list + i * 16 + 8) != 0)
                    return true;
            return false;
        }

        public (uint Key, nint Command) Current => (*(uint*)(list + i * 16), *(nint*)(list + i * 16 + 8));
    }

    /// <summary>The commands of one view in execution order (no recursion into sub lists).</summary>
    public static List<(uint Key, nint Command)> View(int view)
    {
        var result = new List<(uint, nint)>();
        if (!Published(view, out var list, out var count))
            return result;
        for (var i = 0; i < count; i++)
        {
            var cmd = *(nint*)(list + i * 16 + 8);
            if (cmd != 0)
                result.Add((*(uint*)(list + i * 16), cmd));
        }
        return result;
    }

    /// <summary>The commands of one view with keys in [<paramref name="from"/>, <paramref name="to"/>), found by binary
    /// search in the key-sorted list without copying it: entry i is at list + i·16 (key at +0, command at +8).
    /// False when the view has no published list.</summary>
    public static bool Range(int view, uint from, uint to, out nint list, out int first, out int end)
    {
        first = end = 0;
        if (!Published(view, out list, out var count))
            return false;
        first = LowerBound(list, count, from);
        end = LowerBound(list, count, to);
        return true;
    }

    public static uint Key(nint list, int i) => *(uint*)(list + i * 16);

    public static nint Command(nint list, int i) => *(nint*)(list + i * 16 + 8);

    private static int LowerBound(nint list, int count, uint key)
    {
        int lo = 0, hi = count;
        while (lo < hi)
        {
            var mid = (lo + hi) >> 1;
            if (*(uint*)(list + mid * 16) < key)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    }

    /// <summary>Draw state block of a Draw (5) or DrawIndexed(Instanced) (6/7) command, else null.</summary>
    public static byte* DrawState(nint command)
    {
        var type = *(int*)command;
        return type switch
        {
            5 => (byte*)command + KernelOffsets.DrawState,
            6 or 7 => (byte*)command + KernelOffsets.DrawIndexedState,
            _ => null,
        };
    }

    /// <summary>
    /// The pixel shader's CB descriptors paired with the draw's snapshot entries {src, sizeVec4, id}. Null when the
    /// shader or the list cannot be read or the count is implausible.
    /// </summary>
    public static List<ConstantEntry>? PsConstants(byte* state) =>
        Constants(*(nint*)(state + KernelOffsets.DrawStatePs), *(nint*)(state + KernelOffsets.DrawStatePsConstants));

    /// <summary>As <see cref="PsConstants"/>, for the vertex shader's CB descriptors and snapshot list.</summary>
    public static List<ConstantEntry>? VsConstants(byte* state) =>
        Constants(*(nint*)(state + KernelOffsets.DrawStateVs), *(nint*)(state + KernelOffsets.DrawStateVsConstants));

    private static List<ConstantEntry>? Constants(nint ps, nint list)
    {
        ushort count;
        nint descriptors;
        if (ps == 0 || !ModuleInfo.TryRead(ps + KernelOffsets.ShaderConstantBufferCount, 2, &count)
                    || !ModuleInfo.TryRead(ps + KernelOffsets.ShaderConstantBuffers, 8, &descriptors))
            return null;
        var result = new List<ConstantEntry>();
        if (count == 0)
            return result;
        if (count > 16 || list == 0)
            return null;
        var entry = stackalloc ulong[2];
        for (var i = 0; i < count; i++)
        {
            ulong desc;
            if (!ModuleInfo.TryRead(descriptors + i * 8, 8, &desc) || !ModuleInfo.TryRead(list + i * 16, 16, entry))
                return null;
            result.Add(new ConstantEntry((int)(desc & 0xFF), (int)((desc >> 16) & 0xFFFF), (uint)(desc >> 32),
                (nint)entry[0], (int)(entry[1] & 0xFFFFFFFF), (uint)(entry[1] >> 32)));
        }
        return result;
    }
}
