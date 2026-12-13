using System;
using System.Runtime.InteropServices;
using System.Text;

namespace FFXIVLumina.Native;

/// <summary>Names the module that owns an address, as "module.dll+0xRVA". Used to label callbacks and vtables.</summary>
internal static unsafe partial class ModuleInfo
{
    private const uint FromAddress = 0x4;
    private const uint UnchangedRefcount = 0x2;

    [LibraryImport("kernel32.dll", EntryPoint = "GetModuleHandleExW", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool GetModuleHandleEx(uint flags, nint address, out nint module);

    [LibraryImport("kernel32.dll", EntryPoint = "GetModuleFileNameW", SetLastError = true)]
    private static partial uint GetModuleFileName(nint module, char* buffer, uint size);

    public static nint GameBase { get; } = System.Diagnostics.Process.GetCurrentProcess().MainModule!.BaseAddress;

    public static string Describe(nint address)
    {
        if (address == 0)
            return "null";
        if (!GetModuleHandleEx(FromAddress | UnchangedRefcount, address, out var module) || module == 0)
            return $"0x{address:X}";
        var buffer = stackalloc char[260];
        var length = GetModuleFileName(module, buffer, 260);
        var path = new string(buffer, 0, (int)length);
        var name = path[(path.LastIndexOf('\\') + 1)..];
        return $"{name}+0x{address - module:X}";
    }

    /// <summary>The module that owns the vtable of a COM object, e.g. to tell d3d11.dll from a proxy.</summary>
    public static string DescribeVtable(nint comObject) =>
        comObject == 0 ? "null" : Describe(*(nint*)comObject);

    [StructLayout(LayoutKind.Sequential)]
    private struct MemoryBasicInformation
    {
        public nint BaseAddress;
        public nint AllocationBase;
        public uint AllocationProtect;
        public ushort PartitionId;
        public nint RegionSize;
        public uint State;
        public uint Protect;
        public uint Type;
    }

    [LibraryImport("kernel32.dll")]
    private static partial nint VirtualQuery(nint address, out MemoryBasicInformation info, nint length);

    /// <summary>Reads <paramref name="count"/> pointer-sized values only if the whole range is committed and readable.</summary>
    public static bool TryReadPointers(nint address, int count, nint* output) =>
        (address & 7) == 0 && TryRead(address, count * 8, output);

    // lp_safe_copy of the native helper once it is loaded: copies and catches a fault, without asking VirtualQuery first
    private static delegate* unmanaged<void*, nint, nint, int> safeCopy;

    public static void UseSafeCopy(nint export) => safeCopy = (delegate* unmanaged<void*, nint, nint, int>)export;

    /// <summary>Copies <paramref name="bytes"/> bytes only if the whole range is readable (on failure
    /// <paramref name="output"/> may hold part of it).</summary>
    public static bool TryRead(nint address, int bytes, void* output)
    {
        const uint Commit = 0x1000;
        const uint Readable = 0x02 | 0x04 | 0x08 | 0x20 | 0x40 | 0x80; // R, RW, WC, XR, XRW, XWC
        const uint Guard = 0x100;
        if (address < 0x10000 || bytes <= 0)
            return false;
        if (safeCopy != null)
            return safeCopy(output, address, bytes) != 0;
        var end = address + bytes;
        for (var p = address; p < end;)
        {
            var known = KnownReadableEnd(p);
            if (known != 0)
            {
                p = known;
                continue;
            }
            if (VirtualQuery(p, out var info, sizeof(MemoryBasicInformation)) == 0 || info.State != Commit
                || (info.Protect & Readable) == 0 || (info.Protect & Guard) != 0)
                return false;
            RememberReadable(info.BaseAddress, info.BaseAddress + info.RegionSize);
            p = info.BaseAddress + info.RegionSize;
        }
        Buffer.MemoryCopy((void*)address, output, bytes, bytes);
        return true;
    }

    // VirtualQuery costs tens of µs per call in the game (measured: the sky feature's ~40 guarded reads a frame took
    // 1.2-1.7 ms). Inside a read scope (one thread, one short pass such as a feature's Record) a region VirtualQuery
    // found readable is trusted for the rest of the scope: the same check-then-copy window TryRead always had.
    [ThreadStatic] private static nint[]? scopeRegions;   // base, end pairs
    [ThreadStatic] private static int scopeCount, scopeNext, scopeDepth;

    /// <summary>Starts a read scope on this thread (nestable); end it with <see cref="EndReadScope"/> in a finally.</summary>
    public static void BeginReadScope()
    {
        scopeRegions ??= new nint[16];
        scopeDepth++;
    }

    public static void EndReadScope()
    {
        if (scopeDepth > 0 && --scopeDepth == 0)
            scopeCount = scopeNext = 0;
    }

    private static nint KnownReadableEnd(nint p)
    {
        if (scopeDepth == 0)
            return 0;
        for (var i = 0; i < scopeCount; i++)
            if (p >= scopeRegions![2 * i] && p < scopeRegions[2 * i + 1])
                return scopeRegions[2 * i + 1];
        return 0;
    }

    private static void RememberReadable(nint start, nint end)
    {
        if (scopeDepth == 0)
            return;
        var i = scopeNext;
        scopeNext = (scopeNext + 1) % 8;
        if (scopeCount < 8)
            scopeCount++;
        scopeRegions![2 * i] = start;
        scopeRegions[2 * i + 1] = end;
    }

    /// <summary>True if the whole range is committed read-write memory (not guard, not copy-on-write image pages).</summary>
    public static bool IsWritable(nint address, int bytes)
    {
        const uint Commit = 0x1000;
        const uint Writable = 0x04 | 0x40; // RW, XRW
        const uint Guard = 0x100;
        if (address < 0x10000 || bytes <= 0)
            return false;
        var end = address + bytes;
        for (var p = address; p < end;)
        {
            if (VirtualQuery(p, out var info, sizeof(MemoryBasicInformation)) == 0 || info.State != Commit
                || (info.Protect & Writable) == 0 || (info.Protect & Guard) != 0)
                return false;
            p = info.BaseAddress + info.RegionSize;
        }
        return true;
    }

    public static string Rva(nint address) => address == 0 ? "null" : $"0x{address - GameBase:X}";
}
