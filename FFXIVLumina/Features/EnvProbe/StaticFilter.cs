using System;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using FFXIVLumina.Native;

namespace FFXIVLumina.Features.EnvProbe;

/// <summary>
/// Keeps the env cube to basic static scenery: in the env cube's capture view only, a BG object (culling type 1) that
/// is not static, small from the cube's centre, or entirely near it has its visibility word zeroed after the game's own
/// refine, so it is never drawn into the cube. Terrain plates (type 3) have their own refine and are never touched.
/// Every other view passes straight through.
///
/// Where: the type-1 slot of the refine table T0 (T0[type](obj, view, u32* vis, boundA*, boundB*), called per visible
/// entry per view slot by the culling workers, before recording; the capture views use T0). The table is in writable
/// .data: the slot is pointed at a 20-byte thunk of ours that compares the view (edx) with the env cube's and jumps to
/// the game's refine for any other view, so the main view, Skylighting's capture and every other view never enter
/// managed code. Only the cube's view reaches <see cref="Refine"/>, which calls the game's refine once and then applies
/// the tests.
/// Tests, in order: (1) not static: a skeleton (BG+0xB8 → +0x110), the model moved after load (mdl+0x233 == 1) or this
/// instance moved (BG+0xB0 set); then on the bounding sphere (<see cref="Sphere"/>): (2) small: its radius over its
/// distance from the centre &lt; <see cref="SmallRatio"/>; (3) near: it lies entirely within CUBE_NEAR of the centre.
/// </summary>
internal sealed unsafe partial class StaticFilter : IDisposable
{
    public const float SmallRatio = 0.02f;
    public const uint NoView = 0xFFFFFFFF;
    private const int BgType = 1;
    private const int Samples = 8;

    // Manager::Render's refine dispatcher choosing T1 / T0 by view: lea eax,[rcx-14h]; cmp eax,2Bh; jbe; lea r11,[T1];
    // cmp ecx,54h; jl; lea r11,[T0] (T0's disp32 at +0x17, instruction end +0x1B)
    private const string SigTables = "8D 41 EC 83 F8 2B 76 ?? 4C 8D 1D ?? ?? ?? ?? 83 F9 54 7C ?? 4C 8D 1D ?? ?? ?? ??";
    // the BG refine itself (T0[1]): needs +0x88 & 0x41 first
    private const string SigBgRefine = "48 89 5C 24 18 57 41 56 41 57 48 83 EC 20 0F B6 81 88 00 00 00 4D 8B F9 24 41 4D 8B F0";
    private const int TypeTableOffset = 7 * 0x50;   // after T0..T6, 10 slots each: the per-type category bytes

    /// <summary>Shared with the thunk (it reads View, Original, Managed at fixed offsets) and the workers.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct State
    {
        public uint View;          // +0x00: the env cube's capture view (NoView: filter nothing)
        public uint Pad;
        public nint Original;      // +0x08: the game's BG refine
        public nint Managed;       // +0x10: Refine
        public Vector3 Centre;     // where this frame's face is drawn from
        public float Near;         // CUBE_NEAR (0: no near test)
        public long Calls, Ticks;  // refines in the cube's view, and their time (Stopwatch ticks, refine + tests)
        public fixed long Rejected[6];   // by reason (Reasons[1..5])
        public int SampleCount;
        public fixed float Sample[Samples * 12];   // obj (2 floats as bits), pad 2, boundA 4, boundB 4
    }

    public static readonly string[] Reasons = ["kept", "skeleton", "moved model", "moved instance", "small", "near"];

    // the page the thunk reads; set once the slot is ours and never cleared (a culling worker already past the thunk
    // reads s->Original through it); one filter per load
    private static State* state;
    private readonly nint page;
    private readonly nint* slot;
    private readonly nint original;
    private bool restored;

    public State* Data => state;

    private StaticFilter(nint page, nint* slot, nint original)
    {
        this.page = page;
        this.slot = slot;
        this.original = original;
    }

    /// <summary>Finds T0, checks it, writes the thunk and swaps the slot in. Null and an error when anything is off.</summary>
    public static StaticFilter? Create(out string error)
    {
        error = "";
        if (state != null)
        {
            error = "a filter is already installed";
            return null;
        }
        var site = SigScan.FindUnique(SigTables);
        var refine = SigScan.FindUnique(SigBgRefine);
        var t0Disp = site == 0 ? 0 : SigScan.ReadInt32(site + 0x17);
        if (site == 0 || refine == 0)
        {
            error = "refine table or BG refine not found (patched?)";
            return null;
        }
        var t0 = (nint*)(site + 0x1B + t0Disp);
        var types = (byte*)t0 + TypeTableOffset;
        if (!ModuleInfo.IsWritable((nint)t0, 10 * 8) || t0[0] != 0 || t0[BgType] != refine
            || types[0] != 4 || types[1] != 1 || types[2] != 2 || types[3] != 1 || types[9] != 1)
        {
            error = "refine table not as expected (another hook?)";
            return null;
        }
        var page = VirtualAlloc(0, 0x2000, MemCommit | MemReserve, PageReadWrite);
        if (page == 0)
        {
            error = "VirtualAlloc failed";
            return null;
        }
        var code = (byte*)page;
        // cmp edx,[rip+0xFFA] (State.View at +0x1000); je +6; jmp [rip+0xFFA] (Original); jmp [rip+0xFFC] (Managed)
        ReadOnlySpan<byte> thunk =
        [
            0x3B, 0x15, 0xFA, 0x0F, 0x00, 0x00,
            0x74, 0x06,
            0xFF, 0x25, 0xFA, 0x0F, 0x00, 0x00,
            0xFF, 0x25, 0xFC, 0x0F, 0x00, 0x00,
        ];
        thunk.CopyTo(new Span<byte>(code, thunk.Length));
        var s = (State*)(page + 0x1000);
        s->View = NoView;
        s->Original = refine;
        s->Managed = (nint)(delegate* unmanaged<nint, uint, uint*, float*, float*, void>)&Refine;
        uint old;
        if (!VirtualProtect(page, 0x1000, PageExecuteRead, &old))
        {
            VirtualFree(page, 0, MemRelease);
            error = "VirtualProtect failed";
            return null;
        }
        FlushInstructionCache(GetCurrentProcess(), page, 0x1000);
        // the dispatcher reads the slot for every call: from here the thunk runs, passing straight to the game's refine
        // while View is NoView (Refine, which reads state, runs only once Aim sets a view, after state is set below)
        if (Interlocked.CompareExchange(ref t0[BgType], page, refine) != refine)
        {
            VirtualFree(page, 0, MemRelease);   // never in the slot: no worker can be in it
            error = "refine slot changed while installing";
            return null;
        }
        state = s;
        return new StaticFilter(page, &t0[BgType], refine);
    }

    /// <summary>Main thread, before the game's render update: the view to filter (NoView: none) and the cube's centre.</summary>
    public void Aim(uint view, Vector3 centre, float near)
    {
        if (restored)
            return;
        state->Centre = centre;
        state->Near = near;
        Volatile.Write(ref state->View, view);
    }

    // ---- culling workers (the cube's view only) ----

    [UnmanagedCallersOnly]
    private static void Refine(nint obj, uint view, uint* vis, float* boundA, float* boundB)
    {
        var s = state;
        ((delegate* unmanaged<nint, uint, uint*, float*, float*, void>)s->Original)(obj, view, vis, boundA, boundB);
        var start = Stopwatch.GetTimestamp();   // the filter's own cost, not the game's refine
        try
        {
            RefineBody(s, obj, vis, boundA, boundB, start);
        }
        catch (Exception e)
        {
            EnvProbeService.Fault("envprobe static filter", e);
        }
    }

    private static void RefineBody(State* s, nint obj, uint* vis, float* boundA, float* boundB, long start)
    {
        if (*vis != 0)
        {
            var reason = Classify((byte*)obj, s->Centre, s->Near, out _);
            if (reason != 0)
            {
                *vis = 0;
                Interlocked.Increment(ref s->Rejected[reason]);
            }
        }
        // the first few objects refined after load, for the debug state (EnvProbeService filterSamples)
        var k = s->SampleCount;
        if (k < Samples && Interlocked.CompareExchange(ref s->SampleCount, k + 1, k) == k)
        {
            var o = &s->Sample[k * 12];
            *(nint*)o = obj;
            for (var i = 0; i < 4; i++)
            {
                o[4 + i] = boundA == null ? float.NaN : boundA[i];
                o[8 + i] = boundB == null ? float.NaN : boundB[i];
            }
        }
        Interlocked.Increment(ref s->Calls);
        Interlocked.Add(ref s->Ticks, Stopwatch.GetTimestamp() - start);
    }

    /// <summary>
    /// 0 when the object stays in the cube, else the first test that removes it (an index of <see cref="Reasons"/>).
    /// Any thread; reads only the object and its model.
    /// </summary>
    public static int Classify(byte* bg, Vector3 centre, float near, out string why)
    {
        var r = ClassifyCore(bg, centre, near);
        why = Reasons[r];
        return r;
    }

    private static int ClassifyCore(byte* bg, Vector3 centre, float near)
    {
        var mdl = *(byte**)(bg + 0x90);
        var anim = *(byte**)(bg + 0xB8);
        if (anim != null && *(nint*)(anim + 0x110) != 0)
            return 1;
        if (mdl != null && *(mdl + 0x233) == 1)
            return 2;
        if (*(nint*)(bg + 0xB0) != 0)
            return 3;
        if (mdl == null)
            return 0;
        var sphere = Sphere(bg);
        var dist = Vector3.Distance(new Vector3(sphere.X, sphere.Y, sphere.Z), centre);
        if (sphere.W < SmallRatio * dist)
            return 4;
        if (near > 0 && dist + sphere.W < near)
            return 5;
        return 0;
    }

    /// <summary>
    /// The object's bounding sphere (world): the model's box (mdl+0x160, AxisAlignedBounds: Min +0, Max +0x10) placed by
    /// the object's transform, radius = half its diagonal × the largest scale. (mdl+0x294, which the near-camera
    /// update reads as a radius, is not the model's size: it reads 48 for a lamp and 500 for a rock.)
    /// </summary>
    public static Vector4 Sphere(byte* bg)
    {
        var mdl = *(byte**)(bg + 0x90);
        var pos = *(Vector3*)(bg + 0x50);
        var box = mdl == null ? null : *(Vector3**)(mdl + 0x160);
        if (box == null)
            return new Vector4(pos, 0);
        var scale = *(Vector3*)(bg + 0x70);
        var largest = MathF.Max(MathF.Abs(scale.X), MathF.Max(MathF.Abs(scale.Y), MathF.Abs(scale.Z)));
        var min = box[0];
        var max = *(Vector3*)((byte*)box + 0x10);
        var local = (min + max) * 0.5f * scale;
        var centre = pos + Vector3.Transform(local, *(Quaternion*)(bg + 0x60));
        return new Vector4(centre, Vector3.Distance(min, max) * 0.5f * largest);
    }

    /// <summary>Puts the game's refine back in its slot (the thunk stays until <see cref="Dispose"/>).</summary>
    public void Restore()
    {
        if (restored)
            return;
        restored = true;
        Volatile.Write(ref state->View, NoView);
        Interlocked.CompareExchange(ref *slot, original, page);
    }

    /// <summary>After <see cref="Restore"/> and a wait for the culling jobs in flight (the owner waits 500 ms).</summary>
    public void Dispose()
    {
        Restore();
        if (*slot == page)
            return;   // still ours (could not be restored): never free code the game may jump to
        // state is not cleared: a worker past the thunk reads it before the game's refine (the owner waited for those)
        VirtualFree(page, 0, MemRelease);
    }

    private const uint MemCommit = 0x1000, MemReserve = 0x2000, MemRelease = 0x8000;
    private const uint PageReadWrite = 0x04, PageExecuteRead = 0x20;

    [LibraryImport("kernel32.dll")]
    private static partial nint VirtualAlloc(nint address, nuint size, uint type, uint protect);

    [LibraryImport("kernel32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool VirtualProtect(nint address, nuint size, uint protect, uint* old);

    [LibraryImport("kernel32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool VirtualFree(nint address, nuint size, uint type);

    [LibraryImport("kernel32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool FlushInstructionCache(nint process, nint address, nuint size);

    [LibraryImport("kernel32.dll")]
    private static partial nint GetCurrentProcess();
}
