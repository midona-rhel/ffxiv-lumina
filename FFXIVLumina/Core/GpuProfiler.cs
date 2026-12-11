using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;

namespace FFXIVLumina.Core;

/// <summary>
/// Frame timings while timing is on (off by default; the window's timing switch or the debug bridge's /perf):
/// - The game's stages: GPU time of sort-key ranges of the main view (subview C), a D3D11 timestamp query ended by a
///   callback at each range's start and end key.
/// - Lumina's own work: every callback a feature pushes (<see cref="RenderHook.PushCallback(Context*, uint,
///   RenderCommandCallback*, delegate* unmanaged{void*, void}, void*, bool)"/>) runs inside <see cref="Timed"/>,
///   which ends a timestamp query right before and after it and times it on the render thread. A feature's number is
///   its own work only, never game draws between two keys. The owner is the feature recording at the time
///   (<see cref="SetOwner"/>); its ranges from <see cref="Add"/> only name its passes.
/// All of it inside one disjoint query per frame, read back <see cref="Slots"/> frames later (no stall), averaged
/// (exponential, ~20 frames). A pass not seen for <see cref="StaleReads"/> readings (its feature off) is dropped.
/// D3D11 vtables (d3d11.h order): ID3D11Device::CreateQuery 24; ID3D11DeviceContext Begin 27, End 28, GetData 29.
/// Stage names: the sort key's stage nibble (0xC&lt;stage&gt;xxxxxx) and what the game draws in that stage.
/// </summary>
internal sealed unsafe class GpuProfiler : IDisposable
{
    private const int Slots = 4;
    private const int MaxRanges = 48;       // game stage ranges
    private const int MaxPasses = 256;      // timed Lumina callbacks per frame
    private const int MaxLabels = 128;      // distinct pass names
    private const int StaleReads = 30;      // readings (frames) after which an unseen pass or CPU timing is dropped
    private const uint FrameBeginKey = 0xC0000000;   // stage 0 is unused in subview C
    private const uint FrameEndKey = 0xCF7FFFFF;   // inside stage F (keys at the very end may never run)
    private const uint QueryTimestamp = 2, QueryTimestampDisjoint = 3;   // D3D11_QUERY enum
    private const uint DoNotFlush = 1;

    public sealed record Range(string Name, uint Start, uint End, string? Owner = null);

    private struct TimedArg
    {
        public nint Fn;
        public void* Arg;
        public int Slot;
        public int Label;
    }

    private struct Arg
    {
        public int Kind;   // 0 frame begin (read the slot, Begin disjoint), 1 timestamp, 2 frame end (End disjoint)
        public int Slot;
        public int Query;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct QueryDesc
    {
        public uint Query, MiscFlags;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct DisjointData
    {
        public ulong Frequency;
        public int Disjoint;
    }

    // shared with the render thread: written on main before the callbacks that read them are recorded
    private static readonly nint[,] Queries = new nint[Slots, MaxRanges * 2];
    private static readonly nint[] DisjointQueries = new nint[Slots];
    private static readonly int[] SlotRanges = new int[Slots];
    private static readonly bool[] SlotUsed = new bool[Slots];
    private static readonly double[] Average = new double[MaxRanges];
    private static readonly bool[] HasValue = new bool[MaxRanges];

    // Lumina's passes. Render thread: the frame-begin callback reads its slot's passes from Slots frames ago, then
    // opens the slot; each Timed callback takes the next pass index of its slot (count, label and CPU ticks are only
    // written on the render thread, so recording the next frame on the main thread never races them).
    private static readonly nint[,] PassQueries = new nint[Slots, MaxPasses * 2];
    private static readonly int[,] PassLabel = new int[Slots, MaxPasses];
    private static readonly long[,] PassTicks = new long[Slots, MaxPasses];
    private static readonly int[] SlotPasses = new int[Slots];
    private static readonly bool[] SlotOpen = new bool[Slots];
    // per label (render thread writes, main thread reads): averages, and the reading they were last seen in
    private static readonly double[] LabelGpu = new double[MaxLabels], LabelCpu = new double[MaxLabels];
    private static readonly int[] LabelSeen = new int[MaxLabels];
    private static readonly double[] FrameGpu = new double[MaxLabels], FrameCpu = new double[MaxLabels];
    private static readonly bool[] FrameHit = new bool[MaxLabels];

    // main thread: label names, owners and the ranges that name them; the owner now recording
    private readonly string[] labelNames = new string[MaxLabels], labelCpuNames = new string[MaxLabels];
    private int labelCount;
    private readonly List<Range> labelRanges = new();
    private readonly Dictionary<(string Owner, uint Key), int> labelOf = new();
    private static string? owner;
    private static GpuProfiler? active;
    private static int recordSlot;

    private readonly List<Range> ranges = new()
    {
        new("C/1 depth pre-pass", 0xC1000000, 0xC1FFFFFF),
        new("C/2 G-buffer + decals", 0xC2000000, 0xC2FFFFFF),
        new("C/3 velocity, AO, lighting", 0xC3000000, 0xC3FFFFFF),
        new("C/3 velocity + AO (orders 0..9)", 0xC3000000, 0xC3000009),
        new("C/4 transparent G-buffer", 0xC4000000, 0xC4FFFFFF),
        new("C/5 transparent lighting", 0xC5000000, 0xC5FFFFFF),
        new("C/6 material composite", 0xC6000000, 0xC6FFFFFF),
        new("C/7 sky, clouds", 0xC7000000, 0xC7FFFFFF),
        new("C/8 under-water transparents", 0xC8000000, 0xC8FFFFFF),
        new("C/9 water + reflections", 0xC9000000, 0xC9FFFFFF),
        new("C/9 game water reflection (Hi-Z, trace, blur)", 0xC9040000, 0xC90403E9),
        new("C/9 water surface draws", 0xC904070A, 0xC9040713, "water"),
        new("C/A water Z, fog", 0xCA000000, 0xCAFFFFFF),
        // the 7 water Z draws (water/ps3, tessellated by the Waves DS) sit at key 0xCA000000; may include the depth copy at 0xCA000001
        new("C/A water Z draws", 0xCA000000, 0xCA000001, "water"),
        new("C/B transparents, DoF, motion blur", 0xCB000000, 0xCBFFFFFF),
        new("C/C VFX blur, adaptation", 0xCC000000, 0xCCFFFFFF),
        new("C/D tone map, AA, upscale, post", 0xCD000000, 0xCDFFFFFF),
        new("C/E+F HDR post, the game's post when moved, overlays", 0xCE000000, 0xCF7FFFFE),
        new("main view total", 0xC1000000, 0xCF7FFFFE),
    };

    // counters for the bridge: frames begun on the GPU, readings taken, readings not ready / disjoint
    private static int begun, read, notReady, disjoint, ended, lastHr;
    public string Counters => $"begun {begun}, ended {ended}, read {read}, not ready {notReady} (last hr 0x{lastHr:X8}), " +
                              $"disjoint {disjoint}, created {created}";

    private bool created;
    private uint frame;

    public bool Enabled { get; set; }

    /// <summary>
    /// <paramref name="owner"/> null: a range of the game's passes, timed from its start key to its end key.
    /// Otherwise a name for that feature's callbacks at keys from <paramref name="start"/> to <paramref name="end"/>;
    /// they are timed one by one wherever they are, so the range never adds the game's draws in between.
    /// Names must be unique.
    /// </summary>
    public void Add(string? owner, string name, uint start, uint end)
    {
        if (owner != null)
        {
            if (!labelRanges.Exists(r => r.Name == name))
                labelRanges.Add(new Range(name, start, end, owner));
            return;
        }
        if (ranges.Exists(r => r.Name == name))
            return;
        if (ranges.Count >= MaxRanges)
        {
            if (!dropWarned)
                Warn?.Invoke($"GPU profiler full ({MaxRanges} ranges): \"{name}\" and any later range are not measured");
            dropWarned = true;
            return;
        }
        ranges.Add(new Range(name, start, end, owner));
    }

    /// <summary>Where a dropped range is reported, once (FeatureManager: the plugin log).</summary>
    public Action<string>? Warn { get; set; }
    private bool dropWarned;

    /// <summary>The feature id a range (by name, as in Results) counts to; null: the game's own. Main thread; no
    /// allocation, since the window asks this for every result and feature each frame.</summary>
    public string? OwnerOf(string name) => owners.TryGetValue(name, out var o) ? o : null;

    // label name and its "CPU RT" name -> owner (filled as labels are made)
    private readonly Dictionary<string, string?> owners = new();

    /// <summary>Main thread, while recording: the feature id the callbacks pushed from now on count to (null: not
    /// timed). Returns the previous owner, to restore.</summary>
    public static string? SetOwner(string? id)
    {
        var previous = owner;
        owner = id;
        return previous;
    }

    /// <summary>
    /// RenderHook, main thread: while timing is on and an owner is recording, swaps a callback for <see cref="Timed"/>
    /// around it. Leaves it as it is when there is no owner, no command memory or no free label.
    /// </summary>
    public static void Wrap(Context* ctx, uint key, ref delegate* unmanaged<void*, void> fn, ref void* arg)
    {
        var p = active;
        var o = owner;
        if (p == null || o == null)
            return;
        var label = p.Label(o, key);
        if (label < 0)
            return;
        var t = (TimedArg*)ctx->AllocateCommand((ulong)sizeof(TimedArg));
        if (t == null)
            return;
        t->Fn = (nint)fn;
        t->Arg = arg;
        t->Slot = recordSlot;
        t->Label = label;
        fn = &Timed;
        arg = t;
    }

    // the label of an owner's callback at a key: the owner's range around the key, else "<owner> (other passes)"
    private int Label(string o, uint key)
    {
        if (labelOf.TryGetValue((o, key), out var label))
            return label;
        string? name = null;
        foreach (var r in labelRanges)
            if (r.Owner == o && key >= r.Start && key <= r.End)
            {
                name = r.Name;
                break;
            }
        name ??= $"{o} (other passes)";   // mostly binding its settings around its passes
        label = Array.IndexOf(labelNames, name, 0, labelCount);
        if (label < 0)
        {
            if (labelCount >= MaxLabels)
                return -1;
            label = labelCount;
            labelNames[label] = name;
            labelCpuNames[label] = "CPU RT " + name;
            owners[name] = o;
            owners[labelCpuNames[label]] = o;
            labelCount++;
        }
        labelOf[(o, key)] = label;
        return label;
    }

    [UnmanagedCallersOnly]
    private static void Timed(void* argument)
    {
        var a = (TimedArg*)argument;
        int s = a->Slot, i = -1;
        nint ctx = 0;
        try
        {
            ctx = RenderHook.D3DContext();
            if (ctx != 0 && SlotOpen[s] && SlotPasses[s] < MaxPasses)
            {
                i = SlotPasses[s]++;
                PassLabel[s, i] = a->Label;
                End(ctx, PassQueries[s, 2 * i]);
                PassTicks[s, i] = System.Diagnostics.Stopwatch.GetTimestamp();
            }
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("profiler", nameof(Timed), e);
        }
        ((delegate* unmanaged<void*, void>)a->Fn)(a->Arg);
        if (i < 0)
            return;
        try
        {
            PassTicks[s, i] = System.Diagnostics.Stopwatch.GetTimestamp() - PassTicks[s, i];
            End(ctx, PassQueries[s, 2 * i + 1]);
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("profiler", nameof(Timed), e);
        }
    }

    private static void End(nint ctx, nint query) =>
        ((delegate* unmanaged<nint, nint, void>)(*(void***)ctx)[28])(ctx, query);

    // main-thread CPU timings while Enabled (FeatureManager): averaged like the GPU ranges, listed after them
    private readonly Dictionary<string, double> cpu = new();
    private readonly Dictionary<string, int> cpuSeen = new();   // the CPU frame of the last reading
    private readonly List<string> cpuOrder = new();
    private long lastFrameTick;
    private int cpuFrame;

    // the longest single CPU reading per name over the last PeakFrames..2*PeakFrames frames (spikes the average hides):
    // the current window and the one before it
    private const int PeakFrames = 120;
    private readonly Dictionary<string, (double Current, double Previous)> cpuPeak = new();
    private int peakFrame;

    /// <summary>Main thread, once per frame (FeatureManager.Update): the interval since the last frame.</summary>
    public void CpuFrame()
    {
        var now = System.Diagnostics.Stopwatch.GetTimestamp();
        cpuFrame++;
        if (lastFrameTick != 0)
            CpuAdd("CPU frame interval (main thread)", (now - lastFrameTick) * 1000.0 / System.Diagnostics.Stopwatch.Frequency);
        lastFrameTick = now;
        if (++peakFrame >= PeakFrames)
        {
            peakFrame = 0;
            foreach (var name in cpuOrder)
                cpuPeak[name] = (0, cpuPeak.TryGetValue(name, out var p) ? p.Current : 0);
        }
    }

    /// <summary>Main thread: one CPU reading (ms) for <paramref name="name"/> this frame.</summary>
    public void CpuAdd(string name, double ms)
    {
        if (!cpu.TryGetValue(name, out var a))
            cpuOrder.Add(name);
        // a timing that was not taken for a while (its feature was off) starts again from this reading
        cpu[name] = cpuSeen.TryGetValue(name, out var seen) && cpuFrame - seen <= StaleReads ? a + (ms - a) * 0.05 : ms;
        cpuSeen[name] = cpuFrame;
        var peak = cpuPeak.TryGetValue(name, out var p) ? p : default;
        if (ms > peak.Current)
            cpuPeak[name] = (ms, peak.Previous);
    }

    /// <summary>Average GPU ms per game range (ranges without a reading yet are left out), then per Lumina pass, then
    /// the CPU timings: the render-thread time of each pass ("CPU RT ..."), then the main thread's. Passes and CPU
    /// timings not seen lately (their feature off) are left out. Main thread; one list, refilled by every call (the
    /// window reads it each frame): valid until the next call.</summary>
    public List<(string Name, double Ms)> Results()
    {
        var list = results;
        list.Clear();
        for (var i = 0; i < ranges.Count; i++)
            if (HasValue[i])
                list.Add((ranges[i].Name, Math.Round(Average[i], 3)));
        if (Enabled)
        {
            var reading = Volatile.Read(ref read);
            for (var l = 0; l < labelCount; l++)
                if (LabelSeen[l] > 0 && reading - LabelSeen[l] <= StaleReads)
                    list.Add((labelNames[l], Math.Round(LabelGpu[l], 3)));
            for (var l = 0; l < labelCount; l++)
                if (LabelSeen[l] > 0 && reading - LabelSeen[l] <= StaleReads)
                    list.Add((labelCpuNames[l], Math.Round(LabelCpu[l], 3)));
            foreach (var name in cpuOrder)
                if (cpuFrame - cpuSeen[name] <= StaleReads)
                    list.Add((name, Math.Round(cpu[name], 3)));
        }
        else
        {
            cpu.Clear();
            cpuSeen.Clear();
            cpuOrder.Clear();
            cpuPeak.Clear();
            peakFrame = 0;
            lastFrameTick = 0;
        }
        return list;
    }

    private readonly List<(string Name, double Ms)> results = new();

    /// <summary>Per CPU timing, the longest single reading (ms) over the last <see cref="PeakFrames"/> to twice that
    /// many frames; empty while timing is off.</summary>
    public List<(string Name, double Ms)> CpuPeaks()
    {
        var list = new List<(string, double)>();
        if (Enabled)
            foreach (var name in cpuOrder)
                if (cpuFrame - cpuSeen[name] <= StaleReads && cpuPeak.TryGetValue(name, out var p))
                    list.Add((name, Math.Round(Math.Max(p.Current, p.Previous), 3)));
        return list;
    }

    /// <summary>RenderHook.MainViewRecorders, before the features record (Plugin adds it first): opens this frame's
    /// slot for <see cref="Wrap"/>.</summary>
    public void Record(nint context)
    {
        if (!Enabled || !Create())
        {
            active = null;
            return;
        }
        var slot = (int)(frame++ % Slots);
        recordSlot = slot;
        active = this;
        var n = ranges.Count;
        SlotRanges[slot] = n;
        RenderHook.PushCallback(context, FrameBeginKey, &OnCommand, new Arg { Kind = 0, Slot = slot });
        for (var i = 0; i < n; i++)
        {
            RenderHook.PushCallback(context, ranges[i].Start, &OnCommand, new Arg { Kind = 1, Slot = slot, Query = 2 * i });
            RenderHook.PushCallback(context, ranges[i].End, &OnCommand, new Arg { Kind = 1, Slot = slot, Query = 2 * i + 1 });
        }
        RenderHook.PushCallback(context, FrameEndKey, &OnCommand, new Arg { Kind = 2, Slot = slot });
    }

    private bool Create()
    {
        if (created)
            return true;
        // the queries must belong to the device of the context that Begins/Ends them (an injected D3D11 proxy layer
        // can give the kernel device and the context different objects): ID3D11DeviceChild::GetDevice (3), AddRef'd
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return false;
        nint dev = 0;
        ((delegate* unmanaged<nint, nint*, void>)(*(void***)ctx)[3])(ctx, &dev);
        if (dev == 0)
            return false;
        try
        {
            return CreateOn(dev);
        }
        finally
        {
            Release(dev);
        }
    }

    private bool CreateOn(nint dev)
    {
        var create = (delegate* unmanaged<nint, QueryDesc*, nint*, int>)(*(void***)dev)[24];
        for (var s = 0; s < Slots; s++)
        {
            var desc = new QueryDesc { Query = QueryTimestampDisjoint };
            nint q = 0;
            if (create(dev, &desc, &q) < 0)
                return false;
            DisjointQueries[s] = q;
            desc.Query = QueryTimestamp;
            for (var i = 0; i < MaxRanges * 2; i++)
            {
                q = 0;
                if (create(dev, &desc, &q) < 0)
                    return false;
                Queries[s, i] = q;
            }
            for (var i = 0; i < MaxPasses * 2; i++)
            {
                q = 0;
                if (create(dev, &desc, &q) < 0)
                    return false;
                PassQueries[s, i] = q;
            }
        }
        created = true;
        return true;
    }

    [UnmanagedCallersOnly]
    private static void OnCommand(void* argument)
    {
        try
        {
            OnCommandBody(argument);
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("profiler", nameof(OnCommand), e);
        }
    }

    private static void OnCommandBody(void* argument)
    {
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        var arg = (Arg*)argument;
        var vtbl = *(void***)ctx;
        var begin = (delegate* unmanaged<nint, nint, void>)vtbl[27];
        var end = (delegate* unmanaged<nint, nint, void>)vtbl[28];
        switch (arg->Kind)
        {
            case 0:
                begun++;
                if (SlotUsed[arg->Slot])
                    Read(ctx, arg->Slot);
                SlotPasses[arg->Slot] = 0;
                begin(ctx, DisjointQueries[arg->Slot]);
                SlotUsed[arg->Slot] = true;
                SlotOpen[arg->Slot] = true;
                break;
            case 1:
                end(ctx, Queries[arg->Slot, arg->Query]);
                break;
            default:
                ended++;
                SlotOpen[arg->Slot] = false;
                end(ctx, DisjointQueries[arg->Slot]);
                break;
        }
    }

    /// <summary>The slot's results from <see cref="Slots"/> frames ago, if the GPU has them (never waits).</summary>
    private static void Read(nint ctx, int slot)
    {
        var getData = (delegate* unmanaged<nint, nint, void*, uint, uint, int>)(*(void***)ctx)[29];
        DisjointData d;
        var hr = getData(ctx, DisjointQueries[slot], &d, (uint)sizeof(DisjointData), DoNotFlush);
        if (hr != 0)
        {
            lastHr = hr;
            notReady++;
            return;
        }
        if (d.Disjoint != 0 || d.Frequency == 0)
        {
            disjoint++;
            return;
        }
        var reading = read + 1;
        for (var i = 0; i < SlotRanges[slot]; i++)
        {
            ulong t0, t1;
            if (getData(ctx, Queries[slot, 2 * i], &t0, 8, DoNotFlush) != 0 ||
                getData(ctx, Queries[slot, 2 * i + 1], &t1, 8, DoNotFlush) != 0 || t1 < t0)
                continue;
            var ms = (t1 - t0) * 1000.0 / d.Frequency;
            Average[i] = HasValue[i] ? Average[i] + (ms - Average[i]) * 0.05 : ms;
            HasValue[i] = true;
        }
        // Lumina's passes: summed per label for this frame, then averaged; a label unseen for a while starts afresh
        var passes = SlotPasses[slot];
        for (var i = 0; i < passes; i++)
        {
            ulong t0, t1;
            if (getData(ctx, PassQueries[slot, 2 * i], &t0, 8, DoNotFlush) != 0 ||
                getData(ctx, PassQueries[slot, 2 * i + 1], &t1, 8, DoNotFlush) != 0 || t1 < t0)
                continue;
            var l = PassLabel[slot, i];
            FrameGpu[l] += (t1 - t0) * 1000.0 / d.Frequency;
            FrameCpu[l] += PassTicks[slot, i] * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
            FrameHit[l] = true;
        }
        for (var l = 0; l < MaxLabels; l++)
        {
            if (!FrameHit[l])
                continue;
            var fresh = LabelSeen[l] == 0 || reading - LabelSeen[l] > StaleReads;
            LabelGpu[l] = fresh ? FrameGpu[l] : LabelGpu[l] + (FrameGpu[l] - LabelGpu[l]) * 0.05;
            LabelCpu[l] = fresh ? FrameCpu[l] : LabelCpu[l] + (FrameCpu[l] - LabelCpu[l]) * 0.05;
            LabelSeen[l] = reading;
            FrameGpu[l] = FrameCpu[l] = 0;
            FrameHit[l] = false;
        }
        Volatile.Write(ref read, reading);
    }

    /// <summary>After the render hook has waited out recorded commands.</summary>
    public void Dispose()
    {
        active = null;
        if (!created)
            return;
        for (var s = 0; s < Slots; s++)
        {
            Release(DisjointQueries[s]);
            for (var i = 0; i < MaxRanges * 2; i++)
                Release(Queries[s, i]);
            for (var i = 0; i < MaxPasses * 2; i++)
                Release(PassQueries[s, i]);
        }
        Array.Clear(Queries);
        Array.Clear(PassQueries);
        Array.Clear(SlotOpen);
        Array.Clear(LabelSeen);
        Array.Clear(DisjointQueries);
        Array.Clear(SlotUsed);
        Array.Clear(HasValue);
        created = false;
    }

    private static void Release(nint com)
    {
        if (com != 0)
            ((delegate* unmanaged<nint, uint>)(*(void***)com)[2])(com);
    }
}
