using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

namespace FFXIVLumina.Core;

/// <summary>
/// GPU time of sort-key ranges of the main view (subview C), the game's passes and Lumina's alike: a D3D11 timestamp
/// query is ended by a callback at each range's start and end key, all inside one disjoint query per frame, and read
/// back <see cref="Slots"/> frames later (no stall). Results are averaged (exponential, ~20 frames).
/// Off by default; the debug bridge's /perf switches it on. Features register their own ranges with <see cref="Add"/>.
/// D3D11 vtables (d3d11.h order): ID3D11Device::CreateQuery 24; ID3D11DeviceContext Begin 27, End 28, GetData 29.
/// Stage names: the sort key's stage nibble (0xC&lt;stage&gt;xxxxxx) and what the game draws in that stage.
/// </summary>
internal sealed unsafe class GpuProfiler : IDisposable
{
    private const int Slots = 4;
    private const int MaxRanges = 96;
    private const uint FrameBeginKey = 0xC0000000;   // stage 0 is unused in subview C
    private const uint FrameEndKey = 0xCF7FFFFF;   // inside stage F (keys at the very end may never run)
    private const uint QueryTimestamp = 2, QueryTimestampDisjoint = 3;   // D3D11_QUERY enum
    private const uint DoNotFlush = 1;

    public sealed record Range(string Name, uint Start, uint End, string? Owner = null);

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

    private readonly List<Range> ranges = new()
    {
        new("C/1 depth pre-pass", 0xC1000000, 0xC1FFFFFF),
        new("C/2 G-buffer + decals", 0xC2000000, 0xC2FFFFFF),
        new("C/3 velocity, AO, lighting", 0xC3000000, 0xC3FFFFFF),
        new("C/3 velocity + AO (orders 0..9)", 0xC3000000, 0xC3000009),
        new("C/3 Lumina SSGI pass", 0xC30005BF, 0xC30005D5),   // no owner: it contains the SSGI feature's own ranges (no double count)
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
        new("C/E+F overlays", 0xCE000000, 0xCF7FFFFE),
        new("main view total", 0xC1000000, 0xCF7FFFFE),
    };

    // counters for the bridge: frames begun on the GPU, readings taken, readings not ready / disjoint
    private static int begun, read, notReady, disjoint, ended, lastHr;
    public string Counters => $"begun {begun}, ended {ended}, read {read}, not ready {notReady} (last hr 0x{lastHr:X8}), " +
                              $"disjoint {disjoint}, created {created}";

    private bool created;
    private uint frame;

    public bool Enabled { get; set; }

    /// <summary>A feature's own range (e.g. around its pass); shown with the stages. Names must be unique.
    /// <paramref name="owner"/>: the feature id its GPU time counts to in the window; null for a game pass.</summary>
    public void Add(string? owner, string name, uint start, uint end)
    {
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
    public string? OwnerOf(string name)
    {
        if (ownersBuilt != ranges.Count)
        {
            owners.Clear();
            foreach (var r in ranges)
                owners.TryAdd(r.Name, r.Owner);
            ownersBuilt = ranges.Count;
        }
        return owners.TryGetValue(name, out var owner) ? owner : null;
    }

    private readonly Dictionary<string, string?> owners = new();
    private int ownersBuilt = -1;

    // main-thread CPU timings while Enabled (FeatureManager): averaged like the GPU ranges, listed after them
    private readonly Dictionary<string, double> cpu = new();
    private readonly List<string> cpuOrder = new();
    private long lastFrameTick;

    // the longest single CPU reading per name over the last PeakFrames..2*PeakFrames frames (spikes the average hides):
    // the current window and the one before it
    private const int PeakFrames = 120;
    private readonly Dictionary<string, (double Current, double Previous)> cpuPeak = new();
    private int peakFrame;

    /// <summary>Main thread, once per frame (FeatureManager.Update): the interval since the last frame.</summary>
    public void CpuFrame()
    {
        var now = System.Diagnostics.Stopwatch.GetTimestamp();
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
        if (cpu.TryGetValue(name, out var a))
            cpu[name] = a + (ms - a) * 0.05;
        else
        {
            cpu[name] = ms;
            cpuOrder.Add(name);
        }
        var peak = cpuPeak.TryGetValue(name, out var p) ? p : default;
        if (ms > peak.Current)
            cpuPeak[name] = (ms, peak.Previous);
    }

    /// <summary>Average GPU ms per range (ranges without a reading yet are left out), then the CPU timings. Main thread;
    /// one list, refilled by every call (the window reads it each frame): valid until the next call.</summary>
    public List<(string Name, double Ms)> Results()
    {
        var list = results;
        list.Clear();
        for (var i = 0; i < ranges.Count; i++)
            if (HasValue[i])
                list.Add((ranges[i].Name, Math.Round(Average[i], 3)));
        if (Enabled)
            foreach (var name in cpuOrder)
                list.Add((name, Math.Round(cpu[name], 3)));
        else
        {
            cpu.Clear();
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
                if (cpuPeak.TryGetValue(name, out var p))
                    list.Add((name, Math.Round(Math.Max(p.Current, p.Previous), 3)));
        return list;
    }

    /// <summary>RenderHook.MainViewRecorders.</summary>
    public void Record(nint context)
    {
        if (!Enabled || !Create())
            return;
        var slot = (int)(frame++ % Slots);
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
                begin(ctx, DisjointQueries[arg->Slot]);
                SlotUsed[arg->Slot] = true;
                break;
            case 1:
                end(ctx, Queries[arg->Slot, arg->Query]);
                break;
            default:
                ended++;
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
        read++;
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
    }

    /// <summary>After the render hook has waited out recorded commands.</summary>
    public void Dispose()
    {
        if (!created)
            return;
        for (var s = 0; s < Slots; s++)
        {
            Release(DisjointQueries[s]);
            for (var i = 0; i < MaxRanges * 2; i++)
                Release(Queries[s, i]);
        }
        Array.Clear(Queries);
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
