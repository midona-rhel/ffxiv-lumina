using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using Dalamud.Interface.Textures;
using Dalamud.Interface.Textures.TextureWraps;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVLumina.Native;
using GameMain = FFXIVClientStructs.FFXIV.Client.Game.GameMain;

namespace FFXIVLumina.Features.Water.Shore;

/// <summary>
/// The zone bake (<see cref="ZoneBake"/>) at run time, for the Waves: when the territory changes, a background thread
/// (below normal priority) loads the territory's map from the disk cache (pluginConfigs/FFXIVLumina/zonebake/&lt;id&gt;.bin,
/// keyed by the game version) or bakes it from the game's files and saves it, then makes the bed texture from it (the
/// device is free-threaded): R32F 2048² in TopDownCapture's bed layout, so the waves read it as they read that one.
/// The main thread only polls (<see cref="Update"/>): no file, bake or texture work there. A bake superseded by another
/// territory is cancelled; its texture, if it made one, is released by its own thread.
/// The map itself is kept in memory only while a debug picture is wanted (<see cref="View"/>); its bodies, shore distance
/// and fetch are computed only then (<see cref="ZoneBake.Derive"/>); the pictures are
/// rendered on a worker, written to dumps/zonebake/ and shown in the Water tab.
/// </summary>
internal sealed unsafe class ZoneBakeService : IDisposable
{
    private const int RetireFrames = 4;
    private const long RetireMilliseconds = 500;
    private const uint DxgiR32Float = 41, UsageImmutable = 1, BindShaderResource = 0x8;

    /// <summary>The debug picture: 0 off, 1..5 <see cref="ZoneMapImages.View"/> Bodies..Steepness, 6 + d the fetch
    /// toward direction d (0..15).</summary>
    public const int Views = 6 + ZoneMap.Directions;

    public static string ViewName(int v) => v <= 0 ? "off"
        : v < 6 ? ZoneMapImages.Names[v - 1]
        : $"fetch toward {(v - 6) * 360 / ZoneMap.Directions} deg from +x (east) toward +z (south): " + ZoneMapImages.Names[5];

    private sealed class Outcome
    {
        public uint Territory;
        public nint Texture, Srv;
        public ZoneMap? Map;
        public string? Error;
        public bool FromCache, Empty;
        public double Ms, PauseMs;
        public long AllocatedBytes, CacheBytes;
        public int Gen2;
        public string Stats = "";
    }

    private sealed class Picture
    {
        public uint Territory;
        public int View;
        public IDalamudTextureWrap? Wrap;
        public ZoneMap? Map;
        public string? Path, Error;
    }

    private readonly IDataManager data;
    private readonly ITextureProvider textures;
    private readonly IPluginLog log;
    private readonly string cacheFolder, dumpFolder;
    private readonly object gate = new();
    private int generation;
    private bool disposed;
    private Outcome? ready;                       // a finished bake waiting for the main thread
    private CancellationTokenSource? cancel;
    private Thread? worker;
    private string? gameVersion;

    // main thread
    private uint territory;                       // the territory being baked or shown (0 none)
    private nint bedTexture, bedSrv;
    private readonly List<(nint Texture, nint Srv, long Frame, long Tick)> retired = new();
    private long frame;
    private ZoneMap? map;
    private Outcome? report;
    private string state = "idle";
    private int view;
    private Task<Picture?>? painting;
    private Picture? shown;

    public ZoneBakeService(IDataManager data, ITextureProvider textures, IPluginLog log, string configFolder)
    {
        this.data = data;
        this.textures = textures;
        this.log = log;
        cacheFolder = System.IO.Path.Combine(configFolder, "zonebake");
        dumpFolder = System.IO.Path.Combine(configFolder, "dumps", "zonebake");
    }

    /// <summary>The bed map's SRV for this frame (0 while baking or where the zone has no water); uv as TopDownCapture's.</summary>
    public nint BedSrv => bedSrv;

    /// <summary>The territory being baked or shown (0 none).</summary>
    public uint Territory => territory;

    public int View
    {
        get => view;
        set
        {
            view = Math.Clamp(value, 0, Views - 1);
            if (view != 0)
                return;
            map = null;
            shown?.Wrap?.Dispose();
            shown = null;
        }
    }

    /// <summary>The picture of <see cref="View"/> (null while it renders or when off).</summary>
    public IDalamudTextureWrap? PictureWrap => shown?.Wrap;
    public string? PictureError => shown?.Error;
    public string State => state;

    public object DebugState => new
    {
        territory,
        state,
        bound = bedSrv != 0,
        fromCache = report?.FromCache,
        ms = report == null ? (double?)null : Math.Round(report.Ms),
        workerAllocatedMb = report == null ? (double?)null : Math.Round(report.AllocatedBytes / 1048576.0, 1),
        gcPauseMsDuring = report?.PauseMs,
        gen2CollectionsDuring = report?.Gen2,
        cacheKb = report == null ? (long?)null : report.CacheBytes / 1024,
        mapKept = map != null,
        view = ViewName(view),
        picture = shown?.Path,
        pictureError = shown?.Error,
        bake = report?.Stats,
    };

    // ---- main thread ----

    /// <summary>Every frame; <paramref name="wanted"/> false (waves off): any bake stops and the bed is let go.</summary>
    public void Update(bool wanted)
    {
        frame++;
        ReleaseRetired(false);
        TakeReady();
        TakePicture();
        if (!wanted)
        {
            if (territory != 0)
                Stop("off");
            return;
        }
        var gm = GameMain.Instance();
        var id = gm == null ? 0u : gm->CurrentTerritoryTypeId;
        if (id != 0 && id != territory)
            StartBake(id);
        else if (view != 0 && painting == null && report != null && report.Territory == territory
                 && (shown == null || shown.View != view || shown.Territory != territory))
            StartPicture();
    }

    private void Stop(string why)
    {
        cancel?.Cancel();
        cancel = null;
        lock (gate)
        {
            generation++;
            DropReady();
        }
        RetireBed();
        territory = 0;
        map = null;
        report = null;
        state = why;
    }

    private void StartBake(uint id)
    {
        Stop("baking");
        nint device;
        try
        {
            device = Device3D();
            gameVersion ??= string.Join(";", data.GameData.Repositories.OrderBy(r => r.Key, StringComparer.Ordinal)
                                                .Select(r => $"{r.Key}={r.Value.Version}"));
        }
        catch (Exception e)
        {
            state = $"cannot start: {e.Message}";
            territory = id;   // not retried every frame
            return;
        }
        territory = id;
        int gen;
        lock (gate)
            gen = generation;
        var token = (cancel = new CancellationTokenSource()).Token;
        var version = gameVersion;
        var thread = new Thread(() => Bake(gen, id, version, device, token))
        {
            IsBackground = true,
            Priority = ThreadPriority.BelowNormal,
            Name = "Lumina zone bake",
        };
        thread.Start();
        worker = thread;
        state = $"baking territory {id}";
    }

    private void TakeReady()
    {
        Outcome? o;
        lock (gate)
        {
            o = ready;
            ready = null;
        }
        if (o == null)
            return;
        RetireBed();
        bedTexture = o.Texture;
        bedSrv = o.Srv;
        map = view != 0 ? o.Map : null;
        o.Map = null;
        report = o;
        state = o.Error != null ? $"failed: {o.Error}" : o.Empty ? "no water in this zone" : "ready";
        log.Information($"zone bake {o.Territory}: {(o.FromCache ? "from cache" : "baked")} in {o.Ms:0} ms "
                        + $"(worker allocated {o.AllocatedBytes / 1048576.0:0} MB, GC pauses {o.PauseMs:0} ms, "
                        + $"{o.Gen2} gen-2 collections, cache {o.CacheBytes / 1024} KB){(o.Error != null ? $": {o.Error}" : "")}");
    }

    private void DropReady()
    {
        if (ready == null)
            return;
        Release(ready.Texture, ready.Srv);   // never bound
        ready = null;
    }

    private void RetireBed()
    {
        if (bedTexture != 0 || bedSrv != 0)
            retired.Add((bedTexture, bedSrv, frame, Environment.TickCount64));
        bedTexture = bedSrv = 0;
    }

    /// <summary>Releases what the render thread can no longer be using (all of it when <paramref name="all"/>).</summary>
    private void ReleaseRetired(bool all)
    {
        var now = Environment.TickCount64;
        for (var i = retired.Count - 1; i >= 0; i--)
        {
            var r = retired[i];
            if (!all && (frame - r.Frame < RetireFrames || now - r.Tick < RetireMilliseconds))
                continue;
            Release(r.Texture, r.Srv);
            retired.RemoveAt(i);
        }
    }

    private void StartPicture()
    {
        var m = map;
        var v = view;
        var id = territory;
        var version = gameVersion ?? "";
        painting = Task.Run(() => Paint(m, id, version, v));
    }

    private void TakePicture()
    {
        if (painting is not { IsCompleted: true } task)
            return;
        painting = null;
        var p = task.IsCompletedSuccessfully ? task.Result : new Picture { Error = task.Exception?.InnerException?.Message };
        if (p == null)
            return;
        if (p.Territory != territory || view == 0)
        {
            p.Wrap?.Dispose();
            return;
        }
        shown?.Wrap?.Dispose();
        shown = p;
        map ??= p.Map;
        p.Map = null;
    }

    private static nint Device3D()
    {
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            throw new InvalidOperationException("no D3D11 device");
        return (nint)device->D3D11Forwarder;
    }

    // ---- workers ----

    private string CachePath(uint id) => System.IO.Path.Combine(cacheFolder, $"{id}.bin");

    private void Bake(int gen, uint id, string version, nint device, CancellationToken ct)
    {
        var o = new Outcome { Territory = id };
        var allocated = GC.GetAllocatedBytesForCurrentThread();
        var paused = GC.GetTotalPauseDuration();
        var gen2 = GC.CollectionCount(2);
        var clock = Stopwatch.StartNew();
        try
        {
            var path = CachePath(id);
            ZoneMap? m = null;
            try
            {
                m = ZoneMap.Load(path, id, version);
            }
            catch (Exception e)
            {
                log.Warning($"zone bake {id}: cache unreadable, baking anew: {e.Message}");
            }
            if (m != null)
                o.FromCache = true;   // bodies, shore distance and fetch only when a picture asks (Paint)
            else
            {
                m = ZoneBake.Run(data.GameData, id, version, ct);
                ct.ThrowIfCancellationRequested();
                try
                {
                    m.Save(path);
                }
                catch (Exception e)
                {
                    log.Warning($"zone bake {id}: cache not written: {e.Message}");
                }
            }
            o.CacheBytes = File.Exists(path) ? new FileInfo(path).Length : 0;
            o.Stats = m.Stats;
            o.Empty = m.Empty;
            ct.ThrowIfCancellationRequested();
            if (!m.Empty)
                (o.Texture, o.Srv) = CreateBed(device, m);
            o.Map = m;
        }
        catch (OperationCanceledException)
        {
            o.Error = "cancelled";
        }
        catch (Exception e)
        {
            o.Error = e.Message.Split('\n')[0];
            log.Error(e, $"zone bake {id} failed");
        }
        o.Ms = clock.Elapsed.TotalMilliseconds;
        o.AllocatedBytes = GC.GetAllocatedBytesForCurrentThread() - allocated;
        o.PauseMs = Math.Round((GC.GetTotalPauseDuration() - paused).TotalMilliseconds, 1);
        o.Gen2 = GC.CollectionCount(2) - gen2;
        lock (gate)
        {
            if (!disposed && gen == generation)
            {
                ready = o;
                return;
            }
        }
        Release(o.Texture, o.Srv);   // superseded or disposed: never handed out
    }

    /// <summary>The bed over the whole domain as an immutable R32F texture and its view.</summary>
    private static (nint, nint) CreateBed(nint device, ZoneMap m)
    {
        var bed = m.DomainBed();
        var desc = new Texture2DDesc
        {
            Width = ZoneMap.DomainCells, Height = ZoneMap.DomainCells, MipLevels = 1, ArraySize = 1, Format = DxgiR32Float,
            SampleCount = 1, Usage = UsageImmutable, BindFlags = BindShaderResource,
        };
        nint texture = 0;
        fixed (float* p = bed)
        {
            var init = new SubresourceData { Data = p, Pitch = ZoneMap.DomainCells * 4 };
            var hr = ((delegate* unmanaged<nint, Texture2DDesc*, SubresourceData*, nint*, int>)(*(void***)device)[5])(
                device, &desc, &init, &texture);
            if (hr < 0 || texture == 0)
                throw new InvalidOperationException($"bed texture: hr 0x{hr:X8}");
        }
        var srv = D3D11.CreateShaderResourceView(device, texture, out var hrv);
        if (srv == 0)
        {
            D3DCompiler.Release(texture);
            throw new InvalidOperationException($"bed SRV: hr 0x{hrv:X8}");
        }
        return (texture, srv);
    }

    private Picture? Paint(ZoneMap? m, uint id, string version, int v)
    {
        var p = new Picture { Territory = id, View = v };
        try
        {
            m ??= ZoneMap.Load(CachePath(id), id, version);
            if (m != null)
                ZoneBake.Derive(m);   // once per map (kept while pictures are wanted)
            if (m == null)
                p.Error = "no cached map";
            else if (m.Empty)
                p.Error = "no water in this zone";
            else
            {
                var kind = v < 6 ? (ZoneMapImages.View)(v - 1) : ZoneMapImages.View.Fetch;
                var rgba = ZoneMapImages.Render(m, kind, v < 6 ? 0 : v - 6);
                var name = v < 6 ? kind.ToString() : $"Fetch{v - 6}";
                p.Path = System.IO.Path.Combine(dumpFolder, $"{id}-{name}.png");
                ZoneMapImages.WritePng(p.Path, rgba, m.W, m.H);
                p.Wrap = textures.CreateFromRawAsync(RawImageSpecification.Rgba32(m.W, m.H), rgba, "Lumina zone map")
                                 .GetAwaiter().GetResult();
            }
            p.Map = m;
        }
        catch (Exception e)
        {
            p.Error = e.Message.Split('\n')[0];
        }
        lock (gate)
        {
            if (!disposed)
                return p;
        }
        p.Wrap?.Dispose();
        return null;
    }

    private static void Release(nint texture, nint srv)
    {
        if (srv != 0)
            D3DCompiler.Release(srv);
        if (texture != 0)
            D3DCompiler.Release(texture);
    }

    /// <summary>After the waves' last recorded callbacks have run: stops the bake (waits for its thread up to 5 s, as
    /// the waves wait for their compile) and releases everything.</summary>
    public void Dispose()
    {
        cancel?.Cancel();
        lock (gate)
        {
            disposed = true;
            DropReady();
        }
        worker?.Join(5000);
        try
        {
            painting?.Wait(5000);
        }
        catch (AggregateException)
        {
        }
        RetireBed();
        ReleaseRetired(true);
        shown?.Wrap?.Dispose();
        shown = null;
        map = null;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Texture2DDesc
    {
        public uint Width, Height, MipLevels, ArraySize, Format, SampleCount, SampleQuality, Usage, BindFlags,
                    CpuAccessFlags, MiscFlags;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct SubresourceData
    {
        public void* Data;
        public uint Pitch, SlicePitch;
    }
}
