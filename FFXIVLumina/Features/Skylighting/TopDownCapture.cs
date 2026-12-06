using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Features.EnvProbe;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;
using GameMain = FFXIVClientStructs.FFXIV.Client.Game.GameMain;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;

namespace FFXIVLumina.Features.Skylighting;

/// <summary>
/// One orthographic depth capture of the static scenery (BG and terrain: CaptureViews mask 1, no water, characters,
/// VFX), shared by every feature that needs it. It owns the third capture view (0x1D; EnvProbe uses the first two) and
/// takes at most one shot every <see cref="MinInterval"/>..<see cref="MaxInterval"/> frames (adapted to
/// <see cref="CpuBudgetMs"/>), only while a user has asked for work in the last second:
/// (1) sky shots for Skylighting: along sky directions around the camera (<see cref="SkyPending"/>,
///     <see cref="TakeSkyShot"/>);
/// (2) the bed map (requested by Rain while it rains and by Skylighting's debug view 4; Wetness and Water read it
///     through <see cref="Shared"/> whenever it is there): straight-down tiles of the whole territory at
///     <see cref="BedCell"/> yalms per texel, the highest opaque surface per texel (lowest of its 4×4 sub-samples),
///     cached on disk per territory (topdown/bed-&lt;territory&gt;.bin in the plugin's config directory), so a later
///     visit costs nothing. Users read <see cref="Bed"/>: SRV, world-to-UV transform, ready flag.
/// The instance is created by the first <see cref="Acquire"/> and lives until <see cref="DisposeShared"/> (plugin
/// unload, from SkylightingFeature.Dispose).
/// Tiles are baked once the camera comes within <see cref="BakeRadius"/> of them (the zone grows as it is explored),
/// nearest first, from <see cref="SettleMilliseconds"/> after the territory loaded.
/// Main thread: <see cref="Update"/> (from a feature's Update; once per frame however many call it) and
/// <see cref="Record"/> (from a feature's Record). Render thread: the callbacks.
/// </summary>
internal sealed unsafe class TopDownCapture : IDisposable
{
    public const uint Resolution = 512;
    public const float Near = 1, Far = 4000, EyeDistance = 2000;
    public const int MinInterval = 2, MaxInterval = 30;   // frames between shots (adapted to the CPU budget)
    public const double CpuBudgetMs = 0.5;                // main-thread ms per frame the shots may average

    // the bed map: one texture over the whole coordinate range a territory uses
    public const int BedSize = 2048;              // texels per side
    public const float BedCell = 2f;              // yalms per texel
    public const float BedOrigin = -2048f;        // world x/z of texel 0's edge
    public const int TileTexels = 128;            // bed texels per tile side (a capture of 256 yalms at 0.5 yalm/texel)
    public const int Tiles = BedSize / TileTexels;
    public const float TileYalms = TileTexels * BedCell;
    public const float NoBed = -10000f;           // nothing captured (or not baked yet): deep
    public const float BakeRadius = 512f;
    public const long SettleMilliseconds = 3000;
    private const uint BedKey = 0xC30005E4;       // after the capture views, before Skylighting (C/3/0x5E8)
    private const int StagingSlots = 4;

    private const int TextureSrv = 0x70;
    private const uint DxgiR32Float = 41;

    public enum Job { None, Sky, Bed }

    /// <summary>What a sky shot captured (main thread, valid in the frame it is taken).</summary>
    public struct SkyShot
    {
        public KernelTexture* Depth;
        public Vector3 Eye, Right, Up, Forward, Direction;
        public Vector4 Proj, DepthTerms;
    }

    /// <summary>The bed map as users read it: uv = world.xz · Transform.xy + Transform.zw.</summary>
    public struct BedInfo
    {
        public nint Srv;            // R32_FLOAT, bed height in world y (NoBed where nothing / not baked)
        public Vector4 Transform;
        public bool Ready;          // every tile within BakeRadius of the camera is baked or loaded
        public uint Territory;
    }

    private static TopDownCapture? shared;
    private static string? createError;

    /// <summary>The shared instance, created on first use; null (and why) when the capture view cannot be had.</summary>
    public static TopDownCapture? Acquire(out string? error)
    {
        if (shared == null && createError == null)
        {
            var c = CaptureViews.Create(out var e, firstView: 2);
            if (c == null)
                createError = e;
            else
                shared = new TopDownCapture(c);
        }
        error = createError;
        return shared;
    }

    public static TopDownCapture? Shared => shared;

    /// <summary>Plugin unload: stops the view, waits for recorded commands, releases everything.</summary>
    public static void DisposeShared()
    {
        shared?.Dispose();
        shared = null;
        createError = null;
    }

    private readonly CaptureViews capture;
    private string? startError;
    private long lastFrameId = -1, recordedFrameId = -1;
    private int frameIndex, interval = MinInterval, sinceShot;
    private Job job;
    private Job lastJob;
    private long skyRequestTick, bedRequestTick;
    private int lastBedTile = -1;

    // sky
    public int SkyPending;              // shots wanted by Skylighting (it adds; each sky shot takes one)
    public Vector3 SkyCentre;           // what the sky shots are centred on
    public float SkyHalfSize = 136;
    private uint skyIndex;
    private Vector3 skyDirection;
    public const float SkyMaxZenith = 70f * MathF.PI / 180f;

    // bed
    private uint territory;
    private long territoryTick;
    private readonly bool[] baked = new bool[Tiles * Tiles];
    private readonly Dictionary<int, float[]> tileData = new();
    private nint bedTexture, bedSrv;
    private bool bedDirty;
    private long bedDirtyTick;
    private int bakedCount;
    private Vector3 cameraPos;
    private Pipeline* pipeline;
    private readonly PipelineBuild build = new();   // the bed resolve is compiled and created on a worker
    private Staging* staging;
    private readonly List<(nint Texture, nint Srv, long Tick)> retiredBed = new();
    private string state = "idle";

    [StructLayout(LayoutKind.Sequential)]
    private struct Pipeline
    {
        public nint Resolve, Constants, Tile, TileUav;
        public nint Staging0, Staging1, Staging2, Staging3;
    }

    private const int PipelineObjects = 8;

    /// <summary>Readback slots: the render thread maps a staging copy once the GPU is done and copies it here.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Staging
    {
        public fixed int Tile[StagingSlots];      // -1 free; else the tile waiting
        public fixed int Done[StagingSlots];      // 1: Data holds the tile (main thread takes it, then frees the slot)
        public fixed long Data[StagingSlots];     // float* TileTexels²
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ResolveConstants
    {
        public Vector4 Eye, Right, Up, Proj, DepthTerms;
        public Vector4 TileOrigin;   // xz world of the tile's first texel edge, w resolution
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct BedArg
    {
        public Pipeline* Pipeline;
        public Staging* Staging;
        public KernelTexture* Depth;
        public nint BedTexture;
        public int Tile, Resolve;
        public ResolveConstants Constants;
    }

    private TopDownCapture(CaptureViews capture)
    {
        this.capture = capture;
        staging = (Staging*)NativeMemory.AllocZeroed((nuint)sizeof(Staging));
        for (var i = 0; i < StagingSlots; i++)
        {
            staging->Tile[i] = -1;
            staging->Data[i] = (long)NativeMemory.Alloc((nuint)(TileTexels * TileTexels * 4));
        }
    }

    public string State => startError ?? state;
    public double CaptureRecordMs => capture.CaptureRecordMs;
    public int BakedTiles => bakedCount;
    public uint Territory => territory;
    public Job LastJob => lastJob;

    /// <summary>The probe-direction sequence's current direction (towards the sky).</summary>
    public Vector3 SkyDirection => skyDirection;

    public void RequestSky() => skyRequestTick = Environment.TickCount64;
    public void RequestBed() => bedRequestTick = Environment.TickCount64;

    public BedInfo Bed => new()
    {
        Srv = bedSrv,
        Transform = new Vector4(1f / (BedSize * BedCell), 1f / (BedSize * BedCell),
                                -BedOrigin / (BedSize * BedCell), -BedOrigin / (BedSize * BedCell)),
        Ready = bedSrv != 0 && NextTile(cameraPos) < 0,
        Territory = territory,
    };

    /// <summary>True when every bed tile within <paramref name="radius"/> yalms of the camera is baked or loaded (a
    /// nearer test than <see cref="BedInfo.Ready"/>, which waits for the whole BakeRadius).</summary>
    public bool BedBakedWithin(float radius) => bedSrv != 0 && NextTile(cameraPos, radius) < 0;

    private static long FrameId()
    {
        var f = FFXIVClientStructs.FFXIV.Client.System.Framework.Framework.Instance();
        return f == null ? 0 : f->FrameCounter;
    }

    // ---- main thread, before the game's render update ----

    /// <summary>Picks and aims this frame's shot (once per frame; later calls in the same frame do nothing).</summary>
    public void Update()
    {
        var id = FrameId();
        if (id == lastFrameId)
            return;
        lastFrameId = id;
        frameIndex++;
        job = Job.None;
        var now = Environment.TickCount64;
        ReleaseRetired(now);
        CollectReadbacks();
        SaveIfDue(now);

        var m = Manager.Instance();
        var camera = m == null ? null : m->MainCamera;
        var wantSky = now - skyRequestTick < 1000;
        var wantBed = now - bedRequestTick < 1000;
        if (camera == null || camera->IsOrtho || startError != null || (!wantSky && !wantBed))
        {
            if (capture.Active != 0)
                capture.SetViewsEnabled(false);
            state = startError ?? "idle";
            return;
        }
        var view = *(Matrix4x4*)&camera->ViewMatrix;
        var t = new Vector3(view.M41, view.M42, view.M43);
        cameraPos = -new Vector3(
            Vector3.Dot(t, new Vector3(view.M11, view.M12, view.M13)),
            Vector3.Dot(t, new Vector3(view.M21, view.M22, view.M23)),
            Vector3.Dot(t, new Vector3(view.M31, view.M32, view.M33)));

        if (wantBed)
            TrackTerritory(now);
        if (pipeline == null)
        {
            // built once, on a worker (PipelineBuild); no shots until it is ready
            if (build.TryTake(out var built, out var buildError))
            {
                if (buildError != null)
                {
                    startError = $"bed resolve: {buildError.Split('\n')[0]}";
                    Plugin.Log.Error($"topdown: {buildError}");
                    return;
                }
                pipeline = (Pipeline*)built;
            }
            else
            {
                if (!build.Pending)
                {
                    try
                    {
                        var device = Device3D();
                        build.Start(device, () => (nint)Build(device), b => ReleaseBlock(b, PipelineObjects));
                    }
                    catch (Exception e)
                    {
                        startError = $"bed resolve: {e.Message.Split('\n')[0]}";
                        Plugin.Log.Error($"topdown: {e.Message}");
                        return;
                    }
                }
                state = "compiling the bed resolve";
                return;
            }
        }
        if (capture.Active == 0)
        {
            var error = capture.Start(1, Resolution, Near, Far);
            if (error != null)
            {
                startError = $"capture view: {error}";
                Plugin.Log.Error($"topdown: {error}");
                return;
            }
        }

        var bedTile = wantBed && bedTexture != 0 && now - territoryTick >= SettleMilliseconds && FreeStaging() >= 0
            ? NextTile(cameraPos) : -1;
        var skyWanted = wantSky && SkyPending > 0;
        // the game records a shot's view on the main thread: keep the per-frame average within the budget
        var spent = capture.CaptureRecordMs;
        if (spent > CpuBudgetMs && interval < MaxInterval)
            interval++;
        else if (spent < CpuBudgetMs * 0.6 && interval > MinInterval)
            interval--;
        sinceShot++;
        if (sinceShot < interval || (!skyWanted && bedTile < 0))
        {
            capture.SetViewsEnabled(false);
            state = $"waiting; sky {SkyPending} pending, bed {bakedCount} tiles";
            return;
        }
        // both have work: alternate
        job = skyWanted && (bedTile < 0 || lastJob != Job.Sky) ? Job.Sky : Job.Bed;
        lastJob = job;
        sinceShot = 0;
        capture.SetViewsEnabled(true);
        if (job == Job.Sky)
        {
            SkyPending--;
            skyIndex++;
            // R2 sequence over the cone (uniform in solid angle)
            var u = new Vector2(Frac(0.5f + skyIndex * 0.7548776662f), Frac(0.5f + skyIndex * 0.5698402910f));
            var cosT = 1 - u.X * (1 - MathF.Cos(SkyMaxZenith));
            var sinT = MathF.Sqrt(MathF.Max(0, 1 - cosT * cosT));
            var phi = 2 * MathF.PI * u.Y;
            skyDirection = new Vector3(sinT * MathF.Cos(phi), cosT, sinT * MathF.Sin(phi));
            var up = MathF.Abs(skyDirection.Z) < 0.9f ? Vector3.UnitZ : Vector3.UnitX;
            capture.SetOrtho(0, SkyCentre + skyDirection * EyeDistance, -skyDirection, up, SkyHalfSize);
            state = $"sky shot {skyIndex}, every {interval} frames";
        }
        else
        {
            lastBedTile = bedTile;
            int tx = bedTile % Tiles, tz = bedTile / Tiles;
            var centre = new Vector3(BedOrigin + (tx + 0.5f) * TileYalms, EyeDistance, BedOrigin + (tz + 0.5f) * TileYalms);
            // straight down; screen up = −Z, so capture rows run along +Z and columns along +X
            capture.SetOrtho(0, centre, -Vector3.UnitY, -Vector3.UnitZ, TileYalms / 2);
            state = $"bed tile {tx},{tz}, every {interval} frames";
        }
    }

    private static float Frac(float x) => x - MathF.Floor(x);

    // ---- main thread, after the main view is recorded ----

    /// <summary>
    /// The sky shot taken this frame, if this frame took one and the game drew it (call from Record).
    /// </summary>
    public bool TakeSkyShot(out SkyShot shot)
    {
        shot = default;
        if (job != Job.Sky || capture.Active == 0)
            return false;
        var s = &capture.Slots[0];
        if (s->RecordedFrame != capture.Frame || s->Depth == null)
            return false;
        var p = (float*)&s->Camera->ProjectionMatrix2;
        shot = new SkyShot
        {
            Depth = s->Depth, Eye = s->Centre, Right = s->Right, Up = s->Up, Forward = s->Forward,
            Direction = skyDirection,
            Proj = new Vector4(p[0], p[5], p[12], p[13]), DepthTerms = s->DepthTerms,
        };
        return true;
    }

    /// <summary>The bed tile's resolve and pending readbacks (once per frame; later calls do nothing).</summary>
    public void Record(nint context)
    {
        var id = FrameId();
        if (id == recordedFrameId || pipeline == null)
            return;
        recordedFrameId = id;
        var arg = new BedArg { Pipeline = pipeline, Staging = staging, BedTexture = bedTexture, Tile = -1 };
        if (job == Job.Bed && capture.Active != 0 && bedTexture != 0)
        {
            var s = &capture.Slots[0];
            var slot = FreeStaging();
            if (s->RecordedFrame == capture.Frame && s->Depth != null && slot >= 0)
            {
                var p = (float*)&s->Camera->ProjectionMatrix2;
                int tx = lastBedTile % Tiles, tz = lastBedTile / Tiles;
                arg.Depth = s->Depth;
                arg.Tile = lastBedTile;
                arg.Resolve = slot;
                arg.Constants = new ResolveConstants
                {
                    Eye = new Vector4(s->Centre, 0), Right = new Vector4(s->Right, 0), Up = new Vector4(s->Up, 0),
                    Proj = new Vector4(p[0], p[5], p[12], p[13]), DepthTerms = s->DepthTerms,
                    TileOrigin = new Vector4(BedOrigin + tx * TileYalms, 0, BedOrigin + tz * TileYalms, Resolution),
                };
                staging->Tile[slot] = lastBedTile;
                staging->Done[slot] = 0;
                // counted as baked now (the readback follows); a lost readback re-bakes the tile after a reload only
                baked[lastBedTile] = true;
                bakedCount++;
            }
        }
        var waiting = false;
        for (var i = 0; i < StagingSlots; i++)
            waiting |= staging->Tile[i] >= 0 && staging->Done[i] == 0;
        if ((arg.Tile >= 0 || waiting) && bedFaulted == 0)
            RenderHook.PushCallback(context, BedKey, &OnBed, arg);
    }

    // ---- territory, tiles, cache ----

    private void TrackTerritory(long now)
    {
        var gm = GameMain.Instance();
        var id = gm == null ? 0u : gm->CurrentTerritoryTypeId;
        if (id == territory && bedTexture != 0)
            return;
        if (id == 0)
            return;
        Flush();
        territory = id;
        territoryTick = now;
        Array.Clear(baked);
        tileData.Clear();
        bakedCount = 0;
        // drop readbacks of the previous territory
        for (var i = 0; i < StagingSlots; i++)
            staging->Tile[i] = -1;
        var initial = new float[BedSize * BedSize];
        Array.Fill(initial, NoBed);
        try
        {
            LoadCache(id, initial);
        }
        catch (Exception e)
        {
            Plugin.Log.Warning($"topdown: bed cache for territory {id} unreadable, baking anew: {e.Message}");
            Array.Clear(baked);
            tileData.Clear();
            bakedCount = 0;
            Array.Fill(initial, NoBed);
        }
        RetireBed(now);
        try
        {
            (bedTexture, bedSrv) = CreateBedTexture(initial);
        }
        catch (Exception e)
        {
            startError = $"bed map: {e.Message}";
        }
    }

    /// <summary>The nearest unbaked tile within <paramref name="radius"/> (BakeRadius) of <paramref name="at"/>, or −1.</summary>
    private int NextTile(Vector3 at, float radius = BakeRadius)
    {
        var best = -1;
        var bestDistance = radius * radius;
        for (var tz = 0; tz < Tiles; tz++)
        for (var tx = 0; tx < Tiles; tx++)
        {
            var i = tz * Tiles + tx;
            if (baked[i])
                continue;
            // distance from the camera to the tile's rectangle
            float x0 = BedOrigin + tx * TileYalms, z0 = BedOrigin + tz * TileYalms;
            var dx = MathF.Max(0, MathF.Max(x0 - at.X, at.X - (x0 + TileYalms)));
            var dz = MathF.Max(0, MathF.Max(z0 - at.Z, at.Z - (z0 + TileYalms)));
            var d = dx * dx + dz * dz;
            if (d <= bestDistance)
            {
                bestDistance = d;
                best = i;
            }
        }
        return best;
    }

    private int FreeStaging()
    {
        for (var i = 0; i < StagingSlots; i++)
            if (staging->Tile[i] < 0)
                return i;
        return -1;
    }

    private void CollectReadbacks()
    {
        for (var i = 0; i < StagingSlots; i++)
        {
            if (staging->Tile[i] < 0 || Volatile.Read(ref staging->Done[i]) == 0)
                continue;
            var data = new float[TileTexels * TileTexels];
            new ReadOnlySpan<float>((void*)staging->Data[i], data.Length).CopyTo(data);
            tileData[staging->Tile[i]] = data;
            staging->Tile[i] = -1;
            staging->Done[i] = 0;
            bedDirty = true;
            bedDirtyTick = Environment.TickCount64;
        }
    }

    private static string CachePath(uint id) =>
        Path.Combine(Plugin.PluginInterface.GetPluginConfigDirectory(), "topdown", $"bed-{id}.bin");

    private const uint CacheMagic = 0x3144424C;   // "LBD1"

    private void LoadCache(uint id, float[] initial)
    {
        var path = CachePath(id);
        if (!File.Exists(path))
            return;
        using var r = new BinaryReader(File.OpenRead(path));
        if (r.ReadUInt32() != CacheMagic || r.ReadInt32() != BedSize || r.ReadInt32() != TileTexels
            || r.ReadSingle() != BedCell || r.ReadSingle() != BedOrigin)
            throw new InvalidDataException("different layout");
        var count = r.ReadInt32();
        for (var k = 0; k < count; k++)
        {
            var tile = r.ReadInt32();
            if (tile < 0 || tile >= Tiles * Tiles)
                throw new InvalidDataException("bad tile index");
            var data = new float[TileTexels * TileTexels];
            var bytes = r.ReadBytes(data.Length * 4);
            if (bytes.Length != data.Length * 4)
                throw new InvalidDataException("truncated");
            Buffer.BlockCopy(bytes, 0, data, 0, bytes.Length);
            tileData[tile] = data;
            if (!baked[tile])
                bakedCount++;
            baked[tile] = true;
            int tx = tile % Tiles, tz = tile / Tiles;
            for (var row = 0; row < TileTexels; row++)
                Array.Copy(data, row * TileTexels, initial, (tz * TileTexels + row) * BedSize + tx * TileTexels, TileTexels);
        }
    }

    private void SaveIfDue(long now)
    {
        if (bedDirty && now - bedDirtyTick > 2000)
            Flush();
    }

    /// <summary>Writes the territory's tiles (on a worker thread; the tile arrays are copied first).</summary>
    private void Flush()
    {
        if (!bedDirty || territory == 0)
            return;
        bedDirty = false;
        var id = territory;
        var tiles = new List<KeyValuePair<int, float[]>>(tileData);
        Task.Run(() =>
        {
            try
            {
                var path = CachePath(id);
                Directory.CreateDirectory(Path.GetDirectoryName(path)!);
                var temp = path + ".tmp";
                using (var w = new BinaryWriter(File.Create(temp)))
                {
                    w.Write(CacheMagic);
                    w.Write(BedSize);
                    w.Write(TileTexels);
                    w.Write(BedCell);
                    w.Write(BedOrigin);
                    w.Write(tiles.Count);
                    var bytes = new byte[TileTexels * TileTexels * 4];
                    foreach (var (tile, data) in tiles)
                    {
                        w.Write(tile);
                        Buffer.BlockCopy(data, 0, bytes, 0, bytes.Length);
                        w.Write(bytes);
                    }
                }
                File.Move(temp, path, true);
            }
            catch (Exception e)
            {
                Plugin.Log.Warning($"topdown: could not save the bed cache: {e.Message}");
            }
        });
    }

    // ---- render thread ----

    [UnmanagedCallersOnly]
    private static void OnBed(void* argument)
    {
        try
        {
            OnBedBody(argument);
        }
        catch (Exception e)
        {
            bedFaulted = 1;   // no more bed callbacks this session (Record)
            NativeGuard.Fault("topdown", nameof(OnBed), e);
        }
    }

    private static volatile int bedFaulted;

    private static void OnBedBody(void* argument)
    {
        var a = (BedArg*)argument;
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        var p = a->Pipeline;
        var st = a->Staging;
        var stagings = &p->Staging0;
        // finished readbacks (never waits: a copy the GPU has not done yet is tried again next frame)
        for (var i = 0; i < StagingSlots; i++)
        {
            if (st->Tile[i] < 0 || st->Done[i] != 0 || (i == a->Resolve && a->Tile >= 0))
                continue;
            MappedSubresource mapped;
            var hr = Map(ctx, stagings[i], &mapped);
            if (hr < 0)
                continue;
            var dst = (byte*)st->Data[i];
            for (var row = 0; row < TileTexels; row++)
                Buffer.MemoryCopy((byte*)mapped.Data + row * mapped.RowPitch, dst + row * TileTexels * 4,
                    TileTexels * 4, TileTexels * 4);
            Unmap(ctx, stagings[i]);
            Volatile.Write(ref st->Done[i], 1);
        }
        if (a->Tile < 0 || a->Depth == null || a->BedTexture == 0)
            return;
        var depth = *(nint*)((byte*)a->Depth + TextureSrv);
        if (depth == 0)
            return;
        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            D3D11.UpdateSubresource(ctx, p->Constants, &a->Constants);
            D3D11State.SetRenderTarget(ctx, 0);
            D3D11State.CsSetConstantBuffer(ctx, p->Constants);
            D3D11Views.CsSetShaderResource(ctx, 0, depth);
            D3D11Views.CsSetUnorderedAccessView(ctx, 0, p->TileUav);
            D3D11State.CsSetShader(ctx, p->Resolve);
            D3D11.Dispatch(ctx, TileTexels / 8, TileTexels / 8, 1);
            D3D11Views.CsSetUnorderedAccessView(ctx, 0, 0);
            D3D11Views.CsSetShaderResource(ctx, 0, 0);
            int tx = a->Tile % Tiles, tz = a->Tile / Tiles;
            CopyRegion(ctx, a->BedTexture, (uint)(tx * TileTexels), (uint)(tz * TileTexels), p->Tile);
            CopyResource(ctx, stagings[a->Resolve], p->Tile);
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MappedSubresource
    {
        public void* Data;
        public uint RowPitch, DepthPitch;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Box
    {
        public uint Left, Top, Front, Right, Bottom, Back;
    }

    private static void** Vtbl(nint com) => *(void***)com;

    // ID3D11DeviceContext: Map 14, Unmap 15, CopySubresourceRegion 46, CopyResource 47
    private static int Map(nint ctx, nint resource, MappedSubresource* mapped) =>
        ((delegate* unmanaged<nint, nint, uint, uint, uint, MappedSubresource*, int>)Vtbl(ctx)[14])(
            ctx, resource, 0, 1 /* READ */, 0x100000 /* DO_NOT_WAIT */, mapped);

    private static void Unmap(nint ctx, nint resource) =>
        ((delegate* unmanaged<nint, nint, uint, void>)Vtbl(ctx)[15])(ctx, resource, 0);

    private static void CopyRegion(nint ctx, nint destination, uint x, uint y, nint source)
    {
        var box = new Box { Right = TileTexels, Bottom = TileTexels, Back = 1 };
        ((delegate* unmanaged<nint, nint, uint, uint, uint, uint, nint, uint, Box*, void>)Vtbl(ctx)[46])(
            ctx, destination, 0, x, y, 0, source, 0, &box);
    }

    private static void CopyResource(nint ctx, nint destination, nint source) =>
        ((delegate* unmanaged<nint, nint, nint, void>)Vtbl(ctx)[47])(ctx, destination, source);

    // ---- creating and releasing (main thread) ----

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

    private static nint Device3D()
    {
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            throw new InvalidOperationException("no D3D11 device");
        return (nint)device->D3D11Forwarder;
    }

    private static nint CreateTexture(nint device, uint size, uint usage, uint bind, uint cpu, void* data)
    {
        var desc = new Texture2DDesc
        {
            Width = size, Height = size, MipLevels = 1, ArraySize = 1, Format = DxgiR32Float, SampleCount = 1,
            Usage = usage, BindFlags = bind, CpuAccessFlags = cpu,
        };
        var init = new SubresourceData { Data = data, Pitch = size * 4 };
        nint texture = 0;
        var hr = ((delegate* unmanaged<nint, Texture2DDesc*, SubresourceData*, nint*, int>)Vtbl(device)[5])(
            device, &desc, data == null ? null : &init, &texture);
        if (hr < 0 || texture == 0)
            throw new InvalidOperationException($"CreateTexture2D {size}² usage {usage}: hr 0x{hr:X8}");
        return texture;
    }

    private static (nint, nint) CreateBedTexture(float[] initial)
    {
        var device = Device3D();
        fixed (float* data = initial)
        {
            var texture = CreateTexture(device, BedSize, 0, D3D11.BindShaderResource, 0, data);
            var srv = D3D11.CreateShaderResourceView(device, texture, out var hr);
            if (srv == 0)
            {
                D3DCompiler.Release(texture);
                throw new InvalidOperationException($"bed SRV: hr 0x{hr:X8}");
            }
            return (texture, srv);
        }
    }

    // worker thread (PipelineBuild): touches no capture state
    private static Pipeline* Build(nint device)
    {
        var p = (Pipeline*)NativeMemory.AllocZeroed((nuint)sizeof(Pipeline));
        try
        {
            var code = D3DCompiler.Compile(ResolveShader, "topdown_bed.hlsl", "CSBed", "cs_5_0",
                           new List<(string, string)>(), out var messages)
                       ?? throw new InvalidOperationException(messages);
            p->Resolve = Check(D3D11.CreateShader(device, D3D11.CreateComputeShaderIndex, code, out var hr), hr, "CSBed");
            p->Constants = Check(D3D11.CreateConstantBuffer(device, (uint)sizeof(ResolveConstants), out hr), hr, "constants");
            p->Tile = CreateTexture(device, TileTexels, 0, D3D11.BindShaderResource | D3D11.BindUnorderedAccess, 0, null);
            p->TileUav = Check(D3D11.CreateUnorderedAccessView(device, p->Tile, out hr), hr, "tile UAV");
            var stagings = &p->Staging0;
            for (var i = 0; i < StagingSlots; i++)
                stagings[i] = CreateTexture(device, TileTexels, 3 /* STAGING */, 0, 0x20000 /* CPU READ */, null);
            return p;
        }
        catch
        {
            ReleaseBlock((nint)p, PipelineObjects);
            throw;
        }
    }

    private static nint Check(nint created, int hr, string what) =>
        created != 0 ? created : throw new InvalidOperationException($"{what}: hr 0x{hr:X8}");

    private static void ReleaseBlock(nint block, int count)
    {
        var objects = (nint*)block;
        for (var i = 0; i < count; i++)
            D3DCompiler.Release(objects[i]);
        NativeMemory.Free((void*)block);
    }

    private void RetireBed(long now)
    {
        if (bedTexture != 0)
            retiredBed.Add((bedTexture, bedSrv, now));
        bedTexture = bedSrv = 0;
    }

    private void ReleaseRetired(long now)
    {
        for (var i = retiredBed.Count - 1; i >= 0; i--)
        {
            if (now - retiredBed[i].Tick < 1000)
                continue;
            D3DCompiler.Release(retiredBed[i].Srv);
            D3DCompiler.Release(retiredBed[i].Texture);
            retiredBed.RemoveAt(i);
        }
    }

    public void Dispose()
    {
        build.Dispose();
        Flush();
        if (capture.Active != 0)
            capture.Stop();
        Thread.Sleep(500);   // commands already recorded may still use the cameras, targets and our textures
        capture.Release();
        capture.Dispose();
        if (pipeline != null)
            ReleaseBlock((nint)pipeline, PipelineObjects);
        pipeline = null;
        foreach (var r in retiredBed)
        {
            D3DCompiler.Release(r.Srv);
            D3DCompiler.Release(r.Texture);
        }
        retiredBed.Clear();
        D3DCompiler.Release(bedSrv);
        D3DCompiler.Release(bedTexture);
        bedSrv = bedTexture = 0;
        for (var i = 0; i < StagingSlots; i++)
            NativeMemory.Free((void*)staging->Data[i]);
        NativeMemory.Free(staging);
        staging = null;
    }

    /// <summary>
    /// One thread per bed texel of the tile: the 4×4 capture texels under it (0.5 yalm each), each turned into a
    /// world height (straight-down camera: y = eye.y + view z), the lowest kept (a pole or railing over the bed does
    /// not hide it); NoBed where nothing was drawn (a cleared texel is the far plane).
    /// </summary>
    private const string ResolveShader = """
        cbuffer Bed : register(b0)
        {
            float4 g_Eye, g_Right, g_Up, g_Proj, g_DepthTerms, g_TileOrigin;
        };
        Texture2D<float> tDepth : register(t0);
        RWTexture2D<float> uTile : register(u0);

        [numthreads(8, 8, 1)]
        void CSBed(uint3 id : SV_DispatchThreadID)
        {
            float lowest = 1e30;
            [unroll] for (int k = 0; k < 16; k++)
            {
                float2 sub = (float2(k & 3, k >> 2) + 0.5) / 4.0;
                float3 p = float3(g_TileOrigin.x + (id.x + sub.x) * 2.0, 0, g_TileOrigin.z + (id.y + sub.y) * 2.0);
                float3 r = p - g_Eye.xyz;
                float2 ndc = float2(dot(r, g_Right.xyz), dot(r, g_Up.xyz)) * g_Proj.xy + g_Proj.zw;
                if (any(abs(ndc) >= 1.0))
                    continue;
                int2 t = int2(float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * g_TileOrigin.w);
                float z = tDepth.Load(int3(t, 0));
                if (z <= 0.0)
                    continue;
                float vz = (g_DepthTerms.y - z * g_DepthTerms.w) / (z * g_DepthTerms.z - g_DepthTerms.x);
                lowest = min(lowest, g_Eye.y + vz);
            }
            uTile[id.xy] = lowest < 1e29 ? lowest : -10000.0;
        }
        """;
}
