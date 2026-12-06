using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Numerics;
using System.Text;
using System.Threading;
using Lumina;
using Lumina.Data.Files;
using Lumina.Data.Parsing.Layer;
using Lumina.Excel.Sheets;

namespace FFXIVLumina.Features.Water.Shore;

/// <summary>
/// The static shore map of a territory, read from the game's own files (no camera, no rendering): every water mesh,
/// and every static mesh near the water level, of the whole zone. Pure CPU, for a worker thread; reads the game data
/// through Lumina (Dalamud's IDataManager.GameData), touches no game or plugin state.
/// Steps:
/// 1. Scene: the territory's layout (TerritoryType.Bg: level/bg.lgb and level/planmap.lgb; their BG instances and shared
///    groups (.sgb, nested), festival layers skipped) and its terrain plates (bgplate/terrain.tera): model + transform.
///    planner.lgb is not read (Lumina cannot parse it); planevent/planlive hold event objects (conditional).
/// 2. Water: each model's water meshes (the .mdl's own water mesh class: LOD 0 WaterMeshIndex/Count; the renderer makes
///    a WaterPlate of each), its shader package from its material (water.shpk,
///    river.shpk). Rasterised at 2-yalm cell centres: the highest water surface per cell; its extent sets the window.
/// 3. Solids: LOD 0 main meshes of every model whose bounds overlap the window (a plateau high above the sea is still
///    land: nothing under it). Per cell, at the cell's water level (the nearest water's, within 96 yalms): the highest surface below
///    it (the bed), the nearest above it and which way that one faces (an up-facing surface above the water means the
///    point is inside solid: land), and the highest. Each triangle that crosses the water level gives an exact
///    waterline segment (no raster: a 0.3-yalm pile is a real polygon) with its steepness.
///    Layers named "enkei" (distant view) are marked: their beds (e.g. a flat sea floor a few yalms under a whole ocean)
///    are scenery, flagged per cell (FlagBackdropBed; only the debug pictures read it so far).
/// 4. Classification: land, open water, void (no geometry: past the world's edge). Water bodies by flood fill (level
///    within 0.25, river.shpk cells only with river.shpk cells), joined into groups across ≤ 16 yalms of land (piers,
///    causeways; same height and shader family) (<see cref="Group"/>). A group is an ocean if level (≥ 90% of each body's cells within a
///    1-yalm band around its dominant level),
///    open to the void or the domain border over ≥ 64 yalms of edge, large (≥ 0.2 km², or open over ≥ 512 yalms), and
///    within 8 yalms of the lowest such group's level (one sea level per zone),
///    whatever its shader (Kozama'uka's sea uses river.shpk); else a river if it slopes or is mostly river.shpk; else a
///    lake. The kind never sets wave height.
/// 5. Only when wanted (<see cref="Derive"/>): shore distance (exact Euclidean distance transform, Felzenszwalb &amp; Huttenlocher 2012) and fetch: per 16-yalm cell
///    and 16 directions, the distance over water to land (FetchOpen when it leaves the zone over an ocean).
/// </summary>
internal static class ZoneBake
{
    private const float LevelSlack = 0.1f;      // a surface within this of the water level counts as at it
    private const int RefReach = 48;            // cells (96 yalms) the water level is carried out over land
    private const float JoinLevel = 0.25f;      // water cells within this of each other's level are one body
    private const int OceanEdgeCells = 32;      // open edge (cells) that makes a body an ocean (64 yalms)
    private const float FlatLevel = 1f;         // the band (yalms) around a body's dominant level that counts as level
    private const float FlatShare = 0.9f;       // a body is level when this share of its cells lies in that band; else it flows
    private const int JoinGap = 8;              // cells (16 yalms) of land across which level bodies at one height join
    private const int OceanMinCells = 50000;    // a sea covers at least 0.2 km² of the zone (50000 cells of 4 yalm²)
    private const int OceanLongEdge = 256;      // ... or runs out into open space over at least 512 yalms
    private const float OceanLevelSpread = 8f;  // a zone's sea lies at one level: candidates this far above the lowest are not
                                                // (Kozama'uka: sea channels at y 0 and 4; a highland river plain at 110)
    private const int Margin = 32;              // window cells around the water

    /// <summary>One decoded mesh. Its arrays are reused from model to model (<see cref="Decode"/>): only the first
    /// <see cref="Vertices"/> and <see cref="Indices"/> entries are this mesh's.</summary>
    private sealed class Part
    {
        public Vector3[] P = [];
        public Vector3[] N = [];                // vertex normals (when HasNormal)
        public ushort[] I = [];
        public int Vertices, Indices;
        public bool HasNormal;
        public byte WaterKind;                  // 1 water.shpk, 2 river.shpk, 3 other (water meshes only)
    }

    private readonly record struct Instance(string Path, Matrix4x4 M, bool Backdrop);

    /// <summary>Main thread or worker: the territory's Bg path ("" when it has none).</summary>
    public static string BgPath(GameData gd, uint territory) =>
        gd.GetExcelSheet<TerritoryType>()?.GetRowOrDefault(territory)?.Bg.ExtractText() ?? "";

    public static ZoneMap Run(GameData gd, uint territory, string gameVersion, CancellationToken ct, Action<string>? log = null)
    {
        var total = Stopwatch.StartNew();
        var allocated = GC.GetAllocatedBytesForCurrentThread();
        string Mb()   // this thread's allocation since the last call (the worker's: its GC pressure)
        {
            var now = GC.GetAllocatedBytesForCurrentThread();
            var text = $"{(now - allocated) / 1048576.0:0} MB";
            allocated = now;
            return text;
        }
        var stats = new StringBuilder();
        var map = new ZoneMap { Territory = territory, GameVersion = gameVersion, Bg = BgPath(gd, territory) };
        var li = map.Bg.IndexOf("/level/", StringComparison.Ordinal);
        if (li < 0)
        {
            map.Stats = "no level path";
            return map;
        }
        var root = "bg/" + map.Bg[..li];

        // ---- 1. scene ----
        var sw = Stopwatch.StartNew();
        var instances = new List<Instance>();
        var sgbs = new Dictionary<string, SgbFile?>();
        int layers = 0, skippedFestival = 0, failedFiles = 0, backdropLayers = 0;
        foreach (var name in new[] { "bg", "planmap" })
        {
            var lgb = TryFile<LgbFile>(gd, $"{root}/level/{name}.lgb", ref failedFiles);
            if (lgb == null)
                continue;
            foreach (var layer in lgb.Layers)
            {
                layers++;
                if (layer.FestivalID != 0)
                {
                    skippedFestival++;
                    continue;
                }
                var backdrop = layer.Name?.Contains("enkei", StringComparison.OrdinalIgnoreCase) == true;
                if (backdrop)
                    backdropLayers++;
                AddObjects(gd, layer.InstanceObjects, Matrix4x4.Identity, backdrop, instances, sgbs, 0, ref failedFiles);
            }
        }
        var plates = 0;
        var tera = TryFile<TeraFile>(gd, $"{root}/bgplate/terrain.tera", ref failedFiles);
        if (tera != null)
            for (var i = 0; i < tera.PlateCount; i++)
            {
                var p = tera.GetPlatePosition(i);
                instances.Add(new Instance($"{root}/bgplate/{i:D4}.mdl", Matrix4x4.CreateTranslation(p.X, 0, p.Y), false));
                plates++;
            }
        ct.ThrowIfCancellationRequested();
        var byModel = instances.GroupBy(i => i.Path, StringComparer.Ordinal).ToArray();
        stats.Append($"scene {sw.ElapsedMilliseconds} ms, {Mb()}: {instances.Count} instances ({plates} terrain plates), {byModel.Length} models, {layers} layers ({skippedFestival} festival skipped, {backdropLayers} distant-view), {sgbs.Count} sgb");

        // ---- 2. water meshes (and each model's world bounds, for step 3) ----
        sw.Restart();
        var waterTris = new List<(Vector3 A, Vector3 B, Vector3 C, byte Kind)>();
        var buffer = new Vector3[4096];   // transformed vertices, reused
        var pool = new List<Part>();       // decoded meshes, reused from model to model
        var bounds = new Dictionary<string, (Vector3 Min, Vector3 Max)>(StringComparer.Ordinal);
        var materials = new Dictionary<string, byte>(StringComparer.Ordinal);
        int waterModels = 0, missingModels = 0;
        foreach (var group in byModel)
        {
            ct.ThrowIfCancellationRequested();
            var mdl = TryFile<MdlFile>(gd, group.Key, ref failedFiles);
            if (mdl == null || mdl.Lods.Length == 0)
            {
                missingModels++;
                continue;
            }
            bounds[group.Key] = Bounds(mdl);
            var lod = mdl.Lods[0];
            if (lod.WaterMeshCount == 0)
                continue;
            waterModels++;
            var partCount = Decode(mdl, lod.WaterMeshIndex, lod.WaterMeshCount, gd, materials, true, pool);
            foreach (var inst in group)
                for (var k = 0; k < partCount; k++)
                {
                    var part = pool[k];
                    var w = Transform(part.P, part.Vertices, inst.M, ref buffer);
                    for (var t = 0; t + 2 < part.Indices; t += 3)
                        waterTris.Add((w[part.I[t]], w[part.I[t + 1]], w[part.I[t + 2]], part.WaterKind));
                }
        }
        stats.Append($"\nwater {sw.ElapsedMilliseconds} ms, {Mb()}: {waterModels} models with water, {waterTris.Count} triangles, {missingModels} models missing, materials {string.Join(", ", materials.Select(m => $"{m.Key.Split('/')[^1]}={m.Value}"))}");
        if (waterTris.Count == 0)
        {
            map.Stats = stats.Append("\nno water").ToString();
            return map;
        }

        // window: the water's xz extent in domain cells, + margin, clipped to the domain
        float minX = float.MaxValue, minZ = float.MaxValue, maxX = float.MinValue, maxZ = float.MinValue;
        float maxLevel = float.MinValue;
        foreach (var (a, b, c, _) in waterTris)
        {
            minX = MathF.Min(minX, MathF.Min(a.X, MathF.Min(b.X, c.X)));
            maxX = MathF.Max(maxX, MathF.Max(a.X, MathF.Max(b.X, c.X)));
            minZ = MathF.Min(minZ, MathF.Min(a.Z, MathF.Min(b.Z, c.Z)));
            maxZ = MathF.Max(maxZ, MathF.Max(a.Z, MathF.Max(b.Z, c.Z)));
            maxLevel = MathF.Max(maxLevel, MathF.Max(a.Y, MathF.Max(b.Y, c.Y)));
        }
        int x0 = Math.Clamp((int)MathF.Floor((minX - ZoneMap.Origin) / ZoneMap.Cell) - Margin, 0, ZoneMap.DomainCells);
        int z0 = Math.Clamp((int)MathF.Floor((minZ - ZoneMap.Origin) / ZoneMap.Cell) - Margin, 0, ZoneMap.DomainCells);
        int x1 = Math.Clamp((int)MathF.Ceiling((maxX - ZoneMap.Origin) / ZoneMap.Cell) + Margin, 0, ZoneMap.DomainCells);
        int z1 = Math.Clamp((int)MathF.Ceiling((maxZ - ZoneMap.Origin) / ZoneMap.Cell) + Margin, 0, ZoneMap.DomainCells);
        if (x1 <= x0 || z1 <= z0)
        {
            map.Stats = stats.Append("\nwater outside the domain").ToString();
            return map;
        }
        map.X0 = x0; map.Z0 = z0; map.W = x1 - x0; map.H = z1 - z0;
        int W = map.W, H = map.H, N = W * H;
        var grid = new Grid(map);

        map.Level = new float[N];
        Array.Fill(map.Level, float.NaN);
        map.Kind = new byte[N];
        var waterHit = new WaterHit { Level = map.Level, Kind = map.Kind };
        foreach (var (a, b, c, kind) in waterTris)
        {
            waterHit.Current = kind;
            grid.Raster(a, b, c, ref waterHit);
        }
        waterTris.Clear();

        // the reference level: each cell's water, carried RefReach cells out over land (breadth first)
        var scratch = new Scratch(N);
        var refLevel = (float[])map.Level.Clone();
        {
            var queue = scratch.B;   // every cell enters once: a plain array
            var steps = scratch.ClearedC();
            int head = 0, tail = 0;
            for (var i = 0; i < N; i++)
                if (!float.IsNaN(refLevel[i]))
                    queue[tail++] = i;
            while (head < tail)
            {
                var i = queue[head++];
                if (steps[i] >= RefReach)
                    continue;
                int x = i % W, z = i / W;
                for (var k = 0; k < 4; k++)
                {
                    int nx = x + (k == 0 ? -1 : k == 1 ? 1 : 0), nz = z + (k == 2 ? -1 : k == 3 ? 1 : 0);
                    if (nx < 0 || nz < 0 || nx >= W || nz >= H)
                        continue;
                    var j = nz * W + nx;
                    if (!float.IsNaN(refLevel[j]))
                        continue;
                    refLevel[j] = refLevel[i];
                    steps[j] = (byte)(steps[i] + 1);
                    queue[tail++] = j;
                }
            }
        }
        stats.Append($"\nwindow {W}x{H} cells at ({x0}, {z0}), water raster {sw.ElapsedMilliseconds} ms, {Mb()}");

        // ---- 3. solids ----
        sw.Restart();
        var below = new float[N];
        var above = new float[N];
        var top = new float[N];
        var aboveUp = new bool[N];
        var belowBackdrop = new bool[N];
        Array.Fill(below, float.NegativeInfinity);
        Array.Fill(above, float.PositiveInfinity);
        Array.Fill(top, float.NegativeInfinity);
        var solid = new SolidHit { Ref = refLevel, Below = below, Above = above, Top = top, AboveUp = aboveUp, BelowBackdrop = belowBackdrop };
        var segments = new List<float>();
        var segmentSteep = new List<byte>();
        float wx0 = ZoneMap.Origin + x0 * ZoneMap.Cell, wz0 = ZoneMap.Origin + z0 * ZoneMap.Cell;
        float wx1 = ZoneMap.Origin + x1 * ZoneMap.Cell, wz1 = ZoneMap.Origin + z1 * ZoneMap.Cell;
        long solidTris = 0;
        int solidModels = 0, solidInstances = 0;
        foreach (var group in byModel)
        {
            ct.ThrowIfCancellationRequested();
            if (!bounds.TryGetValue(group.Key, out var local))
                continue;
            var hits = group.Where(inst =>
            {
                var (mn, mx) = WorldBounds(local, inst.M);
                return mx.X >= wx0 && mn.X <= wx1 && mx.Z >= wz0 && mn.Z <= wz1;
            }).ToArray();
            if (hits.Length == 0)
                continue;
            var mdl = TryFile<MdlFile>(gd, group.Key, ref failedFiles);
            if (mdl == null)
                continue;
            var lod = mdl.Lods[0];
            var partCount = Decode(mdl, lod.MeshIndex, lod.MeshCount, gd, materials, false, pool);
            solidModels++;
            foreach (var inst in hits)
            {
                solidInstances++;
                var flip = inst.M.GetDeterminant() < 0;
                for (var k = 0; k < partCount; k++)
                {
                    var part = pool[k];
                    var w = Transform(part.P, part.Vertices, inst.M, ref buffer);
                    for (var t = 0; t + 2 < part.Indices; t += 3)
                    {
                        var a = w[part.I[t]];
                        var b = w[part.I[t + 1]];
                        var c = w[part.I[t + 2]];
                        solidTris++;
                        var n = Vector3.Cross(b - a, c - a);
                        var len = n.Length();
                        if (len < 1e-8f)
                            continue;
                        n /= len;
                        var up = GeometricUp(n, part, t, inst.M, flip);
                        solid.Up = up;
                        solid.Backdrop = inst.Backdrop;
                        grid.Raster(a, b, c, ref solid);
                        Waterline(a, b, c, n, grid, refLevel, segments, segmentSteep);
                    }
                }
            }
        }
        stats.Append($"\nsolids {sw.ElapsedMilliseconds} ms, {Mb()}: {solidModels} models, {solidInstances} instances, {solidTris} triangles, {segmentSteep.Count} waterline segments");

        // ---- 4. classification ----
        sw.Restart();
        map.Flags = new byte[N];
        map.Bed = new float[N];
        for (var i = 0; i < N; i++)
        {
            var r = refLevel[i];
            if (float.IsNaN(r))
            {
                map.Bed[i] = ZoneMap.NoBed;
                continue;
            }
            byte f = ZoneMap.FlagNear;
            var land = (above[i] < float.PositiveInfinity && aboveUp[i]) || below[i] >= r - LevelSlack;
            if (land)
                f |= ZoneMap.FlagLand;
            else if (!float.IsNaN(map.Level[i]))
            {
                f |= ZoneMap.FlagWater;
                if (belowBackdrop[i])
                    f |= ZoneMap.FlagBackdropBed;
            }
            else if (below[i] == float.NegativeInfinity && above[i] == float.PositiveInfinity)
                f |= ZoneMap.FlagVoid;
            map.Flags[i] = f;
            map.Bed[i] = land ? top[i]
                : below[i] > float.NegativeInfinity ? below[i] : ZoneMap.NoBed;
        }
        ZoneMap.Quantize(map.Level);
        ZoneMap.Quantize(map.Bed);
        below = above = top = null!;
        aboveUp = belowBackdrop = null!;
        Bodies(map, scratch);
        scratch = null!;
        // keep waterline segments that touch open water (a rock's intersection with the water plane inside a hill is not
        // a waterline)
        var keptSegments = new List<float>(segments.Count);
        var keptSteep = new List<byte>(segmentSteep.Count);
        map.Steep = new byte[N];
        for (var s = 0; s < segmentSteep.Count; s++)
        {
            float ax = segments[4 * s], az = segments[4 * s + 1], bx = segments[4 * s + 2], bz = segments[4 * s + 3];
            if (!grid.NearOpenWater((ax + bx) / 2, (az + bz) / 2))
                continue;
            keptSegments.AddRange([ax, az, bx, bz]);
            keptSteep.Add(segmentSteep[s]);
            var length = MathF.Sqrt((bx - ax) * (bx - ax) + (bz - az) * (bz - az));
            var samples = Math.Max(1, (int)MathF.Ceiling(length / (ZoneMap.Cell * 0.25f)));
            for (var k = 0; k <= samples; k++)
            {
                var u = (float)k / samples;
                var cell = grid.CellAt(ax + (bx - ax) * u, az + (bz - az) * u);
                if (cell >= 0)
                    map.Steep[cell] = Math.Max(map.Steep[cell], segmentSteep[s]);
            }
        }
        map.Segments = keptSegments.ToArray();
        map.SegmentSteep = keptSteep.ToArray();
        stats.Append($"\nclassify {sw.ElapsedMilliseconds} ms, {Mb()}: {map.Bodies.Length} bodies ({string.Join(", ", map.Bodies.Where(b => b.Cells >= 64).OrderByDescending(b => b.Cells).Take(8).Select(b => $"{b.Kind} {b.Cells * 4} yalm² (group {b.Group}) at y {b.Level:0.0} (range {b.LevelMax - b.LevelMin:0.0}, {100 * b.FlatShare:0}% level, river.shpk {100 * b.RiverCells / b.Cells}%) open {b.OpenEdge}"))}), {map.SegmentSteep.Length} segments kept");

        // ---- 5. shore distance and fetch: not here (Derive, when wanted) ----
        stats.Append($"\ntotal {total.ElapsedMilliseconds} ms, {failedFiles} files unreadable");
        map.Stats = stats.ToString();
        log?.Invoke(map.Stats);
        return map;
    }

    /// <summary>What is computed from the stored grids, only when wanted (the debug pictures): the bodies (unless the
    /// bake made them), the shore distance and the fetch.</summary>
    public static void Derive(ZoneMap map)
    {
        if (map.Empty || map.Derived)
            return;
        if (map.Body.Length == 0)
            Bodies(map, new Scratch(map.W * map.H));
        map.Shore = ShoreDistance(map);
        Fetch(map);
    }

    /// <summary>Whole-window work arrays shared by the steps of one bake (each step's use ends before the next's
    /// begins): the breadth-first queues and stacks hold each cell at most once, so N entries always suffice.</summary>
    private sealed class Scratch(int n)
    {
        public readonly int[] A = new int[n];
        public readonly int[] B = new int[n];
        private readonly byte[] c = new byte[n];

        public byte[] ClearedC()
        {
            Array.Clear(c);
            return c;
        }
    }

    // ---- scene ----

    private static void AddObjects(GameData gd, LayerCommon.InstanceObject[] objects, Matrix4x4 parent, bool backdrop, List<Instance> into,
                                   Dictionary<string, SgbFile?> sgbs, int depth, ref int failed)
    {
        foreach (var o in objects)
        {
            var m = ToMatrix(o.Transform) * parent;
            switch (o.AssetType)
            {
                case LayerEntryType.BG when o.Object is LayerCommon.BGInstanceObject bg && bg.AssetPath.EndsWith(".mdl", StringComparison.Ordinal):
                    into.Add(new Instance(bg.AssetPath, m, backdrop));
                    break;
                case LayerEntryType.SharedGroup when o.Object is LayerCommon.SharedGroupInstanceObject sg && depth < 8:
                    if (!sgbs.TryGetValue(sg.AssetPath, out var sgb))
                        sgbs[sg.AssetPath] = sgb = TryFile<SgbFile>(gd, sg.AssetPath, ref failed);
                    if (sgb == null)
                        break;
                    foreach (var group in sgb.LayerGroups)
                        foreach (var layer in group.Layers)
                            if (layer.FestivalID == 0)
                                AddObjects(gd, layer.InstanceObjects, m, backdrop, into, sgbs, depth + 1, ref failed);
                    break;
            }
        }
    }

    /// <summary>[FFXIV layout] scale, then rotation about x, y, z (radians), then translation (row vectors).</summary>
    private static Matrix4x4 ToMatrix(Lumina.Data.Parsing.Common.Transformation t) =>
        Matrix4x4.CreateScale(t.Scale.X, t.Scale.Y, t.Scale.Z) * Matrix4x4.CreateRotationX(t.Rotation.X) * Matrix4x4.CreateRotationY(t.Rotation.Y)
        * Matrix4x4.CreateRotationZ(t.Rotation.Z) * Matrix4x4.CreateTranslation(t.Translation.X, t.Translation.Y, t.Translation.Z);

    private static T? TryFile<T>(GameData gd, string path, ref int failed) where T : Lumina.Data.FileResource
    {
        try
        {
            return gd.GetFile<T>(path);
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            failed++;
            return null;
        }
    }

    // ---- models ----

    private static (Vector3, Vector3) Bounds(MdlFile mdl)
    {
        var b = mdl.BoundingBoxes;
        var mn = new Vector3(b.Min[0], b.Min[1], b.Min[2]);
        var mx = new Vector3(b.Max[0], b.Max[1], b.Max[2]);
        var m2 = mdl.ModelBoundingBoxes;
        if (m2.Min != null && m2.Max != null)
        {
            mn = Vector3.Min(mn, new Vector3(m2.Min[0], m2.Min[1], m2.Min[2]));
            mx = Vector3.Max(mx, new Vector3(m2.Max[0], m2.Max[1], m2.Max[2]));
        }
        var wb = mdl.WaterBoundingBoxes;
        if (wb.Min != null && wb.Max != null && wb.Max[0] >= wb.Min[0])
        {
            mn = Vector3.Min(mn, new Vector3(wb.Min[0], wb.Min[1], wb.Min[2]));
            mx = Vector3.Max(mx, new Vector3(wb.Max[0], wb.Max[1], wb.Max[2]));
        }
        return (mn, mx);
    }

    private static (Vector3, Vector3) WorldBounds((Vector3 Min, Vector3 Max) b, Matrix4x4 m)
    {
        var mn = new Vector3(float.MaxValue);
        var mx = new Vector3(float.MinValue);
        for (var i = 0; i < 8; i++)
        {
            var p = Vector3.Transform(new Vector3((i & 1) != 0 ? b.Max.X : b.Min.X, (i & 2) != 0 ? b.Max.Y : b.Min.Y,
                                                  (i & 4) != 0 ? b.Max.Z : b.Min.Z), m);
            mn = Vector3.Min(mn, p);
            mx = Vector3.Max(mx, p);
        }
        return (mn, mx);
    }

    private static Vector3[] Transform(Vector3[] p, int count, Matrix4x4 m, ref Vector3[] buffer)
    {
        if (buffer.Length < count)
            buffer = new Vector3[Math.Max(count, buffer.Length * 2)];
        for (var i = 0; i < count; i++)
            buffer[i] = Vector3.Transform(p[i], m);
        return buffer;
    }

    /// <summary>
    /// Positions (and normal y) and 16-bit indices of meshes [first, first + count) of the model's LOD 0, from its
    /// vertex declarations ([FFXIV mdl, as Lumina's Mesh reads them]: element at FileHeader.VertexOffset[lod] +
    /// mesh.VertexBufferOffset[stream] + element.Offset + stride · i; indices at FileHeader.IndexOffset[lod] + StartIndex · 2).
    /// </summary>
    private static int Decode(MdlFile mdl, int first, int count, GameData gd, Dictionary<string, byte> materials, bool water,
                              List<Part> pool)
    {
        var used = 0;
        var data = mdl.Data;
        var vertexBase = (int)mdl.FileHeader.VertexOffset[0];
        var indexBase = (int)mdl.FileHeader.IndexOffset[0];
        for (var m = first; m < first + count && m < mdl.Meshes.Length; m++)
        {
            var mesh = mdl.Meshes[m];
            if (m >= mdl.VertexDeclarations.Length || mesh.VertexCount == 0 || mesh.IndexCount < 3)
                continue;
            var decl = mdl.VertexDeclarations[m].VertexElements;
            var pos = decl.FirstOrDefault(e => e.Usage == 0 && e.Stream != 255);
            if (pos.Type == 0 && pos.Usage == 0 && pos.Stream == 0 && pos.Offset == 0 && !decl.Any(e => e.Usage == 0))
                continue;
            var nrm = decl.FirstOrDefault(e => e.Usage == 3 && e.Stream != 255);
            var hasNormal = decl.Any(e => e.Usage == 3 && e.Stream != 255);
            if (used == pool.Count)
                pool.Add(new Part());
            var part = pool[used];
            part.Vertices = mesh.VertexCount;
            part.Indices = (int)mesh.IndexCount;
            part.HasNormal = hasNormal;
            part.WaterKind = 0;
            Grow(ref part.P, part.Vertices);
            if (hasNormal)
                Grow(ref part.N, part.Vertices);
            Grow(ref part.I, part.Indices);
            for (var i = 0; i < mesh.VertexCount; i++)
            {
                var at = vertexBase + (int)mesh.VertexBufferOffset[pos.Stream] + pos.Offset + mesh.VertexBufferStride[pos.Stream] * i;
                part.P[i] = ReadVector(data, at, pos.Type);
                if (hasNormal)
                {
                    var an = vertexBase + (int)mesh.VertexBufferOffset[nrm.Stream] + nrm.Offset + mesh.VertexBufferStride[nrm.Stream] * i;
                    part.N[i] = ReadVector(data, an, nrm.Type);
                }
            }
            var ib = indexBase + (int)mesh.StartIndex * 2;
            for (var i = 0; i < mesh.IndexCount; i++)
            {
                var index = BinaryPrimitives.ReadUInt16LittleEndian(data.AsSpan(ib + i * 2));
                part.I[i] = index < mesh.VertexCount ? index : (ushort)0;
            }
            if (water)
                part.WaterKind = WaterKind(mdl, mesh.MaterialIndex, gd, materials);
            used++;
        }
        return used;
    }

    private static void Grow<T>(ref T[] array, int count)
    {
        if (array.Length < count)
            array = new T[Math.Max(count, array.Length * 3 / 2)];
    }

    private static Vector3 ReadVector(byte[] data, int at, byte type)
    {
        var s = data.AsSpan(at);
        switch (type)
        {
            case 2: // Single3
            case 3: // Single4
                return new Vector3(BinaryPrimitives.ReadSingleLittleEndian(s), BinaryPrimitives.ReadSingleLittleEndian(s[4..]),
                                   BinaryPrimitives.ReadSingleLittleEndian(s[8..]));
            case 13: // Half2
                return new Vector3((float)BinaryPrimitives.ReadHalfLittleEndian(s), (float)BinaryPrimitives.ReadHalfLittleEndian(s[2..]), 0);
            case 14: // Half4
                return new Vector3((float)BinaryPrimitives.ReadHalfLittleEndian(s), (float)BinaryPrimitives.ReadHalfLittleEndian(s[2..]),
                                   (float)BinaryPrimitives.ReadHalfLittleEndian(s[4..]));
            case 8: // ByteFloat4 (unorm; normals as 2 b - 1)
                return new Vector3(s[0] / 255f * 2 - 1, s[1] / 255f * 2 - 1, s[2] / 255f * 2 - 1);
            default:
                return Vector3.Zero;
        }
    }

    /// <summary>The water mesh's shader package: 1 water.shpk, 2 river.shpk, 3 other; 1 when unreadable.</summary>
    private static byte WaterKind(MdlFile mdl, ushort materialIndex, GameData gd, Dictionary<string, byte> cache)
    {
        if (materialIndex >= mdl.MaterialNameOffsets.Length)
            return 1;
        var path = ReadString(mdl.Strings, (int)mdl.MaterialNameOffsets[materialIndex]);
        if (cache.TryGetValue(path, out var kind))
            return kind;
        kind = 1;
        try
        {
            if (gd.GetFile<MtrlFile>(path) is { } mtrl)
            {
                var shpk = new Lumina.Models.Materials.Material(mtrl).ShaderPack ?? "";
                kind = shpk.Equals("water.shpk", StringComparison.OrdinalIgnoreCase) ? (byte)1
                     : shpk.Equals("river.shpk", StringComparison.OrdinalIgnoreCase) ? (byte)2 : (byte)3;
            }
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
        }
        cache[path] = kind;
        return kind;
    }

    private static string ReadString(byte[] strings, int offset)
    {
        if (offset < 0 || offset >= strings.Length)
            return "";
        var end = Array.IndexOf(strings, (byte)0, offset);
        return Encoding.UTF8.GetString(strings, offset, (end < 0 ? strings.Length : end) - offset);
    }

    /// <summary>Whether the triangle faces up: the mesh's own vertex normals (summed, into world by the instance's
    /// rotation) where it has them and they are clear; else its winding (<see cref="WindingSign"/>).</summary>
    private static bool GeometricUp(Vector3 n, Part part, int t, Matrix4x4 m, bool flip)
    {
        var winding = (flip ? -n.Y : n.Y) * WindingSign >= 0;
        if (!part.HasNormal)
            return winding;
        var v = Vector3.TransformNormal(part.N[part.I[t]] + part.N[part.I[t + 1]] + part.N[part.I[t + 2]], m);
        var len = v.Length();
        if (len < 1e-6f || MathF.Abs(v.Y / len) < 0.05f)
            return winding;
        return v.Y >= 0;
    }

    /// <summary>Which way a front face's geometric normal cross(b - a, c - a) is taken to point relative to its vertex
    /// normals, for meshes without normals: +1 along them (assumed, not measured).</summary>
    private const float WindingSign = 1;

    // ---- raster ----

    private sealed class Grid(ZoneMap map)
    {
        private readonly float ox = ZoneMap.Origin + map.X0 * ZoneMap.Cell, oz = ZoneMap.Origin + map.Z0 * ZoneMap.Cell;

        public int CellAt(float x, float z)
        {
            var cx = (int)MathF.Floor((x - ox) / ZoneMap.Cell);
            var cz = (int)MathF.Floor((z - oz) / ZoneMap.Cell);
            return cx < 0 || cz < 0 || cx >= map.W || cz >= map.H ? -1 : cz * map.W + cx;
        }

        public bool NearOpenWater(float x, float z)
        {
            var cx = (int)MathF.Floor((x - ox) / ZoneMap.Cell);
            var cz = (int)MathF.Floor((z - oz) / ZoneMap.Cell);
            for (var dz = -1; dz <= 1; dz++)
            for (var dx = -1; dx <= 1; dx++)
            {
                int x1 = cx + dx, z1 = cz + dz;
                if (x1 >= 0 && z1 >= 0 && x1 < map.W && z1 < map.H && (map.Flags[z1 * map.W + x1] & ZoneMap.FlagWater) != 0)
                    return true;
            }
            return false;
        }

        /// <summary>Calls hit.Hit(cell, y) for each cell centre inside the triangle's xz projection, y interpolated.</summary>
        public void Raster<T>(Vector3 a, Vector3 b, Vector3 c, ref T hit) where T : struct, ICellHit
        {
            // in cell units, centres at i + 0.5
            float ax = (a.X - ox) / ZoneMap.Cell, az = (a.Z - oz) / ZoneMap.Cell;
            float bx = (b.X - ox) / ZoneMap.Cell, bz = (b.Z - oz) / ZoneMap.Cell;
            float cx = (c.X - ox) / ZoneMap.Cell, cz = (c.Z - oz) / ZoneMap.Cell;
            var area = (bx - ax) * (cz - az) - (bz - az) * (cx - ax);
            if (MathF.Abs(area) < 1e-9f)
                return;
            var xa = Math.Max((int)MathF.Ceiling(MathF.Min(ax, MathF.Min(bx, cx)) - 0.5f), 0);
            var xb = Math.Min((int)MathF.Floor(MathF.Max(ax, MathF.Max(bx, cx)) - 0.5f), map.W - 1);
            var za = Math.Max((int)MathF.Ceiling(MathF.Min(az, MathF.Min(bz, cz)) - 0.5f), 0);
            var zb = Math.Min((int)MathF.Floor(MathF.Max(az, MathF.Max(bz, cz)) - 0.5f), map.H - 1);
            if (xa > xb || za > zb)
                return;
            var inv = 1f / area;
            for (var z = za; z <= zb; z++)
            {
                var pz = z + 0.5f;
                for (var x = xa; x <= xb; x++)
                {
                    var px = x + 0.5f;
                    var w0 = ((bx - px) * (cz - pz) - (bz - pz) * (cx - px)) * inv;
                    var w1 = ((cx - px) * (az - pz) - (cz - pz) * (ax - px)) * inv;
                    var w2 = 1 - w0 - w1;
                    if (w0 < -1e-6f || w1 < -1e-6f || w2 < -1e-6f)
                        continue;
                    hit.Hit(z * map.W + x, w0 * a.Y + w1 * b.Y + w2 * c.Y);
                }
            }
        }

        public float RefAt(float[] refLevel, float x, float z)
        {
            var cell = CellAt(x, z);
            return cell < 0 ? float.NaN : refLevel[cell];
        }
    }

    private interface ICellHit
    {
        void Hit(int cell, float y);
    }

    /// <summary>Water raster: the highest water surface per cell and its shader kind.</summary>
    private struct WaterHit : ICellHit
    {
        public float[] Level;
        public byte[] Kind;
        public byte Current;

        public void Hit(int cell, float y)
        {
            if (!(Level[cell] >= y))
            {
                Level[cell] = y;
                Kind[cell] = Current;
            }
        }
    }

    /// <summary>Solid raster at each cell's water level: the highest surface at or below it (the bed, and whether it is
    /// distant-view scenery), the nearest above it and whether that faces up, and the highest.</summary>
    private struct SolidHit : ICellHit
    {
        public float[] Ref, Below, Above, Top;
        public bool[] AboveUp, BelowBackdrop;
        public bool Up, Backdrop;

        public void Hit(int cell, float y)
        {
            var r = Ref[cell];
            if (float.IsNaN(r))
                return;
            if (y > Top[cell])
                Top[cell] = y;
            if (y <= r + LevelSlack)
            {
                if (y > Below[cell])
                {
                    Below[cell] = y;
                    BelowBackdrop[cell] = Backdrop;
                }
            }
            else if (y < Above[cell])
            {
                Above[cell] = y;
                AboveUp[cell] = Up;
            }
        }
    }

    /// <summary>The segment where the triangle crosses its cell's water level (at its centroid), with its steepness.</summary>
    private static void Waterline(Vector3 a, Vector3 b, Vector3 c, Vector3 n, Grid grid, float[] refLevel, List<float> segments,
                                  List<byte> steep)
    {
        var lo = MathF.Min(a.Y, MathF.Min(b.Y, c.Y));
        var hi = MathF.Max(a.Y, MathF.Max(b.Y, c.Y));
        var centre = (a + b + c) / 3;
        var r = grid.RefAt(refLevel, centre.X, centre.Z);
        if (float.IsNaN(r) || lo >= r || hi <= r)
        {
            // a large triangle's centroid may lie outside the near-water band: try its vertices
            if (float.IsNaN(r))
            {
                r = grid.RefAt(refLevel, a.X, a.Z);
                if (float.IsNaN(r)) r = grid.RefAt(refLevel, b.X, b.Z);
                if (float.IsNaN(r)) r = grid.RefAt(refLevel, c.X, c.Z);
            }
            if (float.IsNaN(r) || lo >= r || hi <= r)
                return;
        }
        Span<Vector3> p = stackalloc Vector3[2];
        var k = 0;
        Edge(a, b, r, p, ref k);
        Edge(b, c, r, p, ref k);
        Edge(c, a, r, p, ref k);
        if (k < 2)
            return;
        if (Vector2.DistanceSquared(new Vector2(p[0].X, p[0].Z), new Vector2(p[1].X, p[1].Z)) < 1e-6f)
            return;
        segments.Add(p[0].X); segments.Add(p[0].Z); segments.Add(p[1].X); segments.Add(p[1].Z);
        steep.Add((byte)Math.Clamp((int)MathF.Round((1 - MathF.Abs(n.Y)) * 255), 0, 255));
    }

    private static void Edge(Vector3 a, Vector3 b, float r, Span<Vector3> p, ref int k)
    {
        if (k >= 2 || (a.Y < r) == (b.Y < r))
            return;
        var t = (r - a.Y) / (b.Y - a.Y);
        p[k++] = Vector3.Lerp(a, b, t);
    }

    // ---- bodies ----

    private static void Bodies(ZoneMap map, Scratch scratch)
    {
        int W = map.W, H = map.H;
        map.Body = new ushort[W * H];
        var bodies = new List<BodyInfo>();
        var stack = scratch.A;   // every cell is pushed once
        var top = 0;
        for (var start = 0; start < W * H; start++)
        {
            if ((map.Flags[start] & ZoneMap.FlagWater) == 0 || map.Body[start] != 0 || bodies.Count >= ushort.MaxValue - 1)
                continue;
            var id = (ushort)(bodies.Count + 1);
            var info = new BodyInfo { MinX = int.MaxValue, MinZ = int.MaxValue, MaxX = -1, MaxZ = -1, LevelMin = float.MaxValue, LevelMax = float.MinValue };
            double levelSum = 0;
            map.Body[start] = id;
            stack[top++] = start;
            while (top > 0)
            {
                var i = stack[--top];
                int x = i % W, z = i / W;
                info.Cells++;
                levelSum += map.Level[i];
                info.LevelMin = MathF.Min(info.LevelMin, map.Level[i]);
                info.LevelMax = MathF.Max(info.LevelMax, map.Level[i]);
                if (map.Kind[i] == 2)
                    info.RiverCells++;
                info.MinX = Math.Min(info.MinX, x); info.MaxX = Math.Max(info.MaxX, x);
                info.MinZ = Math.Min(info.MinZ, z); info.MaxZ = Math.Max(info.MaxZ, z);
                var open = (x == 0 && map.X0 == 0) || (z == 0 && map.Z0 == 0)
                           || (x == W - 1 && map.X0 + W == ZoneMap.DomainCells) || (z == H - 1 && map.Z0 + H == ZoneMap.DomainCells);
                for (var k = 0; k < 4; k++)
                {
                    int nx = x + (k == 0 ? -1 : k == 1 ? 1 : 0), nz = z + (k == 2 ? -1 : k == 3 ? 1 : 0);
                    if (nx < 0 || nz < 0 || nx >= W || nz >= H)
                        continue;
                    var j = nz * W + nx;
                    var f = map.Flags[j];
                    if ((f & ZoneMap.FlagVoid) != 0)
                        open = true;
                    if ((f & ZoneMap.FlagWater) == 0 || map.Body[j] != 0)
                        continue;
                    if (MathF.Abs(map.Level[j] - map.Level[i]) > JoinLevel || (map.Kind[j] == 2) != (map.Kind[i] == 2))
                        continue;
                    map.Body[j] = id;
                    stack[top++] = j;
                }
                if (open)
                    info.OpenEdge++;
            }
            info.Level = (float)(levelSum / info.Cells);
            info.Group = bodies.Count;
            bodies.Add(info);
        }
        map.Bodies = bodies.ToArray();
        DominantLevels(map);
        Group(map, scratch);
    }

    /// <summary>
    /// Per body its dominant level: the 1-yalm band (FlatLevel) holding most of its cells, and that share. A sea whose
    /// mesh dips or rises at a few edges (a river mouth at sea level, a ramp under a pier: Western Thanalan's spans 1.8
    /// yalm) is still level; a river that falls along its course has no band holding most of it.
    /// </summary>
    private static void DominantLevels(ZoneMap map)
    {
        const float step = 1f / 8;   // the levels' quantum (ZoneMap.Quantize)
        var half = (int)MathF.Round(FlatLevel / 2 / step);
        var histogram = new int[map.Bodies.Length][];
        for (var b = 0; b < map.Bodies.Length; b++)
            histogram[b] = new int[(int)MathF.Round((map.Bodies[b].LevelMax - map.Bodies[b].LevelMin) / step) + 1];
        for (var i = 0; i < map.Body.Length; i++)
        {
            var b = map.Body[i] - 1;
            if (b < 0)
                continue;
            var h = histogram[b];
            h[Math.Clamp((int)MathF.Round((map.Level[i] - map.Bodies[b].LevelMin) / step), 0, h.Length - 1)]++;
        }
        for (var b = 0; b < map.Bodies.Length; b++)
        {
            var h = histogram[b];
            int best = 0, bestAt = 0, sum = 0;
            for (var k = 0; k <= Math.Min(half, h.Length - 1); k++)
                sum += h[k];
            for (var c = 0; c < h.Length; c++)   // window [c - half, c + half]
            {
                if (c > 0)
                {
                    if (c + half < h.Length)
                        sum += h[c + half];
                    if (c - half - 1 >= 0)
                        sum -= h[c - half - 1];
                }
                if (sum > best)
                {
                    best = sum;
                    bestAt = c;
                }
            }
            ref var info = ref map.Bodies[b];
            info.Level = info.LevelMin + bestAt * step;
            info.FlatShare = (float)best / info.Cells;
        }
    }

    /// <summary>
    /// Joins level bodies at one height, drawn with the same shader, that come within <see cref="JoinGap"/> cells of each other (harbour basins between
    /// piers and breakwaters, a sea split by a causeway: several planes of one sea) into groups, then classifies each group:
    /// geometry first. A level group (DominantLevels: ≥ FlatShare of its cells within FlatLevel) that runs out into open space (past the world's edge, or the
    /// domain's) over ≥ OceanEdgeCells and covers ≥ OceanMinCells (or is open over ≥ OceanLongEdge) is a sea, whatever its shader (Kozama'uka's sea is drawn
    /// with river.shpk); the size keeps a lake whose mesh runs past the end of the terrain at a zone edge (Central
    /// Shroud) a lake, and a zone has one sea level (the lowest such group's; OceanLevelSpread) so a highland water plain
    /// running off the zone's edge (Kozama'uka, 110 yalms up) is not a sea. Sloping water, or mostly river.shpk, flows; the rest is a lake.
    /// </summary>
    private static void Group(ZoneMap map, Scratch scratch)
    {
        int W = map.W, H = map.H, N = W * H;
        var parent = new int[map.Bodies.Length];
        for (var i = 0; i < parent.Length; i++)
            parent[i] = i;
        int Find(int i)
        {
            while (parent[i] != i)
                i = parent[i] = parent[parent[i]];
            return i;
        }
        // grow every body JoinGap cells over anything; where two fronts of level bodies at one height meet, join them
        var owner = scratch.A;            // the bodies' stack is done with it
        var steps = scratch.ClearedC();
        var queue = scratch.B;            // every cell enters once
        int head = 0, tail = 0;
        for (var i = 0; i < N; i++)
        {
            owner[i] = map.Body[i] - 1;
            if (owner[i] >= 0)
                queue[tail++] = i;
        }
        bool Level(int b) => map.Bodies[b].FlatShare >= FlatShare;
        bool RiverShader(int b) => map.Bodies[b].RiverCells * 2 > map.Bodies[b].Cells;
        while (head < tail)
        {
            var i = queue[head++];
            int x = i % W, z = i / W, b = owner[i];
            for (var k = 0; k < 4; k++)
            {
                int nx = x + (k == 0 ? -1 : k == 1 ? 1 : 0), nz = z + (k == 2 ? -1 : k == 3 ? 1 : 0);
                if (nx < 0 || nz < 0 || nx >= W || nz >= H)
                    continue;
                var j = nz * W + nx;
                var o = owner[j];
                if (o < 0)
                {
                    if (steps[i] >= JoinGap)
                        continue;
                    owner[j] = b;
                    steps[j] = (byte)(steps[i] + 1);
                    queue[tail++] = j;
                }
                else if (o != b && Level(o) && Level(b) && RiverShader(o) == RiverShader(b)
                         && MathF.Abs(map.Bodies[o].Level - map.Bodies[b].Level) <= JoinLevel)
                {
                    int ro = Find(o), rb = Find(b);
                    if (ro != rb)
                        parent[ro] = rb;
                }
            }
        }
        var cells = new long[parent.Length];
        var open = new long[parent.Length];
        var river = new long[parent.Length];
        var flatAll = new bool[parent.Length];
        Array.Fill(flatAll, true);
        for (var b = 0; b < parent.Length; b++)
        {
            var r = Find(b);
            var info = map.Bodies[b];
            cells[r] += info.Cells;
            open[r] += info.OpenEdge;
            river[r] += info.RiverCells;
            flatAll[r] &= Level(b);   // only level bodies join, so a group of several is level throughout
        }
        bool Candidate(int r) => flatAll[r] && open[r] >= OceanEdgeCells && (cells[r] >= OceanMinCells || open[r] >= OceanLongEdge);
        var sea = float.PositiveInfinity;   // the lowest candidate's level: the zone's sea level
        for (var b = 0; b < parent.Length; b++)
            if (Candidate(Find(b)))
                sea = MathF.Min(sea, map.Bodies[b].Level);
        for (var b = 0; b < parent.Length; b++)
        {
            var r = Find(b);
            ref var info = ref map.Bodies[b];
            info.Group = r;
            var flat = flatAll[r];
            info.Kind = Candidate(r) && info.Level <= sea + OceanLevelSpread ? BodyKind.Ocean
                : !flat || river[r] * 2 > cells[r] ? BodyKind.River : BodyKind.Lake;
        }
    }

    // ---- shore distance ----

    /// <summary>Open water: the distance (yalms) to the nearest land cell; exact Euclidean (Felzenszwalb &amp; Huttenlocher
    /// 2012, "Distance Transforms of Sampled Functions"), on cell centres.</summary>
    private static float[] ShoreDistance(ZoneMap map)
    {
        int W = map.W, H = map.H;
        const float inf = 1e12f;
        var d = new float[W * H];
        for (var i = 0; i < d.Length; i++)
            d[i] = (map.Flags[i] & ZoneMap.FlagLand) != 0 ? 0 : inf;
        var n = Math.Max(W, H);
        var f = new float[n];
        var outv = new float[n];
        var v = new int[n];
        var zr = new float[n + 1];
        for (var x = 0; x < W; x++)
        {
            for (var z = 0; z < H; z++) f[z] = d[z * W + x];
            Dt1(f, H, outv, v, zr);
            for (var z = 0; z < H; z++) d[z * W + x] = outv[z];
        }
        for (var z = 0; z < H; z++)
        {
            Array.Copy(d, z * W, f, 0, W);
            Dt1(f, W, outv, v, zr);
            Array.Copy(outv, 0, d, z * W, W);
        }
        for (var i = 0; i < d.Length; i++)   // in place: squared cells → yalms
            d[i] = (map.Flags[i] & ZoneMap.FlagWater) != 0 ? MathF.Sqrt(MathF.Min(d[i], 4e8f)) * ZoneMap.Cell : 0;
        return d;
    }

    private static void Dt1(float[] f, int n, float[] d, int[] v, float[] z)
    {
        var k = 0;
        v[0] = 0;
        z[0] = float.NegativeInfinity;
        z[1] = float.PositiveInfinity;
        for (var q = 1; q < n; q++)
        {
            float s;
            while (true)
            {
                s = ((f[q] + (float)q * q) - (f[v[k]] + (float)v[k] * v[k])) / (2f * q - 2f * v[k]);
                if (s > z[k] || k == 0)
                    break;
                k--;
            }
            if (s <= z[k])
            {
                // k == 0 and s at or before z[0]: replace the first parabola
                v[0] = q;
                z[0] = float.NegativeInfinity;
                z[1] = float.PositiveInfinity;
                k = 0;
                continue;
            }
            k++;
            v[k] = q;
            z[k] = s;
            z[k + 1] = float.PositiveInfinity;
        }
        k = 0;
        for (var q = 0; q < n; q++)
        {
            while (z[k + 1] < q)
                k++;
            d[q] = (q - v[k]) * (float)(q - v[k]) + f[v[k]];
        }
    }

    // ---- fetch ----

    /// <summary>
    /// Per fetch cell (FetchBlock² cells: open water if most of it is, land if most of it is, else open space when most of
    /// it is void) and direction d (angle 2π d / 16 from +x toward +z): the distance over water to land looking that way,
    /// i.e. the fetch of a wind blowing from that direction. Leaving the window, or reaching open space, over an ocean:
    /// FetchOpen; over a lake: the distance so far.
    /// </summary>
    private static void Fetch(ZoneMap map)
    {
        const int b = ZoneMap.FetchBlock;
        int FW = (map.W + b - 1) / b, FH = (map.H + b - 1) / b;
        map.FW = FW;
        map.FH = FH;
        var cls = new byte[FW * FH];      // 0 open space, 1 water, 2 land
        var body = new ushort[FW * FH];
        var counts = new Dictionary<ushort, int>();
        for (var fz = 0; fz < FH; fz++)
        for (var fx = 0; fx < FW; fx++)
        {
            int water = 0, voids = 0, total = 0;
            counts.Clear();
            for (var z = fz * b; z < Math.Min(fz * b + b, map.H); z++)
            for (var x = fx * b; x < Math.Min(fx * b + b, map.W); x++)
            {
                var i = z * map.W + x;
                total++;
                if ((map.Flags[i] & ZoneMap.FlagVoid) != 0)
                    voids++;
                else if ((map.Flags[i] & ZoneMap.FlagWater) != 0)
                {
                    water++;
                    counts[map.Body[i]] = counts.GetValueOrDefault(map.Body[i]) + 1;
                }
            }
            var c = fz * FW + fx;
            // open space only where most of the block is void (past the world's edge); dry ground below a nearby water
            // level counts as land
            cls[c] = (byte)(water * 2 >= total ? 1 : voids * 2 >= total ? 0 : 2);
            if (counts.Count > 0)
                body[c] = counts.MaxBy(kv => kv.Value).Key;
        }
        map.Fetch = new float[ZoneMap.Directions * FW * FH];
        var step = 0.5f;   // fetch cells per march step
        var cellYalms = b * ZoneMap.Cell;
        for (var d = 0; d < ZoneMap.Directions; d++)
        {
            var a = 2 * MathF.PI * d / ZoneMap.Directions;
            float dx = MathF.Cos(a) * step, dz = MathF.Sin(a) * step;
            for (var fz = 0; fz < FH; fz++)
            for (var fx = 0; fx < FW; fx++)
            {
                var c = fz * FW + fx;
                if (cls[c] != 1)
                    continue;
                var ocean = body[c] != 0 && map.Bodies[body[c] - 1].Kind == BodyKind.Ocean;
                float px = fx + 0.5f, pz = fz + 0.5f;
                var fetch = 0f;
                while (true)
                {
                    px += dx;
                    pz += dz;
                    fetch += step * cellYalms;
                    int ix = (int)MathF.Floor(px), iz = (int)MathF.Floor(pz);
                    if (ix < 0 || iz < 0 || ix >= FW || iz >= FH)
                    {
                        if (ocean)
                            fetch = ZoneMap.FetchOpen;
                        break;
                    }
                    var k = cls[iz * FW + ix];
                    if (k == 2)
                        break;
                    if (k == 0 && ocean)
                    {
                        fetch = ZoneMap.FetchOpen;
                        break;
                    }
                    if (k == 0)
                        break;
                }
                map.Fetch[d * FW * FH + c] = fetch;
            }
        }
    }
}
