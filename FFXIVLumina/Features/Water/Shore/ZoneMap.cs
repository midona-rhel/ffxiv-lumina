using System;
using System.IO;
using System.IO.Compression;
using System.Text;

namespace FFXIVLumina.Features.Water.Shore;

/// <summary>What a water body is (ZoneBake.Classify). The kind never sets how tall the waves are: that comes from fetch
/// and depth; it only says which water can carry swell (oceans) and which flows (rivers).</summary>
internal enum BodyKind : byte { None = 0, Ocean = 1, Lake = 2, River = 3 }

/// <summary>One connected water body: water cells at one level (±0.25 yalm) joined through their 4 neighbours.</summary>
internal struct BodyInfo
{
    public BodyKind Kind;
    public float Level;        // world y of its surface: the dominant level (the 1-yalm band holding most of its cells)
    public float LevelMin, LevelMax;
    public float FlatShare;    // the share of its cells within ±0.5 yalm of Level (1: all level)
    public int Cells;          // 2-yalm cells
    public int RiverCells;     // cells drawn with river.shpk
    public int OpenEdge;       // cells next to open space (no geometry at all: the edge of the world) or the domain border
    public int MinX, MinZ, MaxX, MaxZ;   // window cells
    public int Group;          // the body this one is joined with (ZoneBake.Group: one sea split by piers); its index
}

/// <summary>
/// The static shore map of one territory (Features/Water/Shore/ZoneBake.cs): grids of 2-yalm cells over the window of
/// the zone that holds its water (+ a margin), in the coordinate frame of TopDownCapture's bed map (domain 2048² cells
/// from world x/z = -2048), so the bed can be handed to the waves as theirs was.
/// Cell (x, z) of the window is domain cell (X0 + x, Z0 + z), centre at world Origin + (X0 + x + 0.5) · Cell.
/// </summary>
internal sealed class ZoneMap
{
    public const int FormatVersion = 1;
    public const int DomainCells = 2048;
    public const float Cell = 2f;
    public const float Origin = -2048f;
    public const float NoBed = -10000f;      // TopDownCapture.NoBed: nothing below (deep)
    public const int FetchBlock = 8;         // fine cells per fetch cell side (16 yalm)
    public const int Directions = 16;        // fetch directions: bin i looks toward angle 2π i / 16 from +x towards +z
    public const float FetchOpen = 100000f;  // fetch that leaves the zone over an ocean: unlimited

    public const byte FlagLand = 1;          // solid at the water level (inside terrain, rock, a wall)
    public const byte FlagVoid = 2;          // no geometry at all near the water level (open space past the world's edge)
    public const byte FlagWater = 4;         // open water: a water mesh and no solid at its level
    public const byte FlagNear = 8;          // within reach of water (the reference level is defined)
    public const byte FlagBackdropBed = 16;  // open water whose bed is distant-view scenery (an "enkei" layer)

    public uint Territory;
    public string GameVersion = "";
    public string Bg = "";
    public int X0, Z0, W, H;                 // window (domain cells)

    public float[] Level = [];               // world y of the highest water surface per cell; NaN none
    public byte[] Kind = [];                 // 0 none, 1 water.shpk, 2 river.shpk, 3 another water shader
    public float[] Bed = [];                 // world y: water cells the highest static surface below the water (NoBed none);
                                             // land the highest surface; else NoBed
    public byte[] Flags = [];
    public ushort[] Body = [];               // 0 none, else index into Bodies + 1
    public float[] Shore = [];               // open water: distance to the nearest land cell centre (yalms); else 0
    public byte[] Steep = [];                // the steepest waterline face crossing the cell: 0 flat .. 255 vertical
    public BodyInfo[] Bodies = [];
    public float[] Segments = [];            // the waterline: x0 z0 x1 z1 (world) per segment
    public byte[] SegmentSteep = [];         // per segment, as Steep
    public int FW, FH;                       // fetch grid (FetchBlock cells each), same origin as the window
    public float[] Fetch = [];               // [d · FW · FH + z · FW + x]: yalms to land looking toward direction d; FetchOpen
    public string Stats = "";                // what the bake read and how long each step took

    public bool Empty => W == 0 || H == 0;

    /// <summary>Bodies, shore distance and fetch are there (ZoneBake.Derive): after a bake or a cache load they are
    /// not, until a debug picture asks for them.</summary>
    public bool Derived => Shore.Length > 0;

    public float WorldX(int x) => Origin + (X0 + x + 0.5f) * Cell;
    public float WorldZ(int z) => Origin + (Z0 + z + 0.5f) * Cell;

    /// <summary>The bed over the whole domain (2048² R32F, TopDownCapture's layout): NoBed outside the window.</summary>
    public float[] DomainBed()
    {
        var bed = new float[DomainCells * DomainCells];
        Array.Fill(bed, NoBed);
        for (var z = 0; z < H; z++)
            Array.Copy(Bed, z * W, bed, (Z0 + z) * DomainCells + X0, W);
        return bed;
    }

    // ---- disk cache ----
    // Only the grids the bake rasterised are stored (heights as 1/8-yalm steps, delta-coded along rows, so the file is
    // small and quick); bodies, shore distance and fetch are derived when wanted (ZoneBake.Derive, ~0.5 s).

    private const uint Magic = 0x325A4D4C;   // "LMZ2"
    private const float HeightStep = 1f / 8;
    private const short NoHeight = short.MinValue;

    public void Save(string path)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        var temp = path + ".tmp";
        using (var file = File.Create(temp))
        using (var zip = new BrotliStream(file, CompressionLevel.Fastest))
        using (var w = new BinaryWriter(zip, Encoding.UTF8))
        {
            w.Write(Magic);
            w.Write(FormatVersion);
            w.Write(Territory);
            w.Write(GameVersion);
            w.Write(Bg);
            w.Write(Stats);
            w.Write(X0); w.Write(Z0); w.Write(W); w.Write(H);
            if (Empty)
                return;
            WriteHeights(w, Level, float.NaN);
            WriteHeights(w, Bed, NoBed);
            w.Write(Kind);
            w.Write(Flags);
            w.Write(Steep);
            w.Write(SegmentSteep.Length);
            w.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(Segments.AsSpan()));
            w.Write(SegmentSteep);
        }
        File.Move(temp, path, true);
    }

    /// <summary>The cached grids (bodies, shore and fetch not yet derived), or null when there is none or it is for
    /// another territory, game version or format.</summary>
    public static ZoneMap? Load(string path, uint territory, string gameVersion)
    {
        if (!File.Exists(path))
            return null;
        using var file = File.OpenRead(path);
        using var zip = new BrotliStream(file, CompressionMode.Decompress);
        using var r = new BinaryReader(zip, Encoding.UTF8);
        if (r.ReadUInt32() != Magic || r.ReadInt32() != FormatVersion || r.ReadUInt32() != territory
            || r.ReadString() != gameVersion)
            return null;
        var m = new ZoneMap { Territory = territory, GameVersion = gameVersion, Bg = r.ReadString(), Stats = r.ReadString() };
        m.X0 = r.ReadInt32(); m.Z0 = r.ReadInt32(); m.W = r.ReadInt32(); m.H = r.ReadInt32();
        if (m.Empty)
            return m;
        var n = m.W * m.H;
        m.Level = ReadHeights(r, m.W, m.H, float.NaN);
        m.Bed = ReadHeights(r, m.W, m.H, NoBed);
        m.Kind = ReadExactly(r, n);
        m.Flags = ReadExactly(r, n);
        m.Steep = ReadExactly(r, n);
        var segments = r.ReadInt32();
        m.Segments = new float[segments * 4];
        r.BaseStream.ReadExactly(System.Runtime.InteropServices.MemoryMarshal.AsBytes(m.Segments.AsSpan()));
        m.SegmentSteep = ReadExactly(r, segments);
        return m;
    }

    /// <summary>Rounds heights to the cache's steps (the bake does this too, so a map from the cache derives the same
    /// bodies as the fresh one).</summary>
    public static void Quantize(float[] a)
    {
        for (var i = 0; i < a.Length; i++)
            if (!float.IsNaN(a[i]) && a[i] > NoBed + 1)
                a[i] = Math.Clamp(MathF.Round(a[i] / HeightStep), short.MinValue + 1, short.MaxValue) * HeightStep;
    }

    private static void WriteHeights(BinaryWriter w, float[] a, float none)
    {
        var q = new short[a.Length];
        for (var i = 0; i < a.Length; i++)
        {
            var v = a[i];
            q[i] = float.IsNaN(v) || v <= NoBed + 1 ? NoHeight
                : (short)Math.Clamp((int)MathF.Round(v / HeightStep), short.MinValue + 1, short.MaxValue);
        }
        // delta along rows (the sentinel passes through as is)
        var d = new short[a.Length];
        for (var i = 0; i < a.Length; i++)
        {
            if (i == 0 || q[i] == NoHeight || q[i - 1] == NoHeight)
            {
                d[i] = q[i];
                continue;
            }
            var delta = (short)(q[i] - q[i - 1]);
            if (delta == NoHeight)
            {
                q[i]++;   // a delta that would read as the sentinel: 1/8 yalm off instead
                delta = (short)(q[i] - q[i - 1]);
            }
            d[i] = delta;
        }
        w.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(d.AsSpan()));
    }

    private static float[] ReadHeights(BinaryReader r, int width, int height, float none)
    {
        var d = new short[width * height];
        r.BaseStream.ReadExactly(System.Runtime.InteropServices.MemoryMarshal.AsBytes(d.AsSpan()));
        var a = new float[d.Length];
        short prev = NoHeight;
        for (var i = 0; i < d.Length; i++)
        {
            short q;
            if (d[i] == NoHeight)
                q = NoHeight;
            else
                q = i > 0 && prev != NoHeight ? (short)(prev + d[i]) : d[i];
            a[i] = q == NoHeight ? none : q * HeightStep;
            prev = q;
        }
        return a;
    }

    private static byte[] ReadExactly(BinaryReader r, int n)
    {
        var b = r.ReadBytes(n);
        if (b.Length != n)
            throw new EndOfStreamException();
        return b;
    }
}
