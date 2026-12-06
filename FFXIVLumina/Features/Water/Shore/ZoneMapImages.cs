using System;
using System.IO;
using System.IO.Compression;

namespace FFXIVLumina.Features.Water.Shore;

/// <summary>
/// Top-down debug pictures of a <see cref="ZoneMap"/> (RGBA8, one pixel per 2-yalm cell of its window, north = −z at the
/// top), for the Water tab and as PNG files. Worker thread (pure).
/// </summary>
internal static class ZoneMapImages
{
    public enum View { Bodies, Depth, ShoreDistance, Waterline, Steepness, Fetch }

    public static readonly string[] Names =
    [
        "water bodies (blue ocean, green lake, cyan river; grey land, black open space; white waterline)",
        "depth under the water (light 0 to dark 40 yalms, log; purple tint: the bed is distant-view scenery)",
        "distance to shore (bands every 16 yalms, to 256)",
        "waterline (beach green to cliff red)",
        "wall steepness per cell (green flat to red vertical)",
        "fetch toward the chosen direction (black 0, white 2000 yalms or more; yellow: open ocean)",
    ];

    /// <summary>The picture of one product; fetchDirection 0..15 for <see cref="View.Fetch"/>.</summary>
    public static byte[] Render(ZoneMap m, View view, int fetchDirection = 0)
    {
        int W = m.W, H = m.H;
        var rgba = new byte[W * H * 4];
        for (var z = 0; z < H; z++)
        for (var x = 0; x < W; x++)
        {
            var i = z * W + x;
            var f = m.Flags[i];
            var land = (f & ZoneMap.FlagLand) != 0;
            var water = (f & ZoneMap.FlagWater) != 0;
            uint c;
            // land shaded by its height around the water level, the rest dark
            var landShade = land ? (uint)Math.Clamp(90 + (m.Bed[i] - Level(m, i)) * 3, 70, 200) : 0;
            uint Grey(uint v) => v | (v << 8) | (v << 16);
            switch (view)
            {
                case View.Bodies:
                    if (water)
                    {
                        var kind = m.Body[i] == 0 ? BodyKind.None : m.Bodies[m.Body[i] - 1].Kind;
                        c = kind switch { BodyKind.Ocean => 0x2060E0u, BodyKind.Lake => 0x30B040u, BodyKind.River => 0x30D0D0u, _ => 0x808080u };
                    }
                    else if (land)
                        c = Grey(landShade);
                    else if ((f & ZoneMap.FlagVoid) != 0)
                        c = 0x000000;
                    else
                        c = (f & ZoneMap.FlagNear) != 0 ? 0x402040u : 0x181818u;   // near water but neither (a dry hollow)
                    break;
                case View.Depth:
                    if (water)
                    {
                        var depth = m.Bed[i] <= ZoneMap.NoBed + 1 ? 1000f : MathF.Max(Level(m, i) - m.Bed[i], 0);
                        var t = MathF.Min(MathF.Log2(1 + depth) / MathF.Log2(41), 1);
                        c = Ramp(1 - t, 0x081840u, 0x60D0FFu);
                        if ((f & ZoneMap.FlagBackdropBed) != 0)
                            c = Ramp(0.45f, c, 0xA040C0u);
                    }
                    else
                        c = Grey(landShade / 2);
                    break;
                case View.ShoreDistance:
                    if (water)
                    {
                        var d = m.Shore[i];
                        var band = ((int)(d / 16) & 1) == 0 ? 1f : 0.8f;
                        c = Scale(Ramp(MathF.Min(d / 256, 1), 0xF0E060u, 0x2040A0u), band);
                    }
                    else
                        c = Grey(landShade / 2);
                    break;
                case View.Steepness:
                    c = m.Steep[i] > 0 ? Ramp(m.Steep[i] / 255f, 0x30E030u, 0xF02020u)
                        : water ? 0x102040u : Grey(landShade / 2);
                    break;
                case View.Fetch:
                    if (water && m.FW > 0)
                    {
                        int fx = x / ZoneMap.FetchBlock, fz = z / ZoneMap.FetchBlock;
                        var fetch = m.Fetch[fetchDirection * m.FW * m.FH + fz * m.FW + fx];
                        c = fetch >= ZoneMap.FetchOpen ? 0xF0D020u : Grey((uint)(MathF.Min(fetch / 2000, 1) * 255));
                    }
                    else
                        c = land ? 0x402020u : 0x000000;
                    break;
                default:   // Waterline: drawn below
                    c = water ? 0x102040u : Grey(landShade / 2);
                    break;
            }
            Put(rgba, i, c);
        }
        if (view is View.Bodies or View.Waterline)
            DrawSegments(m, rgba, view == View.Bodies);
        return rgba;
    }

    private static float Level(ZoneMap m, int i) => float.IsNaN(m.Level[i]) ? m.Bed[i] : m.Level[i];

    private static void DrawSegments(ZoneMap m, byte[] rgba, bool white)
    {
        float ox = ZoneMap.Origin + m.X0 * ZoneMap.Cell, oz = ZoneMap.Origin + m.Z0 * ZoneMap.Cell;
        for (var s = 0; s < m.SegmentSteep.Length; s++)
        {
            float ax = (m.Segments[4 * s] - ox) / ZoneMap.Cell, az = (m.Segments[4 * s + 1] - oz) / ZoneMap.Cell;
            float bx = (m.Segments[4 * s + 2] - ox) / ZoneMap.Cell, bz = (m.Segments[4 * s + 3] - oz) / ZoneMap.Cell;
            var c = white ? 0xFFFFFFu : Ramp(m.SegmentSteep[s] / 255f, 0x30E030u, 0xF02020u);
            var n = Math.Max(1, (int)MathF.Ceiling(MathF.Max(MathF.Abs(bx - ax), MathF.Abs(bz - az)) * 2));
            for (var k = 0; k <= n; k++)
            {
                var u = (float)k / n;
                int x = (int)(ax + (bx - ax) * u), z = (int)(az + (bz - az) * u);
                if (x >= 0 && z >= 0 && x < m.W && z < m.H)
                    Put(rgba, z * m.W + x, c);
            }
        }
    }

    private static void Put(byte[] rgba, int i, uint c)
    {
        rgba[4 * i] = (byte)(c >> 16);
        rgba[4 * i + 1] = (byte)(c >> 8);
        rgba[4 * i + 2] = (byte)c;
        rgba[4 * i + 3] = 255;
    }

    private static uint Ramp(float t, uint a, uint b)
    {
        t = Math.Clamp(t, 0, 1);
        uint Ch(int s) => (uint)MathF.Round(((a >> s) & 255) * (1 - t) + ((b >> s) & 255) * t);
        return (Ch(16) << 16) | (Ch(8) << 8) | Ch(0);
    }

    private static uint Scale(uint c, float k) =>
        ((uint)(((c >> 16) & 255) * k) << 16) | ((uint)(((c >> 8) & 255) * k) << 8) | (uint)((c & 255) * k);

    // ---- PNG (RGBA8, no filter) ----

    public static void WritePng(string path, byte[] rgba, int width, int height)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        using var file = File.Create(path);
        file.Write([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);
        var header = new byte[13];
        WriteBig(header, 0, (uint)width);
        WriteBig(header, 4, (uint)height);
        header[8] = 8;   // bit depth
        header[9] = 6;   // RGBA
        Chunk(file, "IHDR", header);
        using (var raw = new MemoryStream())
        {
            using (var z = new ZLibStream(raw, CompressionLevel.Fastest, true))
                for (var y = 0; y < height; y++)
                {
                    z.WriteByte(0);
                    z.Write(rgba, y * width * 4, width * 4);
                }
            Chunk(file, "IDAT", raw.ToArray());
        }
        Chunk(file, "IEND", []);
    }

    private static void Chunk(Stream s, string type, byte[] data)
    {
        var len = new byte[4];
        WriteBig(len, 0, (uint)data.Length);
        s.Write(len);
        var t = System.Text.Encoding.ASCII.GetBytes(type);
        s.Write(t);
        s.Write(data);
        var crc = Crc(Crc(0xFFFFFFFF, t), data) ^ 0xFFFFFFFF;
        WriteBig(len, 0, crc);
        s.Write(len);
    }

    private static readonly uint[] CrcTable = BuildCrc();

    private static uint[] BuildCrc()
    {
        var table = new uint[256];
        for (uint n = 0; n < 256; n++)
        {
            var c = n;
            for (var k = 0; k < 8; k++)
                c = (c & 1) != 0 ? 0xEDB88320 ^ (c >> 1) : c >> 1;
            table[n] = c;
        }
        return table;
    }

    private static uint Crc(uint crc, byte[] data)
    {
        foreach (var b in data)
            crc = CrcTable[(crc ^ b) & 0xFF] ^ (crc >> 8);
        return crc;
    }

    private static void WriteBig(byte[] b, int at, uint v)
    {
        b[at] = (byte)(v >> 24);
        b[at + 1] = (byte)(v >> 16);
        b[at + 2] = (byte)(v >> 8);
        b[at + 3] = (byte)v;
    }
}
