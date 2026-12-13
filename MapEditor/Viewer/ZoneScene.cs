using System;
using System.IO;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using FFXIVLumina.Layout;
using Lumina;
using Lumina.Data.Files;
using Lumina.Models.Models;
using Vortice.Direct3D11;
using Vortice.DXGI;
using LuminaTexture = Lumina.Models.Materials.Texture;

namespace FFXIVLumina.MapEditor.Viewer;

/// <summary>
/// A zone's static scenery on the GPU, from the game's files: every active BG part and the terrain plates, LOD 0 main
/// meshes with their material's diffuse texture, drawn instanced (one instance per placement).
/// </summary>
internal sealed class ZoneScene : IDisposable
{
    [StructLayout(LayoutKind.Sequential)]
    public struct Vertex
    {
        public Vector3 Position, Normal;
        public Vector2 Uv;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct Instance
    {
        public Vector3 Row0, Row1, Row2, Row3;
    }

    public sealed class Part
    {
        public required ID3D11Buffer Vertices { get; init; }
        public required ID3D11Buffer Indices { get; init; }
        public required uint IndexCount { get; init; }
        public required ID3D11ShaderResourceView Texture { get; init; }
        public required float AlphaThreshold { get; init; }
    }

    public sealed class ModelGroup
    {
        public required string Path { get; init; }
        public List<Part> Parts { get; } = new();
        public uint FirstInstance { get; set; }
        public uint InstanceCount { get; set; }
    }

    // The material constants g_AlphaThreshold and g_EmissiveColor.
    private const uint AlphaThresholdId = 0x29AC0223, EmissiveColorId = 0x38A64362;
    private const float MinEmissive = 0.02f;

    /// <summary>The pieces of each model whose material glows (non-zero emissive colour): box and triangles in model space, with that colour.</summary>
    public Dictionary<string, List<(Vector3 Min, Vector3 Max, Vector3[] Triangles, Vector3 Emissive, string Material)>> GlowParts { get; } = new(StringComparer.Ordinal);

    public List<ModelGroup> Groups { get; } = new();
    public ID3D11Buffer? InstanceBuffer { get; private set; }
    public required ID3D11ShaderResourceView White { get; init; }
    public Vector3 Min { get; private set; } = new(float.MaxValue);
    public Vector3 Max { get; private set; } = new(float.MinValue);
    public int Triangles { get; private set; }
    public List<string> Failed { get; } = new();
    /// <summary>Model-space bounds of each loaded model's main meshes.</summary>
    public Dictionary<string, (Vector3 Min, Vector3 Max)> ModelBounds { get; } = new(StringComparer.Ordinal);

    /// <summary>World-space bounds of a placed model, or null when it was not loaded.</summary>
    public (Vector3 Min, Vector3 Max)? WorldBounds(string model, Matrix4x4 world)
    {
        if (!ModelBounds.TryGetValue(model, out var b))
            return null;
        var min = new Vector3(float.MaxValue);
        var max = new Vector3(float.MinValue);
        for (var i = 0; i < 8; i++)
        {
            var c = Vector3.Transform(new Vector3((i & 1) == 0 ? b.Min.X : b.Max.X, (i & 2) == 0 ? b.Min.Y : b.Max.Y, (i & 4) == 0 ? b.Min.Z : b.Max.Z), world);
            min = Vector3.Min(min, c);
            max = Vector3.Max(max, c);
        }
        return (min, max);
    }

    private readonly List<IDisposable> owned = new();

    public static ZoneScene Load(ID3D11Device device, GameData gd, ZoneLayout zone, Action<string> log)
    {
        var sw = Stopwatch.StartNew();
        var white = CreateTexture(device, 1, 1, Format.R8G8B8A8_UNorm, [0xFF, 0xFF, 0xFF, 0xFF], 4);
        var scene = new ZoneScene { White = white };
        scene.owned.Add(white);

        var placements = new Dictionary<string, List<Matrix4x4>>(StringComparer.Ordinal);
        void Place(string path, Matrix4x4 world)
        {
            if (!placements.TryGetValue(path, out var list))
                placements[path] = list = new List<Matrix4x4>();
            list.Add(world);
        }
        foreach (var i in zone.Instances)
            if (i.Active && i.Type == InstanceType.BgPart && i.Asset.EndsWith(".mdl", StringComparison.Ordinal))
                Place(i.Asset, i.World);
        var li = zone.LevelPath.IndexOf("/level/", StringComparison.Ordinal);
        if (li > 0)
        {
            var root = zone.LevelPath[..li];
            try
            {
                var tera = gd.GetFile<TeraFile>($"{root}/bgplate/terrain.tera");
                if (tera != null)
                    for (var p = 0; p < tera.PlateCount; p++)
                    {
                        var at = tera.GetPlatePosition(p);
                        Place($"{root}/bgplate/{p:D4}.mdl", Matrix4x4.CreateTranslation(at.X, 0, at.Y));
                    }
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                scene.Failed.Add($"terrain: {e.Message}");
            }
        }

        var textures = new Dictionary<string, ID3D11ShaderResourceView>(StringComparer.Ordinal);
        var masks = new Dictionary<string, GlowGrid?>(StringComparer.Ordinal);
        var instances = new List<Instance>();
        var n = 0;
        foreach (var (path, worlds) in placements)
        {
            if (++n % 200 == 0)
                log($"  models {n}/{placements.Count} ({sw.ElapsedMilliseconds / 1000.0:0.0} s)");
            Model model;
            try
            {
                model = new Model(gd, path, Model.ModelLod.High);
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                scene.Failed.Add($"{path}: {e.Message}");
                continue;
            }
            var group = new ModelGroup { Path = path };
            var bmin = new Vector3(float.MaxValue);
            var bmax = new Vector3(float.MinValue);
            foreach (var mesh in model.Meshes)
            {
                if (!mesh.Types.Contains(Mesh.MeshType.Main) || mesh.Vertices.Length == 0 || mesh.Indices.Length == 0)
                    continue;
                var verts = new Vertex[mesh.Vertices.Length];
                var mmin = new Vector3(float.MaxValue);
                var mmax = new Vector3(float.MinValue);
                for (var v = 0; v < verts.Length; v++)
                {
                    var src = mesh.Vertices[v];
                    var p = src.Position ?? Vector4.Zero;
                    var uv = src.UV ?? Vector4.Zero;
                    verts[v] = new Vertex { Position = new Vector3(p.X, p.Y, p.Z), Normal = src.Normal ?? Vector3.UnitY, Uv = new Vector2(uv.X, uv.Y) };
                    mmin = Vector3.Min(mmin, verts[v].Position);
                    mmax = Vector3.Max(mmax, verts[v].Position);
                }
                var texture = white;
                var threshold = 0f;
                var material = mesh.Material;
                if (material != null)
                {
                    var diffuse = material.Textures?.FirstOrDefault(t => t.TextureUsageSimple == LuminaTexture.Usage.Diffuse);
                    if (diffuse != null && !string.IsNullOrEmpty(diffuse.TexturePath))
                    {
                        if (!textures.TryGetValue(diffuse.TexturePath, out var srv))
                        {
                            srv = LoadTexture(device, gd, diffuse.TexturePath, scene.Failed);
                            textures[diffuse.TexturePath] = srv ?? white;
                            if (srv != null)
                                scene.owned.Add(srv);
                        }
                        texture = textures[diffuse.TexturePath];
                    }
                    threshold = AlphaThreshold(material.File);
                    if (Emissive(material.File) is { } glow)
                    {
                        if (!scene.GlowParts.TryGetValue(path, out var list))
                            scene.GlowParts[path] = list = new();
                        // One box per connected piece: a lantern glass each, not one box over every lantern of the mesh.
                        // Only where it glows: the game gives off specular-map alpha × albedo² × g_EmissiveColor
                        // (bg.shpk), so a wall with painted-in windows glows at its windows.
                        var (gv, gi) = GlowingTriangles(verts, mesh.Indices, GlowMask(gd, material, masks));
                        foreach (var (pmin, pmax, tris) in Pieces(gv, gi))
                            list.Add((pmin, pmax, tris, glow, Path.GetFileNameWithoutExtension(material.MaterialPath)));
                    }
                }
                bmin = Vector3.Min(bmin, mmin);
                bmax = Vector3.Max(bmax, mmax);
                var vb = device.CreateBuffer(verts.AsSpan(), BindFlags.VertexBuffer);
                var ib = device.CreateBuffer(mesh.Indices.AsSpan(), BindFlags.IndexBuffer);
                scene.owned.Add(vb);
                scene.owned.Add(ib);
                group.Parts.Add(new Part { Vertices = vb, Indices = ib, IndexCount = (uint)mesh.Indices.Length, Texture = texture, AlphaThreshold = threshold });
                scene.Triangles += mesh.Indices.Length / 3 * worlds.Count;
            }
            if (group.Parts.Count == 0)
                continue;
            scene.ModelBounds[path] = (bmin, bmax);
            group.FirstInstance = (uint)instances.Count;
            group.InstanceCount = (uint)worlds.Count;
            foreach (var w in worlds)
            {
                instances.Add(new Instance
                {
                    Row0 = new Vector3(w.M11, w.M12, w.M13), Row1 = new Vector3(w.M21, w.M22, w.M23),
                    Row2 = new Vector3(w.M31, w.M32, w.M33), Row3 = w.Translation,
                });
                scene.Min = Vector3.Min(scene.Min, w.Translation);
                scene.Max = Vector3.Max(scene.Max, w.Translation);
            }
            scene.Groups.Add(group);
        }
        if (instances.Count > 0)
        {
            scene.InstanceBuffer = device.CreateBuffer(CollectionsMarshal.AsSpan(instances), BindFlags.VertexBuffer);
            scene.owned.Add(scene.InstanceBuffer);
        }
        log($"  scene: {placements.Count} models, {instances.Count} placements, {textures.Count} textures, "
            + $"{scene.Triangles / 1e6:0.0} M triangles, {scene.Failed.Count} failures, {sw.ElapsedMilliseconds / 1000.0:0.0} s");
        return scene;
    }

    /// <summary>
    /// The connected pieces of a mesh, each with its box and triangles (model space, three corners each): triangles join
    /// their vertices, vertices at one spot (seams) are one, and pieces whose boxes touch (panes of one lamp) join too.
    /// </summary>
    private static List<(Vector3 Min, Vector3 Max, Vector3[] Triangles)> Pieces(Vertex[] verts, int[] indices)
    {
        var parent = new int[verts.Length];
        for (var i = 0; i < parent.Length; i++)
            parent[i] = i;
        int Root(int i)
        {
            while (parent[i] != i)
                i = parent[i] = parent[parent[i]];
            return i;
        }
        void Join(int a, int b) => parent[Root(a)] = Root(b);
        var at = new Dictionary<(int, int, int), int>();
        for (var v = 0; v < verts.Length; v++)
        {
            var p = verts[v].Position;
            var cell = ((int)MathF.Round(p.X * 1000), (int)MathF.Round(p.Y * 1000), (int)MathF.Round(p.Z * 1000));
            if (at.TryGetValue(cell, out var w))
                Join(v, w);
            else
                at[cell] = v;
        }
        for (var t = 0; t + 2 < indices.Length; t += 3)
        {
            Join(indices[t], indices[t + 1]);
            Join(indices[t], indices[t + 2]);
        }
        var pieces = new Dictionary<int, (Vector3 Min, Vector3 Max, List<Vector3> Tris)>();
        for (var t = 0; t + 2 < indices.Length; t += 3)
        {
            var r = Root(indices[t]);
            if (!pieces.TryGetValue(r, out var piece))
                pieces[r] = piece = (new Vector3(float.MaxValue), new Vector3(float.MinValue), new List<Vector3>());
            for (var k = 0; k < 3; k++)
            {
                var p = verts[indices[t + k]].Position;
                piece.Tris.Add(p);
                piece.Min = Vector3.Min(piece.Min, p);
                piece.Max = Vector3.Max(piece.Max, p);
            }
            pieces[r] = piece;
        }
        var list = pieces.Values.ToList();
        const float touch = 0.05f;
        bool Touch((Vector3 Min, Vector3 Max, List<Vector3>) x, (Vector3 Min, Vector3 Max, List<Vector3>) y) =>
            x.Min.X - touch <= y.Max.X && y.Min.X - touch <= x.Max.X && x.Min.Y - touch <= y.Max.Y && y.Min.Y - touch <= x.Max.Y
            && x.Min.Z - touch <= y.Max.Z && y.Min.Z - touch <= x.Max.Z;
        for (var changed = true; changed && list.Count > 1;)
        {
            changed = false;
            for (var x = 0; x < list.Count; x++)
                for (var y = list.Count - 1; y > x; y--)
                    if (Touch(list[x], list[y]))
                    {
                        list[x].Tris.AddRange(list[y].Tris);
                        list[x] = (Vector3.Min(list[x].Min, list[y].Min), Vector3.Max(list[x].Max, list[y].Max), list[x].Tris);
                        list.RemoveAt(y);
                        changed = true;
                    }
        }
        return list.Select(x => (x.Min, x.Max, x.Tris.ToArray())).ToList();
    }

    /// <summary>Which blocks of a glowing material's maps give off light (GlowBlock × GlowBlock texels each).</summary>
    private sealed class GlowGrid(int width, int height, bool[] lit)
    {
        public readonly int Width = width, Height = height;
        public readonly bool[] Lit = lit;
        private readonly int[] sums = Prefix(width, height, lit);

        // A summed-area table answers whether every block under a triangle has the same state.
        private static int[] Prefix(int w, int h, bool[] mask)
        {
            var result = new int[(w + 1) * (h + 1)];
            for (int y = 0; y < h; y++)
            {
                int row = 0;
                for (int x = 0; x < w; x++)
                {
                    if (mask[y * w + x])
                        row++;
                    int i = y * (w + 1) + x + 1;
                    result[i + w + 1] = result[i] + row;
                }
            }
            return result;
        }

        // If an interval crosses a wrap, include that entire axis. Mixed boxes still use the original sampling.
        public bool? Uniform(Vector2 a, Vector2 b, Vector2 c)
        {
            if (sums[^1] == 0 || sums[^1] == Lit.Length)
                return sums[^1] != 0;
            static (int, int) Interval(float lo, float hi, int n)
            {
                float tile = MathF.Floor(lo);
                if (MathF.Floor(hi) != tile)
                    return (0, n);
                return (Math.Clamp((int)((lo - tile) * n), 0, n - 1),
                        Math.Clamp((int)((hi - tile) * n), 0, n - 1) + 1);
            }
            var min = Vector2.Min(a, Vector2.Min(b, c));
            var max = Vector2.Max(a, Vector2.Max(b, c));
            var (x0, x1) = Interval(min.X, max.X, Width);
            var (y0, y1) = Interval(min.Y, max.Y, Height);
            int i = y0 * (Width + 1), j = y1 * (Width + 1);
            int n = sums[j + x1] - sums[j + x0] - sums[i + x1] + sums[i + x0];
            return n == 0 ? false : n == (x1 - x0) * (y1 - y0) ? true : null;
        }
    }
    private const int GlowBlock = 8;

    /// <summary>
    /// Where a glowing material lights up: specular alpha × albedo², against a tenth of its brightest texel. Null when the
    /// maps cannot be read: then all of it counts, as before.
    /// </summary>
    private static GlowGrid? GlowMask(GameData gd, Lumina.Models.Materials.Material material, Dictionary<string, GlowGrid?> cache)
    {
        var spec = material.Textures?.FirstOrDefault(t => t.TextureUsageSimple == LuminaTexture.Usage.Specular)?.TexturePath;
        var diff = material.Textures?.FirstOrDefault(t => t.TextureUsageSimple == LuminaTexture.Usage.Diffuse)?.TexturePath;
        if (string.IsNullOrEmpty(spec))
            return null;
        var key = spec + "|" + diff;
        if (cache.TryGetValue(key, out var hit))
            return hit;
        GlowGrid? grid = null;
        try
        {
            var s = gd.GetFile<TexFile>(spec);
            var d = string.IsNullOrEmpty(diff) ? null : gd.GetFile<TexFile>(diff);
            if (s != null)
            {
                int w = s.Header.Width, h = s.Header.Height, dw = d?.Header.Width ?? 1, dh = d?.Header.Height ?? 1;
                byte[] sp = s.ImageData, dp = d?.ImageData ?? [255, 255, 255, 255];
                int bw = (w + GlowBlock - 1) / GlowBlock, bh = (h + GlowBlock - 1) / GlowBlock;
                var peak = new float[bw * bh];
                var max = 0f;
                for (var y = 0; y < h; y++)
                    for (var x = 0; x < w; x++)
                    {
                        var at = ((long)y * dh / h * dw + (long)x * dw / w) * 4;
                        float b = dp[at] / 255f, g = dp[at + 1] / 255f, r = dp[at + 2] / 255f;
                        var v = sp[(y * w + x) * 4 + 3] / 255f * (r * r + g * g + b * b) / 3f;
                        int block = y / GlowBlock * bw + x / GlowBlock;
                        peak[block] = MathF.Max(peak[block], v);
                        max = MathF.Max(max, v);
                    }
                var cut = MathF.Max(0.1f * max, 1e-3f);
                var lit = new bool[peak.Length];
                for (int i = 0; i < peak.Length; i++)
                    lit[i] = peak[i] >= cut;
                grid = new GlowGrid(bw, bh, lit);
            }
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
        }
        cache[key] = grid;
        return grid;
    }

    /// <summary>
    /// The parts of a mesh's triangles that glow by the mask. A big triangle (a whole facade) is cut until each piece covers
    /// about one block of the mask, and only the lit pieces are kept.
    /// </summary>
    private static (Vertex[] Vertices, int[] Indices) GlowingTriangles(Vertex[] verts, ushort[] indices, GlowGrid? mask)
    {
        if (mask == null)
            return (verts, indices.Select(i => (int)i).ToArray());
        var outV = new List<Vertex>();
        bool Lit(Vector2 uv)
        {
            var x = Math.Min((int)((uv.X - MathF.Floor(uv.X)) * mask.Width), mask.Width - 1);
            var y = Math.Min((int)((uv.Y - MathF.Floor(uv.Y)) * mask.Height), mask.Height - 1);
            return mask.Lit[y * mask.Width + x];
        }
        float Blocks(Vector2 d) => MathF.Max(MathF.Abs(d.X * mask.Width), MathF.Abs(d.Y * mask.Height));
        static Vertex Mid(Vertex a, Vertex b) => new() { Position = (a.Position + b.Position) / 2, Normal = a.Normal, Uv = (a.Uv + b.Uv) / 2 };
        void Cut(Vertex a, Vertex b, Vertex c, int depth)
        {
            if (depth == 0 || MathF.Max(MathF.Max(Blocks(a.Uv - b.Uv), Blocks(b.Uv - c.Uv)), Blocks(c.Uv - a.Uv)) <= 1)
            {
                if (Lit(a.Uv) || Lit(b.Uv) || Lit(c.Uv) || Lit((a.Uv + b.Uv + c.Uv) / 3))
                    outV.AddRange([a, b, c]);
                return;
            }
            // Keep the entire triangle when all its blocks glow, or skip it when none do.
            if (mask.Uniform(a.Uv, b.Uv, c.Uv) is { } uniform)
            {
                if (uniform)
                    outV.AddRange([a, b, c]);
                return;
            }
            Vertex ab = Mid(a, b), bc = Mid(b, c), ca = Mid(c, a);
            Cut(a, ab, ca, depth - 1);
            Cut(ab, b, bc, depth - 1);
            Cut(ca, bc, c, depth - 1);
            Cut(ab, bc, ca, depth - 1);
        }
        for (var t = 0; t + 2 < indices.Length; t += 3)
            Cut(verts[indices[t]], verts[indices[t + 1]], verts[indices[t + 2]], 8);
        return (outV.ToArray(), Enumerable.Range(0, outV.Count).ToArray());
    }

    private static Vector3? Emissive(Lumina.Data.Files.MtrlFile? file)
    {
        if (file == null)
            return null;
        foreach (var c in file.Constants)
            if (c.ConstantId == EmissiveColorId && c.ValueSize >= 12)
            {
                var at = c.ValueOffset / 4;
                var e = new Vector3(file.ShaderValues[at], file.ShaderValues[at + 1], file.ShaderValues[at + 2]);
                // Near black is not a light: a leaf canopy has 0.01, the faintest lit glass 0.04.
                return MathF.Max(MathF.Max(e.X, e.Y), e.Z) >= MinEmissive ? e : null;
            }
        return null;
    }

    private static float AlphaThreshold(MtrlFile? file)
    {
        if (file?.Constants == null || file.ShaderValues == null)
            return 0f;
        foreach (var c in file.Constants)
            if (c.ConstantId == AlphaThresholdId && c.ValueSize >= 4 && c.ValueOffset / 4 < file.ShaderValues.Length)
                return file.ShaderValues[c.ValueOffset / 4];
        return 0f;
    }

    /// <summary>A 2D .tex as an sRGB shader resource: block-compressed formats are uploaded as they are, with their
    /// mips; anything else is decoded to BGRA8 (top mip only).</summary>
    public static unsafe ID3D11ShaderResourceView? LoadTexture(ID3D11Device device, GameData gd, string path, List<string>? failed, bool srgb = true)
    {
        TexFile? tex;
        try
        {
            tex = gd.GetFile<TexFile>(path);
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            failed?.Add($"{path}: {e.Message}");
            return null;
        }
        if (tex == null)
        {
            failed?.Add($"{path}: missing");
            return null;
        }
        var h = tex.Header;
        if (h.Depth > 1 || h.ArraySize > 1 || h.Width == 0 || h.Height == 0)
            return null;
        (Format Format, int BlockBytes)? block = h.Format switch
        {
            TexFile.TextureFormat.BC1 => (srgb ? Format.BC1_UNorm_SRgb : Format.BC1_UNorm, 8),
            TexFile.TextureFormat.BC2 => (srgb ? Format.BC2_UNorm_SRgb : Format.BC2_UNorm, 16),
            TexFile.TextureFormat.BC3 => (srgb ? Format.BC3_UNorm_SRgb : Format.BC3_UNorm, 16),
            TexFile.TextureFormat.BC4 => (Format.BC4_UNorm, 8),
            TexFile.TextureFormat.BC5 => (Format.BC5_UNorm, 16),
            TexFile.TextureFormat.BC7 => (srgb ? Format.BC7_UNorm_SRgb : Format.BC7_UNorm, 16),
            _ => null,
        };
        if (block == null)
        {
            var image = tex.ImageData;
            return CreateTexture(device, h.Width, h.Height, srgb ? Format.B8G8R8A8_UNorm_SRgb : Format.B8G8R8A8_UNorm, image, h.Width * 4);
        }
        var data = tex.Data;
        var mips = Math.Max(1, h.MipCount);
        var subresources = new List<SubresourceData>();
        int offset = tex.HeaderLength, w = h.Width, ht = h.Height;
        fixed (byte* p = data)
        {
            for (var m = 0; m < mips; m++)
            {
                var pitch = Math.Max(1, (w + 3) / 4) * block.Value.BlockBytes;
                var size = pitch * Math.Max(1, (ht + 3) / 4);
                if (offset + size > data.Length)
                    break;
                subresources.Add(new SubresourceData((nint)(p + offset), (uint)pitch, (uint)size));
                offset += size;
                w = Math.Max(1, w / 2);
                ht = Math.Max(1, ht / 2);
            }
            if (subresources.Count == 0)
                return null;
            var desc = new Texture2DDescription(block.Value.Format, h.Width, h.Height, 1, (uint)subresources.Count, BindFlags.ShaderResource);
            using var texture = device.CreateTexture2D(desc, subresources.ToArray());
            return device.CreateShaderResourceView(texture);
        }
    }

    public static unsafe ID3D11ShaderResourceView CreateTexture(ID3D11Device device, int width, int height, Format format, byte[] pixels, int pitch)
    {
        fixed (byte* p = pixels)
        {
            var desc = new Texture2DDescription(format, (uint)width, (uint)height, 1, 1, BindFlags.ShaderResource);
            using var texture = device.CreateTexture2D(desc, [new SubresourceData((nint)p, (uint)pitch, (uint)(pitch * height))]);
            return device.CreateShaderResourceView(texture);
        }
    }

    public void Dispose()
    {
        foreach (var o in owned)
            o.Dispose();
        owned.Clear();
    }
}
