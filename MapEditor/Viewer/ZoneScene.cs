using System;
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

    // The material constant g_AlphaThreshold.
    private const uint AlphaThresholdId = 0x29AC0223;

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
                for (var v = 0; v < verts.Length; v++)
                {
                    var src = mesh.Vertices[v];
                    var p = src.Position ?? Vector4.Zero;
                    var uv = src.UV ?? Vector4.Zero;
                    verts[v] = new Vertex { Position = new Vector3(p.X, p.Y, p.Z), Normal = src.Normal ?? Vector3.UnitY, Uv = new Vector2(uv.X, uv.Y) };
                    bmin = Vector3.Min(bmin, verts[v].Position);
                    bmax = Vector3.Max(bmax, verts[v].Position);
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
                }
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
