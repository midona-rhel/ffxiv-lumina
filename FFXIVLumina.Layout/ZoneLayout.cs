using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Numerics;
using Lumina;
using Lumina.Excel.Sheets;

namespace FFXIVLumina.Layout;

/// <summary>The layout object types the editor reads. Values from FFXIVClientStructs (LayoutEngine InstanceType).</summary>
public enum InstanceType : byte
{
    BgPart = 1,
    Light = 3,
    Vfx = 4,
    SharedGroup = 6,
    HelperObject = 15,
}

/// <summary>
/// The key the game itself uses for a placed object, so a key printed here finds the same object in game. It is the
/// top-level object's id, plus one byte per shared group the object is nested in.
/// </summary>
public readonly record struct LayoutKey(uint InstanceKey, uint SubId)
{
    public ulong Packed => (ulong)InstanceKey << 32 | SubId;
    public override string ToString() => $"{InstanceKey:X8}.{SubId:X8}";

    public static bool TryParse(string s, out LayoutKey key)
    {
        key = default;
        var dot = s.IndexOf('.');
        if (dot < 0 || !uint.TryParse(s.AsSpan(0, dot), System.Globalization.NumberStyles.HexNumber, null, out var i)
            || !uint.TryParse(s.AsSpan(dot + 1), System.Globalization.NumberStyles.HexNumber, null, out var sub))
            return false;
        key = new LayoutKey(i, sub);
        return true;
    }
}

/// <summary>A light's parameters as placed in the layout file.</summary>
public sealed record LightParams(
    int Shape,                // 1 world, 2 point, 3 spot, 4 flat, 5 line, 6 specular
    float Attenuation,
    float RangeRate,
    int PointLightType,       // 0 sphere, 1 hemisphere
    float ConeCoefficient,
    float ConeDegrees,
    string Texture,           // light cookie .tex, or ""
    Vector3 Colour,           // 0..1 per channel
    float Intensity,
    bool Specular,
    bool BgShadow,
    bool CharacterShadow,
    Vector2 FlatSkew)
{
    /// <summary>The colour the light is drawn with: colour times intensity, squared.</summary>
    public Vector3 RenderColour => (Colour * Intensity) * (Colour * Intensity);

    /// <summary>0 linear, 1 quadratic, 2 cubic.</summary>
    public int FalloffType => Attenuation <= 1.2f ? 0 : Attenuation <= 2.2f ? 1 : 2;

    public float FalloffFactor => MathF.Max(RangeRate, 1f);

    /// <summary>How far the light reaches: where its brightness falls to 5/255. <paramref name="fade"/> is 1 at full brightness.</summary>
    public float Range(float fade = 1f)
    {
        if (Shape is 1 or 6)
            return 10000f;
        var c = RenderColour;
        var x = MathF.Max(c.X, MathF.Max(c.Y, c.Z)) * fade / (FalloffFactor * (5f / 255f));
        return FalloffType switch { 1 => MathF.Sqrt(x), 2 => MathF.Cbrt(x), _ => x };
    }
}

/// <summary>One placed object of the zone, with its world transform.</summary>
public sealed class PlacedInstance
{
    public required LayoutKey Key { get; init; }
    public required InstanceType Type { get; init; }
    public required uint FileId { get; init; }        // its own InstanceId in the file that holds it
    public required string Name { get; init; }
    public required Matrix4x4 World { get; init; }
    public Vector3 Position => World.Translation;
    public required string LayerName { get; init; }
    /// <summary>Its layer passes the territory's layer filter and is not a festival layer.</summary>
    public required bool Active { get; init; }
    public required int Depth { get; init; }          // 0 top level, 1.. inside shared groups
    public required string Asset { get; init; }       // .mdl, .avfx or .sgb path; "" otherwise
    public required string SourceFile { get; init; }  // the .lgb or .sgb this record is in
    public int Parent { get; init; } = -1;            // index of the shared group it belongs to
    public List<int> Children { get; } = new();
    public LightParams? Light { get; init; }
}

/// <summary>
/// A territory's layout, read from the game's files the way the game loads it. The level file (.lvb) lists layer
/// groups (.lgb). Each territory switches layers on and off with the level's layer filter, and festival layers are off.
/// Shared groups (.sgb) nest up to four levels deep. The keys follow vnavmesh's file walk, which vnavmesh checks against
/// the running game.
/// </summary>
public sealed class ZoneLayout
{
    public required uint Territory { get; init; }
    public required string Name { get; init; }
    public required string LevelPath { get; init; }
    /// <summary>The level's filter key for this territory, which layer filters test (0: none found).</summary>
    public required uint FilterKey { get; init; }
    public List<PlacedInstance> Instances { get; } = new();
    public List<string> Problems { get; } = new();
    public int Duplicates { get; private set; }
    /// <summary>The level's light clipping boxes (.lcb). Each limits where one light reaches, in the light's own space.</summary>
    public Dictionary<(uint Key, uint Member), (Vector3 Min, Vector3 Max)> LightClips { get; } = new();
    public string LightClipPath { get; private set; } = "";

    /// <summary>A light's clipping box, by its layout key. The box file stores the member ids of nested shared groups with
    /// the outermost in the lowest byte, the reverse of the key, so 00385D0F.09060000 is stored as (00385D0F, 0x609).
    /// Null when the level has none for it.</summary>
    public (Vector3 Min, Vector3 Max)? LightClip(PlacedInstance light) =>
        LightClips.TryGetValue((light.Key.InstanceKey, BinaryPrimitives.ReverseEndianness(light.Key.SubId)), out var box) ? box : null;

    private readonly HashSet<ulong> keys = new();
    private readonly Dictionary<string, LayoutFile?> files = new(StringComparer.Ordinal);

    private static string LevelFile(GameData gd, uint territory)
    {
        var bg = gd.GetExcelSheet<TerritoryType>()?.GetRowOrDefault(territory)?.Bg.ExtractText() ?? "";
        return bg.Length == 0 ? "" : $"bg/{bg}.lvb";
    }

    public static ZoneLayout Load(GameData gd, uint territory)
    {
        var row = gd.GetExcelSheet<TerritoryType>()?.GetRowOrDefault(territory);
        var name = row?.PlaceName.ValueNullable?.Name.ExtractText() ?? "";
        var level = LevelFile(gd, territory);
        var lvb = level.Length == 0 ? null : Read(gd, level);
        var scene = lvb?.Section(LayoutFile.SceneSection) ?? -1;
        var zone = new ZoneLayout
        {
            Territory = territory, Name = name, LevelPath = level,
            FilterKey = lvb != null && scene >= 0 ? FindFilter(lvb, scene, territory) : 0,
        };
        if (lvb == null || scene < 0)
        {
            zone.Problems.Add(level.Length == 0 ? "territory has no level" : $"cannot read {level}");
            return zone;
        }

        var embedded = lvb.I32(scene + 0x00);
        var embeddedCount = lvb.I32(scene + 0x04);
        for (var i = 0; i < embeddedCount; i++)
            zone.AddLayerGroup(gd, lvb, scene + embedded + i * 0x10, level);
        var general = scene + lvb.I32(scene + 0x08);
        zone.LightClipPath = lvb.Str(general + lvb.I32(general + 0x34));
        if (zone.LightClipPath.Length > 0)
            zone.ReadLightClips(gd);
        var resources = lvb.I32(scene + 0x14);
        var resourceCount = lvb.I32(scene + 0x18);
        for (var i = 0; i < resourceCount; i++)
        {
            var path = lvb.Str(scene + resources + lvb.I32(scene + resources + i * 4));
            var lgb = zone.Cached(gd, path);
            var group = lgb?.Section(LayoutFile.LayerGroupSection) ?? -1;
            if (lgb == null || group < 0)
            {
                zone.Problems.Add($"cannot read {path}");
                continue;
            }
            zone.AddLayerGroup(gd, lgb, group, path);
        }
        return zone;
    }

    private void ReadLightClips(GameData gd)
    {
        var data = gd.GetFile(LightClipPath)?.Data;
        if (data == null || data.Length < 0x20 || BitConverter.ToUInt32(data, 0) != 0x3142434C || BitConverter.ToUInt32(data, 0x0C) != 0x3143434C)
        {
            Problems.Add($"cannot read {LightClipPath}");
            return;
        }
        var block = 0x0C;
        var entries = block + 0x08 + BitConverter.ToInt32(data, block + 0x0C);
        var count = BitConverter.ToInt32(data, block + 0x10);
        for (var i = 0; i < count && entries + (i + 1) * 0x20 <= data.Length; i++)
        {
            var e = entries + i * 0x20;
            Vector3 V(int o) => new(BitConverter.ToSingle(data, o), BitConverter.ToSingle(data, o + 4), BitConverter.ToSingle(data, o + 8));
            LightClips[(BitConverter.ToUInt32(data, e), BitConverter.ToUInt32(data, e + 4))] = (V(e + 8), V(e + 0x14));
        }
    }

    /// <summary>The key this territory's layer filters test against. Entry layout from FFXIVClientStructs (FileSceneFilter).</summary>
    private static uint FindFilter(LayoutFile lvb, int scene, uint territory)
    {
        var list = lvb.I32(scene + 0x0C);
        if (list <= 0)
            return 0;
        var at = scene + list;
        var entries = at + lvb.I32(at);
        var count = lvb.I32(at + 4);
        for (var i = 0; i < count; i++)
        {
            var e = entries + i * 0x1C;
            if (lvb.U16(e + 0x10) == territory)
                return lvb.U32(e + 0x04);
        }
        return 0;
    }

    private void AddLayerGroup(GameData gd, LayoutFile f, int group, string source)
    {
        var layers = group + f.I32(group + 0x08);
        var count = f.I32(group + 0x0C);
        for (var i = 0; i < count; i++)
        {
            var layer = layers + f.I32(layers + i * 4);
            var layerName = f.StrAt(layer, layer + 0x04);
            var active = f.U16(layer + 0x18) == 0 && PassesFilter(f, layer, FilterKey);
            AddLayer(gd, f, layer, source, layerName, active, default, Matrix4x4.Identity, 0, -1);
        }
    }

    /// <summary>Whether a layer is on for this territory: its filter either needs the key in its list or needs it absent.</summary>
    private static bool PassesFilter(LayoutFile f, int layer, uint key)
    {
        var o = f.I32(layer + 0x14);
        if (o <= 0)
            return true;
        var filter = layer + o;
        var op = f.I32(filter);
        var list = filter + f.I32(filter + 4);
        var n = f.I32(filter + 8);
        var found = false;
        for (var i = 0; i < n && !found; i++)
            found = f.U32(list + i * 4) == key;
        return op switch { 1 => found, 2 => !found, _ => true };
    }

    private void AddLayer(GameData gd, LayoutFile f, int layer, string source, string layerName, bool active, LayoutKey prefab,
                          Matrix4x4 parentWorld, int depth, int parent)
    {
        var instances = layer + f.I32(layer + 0x08);
        var count = f.I32(layer + 0x0C);
        // A child at nesting depth d puts its own id in byte d of SubId, counted from the top, as vnavmesh does.
        var shift = 32 - 8 * depth;
        for (var i = 0; i < count; i++)
        {
            var at = instances + f.I32(instances + i * 4);
            var type = f.I32(at);
            var fileId = f.U32(at + 4);
            var key = depth == 0 ? new LayoutKey(fileId, 0) : new LayoutKey(prefab.InstanceKey, prefab.SubId | (uint)(fileId << shift));
            if (!keys.Add(key.Packed))
            {
                Duplicates++;
                continue;
            }
            var world = LocalMatrix(f, at + 0x0C) * parentWorld;
            var asset = type switch
            {
                (int)InstanceType.BgPart or (int)InstanceType.SharedGroup or (int)InstanceType.HelperObject or (int)InstanceType.Vfx
                    => f.StrAt(at, at + 0x30),
                _ => "",
            };
            var placed = new PlacedInstance
            {
                Key = key, Type = (InstanceType)type, FileId = fileId, Name = f.StrAt(at, at + 0x08), World = world,
                LayerName = layerName, Active = active, Depth = depth, Asset = asset, SourceFile = source, Parent = parent,
                Light = type == (int)InstanceType.Light ? ReadLight(f, at) : null,
            };
            var index = Instances.Count;
            Instances.Add(placed);
            if (parent >= 0)
                Instances[parent].Children.Add(index);

            // SubId has room for four levels of nesting, one byte each.
            if (type is (int)InstanceType.SharedGroup or (int)InstanceType.HelperObject && depth < 4 && asset.EndsWith(".sgb", StringComparison.Ordinal))
            {
                var sgb = Cached(gd, asset);
                var scene = sgb?.Section(LayoutFile.SceneSection) ?? -1;
                if (sgb == null || scene < 0)
                {
                    Problems.Add($"cannot read {asset}");
                    continue;
                }
                var groups = scene + sgb.I32(scene + 0x00);
                var groupCount = sgb.I32(scene + 0x04);
                for (var g = 0; g < groupCount; g++)
                {
                    var group = groups + g * 0x10;
                    var layers = group + sgb.I32(group + 0x08);
                    var layerCount = sgb.I32(group + 0x0C);
                    for (var l = 0; l < layerCount; l++)
                        AddLayer(gd, sgb, layers + sgb.I32(layers + l * 4), asset, layerName, active, key, world, depth + 1, index);
                }
            }
        }
    }

    /// <summary>The light fields after the instance header. Layout from Lumina (LightInstanceObject) and Physis.</summary>
    private static LightParams ReadLight(LayoutFile f, int at) => new(
        Shape: f.I32(at + 0x30),
        Attenuation: f.F32(at + 0x34),
        RangeRate: f.F32(at + 0x38),
        PointLightType: f.I32(at + 0x3C),
        ConeCoefficient: f.F32(at + 0x40),
        ConeDegrees: f.F32(at + 0x44),
        Texture: f.StrAt(at, at + 0x48),
        Colour: new Vector3(f.Data[at + 0x4C], f.Data[at + 0x4D], f.Data[at + 0x4E]) / 255f,
        Intensity: f.F32(at + 0x50),
        Specular: f.Data[at + 0x58] != 0,
        BgShadow: f.Data[at + 0x59] != 0,
        CharacterShadow: f.Data[at + 0x5A] != 0,
        FlatSkew: new Vector2(f.F32(at + 0x60), f.F32(at + 0x64)));

    /// <summary>An instance's transform: scale, then rotation about x, y and z, then translation, as the plugin places models.</summary>
    private static Matrix4x4 LocalMatrix(LayoutFile f, int t)
    {
        var translation = f.Vec3(t);
        var rotation = f.Vec3(t + 12);
        var scale = f.Vec3(t + 24);
        return Matrix4x4.CreateScale(scale) * Matrix4x4.CreateRotationX(rotation.X) * Matrix4x4.CreateRotationY(rotation.Y)
             * Matrix4x4.CreateRotationZ(rotation.Z) * Matrix4x4.CreateTranslation(translation);
    }

    private LayoutFile? Cached(GameData gd, string path)
    {
        if (!files.TryGetValue(path, out var file))
            files[path] = file = Read(gd, path);
        return file;
    }

    private static LayoutFile? Read(GameData gd, string path)
    {
        try
        {
            var data = gd.GetFile(path)?.Data;
            return data == null || data.Length < 12 ? null : new LayoutFile(data);
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            return null;
        }
    }
}
