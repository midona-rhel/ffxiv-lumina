using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;
using FFXIVLumina.Layout;
using Vortice.Direct3D11;

namespace FFXIVLumina.MapEditor.Viewer;

/// <summary>A placed light as the viewer draws it: its frame, derived range and the shader's per-light constants.</summary>
internal sealed class ViewLight
{
    public required PlacedInstance Instance { get; init; }
    public required LightFixture Fixture { get; init; }
    public LightParams Params => Instance.Light!;
    public required Vector3 Position { get; init; }
    /// <summary>The fix's move from where the layout puts it, in world metres.</summary>
    public Vector3 Moved { get; init; }
    /// <summary>Share of the layout light's energy (1 unless split).</summary>
    public float Energy { get; init; } = 1f;
    /// <summary>Which of the split lights this is, of how many (0 of 1 unless split).</summary>
    public int Part { get; init; }
    public int Parts { get; init; } = 1;
    /// <summary>The light a merge folded this one into; it is not drawn.</summary>
    public string? MergedInto { get; set; }
    /// <summary>The shape it is drawn as: the layout's, or point after a merge turned it into one.</summary>
    public int Shape { get; init; }
    public required Vector3 Right { get; init; }
    public required Vector3 Up { get; init; }
    public required Vector3 Forward { get; init; }
    public required Vector3 Scale { get; init; }
    public Vector3 Segment { get; init; }
    public required float Range { get; init; }
    public float Bound { get; init; }
    public (Vector3 Min, Vector3 Max)? Clip { get; set; }
    /// <summary>Point, spot, flat or line: lights the viewer draws. World and specular lights are listed only.</summary>
    public bool Local => Shape is >= 2 and <= 5;
    public ViewerApp.GpuLight Gpu;

    public Vector3 LocalToWorld(Vector3 v) => Position + v.X * Right + v.Y * Up + v.Z * Forward;

    /// <summary>A point of its clipping box in the world. The box is in the axes the shader gets, which are another light's
    /// when this light took the box of a light merged into it.</summary>
    public Vector3 ClipToWorld(Vector3 v) => Position + v.X * ClipAxis(Gpu.Right) + v.Y * ClipAxis(Gpu.Up) + v.Z * ClipAxis(Gpu.Forward);

    public static Vector3 ClipAxis(Vector4 a) => new(a.X, a.Y, a.Z);
}

internal sealed unsafe partial class ViewerApp
{
    [StructLayout(LayoutKind.Sequential)]
    public struct GpuLight
    {
        public Vector4 PositionRange, ColourExponent, Axis, Params, Right, Up, Forward, Projection, RectScale, ClipMin, ClipMax, Rect;
    }

    private const int MaxLights = 8192;

    private bool Shown(ViewLight l) => l.Fixture.Floating ? showFloating : showAttached;

    private static string ShapeName(int s) => s switch { 1 => "world", 2 => "point", 3 => "spot", 4 => "flat", 5 => "line", 6 => "spec", _ => $"shape{s}" };

    private List<ViewLight> BuildLights()
    {
        var list = new List<ViewLight>();
        foreach (var f in LightFixtures.Find(zone))
        {
            var inst = zone.Instances[f.Light];
            if (!inst.Active)
                continue;
            var p = inst.Light!;
            var w = inst.World;
            var r0 = new Vector3(w.M11, w.M12, w.M13);
            var r1 = new Vector3(w.M21, w.M22, w.M23);
            var r2 = new Vector3(w.M31, w.M32, w.M33);
            var scale = new Vector3(r0.Length(), r1.Length(), r2.Length());
            Vector3 right = Vector3.Normalize(r0), up = Vector3.Normalize(r1), forward = Vector3.Normalize(r2);
            // Usually one light where the layout puts it (or moved); a split light becomes one light per physical source.
            var placements = review.PlacementsOf(TypeKey(inst));
            var change = review.EditOf(TypeKey(inst), PlacedKey(inst));
            var shape = change?.Shape == "point" ? 2 : p.Shape;
            for (var part = 0; part < placements.Count; part++)
            {
                var (o, energy) = placements[part];
                energy *= change?.Energy ?? 1f;
                var parts = placements.Count;
                // Stored offsets are in the light's own units, so a copy placed at another scale moves in proportion.
                var metres = o * scale;
                var moved = metres.X * right + metres.Y * up + metres.Z * forward;
                var position = inst.Position + moved;
                var range = p.Range(energy);
                var clip = zone.LightClip(inst);
                // A moved light keeps the level's clipping box where it was: the box is light-local, so it shifts back by the move.
                if (clip is { } box && o != Vector3.Zero)
                    clip = (box.Min - metres, box.Max - metres);
                var colour = p.RenderColour * energy;
                var gpu = new GpuLight
                {
                    PositionRange = new Vector4(position, range),
                    ColourExponent = new Vector4(colour, p.FalloffType + 1),
                    Params = new Vector4(1f / p.FalloffFactor, 1f, shape, 0),
                    Right = new Vector4(right, 0), Up = new Vector4(up, 0), Forward = new Vector4(forward, 0),
                    RectScale = new Vector4(0, 0, clip != null && shape != 4 ? 1 : 0, 0),
                    ClipMin = new Vector4(clip?.Min ?? Vector3.Zero, 0), ClipMax = new Vector4(clip?.Max ?? Vector3.Zero, 0),
                };
                var bound = range;
                var segment = Vector3.Zero;
                switch (shape)
                {
                    case 3:
                        var cosInner = MathF.Cos(MathF.Min(p.ConeDegrees, 170f) * 0.5f * MathF.PI / 180f);
                        gpu.Axis = new Vector4(forward, MathF.Cos(MathF.Min(p.ConeDegrees + p.ConeCoefficient, 175f) * 0.5f * MathF.PI / 180f));
                        gpu.Params.Y = cosInner;
                        break;
                    case 4:
                    {
                        // Flat: a one-sided soft-edged rectangle, scale x by y.
                        var e = MathF.Max(p.ConeCoefficient / 50f, 1e-4f);
                        var (sa, ca) = MathF.SinCos(p.FlatSkew.X);
                        var (sb, cb) = MathF.SinCos(p.FlatSkew.Y);
                        var dir = new Vector3(ca * sb, -sa, ca * cb);
                        var reach = clip?.Max.Z ?? 10000f;
                        gpu.Projection = new Vector4(dir, 0);
                        gpu.Axis = new Vector4(dir.X * right + dir.Y * up + dir.Z * forward, 0);
                        gpu.RectScale.X = 1f / (2 * e + scale.X);
                        gpu.RectScale.Y = 1f / (2 * e + scale.Y);
                        gpu.Right.W = gpu.Up.W = MathF.Sqrt(scale.X * scale.X + scale.Y * scale.Y) / e;
                        gpu.Forward.W = reach;
                        bound = MathF.Sqrt(MathF.Pow(scale.X / 2 + e, 2) + MathF.Pow(scale.Y / 2 + e, 2)) + MathF.Min(range, reach) / MathF.Max(dir.Z, 0.1f);
                        break;
                    }
                    case 5:
                        // A split line is one short line per physical source, sharing the level line's length.
                        var length = scale.X / parts;
                        segment = right * length;
                        gpu.Axis = new Vector4(segment, 0);
                        gpu.Params.W = length > 0 ? 1f / (length * length) : 0;
                        bound = range + length / 2;
                        break;
                }
                list.Add(new ViewLight
                {
                    Instance = inst, Fixture = f, Position = position, Moved = moved, Right = right, Up = up, Forward = forward, Scale = scale,
                    Segment = segment, Range = range, Bound = bound, Clip = clip, Gpu = gpu, Energy = energy, Part = part, Parts = parts,
                    MergedInto = MergeTarget(change?.Into, inst), Shape = shape,
                });
            }
        }
        // A merged light takes the largest clipping box among the lights folded into it. Otherwise keeping a lamp's
        // light, with its box of a metre or two, would cut off a fill folded into it and leave the room dark.
        var donors = list.Where(m => m.MergedInto != null && m.Clip != null).ToLookup(m => m.MergedInto!);
        foreach (var keep in list.Where(k => k.MergedInto == null && k.Clip != null && k.Shape != 4))
        {
            static float Volume((Vector3 Min, Vector3 Max) b) => (b.Max.X - b.Min.X) * (b.Max.Y - b.Min.Y) * (b.Max.Z - b.Min.Z);
            var largest = donors[keep.Instance.Key.ToString()]
                .Where(m => Vector3.Distance(m.Position, keep.Position) <= MergeReach)
                .MaxBy(m => Volume(m.Clip!.Value));
            if (largest == null || Volume(largest.Clip!.Value) <= Volume(keep.Clip!.Value))
                continue;
            // The kept light takes the folded light's box and its axes, so the box stays exactly where the level puts it.
            // The shader uses these axes only for the box; a flat light, which shapes its light with them, keeps its own.
            var shift = largest.Position - keep.Position;
            var offset = new Vector3(Vector3.Dot(shift, largest.Right), Vector3.Dot(shift, largest.Up), Vector3.Dot(shift, largest.Forward));
            keep.Clip = (largest.Clip!.Value.Min + offset, largest.Clip!.Value.Max + offset);
            keep.Gpu.Right = new Vector4(largest.Right, keep.Gpu.Right.W);
            keep.Gpu.Up = new Vector4(largest.Up, keep.Gpu.Up.W);
            keep.Gpu.Forward = new Vector4(largest.Forward, keep.Gpu.Forward.W);
            keep.Gpu.ClipMin = new Vector4(keep.Clip.Value.Min, 0);
            keep.Gpu.ClipMax = new Vector4(keep.Clip.Value.Max, 0);
        }
        return list;
    }

    /// <summary>A merge within one source names the kept light by its record, so each copy of a group folds into its own copy of it.</summary>
    private string? MergeTarget(string? into, PlacedInstance inst) =>
        into?.Contains(':') != true ? into
            : zone.Instances.FirstOrDefault(k => k.Light != null && k.Parent == inst.Parent && TypeKey(k) == into)?.Key.ToString() ?? into;

    private int UploadLights()
    {
        var mapped = context.Map(lightBuffer, MapMode.WriteDiscard);
        var gpu = new Span<GpuLight>((void*)mapped.DataPointer, MaxLights);
        var count = 0;
        for (var i = 0; i < lights.Count && count < MaxLights; i++)
        {
            var l = lights[i];
            if (!l.Local || l.MergedInto != null || !Shown(l) || !Soloed(i) || !(l.Range > 0.01f))
                continue;
            if (!ScreenRect(l.Position, l.Bound, out var rect))
                continue;
            gpu[count] = l.Gpu;
            gpu[count].Rect = rect;
            if (!applyClips)
            {
                gpu[count].RectScale.Z = 0;
                gpu[count].Forward.W = 10000f;
            }
            count++;
        }
        context.Unmap(lightBuffer, 0);
        return count;
    }

    /// <summary>A sphere on screen as an NDC rectangle; false when it is off screen.</summary>
    private bool ScreenRect(Vector3 center, float radius, out Vector4 rect)
    {
        rect = new Vector4(-1, -1, 1, 1);
        if (Vector3.Distance(center, cameraPos) < radius * 1.75f + Near)
            return true;
        var min = new Vector2(float.MaxValue);
        var max = new Vector2(float.MinValue);
        for (var i = 0; i < 8; i++)
        {
            var corner = center + new Vector3((i & 1) == 0 ? -radius : radius, (i & 2) == 0 ? -radius : radius, (i & 4) == 0 ? -radius : radius);
            var clip = Vector4.Transform(new Vector4(corner, 1), viewProj);
            if (clip.W <= Near)
                return true;
            var ndc = new Vector2(clip.X, clip.Y) / clip.W;
            min = Vector2.Min(min, ndc);
            max = Vector2.Max(max, ndc);
        }
        if (max.X < -1 || max.Y < -1 || min.X > 1 || min.Y > 1)
            return false;
        min = Vector2.Max(min, new Vector2(-1));
        max = Vector2.Min(max, new Vector2(1));
        rect = new Vector4(min.X, min.Y, max.X, max.Y);
        return true;
    }

    private void Focus(int i, float distance) => cameraPos = lights[i].Position - Forward() * distance;

    private static string V(Vector3 v) => $"({v.X:0.###}, {v.Y:0.###}, {v.Z:0.###})";

    /// <summary>One light in text: its data, derived values, clipping box, fixture and the lights stacked on it.</summary>
    private string Describe(int i)
    {
        var l = lights[i];
        var p = l.Params;
        var sb = new StringBuilder();
        sb.AppendLine($"light {l.Instance.Key} {ShapeName(p.Shape)}{(p.Shape == 2 && p.PointLightType == 1 ? " (hemisphere)" : "")}, {l.Fixture.Placement}");
        sb.AppendLine($"layer '{l.Instance.LayerName}' in {Path.GetFileName(l.Instance.SourceFile)}, depth {l.Instance.Depth}");
        if (l.MergedInto != null)
            sb.AppendLine($"merged into {l.MergedInto}: not drawn, that light carries its energy");
        if (l.Shape != l.Params.Shape)
            sb.AppendLine($"drawn as a {ShapeName(l.Shape)} light (layout: {ShapeName(l.Params.Shape)})");
        if (l.Energy != 1f && l.Parts == 1)
            sb.AppendLine($"energy x{l.Energy:0.##} of the layout light");
        if (l.Parts > 1)
            sb.AppendLine($"split: light {l.Part + 1} of {l.Parts}, each with {l.Energy:0.##} of the layout light's energy");
        if (l.Moved != Vector3.Zero)
            sb.AppendLine($"moved by the fix: {V(l.Moved)} m in world axes, from {V(l.Instance.Position)}");
        sb.AppendLine($"at {V(l.Position)}, right {V(l.Right)}, up {V(l.Up)}, forward {V(l.Forward)}, scale {V(l.Scale)}");
        sb.AppendLine($"colour {V(p.Colour)} x {p.Intensity:0.###}, render colour {V(p.RenderColour)}");
        sb.AppendLine($"range {l.Range:0.###} m, {(p.FalloffType == 0 ? "linear" : p.FalloffType == 1 ? "quadratic" : "cubic")} falloff, factor {p.FalloffFactor:0.###}");
        if (p.Shape == 3)
            sb.AppendLine($"cone {p.ConeDegrees:0.#} deg, soft edge {p.ConeCoefficient:0.#} deg");
        if (p.Shape == 4)
            sb.AppendLine($"flat {l.Scale.X:0.##} x {l.Scale.Y:0.##} m, edge {MathF.Max(p.ConeCoefficient / 50f, 1e-4f):0.###} m, skew {p.FlatSkew.X:0.###}, {p.FlatSkew.Y:0.###}");
        if (p.Shape == 5)
            sb.AppendLine($"line {l.Scale.X:0.##} m long along its x axis");
        sb.AppendLine(l.Clip is { } c ? $"clipping box (light-local m) min {V(c.Min)} max {V(c.Max)}"
                                      : l.Instance.Depth > 1 ? "clipping box: not matched for lights this deep" : "clipping box: none");
        sb.AppendLine($"shadows bg {p.BgShadow}, character {p.CharacterShadow}; specular {p.Specular}{(p.Texture.Length > 0 ? $"; cookie {p.Texture}" : "")}");
        if (p.Intensity == 0)
            sb.AppendLine("file intensity 0: the colour comes from time-of-day data at runtime (not modelled here)");
        if (l.Fixture.Group >= 0)
        {
            var g = zone.Instances[l.Fixture.Group];
            sb.AppendLine($"group {g.Key} {g.Asset}");
            foreach (var m in l.Fixture.Meshes.Concat(l.Fixture.Effects))
                sb.AppendLine($"  {MemberText(l, zone.Instances[m])}");
        }
        var stacked = Enumerable.Range(0, lights.Count).Where(j => j != i && Vector3.Distance(lights[j].Position, l.Position) < 0.5f).ToList();
        if (stacked.Count > 0)
            sb.AppendLine($"{stacked.Count} other lights within 0.5 m: " + string.Join(", ", stacked.Select(j => $"{lights[j].Instance.Key} {ShapeName(lights[j].Params.Shape)} {Vector3.Distance(lights[j].Position, l.Position):0.##} m")));
        return sb.ToString().TrimEnd();
    }

    private string MemberText(ViewLight l, PlacedInstance m)
    {
        if (m.Type == InstanceType.BgPart && scene.WorldBounds(m.Asset, m.World) is { } b)
        {
            var closest = Vector3.Clamp(l.Position, b.Min, b.Max);
            var inside = closest == l.Position;
            var centre = (b.Min + b.Max) / 2;
            return $"mesh {m.Asset}: light {(inside ? "inside its bounds" : $"{Vector3.Distance(closest, l.Position):0.##} m outside its bounds")}, "
                   + $"bounds {V(b.Min)}..{V(b.Max)}, light minus bounds centre {V(l.Position - centre)}";
        }
        return $"{(m.Type == InstanceType.Vfx ? "effect" : m.Type.ToString())} {m.Asset} at {V(m.Position)}, {Vector3.Distance(m.Position, l.Position):0.##} m from the light";
    }
}
