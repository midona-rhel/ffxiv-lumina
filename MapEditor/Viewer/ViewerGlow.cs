using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text;
using FFXIVLumina.Layout;
using Hexa.NET.ImGui;

namespace FFXIVLumina.MapEditor.Viewer;

/// <summary>A connected piece of a placed mesh whose material glows: box and triangles in world space.</summary>
internal readonly record struct Glow(Vector3 Min, Vector3 Max, Vector3[] Triangles, Vector3 Emissive, string Material, PlacedInstance Part, bool Lamp);

/// <summary>Where a light sits against a glowing piece: enclosed by it, or how far from its glowing surface, and the nearest point of it.</summary>
internal readonly record struct GlowReach(Glow Glow, bool Enclosed, float Surface, Vector3 Nearest)
{
    /// <summary>0 when the light is enclosed by the piece, else the distance to its glowing surface.</summary>
    public float Distance => Enclosed ? 0f : Surface;
}

/// <summary>
/// What could physically give off a light: connected pieces of meshes with a glowing material (the game's own emissive
/// colour) and placed effects. A light is on a piece when the piece encloses it (lantern glass, a crystal) or it is
/// within a few centimetres of its glowing surface; distance is to the surface, not to a box around it, so a glowing
/// sail or facade only counts where it actually glows.
/// </summary>
internal sealed partial class ViewerApp
{
    private const float GlowRadius = 3f;
    /// <summary>
    /// Pieces this small and this thick are lamps: a light snaps into their middle and counts as on the lamp anywhere in
    /// its box. A thinner piece is a pane of a window or wall, however small: a light snaps onto its nearest point.
    /// </summary>
    private const float LampSize = 1.5f, LampDepth = 0.1f;
    private List<Glow> glows = new();
    private List<PlacedInstance> effects = new();

    private void BuildGlows()
    {
        glows = new List<Glow>();
        foreach (var part in zone.Instances.Where(i => i.Active && i.Type == InstanceType.BgPart))
        {
            if (!scene.GlowParts.TryGetValue(part.Asset, out var list))
                continue;
            foreach (var (_, _, tris, emissive, material) in list)
            {
                var world = new Vector3[tris.Length];
                var a = new Vector3(float.MaxValue);
                var b = new Vector3(float.MinValue);
                for (var k = 0; k < tris.Length; k++)
                {
                    world[k] = Vector3.Transform(tris[k], part.World);
                    a = Vector3.Min(a, world[k]);
                    b = Vector3.Max(b, world[k]);
                }
                glows.Add(new Glow(a, b, world, emissive, material, part, IsLamp(a, b, world)));
            }
        }
        effects = zone.Instances.Where(i => i.Active && i.Type == InstanceType.Vfx).ToList();
        reachCache.Clear();
    }

    private static float BoxDistance(Vector3 p, Vector3 min, Vector3 max) => Vector3.Distance(Vector3.Clamp(p, min, max), p);

    /// <summary>Small, and thick along its own facing (a pane turned at an angle has a thick box, but is flat).</summary>
    private static bool IsLamp(Vector3 min, Vector3 max, Vector3[] t)
    {
        var size = max - min;
        if (MathF.Max(MathF.Max(size.X, size.Y), size.Z) > LampSize)
            return false;
        var facing = Vector3.Zero;
        for (var k = 0; k + 2 < t.Length; k += 3)
        {
            var n = Vector3.Cross(t[k + 1] - t[k], t[k + 2] - t[k]);
            facing += Vector3.Dot(n, facing) < 0 ? -n : n;   // the back of a two-sided pane faces the same way
        }
        if (facing == Vector3.Zero)
            return true;
        facing = Vector3.Normalize(facing);
        float lo = float.MaxValue, hi = float.MinValue;
        foreach (var v in t)
        {
            lo = MathF.Min(lo, Vector3.Dot(v, facing));
            hi = MathF.Max(hi, Vector3.Dot(v, facing));
        }
        return hi - lo >= LampDepth;
    }

    private readonly Dictionary<(Vector3, int), GlowReach> reachCache = new();

    /// <summary>Distance to the piece's glowing surface, and whether it surrounds the point.</summary>
    private GlowReach Reach(Vector3 p, int index)
    {
        if (reachCache.TryGetValue((p, index), out var cached))
            return cached;
        var g = glows[index];
        var t = g.Triangles;
        var best = float.MaxValue;
        var nearest = p;
        for (var k = 0; k + 2 < t.Length; k += 3)
        {
            var q = ClosestOnTriangle(p, t[k], t[k + 1], t[k + 2]);
            var d = Vector3.DistanceSquared(p, q);
            if (d < best)
            {
                best = d;
                nearest = q;
            }
        }
        // Enclosed: inside a lamp's box (only its lit blocks are kept, so its glass has gaps a ray can pass), or the
        // glowing surface is hit on at least four of the six sides (lantern glass is often open top and bottom).
        var enclosed = BoxDistance(p, g.Min, g.Max) == 0f && g.Lamp;
        if (!enclosed && BoxDistance(p, g.Min, g.Max) == 0f)
        {
            var sides = 0;
            foreach (var dir in new[] { Vector3.UnitX, -Vector3.UnitX, Vector3.UnitY, -Vector3.UnitY, Vector3.UnitZ, -Vector3.UnitZ })
            {
                for (var k = 0; k + 2 < t.Length; k += 3)
                    if (RayHits(p, dir, t[k], t[k + 1], t[k + 2]))
                    {
                        sides++;
                        break;
                    }
            }
            enclosed = sides >= 4;
        }
        var r = new GlowReach(g, enclosed, MathF.Sqrt(best), nearest);
        if (reachCache.Count > 4096)
            reachCache.Clear();
        reachCache[(p, index)] = r;
        return r;
    }

    /// <summary>Glowing pieces whose surface is within <paramref name="radius"/> of <paramref name="p"/> (or that enclose it), nearest first.</summary>
    private IEnumerable<GlowReach> GlowsNear(Vector3 p, float radius) =>
        Enumerable.Range(0, glows.Count)
            .Where(i => BoxDistance(p, glows[i].Min, glows[i].Max) <= radius)
            .Select(i => Reach(p, i))
            .Where(x => x.Distance <= radius)
            .OrderBy(x => x.Distance);

    private static Vector3 ClosestOnTriangle(Vector3 p, Vector3 a, Vector3 b, Vector3 c)
    {
        Vector3 ab = b - a, ac = c - a, ap = p - a;
        float d1 = Vector3.Dot(ab, ap), d2 = Vector3.Dot(ac, ap);
        if (d1 <= 0 && d2 <= 0) return a;
        var bp = p - b;
        float d3 = Vector3.Dot(ab, bp), d4 = Vector3.Dot(ac, bp);
        if (d3 >= 0 && d4 <= d3) return b;
        var vc = d1 * d4 - d3 * d2;
        if (vc <= 0 && d1 >= 0 && d3 <= 0) return a + d1 / (d1 - d3) * ab;
        var cp = p - c;
        float d5 = Vector3.Dot(ab, cp), d6 = Vector3.Dot(ac, cp);
        if (d6 >= 0 && d5 <= d6) return c;
        var vb = d5 * d2 - d1 * d6;
        if (vb <= 0 && d2 >= 0 && d6 <= 0) return a + d2 / (d2 - d6) * ac;
        var va = d3 * d6 - d5 * d4;
        if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) return b + (d4 - d3) / (d4 - d3 + (d5 - d6)) * (c - b);
        var denom = 1f / (va + vb + vc);
        return a + ab * (vb * denom) + ac * (vc * denom);
    }

    private static bool RayHits(Vector3 o, Vector3 d, Vector3 a, Vector3 b, Vector3 c)
    {
        Vector3 e1 = b - a, e2 = c - a;
        var h = Vector3.Cross(d, e2);
        var det = Vector3.Dot(e1, h);
        if (MathF.Abs(det) < 1e-9f)
            return false;
        var f = 1f / det;
        var s = o - a;
        var u = f * Vector3.Dot(s, h);
        if (u < 0 || u > 1)
            return false;
        var q = Vector3.Cross(s, e1);
        var v = f * Vector3.Dot(d, q);
        if (v < 0 || u + v > 1)
            return false;
        return f * Vector3.Dot(e2, q) > 0;
    }

    private IEnumerable<(PlacedInstance Effect, float Distance)> EffectsNear(Vector3 p, float radius) =>
        effects.Select(e => (e, d: Vector3.Distance(e.Position, p))).Where(x => x.d <= radius).OrderBy(x => x.d);

    private string GlowText(Vector3 p, ICollection<int>? own = null)
    {
        var sb = new StringBuilder();
        var near = GlowsNear(p, GlowRadius).Take(6).ToList();
        sb.AppendLine(near.Count == 0 ? $"no glowing surface within {GlowRadius} m" : $"glowing parts within {GlowRadius} m of their glowing surface (orange boxes in the views):");
        foreach (var r in near)
        {
            var g = r.Glow;
            var where = r.Enclosed ? "light INSIDE it (enclosed by its glowing surface)" : $"light {r.Surface:0.00} m from its glowing surface";
            var target = g.Lamp ? $"its centre is {V((g.Min + g.Max) / 2 - p)} from the light" : $"its nearest glowing point is {V(r.Nearest - p)} from the light";
            sb.AppendLine($"  {g.Material} on {Path.GetFileName(g.Part.Asset)} ({g.Part.Key}): {where}, {target}, size {V(g.Max - g.Min)}, emissive {V(g.Emissive)}; {OwnerText(g, own)}");
        }
        var fx = EffectsNear(p, GlowRadius).Take(4).ToList();
        sb.AppendLine(fx.Count == 0 ? $"no effect within {GlowRadius} m" : $"effects within {GlowRadius} m (magenta rings in the views):");
        foreach (var (e, d) in fx)
            sb.AppendLine($"  {e.Asset} ({e.Key}) {d:0.00} m away, offset {V(e.Position - p)}");
        return sb.ToString().TrimEnd();
    }

    private void DrawGlowsAndEffects(ImDrawListPtr draw, Vector3 p)
    {
        var orange = ImGui.ColorConvertFloat4ToU32(new Vector4(1f, 0.55f, 0.1f, 0.95f));
        var magenta = ImGui.ColorConvertFloat4ToU32(new Vector4(1f, 0.25f, 0.9f, 0.95f));
        foreach (var r in GlowsNear(p, GlowRadius).Take(12))
            DrawWorldBox(draw, r.Glow.Min, r.Glow.Max, orange);
        foreach (var (e, _) in EffectsNear(p, GlowRadius).Take(8))
            if (ToScreen(e.Position, out var s))
            {
                draw.AddCircle(s, 9f, magenta, 16, 2.5f);
                draw.AddText(s + new Vector2(11, -8), magenta, "fx");
            }
    }
}
