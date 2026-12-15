using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Text;

namespace FFXIVLumina.MapEditor.Viewer;

/// <summary>
/// Several lights on one physical source become one: the kept light carries their energy (and may become a point
/// light), the others are folded into it. A leak check measures how much of a light's output lands on surfaces it
/// cannot see, which a point light inside a lamp can do through walls its clipping box does not stop.
/// Sources that need this go to the second, stronger reviewer.
/// </summary>
internal sealed partial class ViewerApp
{
    private const float OnGlow = 0.15f, MergeReach = 1.5f;

    /// <summary>
    /// Lights sitting in or on a glowing part, other than <paramref name="exclude"/>. A light merged into another still
    /// counts: the part is lit, its energy just went to the kept light, which may hang off the part (a lamp's spot).
    /// Unless it went into one of <paramref name="exclude"/>: then it is already part of their light.
    /// </summary>
    private List<int> LightsOn(Glow g, ICollection<int>? exclude)
    {
        var index = glows.IndexOf(g);
        var into = exclude?.Select(i => lights[i].Instance.Key.ToString()).ToHashSet();
        return Enumerable.Range(0, lights.Count)
            .Where(i => exclude?.Contains(i) != true && into?.Contains(lights[i].MergedInto ?? "") != true
                        && BoxDistance(lights[i].Position, g.Min, g.Max) <= OnGlow
                        && Reach(lights[i].Position, index).Distance <= OnGlow)
            .ToList();
    }

    private LightSource SourceOf(int i) => sources.First(x => x.Types.Contains(TypeKey(lights[i])));

    private string OwnerText(Glow g, ICollection<int>? exclude)
    {
        var on = LightsOn(g, exclude);
        return on.Count == 0 ? "no other light on it"
            : "ALREADY CARRIES " + string.Join(", ", on.Select(i => $"light {lights[i].Instance.Key} ({ShapeName(lights[i].Shape)}, source {SourceOf(i).Key}, {Entry(SourceOf(i)).Outcome})"));
    }

    /// <summary>
    /// A source needs the second reviewer when it holds several lights, when the glowing part it belongs to already
    /// carries another light, or when the first reviewer handed it on.
    /// </summary>
    private bool Hard(int s)
    {
        var source = sources[s];
        if (Entry(source).Escalated == true || source.Copies[0].Count > 1)
            return true;
        return Enumerable.Range(0, source.Copies.Count).Any(c => CopyLamp(s, c).Others.Count > 0);
    }

    /// <summary>One copy against its nearest glowing part: how far its light is from it, and other lights already on it.</summary>
    private (GlowReach? Lamp, List<int> Others) CopyLamp(int s, int c)
    {
        var copy = sources[s].Copies[c];
        var near = GlowsNear(lights[copy[0]].Position, GlowRadius).FirstOrDefault();
        return near.Glow.Material == null ? (null, new List<int>()) : (near, LightsOn(near.Glow, copy));
    }

    /// <summary>
    /// Copies that differ from the shown one: off their glowing part while it is on, on a different kind of part, or with
    /// another light already on their lamp. One verdict covers all copies, so these decide it as much as the shown copy.
    /// </summary>
    private string CopiesText(int s, int shown)
    {
        var source = sources[s];
        if (source.Copies.Count < 2)
            return "";
        static string State(GlowReach? r) => r is not { } x ? "no glowing part within 3 m"
            : x.Distance <= OnGlow ? $"on {x.Glow.Material}" : $"{x.Distance:0.00} m from {x.Glow.Material}";
        var states = Enumerable.Range(0, source.Copies.Count).Select(c => CopyLamp(s, c)).ToList();
        var mine = State(states[shown].Lamp);
        var odd = Enumerable.Range(0, states.Count).Where(c => c != shown && (State(states[c].Lamp) != mine || states[c].Others.Count > 0)).ToList();
        var sb = new StringBuilder($"all {source.Copies.Count} copies: {states.Count(x => x.Lamp is { } r && r.Distance <= OnGlow)} on a glowing part, "
                                   + $"{states.Count(x => x.Others.Count > 0)} whose lamp already carries another light; ");
        if (odd.Count == 0)
            return sb.Append("the others match the shown copy.").ToString();
        sb.AppendLine($"{odd.Count} differ from the shown copy ({mine}):");
        foreach (var c in odd.Take(10))
            sb.AppendLine($"  copy {c}: {State(states[c].Lamp)}"
                          + (states[c].Others.Count > 0 ? "; its lamp ALREADY CARRIES " + string.Join(", ", states[c].Others.Select(i => $"light {lights[i].Instance.Key} (source {SourceOf(i).Key})")) : ""));
        if (odd.Count > 10)
            sb.AppendLine($"  ... {odd.Count - 10} more (review_views with copy n shows any of them)");
        return sb.ToString().TrimEnd();
    }

    /// <summary>
    /// How much of a light's output lands on surfaces it cannot see: per direction it shines, the nearest surface and
    /// the farthest surface it lights (in range, in its clipping box, facing it). A lit surface well behind the nearest
    /// one is light through a wall. Measured as drawn, and as a point light. Render thread only.
    /// </summary>
    private string LeakText(int i)
    {
        var l = lights[i];
        var (near, viewProjs) = ProbeDepth(l.Position, l);
        var (far, _) = ProbeDepth(l.Position, l, litOnly: true);
        var cosCone = l.Shape == 3 ? l.Gpu.Axis.W : -2f;
        double all = 0, cone = 0, coneWall = 0, coneLeak = 0, pointLeak = 0;
        var nearestLeak = float.MaxValue;
        for (var f = 0; f < 6; f++)
        {
            Matrix4x4.Invert(viewProjs[f], out var inv);
            for (var y = 0; y < ProbeSize; y++)
                for (var x = 0; x < ProbeSize; x++)
                {
                    var nx = (x + 0.5f) / ProbeSize * 2 - 1;
                    var ny = 1 - (y + 0.5f) / ProbeSize * 2;
                    var weight = 1.0 / Math.Pow(1 + nx * nx + ny * ny, 1.5);
                    var p = Vector4.Transform(new Vector4(nx, ny, 1f, 1f), inv);
                    var dir = Vector3.Normalize(new Vector3(p.X, p.Y, p.Z) / p.W - l.Position);
                    var k = y * ProbeSize + x;
                    var leak = far[f][k] > near[f][k] + 0.25f;
                    all += weight;
                    if (leak)
                        pointLeak += weight;
                    if (Vector3.Dot(dir, l.Forward) < cosCone)
                        continue;
                    cone += weight;
                    if (near[f][k] < l.Range)
                        coneWall += weight;
                    if (leak)
                    {
                        coneLeak += weight;
                        nearestLeak = MathF.Min(nearestLeak, near[f][k]);
                    }
                }
        }
        var sb = new StringBuilder($"leak check for {l.Instance.Key} (range {l.Range:0.#} m, clipping box {(l.Clip != null ? "yes" : "none")}, game bg shadows {l.Params.BgShadow}): ");
        sb.Append($"as drawn ({ShapeName(l.Shape)}): a surface within range in {100 * coneWall / Math.Max(cone, 1e-9):0}% of its output, "
                  + $"light through a wall onto a surface it cannot see in {100 * coneLeak / Math.Max(cone, 1e-9):0}%");
        if (coneLeak > 0)
            sb.Append($" (nearest such wall {nearestLeak:0.0} m away)");
        if (l.Shape != 2)
            sb.Append($"; as a point light: through a wall in {100 * pointLeak / all:0}% of its output");
        return sb.Append('.').ToString();
    }

    public string ReviewLeak(string key) => LeakText(Find(key));

    /// <summary>
    /// Folds lights into one or two lamps: <paramref name="keepKey"/> names the lamps sharing the total energy
    /// of them (or <paramref name="energy"/> times its own), optionally as a point light; <paramref name="mergeKeys"/>
    /// are no longer drawn. Lights of one source change in every copy; lights from different sources change only here.
    /// </summary>
    public string ReviewMerge(string sourceKey, string keepKey, string[] mergeKeys, string? shape, float? energy)
    {
        var s = FindSource(sourceKey);
        var entry = Entry(sources[s]);
        if (shape != null && shape != "point" && shape != "keep")
            throw new ArgumentException("shape is 'point' or omitted (keep the kept light's shape)");
        // Sources the previous merge marked as merged are no longer merged, whether it is undone or replaced. Every
        // change saves at once, so nothing is cleared until the new merge has been checked.
        var folded = Enumerable.Range(0, lights.Count)
            .Where(i => lights[i].MergedInto != null && entry.Edits != null
                        && (entry.Edits.ContainsKey(TypeKey(lights[i])) || entry.Edits.ContainsKey(PlacedKey(lights[i].Instance))))
            .Select(SourceOf).Distinct().Select(Entry).Where(e => e.MergedInto != null).ToList();
        if (mergeKeys.Length == 0)
        {
            foreach (var other in folded)
                review.SetMerged(other, null, "agent", "merge undone");
            review.SetEdits(entry, null, "agent", "undid the merge");
            ReloadLights();
            return "merge undone.";
        }
        // Preview the replacement without the previous merge. No saved state changes until validation passes.
        ReviewStore.Edit? OtherEdit(int i) => review.EditOf(TypeKey(lights[i]), PlacedKey(lights[i].Instance), entry);
        float OtherEnergy(int i) => OtherEdit(i)?.Energy ?? 1f;
        string? Target(int i) => MergeTarget(OtherEdit(i)?.Into, lights[i].Instance);
        int WholeLight(string key)
        {
            int i = Find(key);
            if (lights[i].Parts != 1)
                throw new ArgumentException($"Undo the split of {key} before merging it.");
            return i;
        }
        int Keeper(string key)
        {
            int k = WholeLight(key);
            var visited = new HashSet<int>();
            while (Target(k) is { } into)
            {
                if (!visited.Add(k))
                    throw new ArgumentException($"Circular merge involving {key}.");
                k = WholeLight(into);
            }
            return k;
        }
        var keys = keepKey.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
        if (keys.Length is < 1 or > 2)
            throw new ArgumentException("Choose one or two lamps to keep.");
        var keeps = keys.Select(Keeper).Distinct().ToList();
        var merged = mergeKeys.Select(WholeLight).Distinct().Where(i => !keeps.Contains(i)).ToList();
        if (merged.Count == 0)
            throw new ArgumentException("Choose a different light to merge into the kept light.");
        foreach (var i in merged)
            if (Target(i) is { } existing)
                throw new ArgumentException($"{lights[i].Instance.Key} already contributes to {existing}. Undo that merge first.");
        foreach (var i in merged)
        {
            var p = lights[i].Position;
            var reach = keeps.Min(k => Vector3.Distance(p, lights[k].Position));
            foreach (var a in keeps)
                foreach (var b in keeps.Where(b => b != a))
                    reach = MathF.Min(reach, SegmentDistance(p, lights[a].Position, lights[b].Position));
            if (reach > MergeReach)
                throw new ArgumentException($"{lights[i].Instance.Key} is {reach:0.00} m from {keepKey}; only lights within {MergeReach} m of a kept light, "
                                            + "or of the line between two, merge. Move or snap them onto the same glowing part first.");
        }

        // One source repeated across group copies: edit the light records so every copy merges alike.
        var all = merged.Concat(keeps).ToList();
        // The kept light carries the sum of their colours. That sum is each light's brightness at 1 m, so it only stands
        // for them at every distance when they fall off alike: a lantern's spot folded into its 2 m glass light made
        // the glass light 19 times brighter all round and cut the spot's reach.
        var kind = lights[keeps[0]].Params;
        foreach (var i in all)
        {
            var p = lights[i].Params;
            if (p.Shape != kind.Shape || p.FalloffType != kind.FalloffType || p.FalloffFactor != kind.FalloffFactor
                || (p.Shape == 3 && p.ConeDegrees != kind.ConeDegrees))
                throw new ArgumentException($"{lights[i].Instance.Key} differs from {keepKey} in shape, falloff or cone; only lights of one kind merge. Leave them apart.");
        }
        var sameSource = all.All(i => SourceOf(i) == sources[s]);
        string KeyOf(int i) => sameSource ? TypeKey(lights[i]) : PlacedKey(lights[i].Instance);
        static float Lum(ViewLight l) => (l.Params.RenderColour.X + l.Params.RenderColour.Y + l.Params.RenderColour.Z) / 3f;
        // Share the total after removing this source's old contribution. Store only this source's change.
        if (keeps.Any(k => Lum(lights[k]) <= 1e-4f) && energy == null)
            throw new ArgumentException("A lamp with no base energy cannot receive a share.");
        var total = all.Sum(i => Lum(lights[i]) * OtherEnergy(i));
        float Factor(int k) => energy ?? (1 + total / keeps.Count / Lum(lights[k]) - OtherEnergy(k));
        var set = keeps.ToDictionary(KeyOf, k => new ReviewStore.Edit { Energy = MathF.Round(Factor(k), 3), Shape = shape == "point" ? "point" : null });
        int Nearest(int i) => keeps.MinBy(k => Vector3.Distance(lights[i].Position, lights[k].Position));
        foreach (var i in merged)
            set[KeyOf(i)] = new() { Into = sameSource ? KeyOf(Nearest(i)) : lights[Nearest(i)].Instance.Key.ToString() };
        foreach (var other in folded)
            review.SetMerged(other, null, "agent", "merge replaced");
        var what = $"merged {merged.Count} light(s) into {keepKey}: energy {string.Join(", ", keeps.Select(k => $"x{Factor(k):0.##}"))}"
                   + (shape == "point" ? ", now a point light" : "");
        review.SetEdits(entry, set, "agent", what);

        // A source whose lights were all folded into another source's light is settled by this merge.
        foreach (var other in merged.Select(SourceOf).Distinct())
            if (other.Copies.Count == 1 && other.Copies[0].All(merged.Contains))
                review.SetMerged(Entry(other), keepKey, "agent", $"its light was merged into {keepKey} (source {sources[s].Key})");
        ReloadLights();
        return what + ".\n" + string.Join("\n", keeps.Select(LeakText)) + "\nCall review_views to check, then review_verdict ok.";
    }

    private static float SegmentDistance(Vector3 p, Vector3 a, Vector3 b)
    {
        var ab = b - a;
        var t = ab.LengthSquared() > 0 ? Math.Clamp(Vector3.Dot(p - a, ab) / ab.LengthSquared(), 0f, 1f) : 0f;
        return Vector3.Distance(p, a + t * ab);
    }

    public string ReviewEscalate(string key, string why)
    {
        if (string.IsNullOrWhiteSpace(why))
            throw new ArgumentException("say why it needs the second reviewer");
        review.Escalate(Entry(sources[FindSource(key)]), why);
        ReleaseClaim(key);
        return "handed on. " + ReviewStatus();
    }

    public string ReviewReopen(string key, string why, bool escalate)
    {
        review.Reopen(Entry(sources[FindSource(key)]), why, escalate);
        return "reopened. " + ReviewStatus();
    }
}
