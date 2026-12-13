using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text;
using FFXIVLumina.Layout;
using Hexa.NET.ImGui;

namespace FFXIVLumina.MapEditor.Viewer;

/// <summary>
/// One physical light source as the layout repeats it: the light records of one shared group file that sit together
/// (every placement of that group is a copy), or lights placed directly in the level that are stacked on one spot.
/// Reviewed once for all copies.
/// </summary>
internal sealed class LightSource
{
    public required string Key { get; init; }
    public required string Title { get; init; }
    /// <summary>Light record keys (the unit moves are stored by).</summary>
    public required List<string> Types { get; init; }
    /// <summary>Each copy's lights, indexes into the viewer's light list.</summary>
    public required List<List<int>> Copies { get; init; }
}

internal sealed partial class ViewerApp
{
    private const float GroupJoin = 1.0f, StackJoin = 0.5f, NearbyRadius = 4f;

    private ReviewStore review = null!;
    private List<LightSource> sources = new();
    private int reviewSource = -1, reviewCopy;
    private int reviewFilter;          // 0 questions, 1 agent, 2 done, 3 all
    private string commentText = "";
    private HashSet<int>? soloGroup;

    public void UseReview(ReviewStore store) => review = store;

    private bool Soloed(int i) => soloGroup != null ? soloGroup.Contains(i) : solo < 0 || solo == i;

    private string TypeKey(ViewLight l) => TypeKey(l.Instance);

    /// <summary>One placed light, for edits that apply to it alone. Layout keys repeat across levels, so the level is part of it.
    /// It is the level, not the territory, because a city's opening and quest variants load the same level and share its fixes.</summary>
    private string PlacedKey(PlacedInstance l) => $"inst:{Level}:{l.Key}";

    /// <summary>The level's name, such as s1t2. Each level's name is unique in the game.</summary>
    private string Level => System.IO.Path.GetFileNameWithoutExtension(zone.LevelPath);

    private string TypeKey(PlacedInstance l) => l.Parent >= 0 ? $"sgb:{l.SourceFile}#{l.FileId}" : $"lgb:{Level}:{l.Key}";

    private void BuildSources()
    {
        var typeOf = lights.Select(TypeKey).ToArray();
        var parent = typeOf.Distinct().ToDictionary(k => k, k => k);
        string Root(string k) => parent[k] == k ? k : parent[k] = Root(parent[k]);
        void Join(string a, string b)
        {
            var (ra, rb) = (Root(a), Root(b));
            if (ra == rb)
                return;
            if (string.CompareOrdinal(ra, rb) < 0)
                parent[rb] = ra;
            else
                parent[ra] = rb;
        }

        // Lights of one group placement that sit together are one source; lights placed in the level stacked on one spot too.
        foreach (var placement in Enumerable.Range(0, lights.Count).GroupBy(i => lights[i].Instance.Parent))
        {
            var members = placement.ToList();
            var join = placement.Key >= 0 ? GroupJoin : StackJoin;
            for (var a = 0; a < members.Count; a++)
                for (var b = a + 1; b < members.Count; b++)
                    if (Vector3.Distance(lights[members[a]].Instance.Position, lights[members[b]].Instance.Position) < join)
                        Join(typeOf[members[a]], typeOf[members[b]]);
        }

        sources = Enumerable.Range(0, lights.Count)
            .GroupBy(i => Root(typeOf[i]))
            .Select(g =>
            {
                var copies = g.GroupBy(i => lights[i].Instance.Parent).Select(c => c.ToList()).ToList();
                var first = lights[copies[0][0]];
                var types = g.Select(i => typeOf[i]).Distinct().ToList();
                var what = string.Join(" + ", copies[0].GroupBy(i => ShapeName(lights[i].Params.Shape)).Select(s => s.Count() > 1 ? $"{s.Count()} {s.Key}" : s.Key));
                var title = first.Instance.Parent >= 0
                    ? $"{what} in {Path.GetFileNameWithoutExtension(first.Instance.SourceFile)}"
                    : $"{what} at {first.Instance.Key} '{first.Instance.LayerName}'";
                return new LightSource { Key = g.Key, Title = title, Types = types, Copies = copies };
            })
            .OrderByDescending(s => s.Copies.Count).ThenBy(s => s.Key, StringComparer.Ordinal)
            .ToList();
        reviewSource = -1;
        soloGroup = null;
    }

    private ReviewStore.Entry Entry(LightSource s) => review.Get(s.Key, s.Title);

    /// <summary>
    /// Rebuilds the lights after a review change. A split changes how many lights there are, so every index into the
    /// old list is stale: sources are grouped again, and the shown source and selection are found again by light.
    /// </summary>
    private void ReloadLights()
    {
        (LayoutKey, int)? Id(int i) => i >= 0 && i < lights.Count ? (lights[i].Instance.Key, lights[i].Part) : null;
        int Index((LayoutKey, int)? id) => id is { } x ? lights.FindIndex(l => l.Instance.Key == x.Item1 && l.Part == x.Item2) : -1;
        var shown = reviewSource >= 0 ? sources[reviewSource].Key : null;
        var copy = reviewCopy;
        var (sel, sol, stacked) = (Id(selected), Id(solo), stack.Select(Id).ToList());
        lights = BuildLights();
        BuildSources();
        (selected, solo) = (Index(sel), Index(sol));
        stack = stacked.Select(Index).Where(i => i >= 0).ToList();
        reviewSource = shown == null ? -1 : sources.FindIndex(x => x.Key == shown);
        if (reviewSource >= 0)
        {
            reviewCopy = Math.Min(copy, sources[reviewSource].Copies.Count - 1);
            soloGroup = sources[reviewSource].Copies[reviewCopy].ToHashSet();
        }
    }

    /// <summary>Selects one copy of a source, draws only its lights and frames it.</summary>
    private void ShowSource(int s, int copy)
    {
        reviewSource = s;
        reviewCopy = Math.Clamp(copy, 0, sources[s].Copies.Count - 1);
        var shown = sources[s].Copies[reviewCopy];
        soloGroup = shown.ToHashSet();
        solo = -1;
        selected = shown[0];
        stack = shown.Count > 1 ? shown.ToList() : new List<int>();
        AutoView(shown[0]);
    }

    private static readonly Vector4 AgentColour = new(0.55f, 0.72f, 1f, 1f), UserColour = new(1f, 0.78f, 0.45f, 1f),
                                     DoneColour = new(0.45f, 0.85f, 0.55f, 1f), HideColour = new(0.72f, 0.66f, 0.95f, 1f);

    private static (string Text, Vector4 Colour) StateLabel(ReviewStore.Entry e) => e.State switch
    {
        ReviewState.Agent => (e.UserSpokeLast ? "your comment" : e.Escalated == true ? "sonnet" : "agent", AgentColour),
        ReviewState.User => ("question", UserColour),
        _ => e.Final == "hide" ? ("hidden", HideColour) : e.Final == "merged" ? ("merged", HideColour)
            : (e.Edits != null ? "merged in" : e.Splits != null ? "split" : e.Moves != null ? "moved" : "ok", DoneColour),
    };

    private void DrawReview()
    {
        var all = sources.Select(Entry).ToList();
        int Count(ReviewState s) => all.Count(e => e.State == s);
        string[] filters = [$"Questions {Count(ReviewState.User)}", $"Agent {Count(ReviewState.Agent)}", $"Done {Count(ReviewState.Done)}", $"All {all.Count}"];
        for (var f = 0; f < filters.Length; f++)
        {
            if (f > 0)
                ImGui.SameLine();
            if (ImGui.RadioButton(filters[f], reviewFilter == f))
                reviewFilter = f;
        }
        var done = all.Where(e => e.State == ReviewState.Done).ToList();
        ImGui.TextDisabled($"{lights.Count} lights, {sources.Count} sources ({sources.Count(s => s.Copies.Count > 1)} repeat). "
                           + $"Done: {done.Count(e => e.Final == "ok" && e.Moves == null)} ok, {done.Count(e => e.Final == "ok" && e.Moves != null)} moved, {done.Count(e => e.Final == "hide")} hidden");

        ImGui.BeginChild("sources", new Vector2(0, MathF.Max(160f, ImGui.GetContentRegionAvail().Y * 0.4f)), ImGuiChildFlags.Borders);
        for (var s = 0; s < sources.Count; s++)
        {
            var e = all[s];
            var show = reviewFilter switch { 0 => e.State == ReviewState.User, 1 => e.State == ReviewState.Agent, 2 => e.State == ReviewState.Done, _ => true };
            if (!show)
                continue;
            var (label, colour) = StateLabel(e);
            ImGui.PushID(s);
            if (ImGui.Selectable("##source", s == reviewSource, ImGuiSelectableFlags.None, new Vector2(0, ImGui.GetTextLineHeight())))
                ShowSource(s, 0);
            ImGui.SameLine(8);
            ImGui.TextColored(colour, label);
            ImGui.SameLine(110);
            ImGui.Text(sources[s].Title);
            if (sources[s].Copies.Count > 1)
            {
                ImGui.SameLine();
                ImGui.TextDisabled($"x{sources[s].Copies.Count}");
            }
            ImGui.PopID();
        }
        ImGui.EndChild();

        if (reviewSource < 0 || reviewSource >= sources.Count)
        {
            ImGui.TextDisabled(Count(ReviewState.User) > 0 ? "Pick a question to look at it." : "Nothing waits for you here.");
            return;
        }
        var source = sources[reviewSource];
        var entry = all[reviewSource];
        ImGui.Spacing();
        ImGui.Text(source.Title);
        if (source.Copies.Count > 1)
        {
            ImGui.SameLine();
            ImGui.TextDisabled($"copy {reviewCopy + 1} of {source.Copies.Count}");
            ImGui.SameLine();
            if (ImGui.ArrowButton("prev", ImGuiDir.Left))
                ShowSource(reviewSource, (reviewCopy + source.Copies.Count - 1) % source.Copies.Count);
            ImGui.SameLine();
            if (ImGui.ArrowButton("next", ImGuiDir.Right))
                ShowSource(reviewSource, (reviewCopy + 1) % source.Copies.Count);
        }
        ImGui.SameLine();
        if (ImGui.SmallButton("best view"))
            AutoView(source.Copies[reviewCopy][0]);
        ImGui.SameLine();
        if (ImGui.SmallButton(soloGroup != null ? "all lights" : "this source only"))
            soloGroup = soloGroup != null ? null : source.Copies[reviewCopy].ToHashSet();

        ImGui.TextDisabled("Relight:");
        ImGui.SameLine();
        ImGui.TextColored(StateLabel(entry).Colour, entry.Outcome);
        if (entry.Moves != null)
        {
            ImGui.SameLine();
            ImGui.TextDisabled("(grey dot: layout position)");
            ImGui.SameLine();
            if (ImGui.SmallButton("undo move"))
                MoveSource(reviewSource, reviewCopy, Vector3.Zero, false, false, "user");
        }

        ImGui.BeginChild("thread", new Vector2(0, MathF.Max(90f, ImGui.GetContentRegionAvail().Y - 120f)), ImGuiChildFlags.Borders);
        foreach (var n in entry.Notes)
        {
            if (n.Kind == "action")
            {
                ImGui.TextDisabled($"{n.At.ToLocalTime():MMM d HH:mm}  {(n.From == "user" ? "you" : "agent")}: {n.Text}");
                continue;
            }
            ImGui.TextColored(n.From == "user" ? UserColour : AgentColour, n.From == "user" ? "You" : "Agent");
            ImGui.SameLine();
            ImGui.TextDisabled(n.At.ToLocalTime().ToString("MMM d HH:mm"));
            ImGui.Indent(10);
            ImGui.TextWrapped(n.Text);
            ImGui.Unindent(10);
        }
        if (entry.Notes.Count == 0)
            ImGui.TextDisabled("The agent has not looked at this source yet.");
        foreach (var i in source.Copies[reviewCopy])
            if (ImGui.CollapsingHeader($"Light {lights[i].Instance.Key}"))
                ImGui.TextWrapped(Describe(i));
        ImGui.EndChild();

        ImGui.SetNextItemWidth(-1);
        ImGui.InputTextMultiline("##comment", ref commentText, 2000, new Vector2(-1, 52));
        var hasComment = commentText.Trim().Length > 0;
        if (Button("Keep", new Vector4(0.18f, 0.45f, 0.28f, 1f)))
            DecideAndNext(entry, "ok");
        ImGui.SameLine();
        if (Button("Hide", new Vector4(0.33f, 0.28f, 0.52f, 1f)))
            DecideAndNext(entry, "hide");
        ImGui.SameLine();
        ImGui.BeginDisabled(!hasComment);
        if (ImGui.Button("Comment", new Vector2(110, 0)))
        {
            review.AddNote(entry, "user", commentText);
            commentText = "";
        }
        ImGui.EndDisabled();
        if (ImGui.IsItemHovered(ImGuiHoveredFlags.AllowWhenDisabled))
            ImGui.SetTooltip("Sends it back to the agent to answer or fix.");
    }

    private static bool Button(string label, Vector4 colour)
    {
        ImGui.PushStyleColor(ImGuiCol.Button, colour);
        ImGui.PushStyleColor(ImGuiCol.ButtonHovered, new Vector4(colour.X * 1.25f, colour.Y * 1.25f, colour.Z * 1.25f, 1f));
        var pressed = ImGui.Button(label, new Vector2(110, 0));
        ImGui.PopStyleColor(2);
        return pressed;
    }

    private void DecideAndNext(ReviewStore.Entry entry, string decision)
    {
        review.Decide(entry, decision, commentText);
        commentText = "";
        for (var step = 1; step <= sources.Count; step++)
        {
            var s = (reviewSource + step) % sources.Count;
            if (Entry(sources[s]).State == ReviewState.User)
            {
                ShowSource(s, 0);
                return;
            }
        }
    }

    /// <summary>Moves every light of a source by one offset, taken in one copy's frame so rotated copies move alike.</summary>
    private void MoveSource(int s, int copyIndex, Vector3 move, bool relative, bool isWorld, string by)
    {
        var source = sources[s];
        var copy = CopyOf(s, copyIndex);
        var local = new Dictionary<string, Vector3>();
        foreach (var i in copy)
        {
            var l = lights[i];
            var key = TypeKey(l);
            local[key] = (relative ? review.MoveOf(key) : Vector3.Zero) + ToLocal(l, move, isWorld);
        }
        var metres = local.Values.Select(v => v.Length()).DefaultIfEmpty().Max();
        review.SetMoves(Entry(source), local, by, metres > 0 ? $"moved the lights {metres:0.00} m from the layout position" : "undid the move");
        ReloadLights();
    }

    private List<int> CopyOf(int s, int copy) =>
        copy >= 0 && copy < sources[s].Copies.Count ? sources[s].Copies[copy]
            : throw new ArgumentException($"copy {copy} does not exist; the source has {sources[s].Copies.Count}");

    /// <summary>
    /// An offset in the light's own units: along its axes, divided by its scale. Applied the same way to every copy, it
    /// lands on the same spot of a lamp placed at another scale.
    /// </summary>
    private static Vector3 ToLocal(ViewLight l, Vector3 offset, bool isWorld) =>
        (isWorld ? new Vector3(Vector3.Dot(offset, l.Right), Vector3.Dot(offset, l.Up), Vector3.Dot(offset, l.Forward)) : offset)
        / Vector3.Max(l.Scale, new Vector3(1e-4f));

    private int FindSource(string key)
    {
        var s = sources.FindIndex(x => x.Key == key);
        return s >= 0 ? s : throw new ArgumentException($"no light source {key} in this zone (use the source key review_claim gives)");
    }

    /// <summary>
    /// A review agent's instructions for this zone. The briefs are part of the editor, so a rule change reaches every agent
    /// started after it; the helper they drive the editor with is copied next to it.
    /// </summary>
    public string ReviewBrief(string role, string name, int port)
    {
        using var file = typeof(ViewerApp).Assembly.GetManifestResourceStream($"brief-{role}.txt")
                         ?? throw new ArgumentException("role is 'first' or 'second'");
        var tools = AppContext.BaseDirectory.Replace('\\', '/').TrimEnd('/');
        var shots = Directory.CreateDirectory(Path.Combine(Path.GetTempPath(), "lumina-review", Level)).FullName.Replace('\\', '/');
        return new StreamReader(file).ReadToEnd()
            .Replace("python -I {TOOLS}/mcp.py", $"MCP_PORT={port} python -I {tools}/mcp.py")
            .Replace("{SHOTS}", shots).Replace("{ZONE}", zone.Name).Replace("{NAME}", name).Replace("{FILE}", name);
    }

    public string ReviewStatus()
    {
        var all = sources.Select(Entry).ToList();
        var done = all.Where(e => e.State == ReviewState.Done).ToList();
        var waiting = Enumerable.Range(0, sources.Count).Where(s => all[s].State == ReviewState.Agent).ToList();
        var hard = waiting.Count(Hard);
        return (review.SaveError != null ? $"NOT SAVED: {review.SaveError}\n" : "") + $"{zone.Name}: {lights.Count} lights in {sources.Count} sources ({sources.Count(s => s.Copies.Count > 1)} repeat). "
               + $"agent's turn {waiting.Count} ({waiting.Count - hard} first reviewer, {hard} second reviewer), questions for the user {all.Count(e => e.State == ReviewState.User)}, "
               + $"done {done.Count} ({done.Count(e => e.Final == "ok" && e.Moves == null)} ok, {done.Count(e => e.Final == "ok" && e.Moves != null)} moved, {done.Count(e => e.Final == "hide")} hidden)";
    }

    public string ReviewShow(string key, int copy)
    {
        var s = FindSource(key);
        ShowSource(s, copy);
        return SourceText(s, reviewCopy);
    }

    private string SourceText(int s, int copyIndex)
    {
        var source = sources[s];
        var e = Entry(source);
        var copy = source.Copies[copyIndex];
        var sb = new StringBuilder();
        sb.AppendLine($"source {source.Key}: {source.Title}; {copy.Count} light(s), {source.Copies.Count} copies in this zone, copy {copyIndex} shown");
        sb.AppendLine($"relight now: {e.Outcome}");
        foreach (var n in e.Notes)
            sb.AppendLine($"[{n.From}{(n.Kind == "action" ? " action" : "")}] {n.Text}");
        foreach (var i in copy)
        {
            sb.AppendLine();
            sb.AppendLine(Describe(i));
        }
        sb.AppendLine();
        sb.AppendLine(GlowText(lights[copy[0]].Position, copy));
        if (CopiesText(s, copyIndex) is { Length: > 0 } copies)
            sb.AppendLine(copies);
        sb.AppendLine(Nearby(lights[copy[0]].Instance.Key.ToString(), 3f, 6, 25f));

        // Other lights around: they may be the same physical source, or show where this one belongs.
        var centre = copy.Aggregate(Vector3.Zero, (a, i) => a + lights[i].Position) / copy.Count;
        var near = Enumerable.Range(0, lights.Count).Where(i => !copy.Contains(i) && Vector3.Distance(lights[i].Position, centre) < NearbyRadius)
                             .OrderBy(i => Vector3.Distance(lights[i].Position, centre)).Take(8).ToList();
        sb.AppendLine($"{near.Count} other lights within {NearbyRadius} m:");
        foreach (var i in near)
        {
            var other = sources.First(x => x.Types.Contains(TypeKey(lights[i])));
            sb.AppendLine($"  {lights[i].Instance.Key} {ShapeName(lights[i].Params.Shape)} {Vector3.Distance(lights[i].Position, centre):0.00} m away, offset {V(lights[i].Position - centre)}, "
                          + $"colour {V(lights[i].Params.Colour)} x{lights[i].Params.Intensity:0.##}, range {lights[i].Range:0.#}; source {other.Key} ({Entry(other).Outcome})");
        }
        return sb.ToString().TrimEnd();
    }

    public string ReviewMove(string key, int copy, Vector3 move, bool world, bool relative)
    {
        var s = FindSource(key);
        MoveSource(s, copy, move, relative, world, "agent");
        s = FindSource(key);
        var first = lights[CopyOf(s, copy)[0]];
        return $"{sources[s].Copies.Count} copies moved; shown copy's first light now at {V(first.Position)}, {V(first.Moved)} m from the layout.\n"
               + "Measured after the move: " + NearestGlowText(first.Position);
    }

    /// <summary>Moves a source's light onto a glowing part near it, chosen by the part's instance key and material.</summary>
    public string ReviewSnap(string key, int copy, string partKey, string? material)
    {
        var s = FindSource(key);
        var first = lights[CopyOf(s, copy)[0]];
        var layout = first.Instance.Position;
        var candidates = GlowsNear(first.Position, GlowRadius)
            .Where(x => x.Glow.Part.Key.ToString() == partKey && (material == null || x.Glow.Material == material)).ToList();
        if (candidates.Count == 0)
            throw new ArgumentException($"no glowing part {partKey}{(material != null ? $" ({material})" : "")} within {GlowRadius} m of the light; use a part key from the glowing parts list");
        // A lamp: into its middle. A pane or bigger glowing surface: onto its nearest glowing point.
        var reach = candidates[0];
        var wanted = reach.Glow.Lamp ? (reach.Glow.Min + reach.Glow.Max) / 2 : reach.Nearest;
        var target = wanted;
        // The level lights only its clipping box with this light, so it stays inside it (a window light often sits on the
        // box's side, lighting the room side only).
        if (zone.LightClip(first.Instance) is { } box)
        {
            var o = wanted - layout;
            var kept = Vector3.Clamp(new Vector3(Vector3.Dot(o, first.Right), Vector3.Dot(o, first.Up), Vector3.Dot(o, first.Forward)), box.Min, box.Max);
            target = layout + kept.X * first.Right + kept.Y * first.Up + kept.Z * first.Forward;
        }
        var g = reach.Glow;
        MoveSource(s, copy, target - layout, false, true, "agent");
        s = FindSource(key);
        first = lights[CopyOf(s, copy)[0]];
        var capped = Vector3.Distance(target, wanted) > OnGlow
            ? $"The part is outside the light's clipping box: kept inside it, {Vector3.Distance(target, wanted):0.00} m short.\n" : "";
        return $"{sources[s].Copies.Count} copies moved onto {g.Material} on {Path.GetFileName(g.Part.Asset)}: {first.Moved.Length():0.00} m from the layout position.\n"
               + capped + "Measured after the move: " + NearestGlowText(first.Position);
    }

    private string NearestGlowText(Vector3 p)
    {
        var near = GlowsNear(p, GlowRadius).FirstOrDefault();
        return near.Glow.Material == null ? $"no glowing surface within {GlowRadius} m"
            : $"{near.Glow.Material} on {Path.GetFileName(near.Glow.Part.Asset)} ({near.Glow.Part.Key}): "
              + (near.Enclosed ? "light INSIDE it" : near.Surface <= OnGlow ? $"light on its glowing surface ({near.Surface:0.00} m)" : $"light {near.Surface:0.00} m from its glowing surface");
    }

    /// <summary>
    /// Splits a source's light into one light per physical source: offsets in world metres from where the light is now
    /// (after any move), each turned into the light's own frame so every copy splits alike. Each part gets <paramref name="energyEach"/>
    /// of the energy (default 1/n, so the total stays the same). No offsets undoes the split.
    /// </summary>
    public string ReviewSplit(string key, int copyIndex, Vector3[] offsets, float? energyEach)
    {
        var s = FindSource(key);
        if (offsets.Length == 1)
            throw new ArgumentException("a split needs two or more positions; use review_move for one");
        var copy = CopyOf(s, copyIndex);
        var energy = energyEach ?? (offsets.Length > 0 ? 1f / offsets.Length : 1f);
        var local = new Dictionary<string, List<Vector3>>();
        foreach (var i in copy)
        {
            var l = lights[i];
            local[TypeKey(l)] = offsets.Select(o => review.MoveOf(TypeKey(l)) + ToLocal(l, o, true)).ToList();
        }
        review.SetSplits(Entry(sources[s]), local, energy, "agent",
                         offsets.Length > 1 ? $"split into {offsets.Length} lights, {energy:0.##} of the energy each" : "undid the split");
        ReloadLights();
        return $"{sources[s].Copies.Count} copies split into {Math.Max(1, offsets.Length)} lights each. Call review_views to check.";
    }

    public string ReviewComment(string key, string text)
    {
        if (string.IsNullOrWhiteSpace(text))
            throw new ArgumentException("text is empty");
        review.AddNote(Entry(sources[FindSource(key)]), "agent", text);
        return "saved. " + ReviewStatus();
    }

    public string ReviewVerdict(string key, string verdict, string note)
    {
        if (!ReviewStore.Verdicts.Contains(verdict))
            throw new ArgumentException($"verdict must be one of {string.Join(", ", ReviewStore.Verdicts)}");
        if (string.IsNullOrWhiteSpace(note))
            throw new ArgumentException("note is required: say what you saw");
        var entry = Entry(sources[FindSource(key)]);
        // Only the second reviewer asks the user; a first-pass doubt goes to it.
        if (verdict == "question" && entry.Escalated != true)
            return ReviewEscalate(key, note);
        review.SetVerdict(entry, verdict, note);
        ReleaseClaim(key);
        return "saved. " + ReviewStatus();
    }
}
