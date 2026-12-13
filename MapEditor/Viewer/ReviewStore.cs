using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace FFXIVLumina.MapEditor.Viewer;

/// <summary>
/// Review state of every light source, shared by all zones. The decisions (verdicts, moves, splits, merges) are the fix
/// list, kept in the repository with one source per line so changes read well in a diff. The conversation behind them
/// is only useful while reviewing, so it goes to a notes file next to it that stays local.
/// </summary>
internal sealed class ReviewStore
{
    /// <summary>
    /// ok: a physical source, light placed on it. hide: no physical source (normal mode: out of atmosphere; real-light
    /// mode: off). question: the agent is unsure. merged: its light was folded into another light on the same source.
    /// </summary>
    public static readonly string[] Verdicts = ["ok", "hide", "question"];

    public sealed class Note
    {
        public string From { get; set; } = "";
        /// <summary>null for a comment; "action" for a recorded change (verdict, move, decision).</summary>
        public string? Kind { get; set; }
        public string Text { get; set; } = "";
        public DateTime At { get; set; }
    }

    public sealed class Split
    {
        public float[][] Offsets { get; set; } = [];
        public float Energy { get; set; } = 1f;
    }

    /// <summary>A change to one light: folded into another light (off here), its energy scaled, or turned into a point light.</summary>
    public sealed class Edit
    {
        public string? Into { get; set; }
        public float? Energy { get; set; }
        public string? Shape { get; set; }
    }

    public sealed class Entry
    {
        public string Key { get; set; } = "";
        [JsonIgnore] public string Title { get; set; } = "";
        public string? Verdict { get; set; }
        /// <summary>The user's own verdict, overriding the agent's.</summary>
        public string? Decision { get; set; }
        /// <summary>Moves per light record (type key), along that light's right, up and forward axes in its own units (metres divided by its scale).</summary>
        public Dictionary<string, float[]>? Moves { get; set; }
        /// <summary>Lights split into one per physical source: per light record, each part's offset in the light's own units and its energy share.</summary>
        public Dictionary<string, Split>? Splits { get; set; }
        /// <summary>Light edits from a merge, per light record (type key) or per placed light ("inst:" + territory + ":" + its key).</summary>
        public Dictionary<string, Edit>? Edits { get; set; }
        /// <summary>Handed from the first-pass agent to the stronger one: a merge, a split, or a real doubt.</summary>
        public bool? Escalated { get; set; }
        /// <summary>Set by the merge that folded this source's light into another one.</summary>
        public string? MergedInto { get; set; }
        [JsonIgnore] public List<Note> Notes { get; set; } = new();

        [JsonIgnore] public bool UserSpokeLast => Notes.LastOrDefault(n => n.Kind == null) is { From: "user" };
        [JsonIgnore] public string? Final => Decision ?? (MergedInto != null ? "merged" : Verdict);

        [JsonIgnore] public ReviewState State => (Verdict == null && MergedInto == null && Decision == null) || UserSpokeLast ? ReviewState.Agent
                                                : Final == "question" ? ReviewState.User : ReviewState.Done;

        [JsonIgnore] public string EditText => string.Join("; ", new[]
        {
            Edits!.Values.Count(x => x.Into != null) is var n and > 0 ? $"{n} light(s) folded into one" : null,
            Edits.Values.FirstOrDefault(x => x.Energy != null)?.Energy is { } en ? $"energy x{en:0.##}" : null,
            Edits.Values.Any(x => x.Shape == "point") ? "turned into a point light" : null,
            Moves != null ? $"moved {MovedMetres:0.00} m" : null,
        }.Where(x => x != null));

        [JsonIgnore] public float MovedMetres => Moves?.Values.Max(m => MathF.Sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2])) ?? 0f;

        /// <summary>What the plugin is to do with every copy of this source.</summary>
        [JsonIgnore] public string Outcome => Final switch
        {
            "merged" => $"merged into {MergedInto}: off in real-light mode, that light carries its energy",
            "ok" when Edits != null => "edited: " + EditText,
            "ok" when Splits != null => $"edited: split into {Splits.Values.Max(x => x.Offsets.Length)} lights, one per source",
            "ok" => Moves != null ? $"edited: moved {MovedMetres:0.00} m onto its source" : "enabled, unchanged",
            "hide" => "no physical source: normal mode keeps it out of atmosphere, real-light mode turns it off",
            "question" => "undecided",
            _ => Splits != null ? "edited: split" : Moves != null ? $"edited: moved {MovedMetres:0.00} m" : "not reviewed",
        };
    }

    private static readonly JsonSerializerOptions Json = new() { DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull };
    private readonly Dictionary<string, Entry> entries;
    private readonly Dictionary<string, Vector3> moves = new();
    private readonly Dictionary<string, Split> splits = new();
    private readonly Dictionary<string, List<Edit>> edits = new();

    public string Path { get; }
    /// <summary>Why the last save failed, or null. Every save writes the whole file, so the next one catches up.</summary>
    public string? SaveError { get; private set; }

    private ReviewStore(string path, Dictionary<string, Entry> entries)
    {
        Path = path;
        this.entries = entries;
        foreach (var e in entries.Values)
        {
            IndexMoves(e);
            IndexEdits(e);
        }
    }

    private string NotesPath => System.IO.Path.ChangeExtension(Path, ".notes.json");

    public static ReviewStore Load(string path)
    {
        var list = File.Exists(path) ? JsonSerializer.Deserialize<List<Entry>>(File.ReadAllText(path), Json) ?? [] : [];
        var store = new ReviewStore(path, list.ToDictionary(e => e.Key));
        if (File.Exists(store.NotesPath))
            foreach (var (key, notes) in JsonSerializer.Deserialize<Dictionary<string, List<Note>>>(File.ReadAllText(store.NotesPath), Json) ?? [])
                store.Get(key, "").Notes = notes;
        return store;
    }

    public Entry Get(string key, string title)
    {
        if (!entries.TryGetValue(key, out var e))
            entries[key] = e = new Entry { Key = key };
        e.Title = title;
        return e;
    }

    /// <summary>A light record's move, in the light's own units.</summary>
    public Vector3 MoveOf(string typeKey) => moves.TryGetValue(typeKey, out var m) ? m : Vector3.Zero;

    private void IndexMoves(Entry e)
    {
        foreach (var (k, m) in e.Moves ?? [])
            moves[k] = new Vector3(m[0], m[1], m[2]);
        foreach (var (k, sp) in e.Splits ?? [])
            splits[k] = sp;
    }

    // Moving or splitting a light must not append its existing energy contribution again.
    private void IndexEdits(Entry e)
    {
        foreach (var (k, ed) in e.Edits ?? [])
            (edits.TryGetValue(k, out var list) ? list : edits[k] = new()).Add(ed);
    }

    /// <summary>
    /// A light's edit, from every source that changed it: the placed light's own and its light record's. Several merges
    /// into one light add up (each factor is 1 plus the merged lights' share of its layout energy), so a later merge,
    /// or one into a single copy of a group light, never replaces an earlier one.
    /// </summary>
    public Edit? EditOf(string typeKey, string placedKey, Entry? excluding = null)
    {
        var all = edits.GetValueOrDefault(placedKey, []).Concat(edits.GetValueOrDefault(typeKey, [])).ToList();
        if (excluding?.Edits is { } own)
        {
            if (own.TryGetValue(placedKey, out var placed))
                all.Remove(placed);
            if (own.TryGetValue(typeKey, out var record))
                all.Remove(record);
        }
        return all.Count == 0 ? null : new Edit
        {
            Into = all.Select(x => x.Into).FirstOrDefault(x => x != null),
            Energy = all.Any(x => x.Energy != null) ? 1 + all.Sum(x => (x.Energy ?? 1) - 1) : null,
            Shape = all.Any(x => x.Shape == "point") ? "point" : null,
        };
    }

    public void SetEdits(Entry e, Dictionary<string, Edit>? set, string by, string what)
    {
        foreach (var (k, ed) in e.Edits ?? [])
            if (edits[k].Remove(ed) && edits[k].Count == 0)
                edits.Remove(k);
        e.Edits = set is { Count: > 0 } ? set : null;
        IndexEdits(e);
        AddNote(e, by, what, "action");
    }

    public void SetMerged(Entry e, string? into, string by, string what)
    {
        e.MergedInto = into;
        AddNote(e, by, what, "action");
    }

    public void Escalate(Entry e, string why)
    {
        RefuseMerged(e);
        e.Escalated = true;
        e.Verdict = null;
        e.Decision = null;
        AddNote(e, "agent", "handed to the second reviewer", "action");
        AddNote(e, "agent", why);
    }

    /// <summary>Sends a settled source back for review, e.g. after a rule changed.</summary>
    public void Reopen(Entry e, string why, bool escalate)
    {
        RefuseMerged(e);
        e.Verdict = null;
        e.Decision = null;
        if (escalate)
            e.Escalated = true;
        AddNote(e, "review", $"reopened{(escalate ? " for the second reviewer" : "")} after a rule change: {why}", "action");
    }

    private static void RefuseMerged(Entry e)
    {
        if (e.MergedInto != null)
            throw new ArgumentException($"its light is merged into {e.MergedInto}; that merge decides it, so reopen the source that made the merge");
    }

    /// <summary>Where a light record's light or lights go: offsets in the light's own units, with their energy share.</summary>
    public List<(Vector3 Offset, float Energy)> PlacementsOf(string typeKey) =>
        splits.TryGetValue(typeKey, out var sp)
            ? sp.Offsets.Select(o => (new Vector3(o[0], o[1], o[2]), sp.Energy)).ToList()
            : [(MoveOf(typeKey), 1f)];

    public void SetSplits(Entry e, IReadOnlyDictionary<string, List<Vector3>> local, float energy, string by, string what)
    {
        foreach (var k in local.Keys)
            splits.Remove(k);
        var kept = local.Where(x => x.Value.Count > 1).ToDictionary(x => x.Key, x => new Split
        {
            Offsets = x.Value.Select(v => new[] { MathF.Round(v.X, 3), MathF.Round(v.Y, 3), MathF.Round(v.Z, 3) }).ToArray(),
            Energy = MathF.Round(energy, 4),
        });
        e.Splits = kept.Count > 0 ? kept : null;
        IndexMoves(e);
        AddNote(e, by, what, "action");
    }

    public void SetMoves(Entry e, IReadOnlyDictionary<string, Vector3> local, string by, string what)
    {
        foreach (var k in local.Keys)
            moves.Remove(k);
        var kept = local.Where(x => x.Value.LengthSquared() > 1e-8f)
                        .ToDictionary(x => x.Key, x => new[] { MathF.Round(x.Value.X, 3), MathF.Round(x.Value.Y, 3), MathF.Round(x.Value.Z, 3) });
        e.Moves = kept.Count > 0 ? kept : null;
        IndexMoves(e);
        AddNote(e, by, what, "action");
    }

    public void SetVerdict(Entry e, string verdict, string note)
    {
        e.Verdict = verdict;
        AddNote(e, "agent", $"{verdict}: {e.Outcome}", "action");
        AddNote(e, "agent", note);
    }

    public void Decide(Entry e, string decision, string? comment)
    {
        e.Decision = decision;
        AddNote(e, "user", $"{decision}: {e.Outcome}", "action");
        if (!string.IsNullOrWhiteSpace(comment))
            AddNote(e, "user", comment);
    }

    public void AddNote(Entry e, string from, string text, string? kind = null)
    {
        if (!string.IsNullOrWhiteSpace(text))
            e.Notes.Add(new Note { From = from, Kind = kind, Text = text.Trim(), At = DateTime.UtcNow });
        Save();
    }

    private void Save()
    {
        Directory.CreateDirectory(System.IO.Path.GetDirectoryName(Path)!);
        var sorted = entries.Values.OrderBy(e => e.Key, StringComparer.Ordinal).ToList();
        var decided = sorted.Where(e => e.Verdict != null || e.Decision != null || e.Moves != null || e.Splits != null || e.Edits != null
                                        || e.MergedInto != null || e.Escalated != null);
        var fixes = "[\n" + string.Join(",\n", decided.Select(e => JsonSerializer.Serialize(e, Json))) + "\n]\n";
        var notes = JsonSerializer.Serialize(sorted.Where(e => e.Notes.Count > 0).ToDictionary(e => e.Key, e => e.Notes),
                                             new JsonSerializerOptions(Json) { WriteIndented = true });
        // The files sit in a synced folder that can hold them open for a moment.
        for (var attempt = 0; ; attempt++)
        {
            try
            {
                Write(Path, fixes);
                Write(NotesPath, notes);
                SaveError = null;
                return;
            }
            catch (Exception x) when (x is IOException or UnauthorizedAccessException)
            {
                if (attempt >= 20)
                {
                    SaveError = x.Message;
                    return;
                }
                System.Threading.Thread.Sleep(50);
            }
        }
    }

    private static void Write(string path, string text)
    {
        File.WriteAllText(path + ".tmp", text);
        File.Move(path + ".tmp", path, true);
    }

    /// <summary>The review file next to the editor's sources, found by walking up from the program folder.</summary>
    public static string DefaultPath()
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir != null; dir = dir.Parent)
            if (File.Exists(System.IO.Path.Combine(dir.FullName, "MapEditor", "MapEditor.csproj")))
                return System.IO.Path.Combine(dir.FullName, "MapEditor", "LightReview", "lights.json");
        return System.IO.Path.Combine(AppContext.BaseDirectory, "LightReview", "lights.json");
    }
}

internal enum ReviewState
{
    /// <summary>No verdict yet, or the user's comment awaits an answer.</summary>
    Agent,
    /// <summary>The agent asked a question.</summary>
    User,
    /// <summary>Settled: ok or hidden, by the agent or the user.</summary>
    Done,
}
