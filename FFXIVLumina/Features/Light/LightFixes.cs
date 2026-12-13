using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics;
using System.Text.Json;

namespace FFXIVLumina.Features.Light;

/// <summary>
/// The map editor's light fix list (MapEditor/LightReview/lights.json), read for lookups by light. One entry per light
/// source; lights are named by their record ("lgb:level:key" placed in the level, "sgb:file#id" inside a shared group,
/// the same in every level that places it) or as one placed light ("inst:level:key").
/// </summary>
internal sealed class LightFixes
{
    private sealed class Entry
    {
        public string Key { get; set; } = "";
        public string? Verdict { get; set; }
        public string? Decision { get; set; }
        public string? MergedInto { get; set; }
        public Dictionary<string, float[]>? Moves { get; set; }
        public Dictionary<string, Split>? Splits { get; set; }
        public Dictionary<string, Edit>? Edits { get; set; }
    }

    private sealed class Split
    {
        public float[][] Offsets { get; set; } = [];
        public float Energy { get; set; } = 1f;
    }

    private sealed class Edit
    {
        public string? Into { get; set; }
        public float? Energy { get; set; }
        public string? Shape { get; set; }
    }

    private readonly HashSet<string> noSource = new();
    private readonly Dictionary<string, Vector3> moves = new();
    private readonly Dictionary<string, (Vector3[] Offsets, float Energy)> splits = new();
    // A light can take energy from several merges; each adds what was folded into it.
    private readonly Dictionary<string, float> extraEnergy = new();
    private readonly HashSet<string> point = new();
    private readonly Dictionary<string, string> into = new();

    public int Sources { get; }

    private LightFixes(List<Entry> entries)
    {
        Sources = entries.Count;
        foreach (var e in entries)
        {
            if ((e.Decision ?? (e.MergedInto != null ? "merged" : e.Verdict)) == "hide")
                noSource.Add(e.Key);
            foreach (var (k, m) in e.Moves ?? [])
                moves[k] = new Vector3(m[0], m[1], m[2]);
            foreach (var (k, s) in e.Splits ?? [])
                splits[k] = (Array.ConvertAll(s.Offsets, o => new Vector3(o[0], o[1], o[2])), s.Energy);
            foreach (var (k, ed) in e.Edits ?? [])
            {
                if (ed.Energy is { } energy)
                    extraEnergy[k] = extraEnergy.GetValueOrDefault(k) + energy - 1f;
                if (ed.Shape == "point")
                    point.Add(k);
                if (ed.Into != null)
                    into[k] = ed.Into;
            }
        }
    }

    public static LightFixes Load(string path) =>
        new(JsonSerializer.Deserialize<List<Entry>>(File.ReadAllText(path)) ?? []);

    /// <summary>No physical source: the light stays, but nothing should be drawn as coming from it.</summary>
    public bool NoSource(string record) => noSource.Contains(record);

    /// <summary>Where its parts go, in the light's own axes and units, with each part's share of its energy.</summary>
    public (Vector3[] Offsets, float Energy) Placements(string record) =>
        splits.TryGetValue(record, out var s) ? s : ([moves.GetValueOrDefault(record)], 1f);

    public float Energy(string record, string placed) =>
        1f + extraEnergy.GetValueOrDefault(record) + extraEnergy.GetValueOrDefault(placed);

    public bool Point(string record, string placed) => point.Contains(record) || point.Contains(placed);

    /// <summary>The light this one was folded into: a placed light's key, or a record in the same group copy.</summary>
    public string? Into(string record, string placed) => into.GetValueOrDefault(placed) ?? into.GetValueOrDefault(record);
}
