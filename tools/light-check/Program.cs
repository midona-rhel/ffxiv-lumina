using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using FFXIVLumina.Features.Light;
using FFXIVLumina.MapEditor.Viewer;

if (args.Length != 2)
    throw new ArgumentException("Expected paths to the packaged lights.json and the editor's lights.json.");

static void Require(bool ok, string detail)
{
    if (!ok)
        throw new InvalidDataException(detail);
}

var shipped = LightFixes.Load(args[0]);
var source = File.ReadAllBytes(args[1]);
Require(source.SequenceEqual(File.ReadAllBytes(args[0])), "Packaged light fixes differ from the editor.");
var entries = JsonSerializer.Deserialize<List<ReviewStore.Entry>>(source)!;
Require(entries.Count > 0 && shipped.Sources == entries.Count, "Missing light sources.");
var keys = new HashSet<string>();
var sums = new Dictionary<string, float>();
int moves = 0, hidden = 0, targets = 0;

static void CheckKey(string name)
{
    var parts = name.Split(':');
    if (parts[0] is "lgb" or "inst")
        Require(parts.Length == 3 && parts[1].Length > 0 && !uint.TryParse(parts[1], out _), $"Expected level name in {name}");
}

foreach (var entry in entries)
{
    CheckKey(entry.Key);
    Require(keys.Add(entry.Key), $"Duplicate source {entry.Key}");
    Require(shipped.NoSource(entry.Key) == (entry.Final == "hide"), entry.Key);
    if (shipped.NoSource(entry.Key))
        hidden++;
    foreach (var (key, offset) in entry.Moves ?? [])
    {
        CheckKey(key);
        if (entry.Splits?.ContainsKey(key) == true)
            continue;
        Require(shipped.Placements(key).Offsets.Single() == new Vector3(offset), key);
        moves++;
    }
    foreach (var (key, split) in entry.Splits ?? [])
    {
        CheckKey(key);
        var actual = shipped.Placements(key);
        Require(actual.Energy == split.Energy && actual.Offsets.SequenceEqual(split.Offsets.Select(v => new Vector3(v))), key);
    }
    foreach (var (key, edit) in entry.Edits ?? [])
    {
        CheckKey(key);
        if (edit.Into is { } into)
        {
            CheckKey(into);
            Require(shipped.Into(key, key) == into, key);
            targets++;
        }
        if (edit.Energy is { } energy)
            sums[key] = sums.GetValueOrDefault(key, 1f) + (energy - 1f);
    }
}
foreach (var (key, expected) in sums)
    Require(MathF.Abs(shipped.Energy(key, "") - expected) < 0.0001f, key);

Require(shipped.Into("", "inst:s1t2:0040271F.04000000") == null, "A Limsa lantern must keep its own light.");
foreach (var spot in new[] { "sgb:bg/ffxiv/wil_w1/shared/for_bg/sgbg_w1t0_a0_lamp3.sgb#3", "sgb:bg/ffxiv/wil_w1/shared/for_bg/sgbg_w1t0_a0_lamp7.sgb#6" })
    Require(shipped.Into(spot, "") == null, $"{spot} must stay apart from the lantern's glass light.");
Console.WriteLine($"{entries.Count} sources, {moves} moves, {hidden} fills, {targets} merge targets, {sums.Count} energy edits.");

var temp = Directory.CreateTempSubdirectory("light-check-");
try
{
    var store = ReviewStore.Load(Path.Combine(temp.FullName, "lights.json"));
    var a = store.Get("a", "");
    var b = store.Get("b", "");
    store.SetEdits(a, new() { ["lamp"] = new() { Energy = 1.5f } }, "test", "");
    store.SetEdits(b, new() { ["copy"] = new() { Energy = 1.25f } }, "test", "");
    store.SetMoves(a, new Dictionary<string, Vector3> { ["lamp"] = Vector3.One }, "test", "");
    store.SetSplits(a, new Dictionary<string, List<Vector3>> { ["lamp"] = [Vector3.Zero, Vector3.One] }, 0.5f, "test", "");
    Require(store.EditOf("lamp", "copy")?.Energy == 1.75f, "Edit counted again after moving or splitting.");
    Require(store.EditOf("lamp", "copy", a)?.Energy == 1.25f, "Replacement counted the previous merge.");
    store.SetEdits(a, null, "test", "");
    Require(store.EditOf("lamp", "copy")?.Energy == 1.25f, "Undo removed another contribution.");
    store.SetEdits(b, null, "test", "");
    Require(store.EditOf("lamp", "copy") == null, "Undo left stale energy.");
}
finally
{
    temp.Delete(true);
}
