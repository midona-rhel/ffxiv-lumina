using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using FFXIVLumina.Layout;
using Lumina;

namespace FFXIVLumina.MapEditor;

/// <summary>
/// <c>LuminaMapEditor lights &lt;territory&gt;</c> lists every light of a zone with its key, placement and fixture.
/// <c>LuminaMapEditor view &lt;territory&gt;</c> shows the zone lit by its lights in a window, with an MCP server on
/// http://127.0.0.1:47821/mcp so the view can be driven by scripts (<c>--port</c> changes the port). Review decisions
/// are kept in MapEditor/LightReview/lights.json (<c>--review &lt;file&gt;</c> uses another file).
/// <c>--all</c> also lists lights on layers that are off; <c>--game &lt;folder&gt;</c> overrides XIVLauncher's game folder.
/// </summary>
internal static class Program
{
    private static int Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        var rest = new List<string>();
        string? game = null;
        var port = 47821;
        var all = false;
        string? reviewPath = null;
        for (var i = 0; i < args.Length; i++)
        {
            if (args[i] == "--game" && i + 1 < args.Length)
                game = args[++i];
            else if (args[i] == "--port" && i + 1 < args.Length)
                port = int.Parse(args[++i]);
            else if (args[i] == "--review" && i + 1 < args.Length)
                reviewPath = args[++i];
            else if (args[i] == "--all")
                all = true;
            else
                rest.Add(args[i]);
        }
        if (rest.Count < 2 || !uint.TryParse(rest[1], out var territory) || rest[0] is not ("lights" or "view"))
        {
            Console.Error.WriteLine("usage: LuminaMapEditor lights|view <territory> [--all] [--port <mcp port>] [--review <file>] [--game <folder>]");
            return 2;
        }
        game ??= LauncherGamePath();
        if (game == null)
        {
            Console.Error.WriteLine("no game folder: pass --game");
            return 2;
        }
        var gd = new GameData(Path.Combine(game, "game", "sqpack"));
        if (rest[0] == "view")
        {
            using var viewer = new Viewer.ViewerApp(gd);
            var store = Viewer.ReviewStore.Load(reviewPath ?? Viewer.ReviewStore.DefaultPath());
            viewer.UseReview(store);
            Console.WriteLine($"review file: {store.Path}");
            var web = Viewer.EditorTools.Start(viewer, port);
            Console.WriteLine($"MCP server: http://127.0.0.1:{port}/mcp");
            viewer.Run(territory);
            web.StopAsync().Wait(2000);
            return 0;
        }
        var zone = ZoneLayout.Load(gd, territory);
        return Lights(zone, all);
    }

    private static int Lights(ZoneLayout zone, bool all)
    {
        var fixtures = LightFixtures.Find(zone);
        var shown = fixtures.Where(f => all || zone.Instances[f.Light].Active).ToList();
        Header(zone);
        Console.WriteLine($"lights: {fixtures.Count} in the files, {shown.Count} shown; "
                          + string.Join(", ", shown.GroupBy(f => f.Placement).Select(g => $"{g.Key} {g.Count()}")));
        foreach (var f in shown.OrderBy(f => zone.Instances[f.Light].Key.Packed))
        {
            var l = zone.Instances[f.Light];
            var p = l.Light!;
            Console.WriteLine($"{l.Key} {Shape(p.Shape),-5} {(l.Active ? "" : "inactive ")}{f.Placement} at {Vec(l.Position)} "
                              + $"colour {Vec(p.Colour)} x{p.Intensity:0.##} range {p.Range():0.##} ({Falloff(p.FalloffType)}, factor {p.FalloffFactor:0.##})"
                              + (p.Shape == 3 ? $" cone {p.ConeDegrees:0.#}" : "") + $" scale {Vec(Scale(l.World))}  layer '{l.LayerName}'");
            if (f.Group >= 0)
            {
                var g = zone.Instances[f.Group];
                Console.WriteLine($"    group {g.Key} {g.Asset}");
                foreach (var m in f.Meshes.Concat(f.Effects))
                    Console.WriteLine($"      {zone.Instances[m].Type,-6} {zone.Instances[m].Asset} at {Vec(zone.Instances[m].Position)}");
            }
        }
        return 0;
    }

    private static void Header(ZoneLayout zone)
    {
        Console.WriteLine($"territory {zone.Territory} '{zone.Name}' {zone.LevelPath} filter {zone.FilterKey:X}: "
                          + $"{zone.Instances.Count} instances, {zone.Duplicates} duplicate keys");
        foreach (var p in zone.Problems.Take(10))
            Console.WriteLine($"problem: {p}");
    }

    private static string Falloff(int f) => f switch { 0 => "linear", 1 => "quadratic", _ => "cubic" };
    private static string Shape(int s) => s switch { 1 => "world", 2 => "point", 3 => "spot", 4 => "flat", 5 => "line", 6 => "spec", _ => s.ToString() };
    private static Vector3 Scale(Matrix4x4 m) => new(new Vector3(m.M11, m.M12, m.M13).Length(), new Vector3(m.M21, m.M22, m.M23).Length(), new Vector3(m.M31, m.M32, m.M33).Length());
    private static string Vec(Vector3 v) => $"({v.X:0.##}, {v.Y:0.##}, {v.Z:0.##})";

    /// <summary>The game folder XIVLauncher was set up with.</summary>
    private static string? LauncherGamePath()
    {
        var config = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData), "XIVLauncher", "launcherConfigV3.json");
        if (!File.Exists(config))
            return null;
        using var doc = JsonDocument.Parse(File.ReadAllText(config));
        return doc.RootElement.TryGetProperty("GamePath", out var p) ? p.GetString() : null;
    }
}
