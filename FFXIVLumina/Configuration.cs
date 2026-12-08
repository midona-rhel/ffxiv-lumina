using System.Collections.Generic;

namespace FFXIVLumina;

/// <summary>Saved by Core/ConfigStore.cs (System.Text.Json, the plugin's own config.json), not through Dalamud.</summary>
public sealed class Configuration
{
    public int Version { get; set; } = 3;

    /// <summary>Per feature id: the tunables changed from their defaults in its shader files (define name → value).</summary>
    public Dictionary<string, Dictionary<string, float>> Tunables { get; set; } = new();

    /// <summary>The master switch: off runs the game's own rendering only (features keep their own on/off).</summary>
    public bool LuminaOn { get; set; } = true;

    public string? SelectedFeature { get; set; }

    /// <summary>Per feature id: switched on by the player (restored on load); missing: the feature's default.</summary>
    public Dictionary<string, bool> Enabled { get; set; } = new();

    /// <summary>Per feature id: its non-shader settings (Feature.Settings), name → value as text.</summary>
    public Dictionary<string, Dictionary<string, string>> Settings { get; set; } = new();

    /// <summary>Version 1: the water shader's tunables. Moved to Tunables["water"] on load.</summary>
    public Dictionary<string, float>? Water { get; set; }

    // Version 3: the Waves, SSR, Env cube, Caustics and Foam features became parts of Water (one switch, one tab)
    private static readonly string[] MergedIntoWater = ["waves", "ssr", "envprobe", "caustics", "foam"];
    private static readonly (string Feature, string Name)[] MovedToWater =
        [("waves", "WAVE_HEIGHT"), ("waves", "WAVE_WIND"), ("caustics", "CAUSTICS")];

    public void Migrate()
    {
        if (Water is { Count: > 0 } && !Tunables.ContainsKey("water"))
            Tunables["water"] = Water;
        Water = null;
        if (Version < 3)
        {
            // Water's switch stays its own; the parts' saved values that are still tunables move to Water's; the rest
            // (their switches, settings and other tunables, now constants) are dropped
            foreach (var (feature, name) in MovedToWater)
            {
                if (!Tunables.TryGetValue(feature, out var from) || !from.TryGetValue(name, out var value))
                    continue;
                if (!Tunables.TryGetValue("water", out var water))
                    Tunables["water"] = water = new Dictionary<string, float>();
                water.TryAdd(name, value);
            }
            foreach (var id in MergedIntoWater)
            {
                Tunables.Remove(id);
                Enabled.Remove(id);
                Settings.Remove(id);
            }
        }
        Version = 3;
    }
}
