using System.Collections.Generic;

namespace FFXIVLumina;

/// <summary>Saved by Core/ConfigStore.cs (System.Text.Json, the plugin's own config.json), not through Dalamud.</summary>
public sealed class Configuration
{
    /// <summary>Per feature id: the tunables changed from their defaults in its shader files (define name → value).</summary>
    public Dictionary<string, Dictionary<string, float>> Tunables { get; set; } = new();

    /// <summary>The master switch: off runs the game's own rendering only (features keep their own on/off).</summary>
    public bool LuminaOn { get; set; } = true;

    public string? SelectedFeature { get; set; }

    /// <summary>Per feature id: switched on by the player (restored on load); missing: the feature's default.</summary>
    public Dictionary<string, bool> Enabled { get; set; } = new();

    /// <summary>Per feature id: its non-shader settings (Feature.Settings), name → value as text.</summary>
    public Dictionary<string, Dictionary<string, string>> Settings { get; set; } = new();
}
