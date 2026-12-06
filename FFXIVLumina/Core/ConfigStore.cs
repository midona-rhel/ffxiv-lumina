using System;
using System.IO;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;
using Dalamud.Plugin.Services;

namespace FFXIVLumina.Core;

/// <summary>
/// <see cref="Configuration"/> on disk: System.Text.Json with a source-generated context, in the plugin's own config
/// folder. Not Dalamud's GetPluginConfig/SavePluginConfig: they run our type through Dalamud's Newtonsoft, whose static
/// caches (and System.ComponentModel.TypeDescriptor's, which Newtonsoft fills) hold the Configuration type for good, so
/// every hot reload would leave the old assembly loaded. The generated metadata lives in this assembly and unloads
/// with it.
/// </summary>
internal static class ConfigStore
{
    private const string FileName = "config.json";
    private static readonly object Gate = new();

    /// <summary>
    /// <paramref name="directory"/>/config.json; if it does not exist yet, Dalamud's old file (<paramref name="legacyFile"/>,
    /// Newtonsoft with "$type" names) read once with System.Text.Json and saved in the new place; else the defaults.
    /// </summary>
    public static Configuration Load(string directory, string legacyFile, IPluginLog log)
    {
        var path = Path.Combine(directory, FileName);
        var source = File.Exists(path) ? path : File.Exists(legacyFile) ? legacyFile : null;
        if (source == null)
            return new Configuration();
        try
        {
            var node = JsonNode.Parse(File.ReadAllText(source));
            if (source == legacyFile)
                StripTypeNames(node);
            var config = node.Deserialize(ConfigJsonContext.Default.Configuration) ?? new Configuration();
            if (source == legacyFile)
            {
                Save(config, directory, log);
                log.Information($"config: {legacyFile} copied to {path}");
            }
            return config;
        }
        catch (Exception e)
        {
            // the next save writes the defaults over it: keep the unreadable file next to it
            log.Error(e, $"config: cannot read {source}; defaults used, the file is kept as {Path.GetFileName(source)}.bad");
            try
            {
                File.Copy(source, source + ".bad", true);
            }
            catch (Exception)
            {
                // nothing more to do
            }
            return new Configuration();
        }
    }

    public static void Save(Configuration config, string directory, IPluginLog log)
    {
        lock (Gate)
        {
            try
            {
                Directory.CreateDirectory(directory);
                var path = Path.Combine(directory, FileName);
                File.WriteAllText(path + ".tmp", JsonSerializer.Serialize(config, ConfigJsonContext.Default.Configuration));
                File.Move(path + ".tmp", path, true);
            }
            catch (Exception e)
            {
                log.Error(e, "config: save failed");
            }
        }
    }

    /// <summary>Newtonsoft's TypeNameHandling entries ("$type") in Dalamud's file: not values.</summary>
    private static void StripTypeNames(JsonNode? node)
    {
        if (node is JsonObject o)
        {
            o.Remove("$type");
            foreach (var (_, child) in o)
                StripTypeNames(child);
        }
        else if (node is JsonArray a)
        {
            foreach (var child in a)
                StripTypeNames(child);
        }
    }
}

[JsonSourceGenerationOptions(WriteIndented = true)]
[JsonSerializable(typeof(Configuration))]
internal sealed partial class ConfigJsonContext : JsonSerializerContext;
