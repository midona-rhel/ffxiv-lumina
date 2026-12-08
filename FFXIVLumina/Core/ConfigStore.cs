using System;
using System.IO;
using System.Text.Json;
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

    public static Configuration Load(string directory, IPluginLog log)
    {
        var path = Path.Combine(directory, FileName);
        if (!File.Exists(path))
            return new Configuration();
        try
        {
            return JsonSerializer.Deserialize(File.ReadAllText(path), ConfigJsonContext.Default.Configuration) ?? new Configuration();
        }
        catch (Exception e)
        {
            // the next save writes the defaults over it: keep the unreadable file next to it
            log.Error(e, $"config: cannot read {path}; defaults used, the file is kept as {Path.GetFileName(path)}.bad");
            try
            {
                File.Copy(path, path + ".bad", true);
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

}

[JsonSourceGenerationOptions(WriteIndented = true)]
[JsonSerializable(typeof(Configuration))]
internal sealed partial class ConfigJsonContext : JsonSerializerContext;
