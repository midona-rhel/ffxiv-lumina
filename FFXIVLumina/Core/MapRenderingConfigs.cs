using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using Dalamud.Game;
using Dalamud.Plugin.Services;
using MapRow = Lumina.Excel.Sheets.Map;
using TerritoryRow = Lumina.Excel.Sheets.TerritoryType;

namespace FFXIVLumina.Core;

internal readonly record struct RenderMap(uint TerritoryId, uint MapId)
{
    public string IdFileName => FormattableString.Invariant($"{TerritoryId}-{MapId}.json");

    public string NamedFileName(string name)
    {
        var slug = Regex.Replace(name.ToLowerInvariant(), "[^a-z0-9]+", "-").Trim('-');
        return slug.Length == 0 ? IdFileName : FormattableString.Invariant($"{TerritoryId}-{MapId}-{slug}.json");
    }

    public string GetName(IDataManager data, ClientLanguage? language = null)
    {
        var name = data.GetExcelSheet<MapRow>(language)?.GetRowOrDefault(MapId)?.PlaceName.ValueNullable?.Name.ExtractText();
        if (!string.IsNullOrWhiteSpace(name))
            return name;
        name = data.GetExcelSheet<TerritoryRow>(language)?.GetRowOrDefault(TerritoryId)?.PlaceName.ValueNullable?.Name.ExtractText();
        return string.IsNullOrWhiteSpace(name) ? FormattableString.Invariant($"Map {MapId}") : name;
    }
}

internal readonly record struct MapLightId(uint InstanceId, uint SubId)
{
    public ulong LayoutKey => ((ulong)InstanceId << 32) | SubId;
}

internal sealed record MapRenderingConfig(int Version, uint TerritoryId, uint MapId, string? MapName, MapLightId[] VolumetricLights);

/// <summary>Loads the published config for the current map. Debug builds can also load and save a local draft.</summary>
internal sealed class MapRenderingConfigs(string configDirectory, IPluginLog log) : IDisposable
{
    private const int Version = 1;
    private const string Source = "https://raw.githubusercontent.com/midona-rhel/ffxiv-lumina/main/map-configs/";
    private readonly HttpClient http = new() { Timeout = TimeSpan.FromSeconds(5), MaxResponseContentBufferSize = 1024 * 1024 };
    private CancellationTokenSource? request;
    private Task<MapRenderingConfig?>? loading;
    private readonly HashSet<MapLightId> lights = new();
#if DEBUG
    private string mapName = "";
#endif

#if DEBUG
    private readonly string? checkoutConfigs;

    public MapRenderingConfigs(string configDirectory, IPluginLog log, DirectoryInfo? buildDirectory)
        : this(configDirectory, log)
    {
        for (var directory = buildDirectory; directory != null; directory = directory.Parent)
        {
            var git = Path.Combine(directory.FullName, ".git");
            var project = Path.Combine(directory.FullName, "FFXIVLumina", "FFXIVLumina.csproj");
            if (File.Exists(project) && (Directory.Exists(git) || File.Exists(git)))
            {
                checkoutConfigs = Path.Combine(directory.FullName, "map-configs");
                break;
            }
        }
    }
#endif

    public RenderMap? Map { get; private set; }
    public bool Loading => loading != null;
    public IReadOnlySet<MapLightId> Lights => lights;

    public void Update(RenderMap? map, IDataManager data)
    {
        if (Map != map)
        {
            CancelLoad();
            Map = map;
            lights.Clear();
            if (map is { } current)
            {
                // Use the English name so every client requests the same file.
                var name = current.GetName(data, ClientLanguage.English);
                var fileName = current.NamedFileName(name);
#if DEBUG
                mapName = name;
#endif
                request = new CancellationTokenSource();
                var token = request.Token;
                loading = Task.Run(() => LoadAsync(current, fileName, token));
            }
        }

        if (loading is not { IsCompleted: true } completed)
            return;
        if (completed.IsCompletedSuccessfully && completed.Result is { } config)
            lights.UnionWith(config.VolumetricLights);
        else if (completed.Exception is { } error)
            log.Error(error, "Could not load the map rendering config.");
        loading = null;
        request?.Dispose();
        request = null;
    }

    private async Task<MapRenderingConfig?> LoadAsync(RenderMap map, string fileName, CancellationToken token)
    {
#if DEBUG
        if (checkoutConfigs != null && ReadDraft(checkoutConfigs, map, fileName) is { } checkoutDraft)
            return checkoutDraft;
        if (ReadDraft(Path.Combine(configDirectory, "map-configs"), map, fileName) is { } draft)
            return draft;
#endif
        var path = Path.Combine(configDirectory, "map-config-cache", map.IdFileName);
        var cached = ReadLocal(path, map);
        try
        {
            using var response = await http.GetAsync(Source + fileName, token).ConfigureAwait(false);
            token.ThrowIfCancellationRequested();
            if (response.StatusCode == HttpStatusCode.NotFound)
            {
                File.Delete(path);
                return null;
            }
            response.EnsureSuccessStatusCode();
            var data = await response.Content.ReadAsByteArrayAsync(token).ConfigureAwait(false);
            var config = Parse(data, map);
            token.ThrowIfCancellationRequested();
            try
            {
                Write(path, data);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                log.Warning($"Could not cache rendering config for {fileName}: {e.Message}");
            }
            return config;
        }
        catch (Exception e) when (e is HttpRequestException or OperationCanceledException or IOException
            or UnauthorizedAccessException or JsonException or ObjectDisposedException)
        {
            if (!token.IsCancellationRequested)
                log.Warning($"Could not refresh rendering config for {fileName}: {e.Message}");
            return cached;
        }
    }

    private MapRenderingConfig? ReadLocal(string path, RenderMap map)
    {
        try
        {
            return File.Exists(path) ? Parse(File.ReadAllBytes(path), map) : null;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException)
        {
            log.Warning($"Could not read rendering config {Path.GetFileName(path)}: {e.Message}");
            return null;
        }
    }

    private static MapRenderingConfig Parse(byte[] data, RenderMap map)
    {
        var config = JsonSerializer.Deserialize(data, MapConfigJson.Default.MapRenderingConfig);
        if (config == null || config.Version != Version || config.TerritoryId != map.TerritoryId
            || config.MapId != map.MapId || config.VolumetricLights == null
            || Array.Exists(config.VolumetricLights, light => light.InstanceId == 0))
            throw new JsonException("Invalid map, version or light list.");
        return config;
    }

    private static void Write(string path, byte[] data)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        var temp = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            File.WriteAllBytes(temp, data);
            File.Move(temp, path, true);
        }
        finally
        {
            File.Delete(temp);
        }
    }

#if DEBUG
    private MapRenderingConfig? ReadDraft(string directory, RenderMap map, string fileName) =>
        ReadLocal(Path.Combine(directory, fileName), map) ?? ReadLocal(Path.Combine(directory, map.IdFileName), map);

    public bool ToggleLight(RenderMap map, MapLightId light)
    {
        if (Map != map || Loading)
            return false;
        if (!lights.Remove(light))
            lights.Add(light);
        return true;
    }

    public string? SaveDraft(RenderMap map)
    {
        if (Map != map || Loading)
            return null;
        var config = new MapRenderingConfig(Version, map.TerritoryId, map.MapId, mapName,
            lights.OrderBy(light => light.LayoutKey).ToArray());
        var path = Path.Combine(checkoutConfigs ?? Path.Combine(configDirectory, "map-configs"), map.NamedFileName(mapName));
        Write(path, JsonSerializer.SerializeToUtf8Bytes(config, MapConfigJson.Default.MapRenderingConfig));
        return path;
    }
#endif

    private void CancelLoad()
    {
        request?.Cancel();
        request?.Dispose();
        request = null;
        loading = null;
    }

    public void Dispose()
    {
        CancelLoad();
        http.Dispose();
    }
}

[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase, WriteIndented = true)]
[JsonSerializable(typeof(MapRenderingConfig))]
internal sealed partial class MapConfigJson : JsonSerializerContext;
