using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.InteropServices;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Game;
using FFXIVClientStructs.FFXIV.Client.LayoutEngine;
using FFXIVClientStructs.FFXIV.Client.LayoutEngine.Layer;
using FFXIVClientStructs.FFXIV.Client.UI.Agent;
using FFXIVClientStructs.Interop;
using FFXIVClientStructs.STD;

namespace FFXIVLumina.Core;

internal sealed unsafe class MapLights(IPluginLog log) : IDisposable
{
    private const int LoadedLayout = 7;
    public MapRenderingConfigs Configs { get; } =
#if DEBUG
        new(Plugin.PluginInterface.GetPluginConfigDirectory(), log, Plugin.PluginInterface.AssemblyLocation.Directory);
#else
        new(Plugin.PluginInterface.GetPluginConfigDirectory(), log);
#endif
    private readonly HashSet<nint> allowedSceneLights = new();
    private readonly List<SceneLights.Light> allowedLights = new();

    public void Update() => Configs.Update(GetLayout(out var map) == null ? null : map, Plugin.Data);

    public ReadOnlySpan<SceneLights.Light> GetAllowedLights(Vector3 camera)
    {
        if (Configs.Lights.Count == 0)
            return [];
        var layout = GetLayout(out var map);
        if (layout == null || map != Configs.Map)
            return [];

        var instances = GetLightInstances(layout);
        if (instances == null)
            return [];

        // A placed light can get a new scene object when it streams in.
        allowedSceneLights.Clear();
        foreach (var id in Configs.Lights)
            if (instances->TryGetValue(id.LayoutKey, out var instance, copyCtor: false) && instance.Value != null)
            {
                var sceneLight = ((LightLayoutInstance*)instance.Value)->GraphicsObject;
                if (sceneLight != null)
                    allowedSceneLights.Add((nint)sceneLight);
            }
        if (allowedSceneLights.Count == 0)
            return [];

        allowedLights.Clear();
        foreach (var light in SceneLights.GetAll(camera, SceneLights.Consumer.Fog))
            if (allowedSceneLights.Contains(light.SceneObject))
                allowedLights.Add(light);
        return CollectionsMarshal.AsSpan(allowedLights);
    }

    private static LayoutManager* GetLayout(out RenderMap map)
    {
        map = default;
        var client = Plugin.ClientState;
        if (!client.IsLoggedIn || client.TerritoryType == 0 || client.MapId == 0)
            return null;
        var agent = AgentMap.Instance();
        var world = LayoutWorld.Instance();
        var layout = world == null ? null : world->ActiveLayout;
        var game = GameMain.Instance();
        // During travel the territory, current map and loaded layout can update on different frames.
        if (agent == null || game == null || layout == null || layout->InitState != LoadedLayout
            || game->CurrentTerritoryTypeId != client.TerritoryType || agent->CurrentMapId != client.MapId
            || agent->CurrentTerritoryId != client.TerritoryType
            || (layout->TerritoryTypeId != 0 && layout->TerritoryTypeId != client.TerritoryType))
            return null;
        map = new RenderMap(client.TerritoryType, client.MapId);
        return layout;
    }

    private static StdMap<ulong, Pointer<ILayoutInstance>>* GetLightInstances(LayoutManager* layout) =>
        layout->InstancesByType.TryGetValue(InstanceType.Light, out var entries, copyCtor: false) ? entries.Value : null;

#if DEBUG
    public readonly record struct PlacedLight(MapLightId Id, Vector3 Position, Vector3 Colour, SceneLights.Kind Kind);

    public void ReadPlacedLights(List<PlacedLight> lights)
    {
        lights.Clear();
        var layout = GetLayout(out var map);
        if (layout == null || Configs.Map != map)
            return;
        var instances = GetLightInstances(layout);
        if (instances == null)
            return;
        foreach (var pair in *instances)
        {
            var placed = (LightLayoutInstance*)pair.Item2.Value;
            if (placed == null)
                continue;
            var scene = placed->GraphicsObject;
            var light = scene == null ? null : scene->RenderLight;
            if (light == null || light->Transform == null || placed->LightType is not (LightType.Point or LightType.Spot))
                continue;
            var id = new MapLightId((uint)(pair.Item1 >> 32), (uint)pair.Item1);
            if (id.InstanceId != 0)
                lights.Add(new PlacedLight(id, light->Transform->Position, light->Color, (SceneLights.Kind)placed->LightType));
        }
    }
#endif

    public void Dispose() => Configs.Dispose();
}
