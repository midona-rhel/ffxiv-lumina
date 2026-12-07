#if DEBUG
using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics;
using System.Threading;
using Dalamud.Bindings.ImGui;
using Dalamud.Plugin.Services;
using FFXIVLumina.Core;

namespace FFXIVLumina.UI;

internal sealed class MapEditorWindow(MapLights mapLights, IDataManager data, IFramework framework, IPluginLog log)
{
    private sealed record MapView(RenderMap Map, string Name, bool Loading,
        MapLights.PlacedLight[] Lights, HashSet<MapLightId> Allowed);

    private readonly List<MapLights.PlacedLight> lights = new();
    private readonly WorldMarkerOverlay<MapLightId> markers = new(Plugin.GameGui);
    private volatile MapView? current;
    private volatile string? saveStatus;
    private long nextRefresh;
    private bool isOpen;

    private bool IsOpen => Volatile.Read(ref isOpen);
    public void Open() => Volatile.Write(ref isOpen, true);

    public void Update()
    {
        var configs = mapLights.Configs;
        if (!IsOpen || configs.Map is not { } map)
        {
            current = null;
            saveStatus = null;
            return;
        }

        long now = Environment.TickCount64;
        var previous = current;
        if (previous?.Map == map && previous.Loading == configs.Loading && now < nextRefresh)
            return;
        nextRefresh = now + 250;
        if (previous?.Map != map)
            saveStatus = null;
        string name = previous?.Map == map ? previous.Name : map.GetName(data);
        if (configs.Loading)
            lights.Clear();
        else
            mapLights.ReadPlacedLights(lights);
        // The window draws on a separate thread. Give it a copy of the map and its lights.
        current = new MapView(map, name, configs.Loading, lights.ToArray(), new HashSet<MapLightId>(configs.Lights));
    }

    public void Draw()
    {
        var open = IsOpen;
        if (!open)
            return;
        ImGui.SetNextWindowSize(new Vector2(360, 195), ImGuiCond.FirstUseEver);
        try
        {
            if (ImGui.Begin("Map Editor", ref open))
                DrawContents(current);
        }
        finally
        {
            ImGui.End();
            if (!open)
                Volatile.Write(ref isOpen, false);
        }
    }

    private void DrawContents(MapView? view)
    {
        if (view == null)
        {
            ImGui.TextUnformatted("Waiting for the map to load.");
            return;
        }
        ImGui.TextUnformatted(view.Name);
        if (view.Loading)
        {
            ImGui.TextUnformatted("Loading map config…");
            return;
        }

        if (ImGui.Button("Save map config"))
            Save(view.Map);
        if (saveStatus is { } status)
            ImGui.TextWrapped(status);

        if (!ImGui.BeginTabBar("Map settings"))
            return;
        try
        {
            if (!ImGui.BeginTabItem("Lights"))
                return;
            try
            {
                DrawLights(view);
            }
            finally
            {
                ImGui.EndTabItem();
            }
        }
        finally
        {
            ImGui.EndTabBar();
        }
    }

    private void DrawLights(MapView view)
    {
        markers.BeginFrame(SceneLights.Reach);
        foreach (var light in view.Lights)
        {
            var shape = light.Kind == SceneLights.Kind.Spot ? WorldMarkerShape.Triangle : WorldMarkerShape.Circle;
            markers.Add(light.Id, light.Position, light.Colour, shape);
        }
        var (hovered, clicked) = markers.ReadInput();
        if (clicked is { } id)
            ToggleLight(view.Map, id);

        ImGui.TextUnformatted($"{view.Allowed.Count} allowed");
        ImGui.TextUnformatted(markers.Visible.IsEmpty ? "No nearby placed lights in view." : "Click a light marker to allow or disallow it.");
        foreach (var marker in markers.Visible)
            WorldMarkerOverlay<MapLightId>.Draw(marker, view.Allowed.Contains(marker.Id), hovered == marker.Id);
    }

    private void ToggleLight(RenderMap map, MapLightId light) => _ = framework.RunOnFrameworkThread(() =>
    {
        var configs = mapLights.Configs;
        if (!configs.ToggleLight(map, light))
            return;
        saveStatus = null;
        if (current is { } view && view.Map == map)
            current = view with { Allowed = new HashSet<MapLightId>(configs.Lights) };
    });

    private void Save(RenderMap map) => _ = framework.RunOnFrameworkThread(() =>
    {
        var configs = mapLights.Configs;
        try
        {
            if (configs.SaveDraft(map) is { } path)
                saveStatus = $"Saved {path}";
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            log.Error(e, "Could not save the map rendering config.");
            saveStatus = "Could not save the map config. See the Dalamud log.";
        }
    });
}
#endif
