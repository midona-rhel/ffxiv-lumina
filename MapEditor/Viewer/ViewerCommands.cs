using System;
using System.Linq;
using System.Numerics;
using System.Text;
using FFXIVLumina.Layout;

namespace FFXIVLumina.MapEditor.Viewer;

/// <summary>What the MCP tools do, as text. Render thread only: callers go through <see cref="ViewerApp.Invoke{T}"/>.</summary>
internal sealed partial class ViewerApp
{
    public string ZoneSummary()
    {
        var sb = new StringBuilder();
        sb.AppendLine($"{zone.Name} (territory {zone.Territory}), level {zone.LevelPath}");
        sb.AppendLine($"{scene.Groups.Count} models, {scene.Triangles / 1e6:0.0} M triangles, {scene.Failed.Count} models or textures failed to load");
        sb.AppendLine($"{lights.Count} active lights: " + string.Join(", ", lights.GroupBy(l => ShapeName(l.Params.Shape)).Select(g => $"{g.Count()} {g.Key}")));
        sb.AppendLine("placement: " + string.Join(", ", lights.GroupBy(l => l.Fixture.Placement).Select(g => $"{g.Count()} {g.Key}")));
        sb.AppendLine($"clipping boxes: {zone.LightClips.Count} in {zone.LightClipPath}, {lights.Count(l => l.Clip != null)} matched to active lights");
        sb.AppendLine($"{lights.Count(l => l.Params.Intensity == 0)} lights with file intensity 0 (time-of-day colour, not modelled); "
                      + $"{lights.Count(l => l.Params.Shape == 2 && l.Params.PointLightType == 1)} hemisphere point lights");
        foreach (var p in zone.Problems.Take(10))
            sb.AppendLine($"problem: {p}");
        return sb.ToString().TrimEnd();
    }

    public string ListLights(string? placement, string? shape, Vector3? near, float radius, int offset, int limit)
    {
        var q = Enumerable.Range(0, lights.Count).Where(i =>
            (placement == null || lights[i].Fixture.Placement.ToString().Equals(placement, StringComparison.OrdinalIgnoreCase))
            && (shape == null || ShapeName(lights[i].Params.Shape).Equals(shape, StringComparison.OrdinalIgnoreCase))
            && (near == null || Vector3.Distance(lights[i].Position, near.Value) <= radius));
        if (near != null)
            q = q.OrderBy(i => Vector3.Distance(lights[i].Position, near.Value));
        var all = q.ToList();
        var sb = new StringBuilder($"{all.Count} lights match; showing {offset}..{Math.Min(all.Count, offset + limit) - 1}\n");
        foreach (var i in all.Skip(offset).Take(limit))
        {
            var l = lights[i];
            var group = l.Fixture.Group >= 0 ? System.IO.Path.GetFileName(zone.Instances[l.Fixture.Group].Asset) : "-";
            sb.AppendLine($"{l.Instance.Key} {ShapeName(l.Params.Shape)} {l.Fixture.Placement} at {V(l.Position)} range {l.Range:0.##}"
                          + $"{(l.Clip != null ? " clipped" : "")} group {group} layer '{l.Instance.LayerName}'");
        }
        return sb.ToString().TrimEnd();
    }

    public int Find(string key)
    {
        if (!LayoutKey.TryParse(key, out var k))
            throw new ArgumentException($"'{key}' is not a light key (XXXXXXXX.XXXXXXXX)");
        var i = lights.FindIndex(l => l.Instance.Key == k);
        return i >= 0 ? i : throw new ArgumentException($"no active light {key} in this zone");
    }

    public string LightText(string key) => Describe(Find(key));

    /// <summary>Meshes and effects near a light, closest first: meshes by distance to their bounds, effects to their origin.</summary>
    public string Nearby(string key, float radius, int limit, float maxSize = float.MaxValue)
    {
        var l = lights[Find(key)];
        var near = zone.Instances
            .Where(m => m.Active && (m.Type == InstanceType.BgPart || m.Type == InstanceType.Vfx))
            .Select(m =>
            {
                if (m.Type == InstanceType.BgPart && scene.WorldBounds(m.Asset, m.World) is { } b)
                    return (m, d: Vector3.Distance(b.Max, b.Min) > maxSize ? float.MaxValue : Vector3.Distance(Vector3.Clamp(l.Position, b.Min, b.Max), l.Position));
                return (m, d: Vector3.Distance(m.Position, l.Position));
            })
            .Where(x => x.d <= radius).OrderBy(x => x.d).Take(limit).ToList();
        var sb = new StringBuilder($"{near.Count} meshes/effects within {radius} m of {key}\n");
        foreach (var (m, _) in near)
            sb.AppendLine($"{m.Key} {MemberText(l, m)}{(m.Parent >= 0 ? $" (in group {zone.Instances[m.Parent].Key})" : "")}");
        return sb.ToString().TrimEnd();
    }

    public string SetCamera(Vector3 position, float? yawDeg, float? pitchDeg)
    {
        cameraPos = position;
        if (yawDeg != null)
            yaw = yawDeg.Value * MathF.PI / 180f;
        if (pitchDeg != null)
            pitch = Math.Clamp(pitchDeg.Value * MathF.PI / 180f, -1.55f, 1.55f);
        return CameraText();
    }

    public string FocusLight(string key, float distance, float? yawDeg, float? pitchDeg, bool soloLight)
    {
        var i = Find(key);
        selected = i;
        stack.Clear();
        solo = soloLight ? i : -1;
        soloGroup = null;
        if (yawDeg != null)
            yaw = yawDeg.Value * MathF.PI / 180f;
        if (pitchDeg != null)
            pitch = Math.Clamp(pitchDeg.Value * MathF.PI / 180f, -1.55f, 1.55f);
        Focus(i, distance);
        return CameraText();
    }

    public string CameraText() => $"camera at {V(cameraPos)}, yaw {yaw * 180 / MathF.PI:0.#} deg, pitch {pitch * 180 / MathF.PI:0.#} deg, "
                                  + $"looking along {V(Forward())}; window {width}x{height}";

    public string SetView(float? sunValue, float? ambientValue, float? exposureValue, bool? lightsOn, bool? markers, bool? attached,
                          bool? floating, bool? panel, float? markerRange, string? soloKey, bool? clips = null)
    {
        if (sunValue != null) sun = sunValue.Value;
        if (ambientValue != null) ambient = ambientValue.Value;
        if (exposureValue != null) exposure = exposureValue.Value;
        if (lightsOn != null) drawLights = lightsOn.Value;
        if (markers != null) drawMarkers = markers.Value;
        if (attached != null) showAttached = attached.Value;
        if (floating != null) showFloating = floating.Value;
        if (panel != null) showPanel = panel.Value;
        if (markerRange != null) markerDistance = markerRange.Value;
        if (clips != null)
            applyClips = clips.Value;
        if (soloKey != null)
        {
            solo = soloKey.Length == 0 ? -1 : Find(soloKey);
            soloGroup = null;
        }
        return $"sun {sun}, ambient {ambient}, exposure {exposure}, lights {drawLights}, markers {drawMarkers} (within {markerDistance} m), "
               + $"attached {showAttached}, not in a fixture group {showFloating}, panel {showPanel}, clipping boxes {applyClips}, solo {(solo >= 0 ? lights[solo].Instance.Key.ToString() : "none")}";
    }
}
