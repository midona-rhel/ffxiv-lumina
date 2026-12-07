using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.InteropServices;
using Dalamud.Bindings.ImGui;
using Dalamud.Interface.Utility;
using Dalamud.Plugin.Services;
using FFXIVLumina.Native;

namespace FFXIVLumina.UI;

internal enum WorldMarkerShape { Circle, Square, Triangle }

/// <summary>Projects world positions and lets a feature handle clicks on the visible markers.</summary>
internal sealed class WorldMarkerOverlay<TId>(IGameGui gameGui) where TId : struct
{
    public readonly record struct Marker(TId Id, Vector3 Colour, WorldMarkerShape Shape, Vector2 Screen, float CameraDistanceSquared);

    private readonly List<Marker> visible = new();
    private Vector3? cameraPosition;
    private float maxDistanceSquared;
    private bool holdingClick;

    public ReadOnlySpan<Marker> Visible => CollectionsMarshal.AsSpan(visible);

    public void BeginFrame(float maxDistance)
    {
        visible.Clear();
        maxDistanceSquared = maxDistance * maxDistance;
        cameraPosition = CameraView.WorldPosition();
    }

    public void Add(TId id, Vector3 position, Vector3 colour, WorldMarkerShape shape)
    {
        if (cameraPosition is not { } camera)
            return;
        float distanceSquared = Vector3.DistanceSquared(camera, position);
        if (distanceSquared <= maxDistanceSquared && gameGui.WorldToScreen(position, out var screen))
            visible.Add(new Marker(id, colour, shape, screen, distanceSquared));
    }

    public (TId? Hovered, TId? Clicked) ReadInput()
    {
        var hovered = FindHovered();
        // Claim the pointer before the press so Dalamud delivers the click to ImGui.
        if (hovered.HasValue || holdingClick)
        {
            ImGui.GetIO().WantCaptureMouse = true;
            ImGui.SetNextFrameWantCaptureMouse(true);
        }

        var clicked = ImGui.IsMouseClicked(ImGuiMouseButton.Left) ? hovered : null;
        if (clicked.HasValue)
            holdingClick = true;
        holdingClick &= ImGui.IsMouseDown(ImGuiMouseButton.Left);
        return (hovered, clicked);
    }

    private TId? FindHovered()
    {
        if (ImGui.IsWindowHovered(ImGuiHoveredFlags.AnyWindow | ImGuiHoveredFlags.AllowWhenBlockedByPopup
                | ImGuiHoveredFlags.AllowWhenBlockedByActiveItem) || ImGui.IsAnyItemActive())
            return null;

        var mouse = ImGui.GetMousePos();
        float radius = 12f * ImGuiHelpers.GlobalScale;
        float closestOnScreen = radius * radius;
        float closestToCamera = float.MaxValue;
        TId? hovered = null;
        foreach (var marker in visible)
        {
            float distance = Vector2.DistanceSquared(mouse, marker.Screen);
            if (distance > closestOnScreen || (distance == closestOnScreen && marker.CameraDistanceSquared >= closestToCamera))
                continue;
            hovered = marker.Id;
            closestOnScreen = distance;
            closestToCamera = marker.CameraDistanceSquared;
        }
        return hovered;
    }

    public static void Draw(Marker marker, bool active, bool hovered)
    {
        float scale = ImGuiHelpers.GlobalScale;
        float radius = (hovered ? 7.5f : 5.5f) * scale;
        float alpha = hovered ? 0.55f : 1f;
        var colour = marker.Colour / Math.Max(1f, Math.Max(marker.Colour.X, Math.Max(marker.Colour.Y, marker.Colour.Z)));
        uint fill = ImGui.GetColorU32(new Vector4(colour, alpha));
        uint black = ImGui.GetColorU32(new Vector4(0f, 0f, 0f, alpha));
        uint white = ImGui.GetColorU32(new Vector4(1f, 1f, 1f, alpha));
        uint highlight = ImGui.GetColorU32(new Vector4(0.24f, 0.63f, 1f, 1f));
        var draw = ImGui.GetBackgroundDrawList();
        DrawShape(draw, marker.Shape, marker.Screen, radius, fill, 0f);
        DrawShape(draw, marker.Shape, marker.Screen, radius + 0.5f * scale, black, 1.8f * scale);
        DrawShape(draw, marker.Shape, marker.Screen, radius + 2f * scale, white, 1.4f * scale);
        if (active)
            DrawShape(draw, marker.Shape, marker.Screen, radius + 4f * scale, highlight, 1.8f * scale);
    }

    private static void DrawShape(ImDrawListPtr draw, WorldMarkerShape shape, Vector2 centre, float radius, uint colour,
        float thickness)
    {
        switch (shape)
        {
            case WorldMarkerShape.Circle:
                if (thickness == 0f)
                    draw.AddCircleFilled(centre, radius, colour);
                else
                    draw.AddCircle(centre, radius, colour, 0, thickness);
                break;
            case WorldMarkerShape.Square:
                var offset = new Vector2(radius);
                if (thickness == 0f)
                    draw.AddRectFilled(centre - offset, centre + offset, colour);
                else
                    draw.AddRect(centre - offset, centre + offset, colour, 0f, ImDrawFlags.None, thickness);
                break;
            case WorldMarkerShape.Triangle:
                var top = centre + new Vector2(0, -radius);
                var right = centre + new Vector2(radius, radius);
                var left = centre + new Vector2(-radius, radius);
                if (thickness == 0f)
                    draw.AddTriangleFilled(top, right, left, colour);
                else
                    draw.AddTriangle(top, right, left, colour, thickness);
                break;
        }
    }
}
