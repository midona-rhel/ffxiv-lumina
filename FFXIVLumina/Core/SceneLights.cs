using System;
using System.Collections.Generic;
using System.Numerics;
using FFXIVClientStructs.FFXIV.Client.Graphics.Culling;
using FFXIVLumina.Native;
using RenderLight = FFXIVClientStructs.FFXIV.Client.Graphics.Render.Light;
using SceneLight = FFXIVClientStructs.FFXIV.Client.Graphics.Scene.Light;

namespace FFXIVLumina.Core;

/// <summary>
/// Shares a list of the game's nearby point lights and spotlights, including lights outside the camera view.
/// The first request each frame refreshes the list on the main thread.
/// </summary>
internal static unsafe class SceneLights
{
    private const int Words = KernelOffsets.Culling.ObjectCount / 32, Chunks = 8;
    private const float Margin = 10f;

    /// <summary>Maximum distance in metres from the camera to the edge of a light's range.</summary>
    public const float Reach = 48f;

    /// <summary>Maximum number of lights returned by <see cref="Get"/>.</summary>
    public const int Max = 64;

    public enum Kind : byte { Point = 2, Spot = 3 }

    [Flags]
    public enum Consumer { Fog = 1, ClusteredLighting = 2 }

    public readonly struct Light
    {
        public int Slot { get; init; }
        public Vector3 Position { get; init; }   // world
        public float Range { get; init; }        // radius of its reach (m)
        public Vector3 Colour { get; init; }     // colour × intensity (the game's light units, as LUMINA_SUN)
        public Kind Type { get; init; }
        public float Exponent { get; init; }     // falloff: 1 linear, 2 quadratic, 3 cubic
        public float InvFalloff { get; init; }   // 1 / falloff factor
        public Vector3 Axis { get; init; }       // spot: the direction it points (world); point: +y
        public float CosInner { get; init; }     // spot: cos of the inner half angle; point: 1
        public float CosOuter { get; init; }     // spot: cos of the outer half angle; point: -2
        public float Distance { get; init; }     // from the camera to the edge of its range (≤ 0 inside it)
        public bool NoSource { get; init; }      // lights a place but has no lamp, flame or window of its own
    }

    /// <summary>Lights that the light review found to have no physical source, by their Scene.Light. Filled by the
    /// Light feature; effects that draw a light as coming from somewhere (fog) leave them out.</summary>
    public static readonly HashSet<nint> WithoutSource = new();

    private static readonly HashSet<int> near = new();
    private static readonly List<int> drop = new();
    private static readonly Light[] list = new Light[Max];
    private static Light[]? all;
    private static Consumer consumers;
    private static int count, allCount, chunk, seen, known;
    private static long frame = -1;

    /// <summary>Number of light slots found in the last full scan.</summary>
    public static int Known => known;
    public static int Near => near.Count;
    public static int Count => count;
    public static int Hidden { get; private set; }

    /// <summary>Returns up to <see cref="Max"/> active lights within <see cref="Reach"/>, nearest first.
    /// The first caller supplies the camera position for the frame. Use the returned span in that frame.</summary>
    public static ReadOnlySpan<Light> Get(Vector3 camera)
    {
        var id = FrameId();
        if (id != frame || id == 0)
        {
            frame = id;
            Scan(camera);
        }
        return new ReadOnlySpan<Light>(list, 0, count);
    }

    /// <summary>Returns every active light within <see cref="Reach"/> for this frame.
    /// Call <see cref="StopFullCapture"/> when the feature stops using the full list.</summary>
    public static ReadOnlySpan<Light> GetAll(Vector3 camera, Consumer consumer)
    {
        consumers |= consumer;
        if (all == null)
        {
            all = new Light[KernelOffsets.Culling.ObjectCount];
            frame = -1;
        }
        Get(camera);
        return all.AsSpan(0, allCount);
    }

    /// <summary>Releases the full list once every feature that requested it has stopped using it.</summary>
    public static void StopFullCapture(Consumer consumer)
    {
        consumers &= ~consumer;
        if (consumers == 0)
            all = null;
    }

    private static long FrameId()
    {
        var f = FFXIVClientStructs.FFXIV.Client.System.Framework.Framework.Instance();
        return f == null ? 0 : f->FrameCounter;
    }

    private static void Scan(Vector3 camera)
    {
        count = allCount = Hidden = 0;
        var cm = CullingManager.Instance();
        if (cm == null)
            return;
        var objects = (byte*)cm->Objects;
        var mask = cm->ObjectSlotMask;
        if (objects == null || mask == null)
            return;

        // Check one eighth of the table each frame. Track lights slightly beyond Reach so the camera can move
        // toward them between scans.
        var w0 = chunk * Words / Chunks;
        var w1 = (chunk + 1) * Words / Chunks;
        if (chunk == 0)
        {
            known = seen;
            seen = 0;
        }
        chunk = (chunk + 1) % Chunks;
        for (var w = w0; w < w1; w++)
        {
            var bits = mask[w];
            while (bits != 0)
            {
                var slot = w * 32 + BitOperations.TrailingZeroCount(bits);
                bits &= bits - 1;
                if (!IsLight(objects, slot))
                    continue;
                seen++;
                var light = Render(Owner(objects, slot));
                if (light != null && Vector3.Distance(light->Transform->Position, camera) - light->Range < Reach + Margin)
                    near.Add(slot);
                else
                    near.Remove(slot);
            }
        }

        drop.Clear();
        foreach (var slot in near)
        {
            if ((mask[slot >> 5] & (1u << (slot & 31))) == 0 || !IsLight(objects, slot))
            {
                drop.Add(slot);
                continue;
            }
            var owner = Owner(objects, slot);
            var light = Render(owner);
            if (light == null)
                continue;
            var shape = (int)light->LightShape;
            // Fog, rain, and clustered lighting use this list for point lights and spotlights.
            if (shape != 2 && shape != 3)
                continue;
            var range = light->Range;
            var colour = light->Color * light->Intensity;
            if (!(range > 0.01f) || !(colour.X + colour.Y + colour.Z > 1e-4f))
                continue;
            var pos = light->Transform->Position;
            var distance = Vector3.Distance(pos, camera) - range;
            if (!(distance < Reach))
                continue;
            // Hidden lights can still have intensity. Keep tracking them so we pick up the game's next visibility change.
            if (!owner->IsVisible)
            {
                Hidden++;
                continue;
            }
            Vector3 axis = Vector3.UnitY;
            float cosInner = 1, cosOuter = -2;
            if (shape == 3)
            {
                // Match the game's spotlight angle limits and rotate the beam direction into world space.
                axis = Vector3.Transform(Vector3.UnitZ, light->Transform->Rotation);
                cosInner = MathF.Cos(MathF.Min(light->SpotLightAngleDegrees, 170f) * 0.5f * MathF.PI / 180f);
                cosOuter = MathF.Cos(MathF.Min(light->SpotLightAngleDegrees + light->AngularFalloffDegrees, 175f) * 0.5f * MathF.PI / 180f);
            }
            var l = new Light
            {
                Slot = slot, Position = pos, Range = range, Colour = colour, Type = (Kind)shape,
                Exponent = Math.Clamp((int)light->FalloffType + 1, 1, 3),
                InvFalloff = light->FalloffFactor > 1e-4f ? 1f / light->FalloffFactor : 1f,
                Axis = axis, CosInner = cosInner, CosOuter = cosOuter, Distance = distance,
                NoSource = WithoutSource.Count > 0 && WithoutSource.Contains((nint)owner),
            };
            if (all != null)
                all[allCount++] = l;
            // Keep the shorter list sorted so callers can take the nearest lights first.
            if (count == Max && !(l.Distance < list[Max - 1].Distance))
                continue;
            var i = count < Max ? count++ : Max - 1;
            while (i > 0 && list[i - 1].Distance > l.Distance)
            {
                list[i] = list[i - 1];
                i--;
            }
            list[i] = l;
        }
        foreach (var slot in drop)
            near.Remove(slot);
    }

    private static bool IsLight(byte* objects, int slot) =>
        objects[slot * KernelOffsets.Culling.ObjectStride + KernelOffsets.Culling.ObjectType] == KernelOffsets.Culling.LightObjectType;

    private static SceneLight* Owner(byte* objects, int slot) =>
        *(SceneLight**)(objects + slot * KernelOffsets.Culling.ObjectStride + KernelOffsets.Culling.ObjectOwner);

    private static RenderLight* Render(SceneLight* owner)
    {
        if (owner == null)
            return null;
        var light = owner->RenderLight;
        return light == null || light->Transform == null ? null : light;
    }
}
