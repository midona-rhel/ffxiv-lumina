using System;
using System.Collections.Generic;
using System.Numerics;
using FFXIVClientStructs.FFXIV.Client.Graphics.Culling;
using RenderLight = FFXIVClientStructs.FFXIV.Client.Graphics.Render.Light;
using SceneLight = FFXIVClientStructs.FFXIV.Client.Graphics.Scene.Light;

namespace FFXIVLumina.Core;

/// <summary>
/// The game's local lights (point and spot) near the camera, in world space, for every feature that lights something
/// with them (Rain's drops, the Fog feature's volumetric light). Scanned at most once per game frame, on the first
/// <see cref="Get"/> of that frame, so features share one scan and nothing is scanned while no feature asks. Main thread
/// only.
/// Source: the CullingManager's object table (entries at +0x10, 0x10 bytes each, +0x02 type, +0x08 owner; the slot bitset at +0x18, 0xA000 entries; type 5 = a Scene::Light whose RenderLight is the Render::Light the
/// lighting pass draws). This includes lights off screen. The bitset is rescanned an eighth per frame (every slot every
/// 8 frames); each light found there is kept as near when its range comes within <see cref="Reach"/> plus
/// <see cref="Margin"/> of the camera; only the near lights are read every frame (each checked against the bitset, its
/// type, and its scene visibility). Keeping hidden lights in the near set picks up visibility changes on the next frame.
/// </summary>
internal static unsafe class SceneLights
{
    private const int Entries = 0xA000, Words = Entries / 32, Chunks = 8, EntrySize = 0x10, TypeLight = 5;
    private const float Margin = 10f;   // metres the camera may move in the 8 frames before a light is looked at again

    /// <summary>Lights whose range comes within this many metres of the camera are listed.</summary>
    public const float Reach = 48f;

    /// <summary>At most this many lights are listed (the nearest).</summary>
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
    }

    private static readonly HashSet<int> near = new();
    private static readonly List<int> drop = new();
    private static readonly Light[] list = new Light[Max];
    private static Light[]? all;
    private static Consumer consumers;
    private static int count, allCount, chunk, seen, known;
    private static long frame = -1;

    /// <summary>Light slots in the table (the last full pass over it), the near ones, and those listed this frame.</summary>
    public static int Known => known;
    public static int Near => near.Count;
    public static int Count => count;
    public static int Hidden { get; private set; }

    /// <summary>This frame's lights, nearest first (by <see cref="Light.Distance"/>), all within <see cref="Reach"/>.
    /// The first call in a game frame scans with <paramref name="camera"/>; later calls in the same frame return that
    /// list. The span is valid until the next frame's first call.</summary>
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

    /// <summary>All active point and spot lights within Reach, in scan order, from the same frame's inventory.</summary>
    public static ReadOnlySpan<Light> GetAll(Vector3 camera, Consumer consumer)
    {
        consumers |= consumer;
        if (all == null)
        {
            all = new Light[Entries];
            frame = -1;
        }
        Get(camera);
        return all.AsSpan(0, allCount);
    }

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
                if (objects[slot * EntrySize + 2] != TypeLight)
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
            if ((mask[slot >> 5] & (1u << (slot & 31))) == 0 || objects[slot * EntrySize + 2] != TypeLight)
            {
                drop.Add(slot);
                continue;
            }
            var owner = Owner(objects, slot);
            var light = Render(owner);
            if (light == null)
                continue;
            var shape = (int)light->LightShape;
            if (shape != 2 && shape != 3)   // point, spot (directional: the sun, read separately; flat lights left out)
                continue;
            var range = light->Range;
            var colour = light->Color * light->Intensity;
            if (!(range > 0.01f) || !(colour.X + colour.Y + colour.Z > 1e-4f))
                continue;
            var pos = light->Transform->Position;
            var distance = Vector3.Distance(pos, camera) - range;
            if (!(distance < Reach))
                continue;
            // Scene visibility tracks the game's enable state. Hidden fixtures retain their render light parameters.
            if (!owner->IsVisible)
            {
                Hidden++;
                continue;
            }
            Vector3 axis = Vector3.UnitY;
            float cosInner = 1, cosOuter = -2;
            if (shape == 3)
            {
                // as the game's lighting pass does it: spot axis = rotate((0, 0, 1), q); inner cos(min(angle, 170)/2), outer
                // cos(min(angle + falloff, 175)/2)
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
            };
            if (all != null)
                all[allCount++] = l;
            // insertion into the sorted list, keeping the nearest Max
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

    // the Render::Light of a light slot's owner; null when it has none (or no transform)
    private static SceneLight* Owner(byte* objects, int slot) =>
        *(SceneLight**)(objects + slot * EntrySize + 8);

    private static RenderLight* Render(SceneLight* owner)
    {
        if (owner == null)
            return null;
        var light = owner->RenderLight;
        return light == null || light->Transform == null ? null : light;
    }
}
