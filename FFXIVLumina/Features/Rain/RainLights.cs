using System;
using System.Numerics;
using FFXIVLumina.Core;

namespace FFXIVLumina.Features.Rain;

/// <summary>
/// The game's local lights near the camera, for the rain's drops (rain.hlsl DropLight): the nearest <see cref="Max"/>
/// of the shared scan (Core/SceneLights.cs) whose range reaches within the drops' reach. Main thread only.
/// </summary>
internal sealed class RainLights
{
    public const int Max = 8;

    public struct Light
    {
        public Vector3 Position;            // world
        public float Range;
        public Vector3 Colour;              // colour × intensity (light units)
        public float Exponent;              // falloff: 1 linear, 2 quadratic, 3 cubic
        public Vector3 Axis;                // spot: the direction it points
        public float CosOuter;              // spot: cos of the outer half angle; -2 = point light
        public float InvFalloff;            // 1 / falloff factor
        public float CosInner;
        public float Distance;              // from the camera to the light's range
    }

    /// <summary>Light slots in the table (the last full pass over it), and of those the near ones.</summary>
    public int Known => SceneLights.Known;
    public int Near => SceneLights.Near;

    /// <summary>Up to <see cref="Max"/> point and spot lights whose range reaches within <paramref name="reach"/> metres
    /// of the camera, nearest first.</summary>
    public int Collect(Vector3 camera, float reach, Span<Light> output)
    {
        var count = 0;
        foreach (var l in SceneLights.Get(camera))
        {
            if (count >= output.Length || !(l.Distance < reach))
                break;   // nearest first: the rest are further
            output[count++] = new Light
            {
                Position = l.Position, Range = l.Range, Colour = l.Colour, Exponent = l.Exponent, Axis = l.Axis,
                CosOuter = l.CosOuter, InvFalloff = l.InvFalloff, CosInner = l.CosInner, Distance = l.Distance,
            };
        }
        return count;
    }
}
