using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using FFXIVLumina.Layout;
using Vortice.Direct3D11;
using Vortice.DXGI;
using Vortice.Mathematics;

namespace FFXIVLumina.MapEditor.Viewer;

/// <summary>
/// Picks a camera spot for a light from the scene itself: depth is rendered in six directions from the light (its own
/// fixture meshes left out), and the camera goes where the view of the light is open the furthest, on the side most of
/// the open space is, a little above it.
/// </summary>
internal sealed unsafe partial class ViewerApp
{
    private const int ProbeSize = 96;

    [StructLayout(LayoutKind.Sequential)]
    private struct ProbeConstants
    {
        public fixed float BoxMin[64];
        public fixed float BoxMax[64];
        public uint BoxCount, Mode;
        public Vector2 Pad;
        public Vector4 LightPosRange, LightRight, LightUp, LightForward, LightClipMin, LightClipMax;
    }

    private const int MaxProbeBoxes = 16;

    private ID3D11Texture2D? probeDepth, probeStaging;
    private ID3D11DepthStencilView? probeDsv;
    private ID3D11Buffer? probeCb;

    private static readonly (Vector3 Axis, Vector3 Up)[] Faces =
    [
        (Vector3.UnitX, Vector3.UnitY), (-Vector3.UnitX, Vector3.UnitY), (Vector3.UnitY, Vector3.UnitZ),
        (-Vector3.UnitY, Vector3.UnitZ), (Vector3.UnitZ, Vector3.UnitY), (-Vector3.UnitZ, Vector3.UnitY),
    ];

    /// <summary>
    /// The lamp around a light: its group's meshes, and any small mesh it sits in or right next to (a light moved into a
    /// lantern, a light placed in the level beside its lamp). Probes leave these out so they do not hide everything.
    /// </summary>
    private List<(Vector3 Min, Vector3 Max)> OwnLamp(ViewLight light)
    {
        var boxes = new List<(Vector3 Min, Vector3 Max, float D)>();
        void Add(PlacedInstance inst)
        {
            if (scene.WorldBounds(inst.Asset, inst.World) is not { } b || Vector3.Distance(b.Min, b.Max) > 6f)
                return;
            boxes.Add((b.Min, b.Max, BoxDistance(light.Position, b.Min, b.Max)));
        }
        foreach (var m in light.Fixture.Meshes)
            Add(zone.Instances[m]);
        foreach (var inst in zone.Instances)
            if (inst.Active && inst.Type == InstanceType.BgPart && Vector3.DistanceSquared(inst.Position, light.Position) < 64f
                && scene.WorldBounds(inst.Asset, inst.World) is { } b && BoxDistance(light.Position, b.Min, b.Max) < 0.6f)
                Add(inst);
        // A lamp that is part of a big mesh (lanterns on a flag pole): its glowing piece and the housing around it.
        const float housing = 0.3f;
        foreach (var r in GlowsNear(light.Position, 0.3f))
            if (Vector3.Distance(r.Glow.Min, r.Glow.Max) <= 6f)
                boxes.Add((r.Glow.Min - new Vector3(housing), r.Glow.Max + new Vector3(housing), r.Distance));
        return boxes.OrderBy(b => b.D).Select(b => (b.Min, b.Max)).Distinct().Take(MaxProbeBoxes).ToList();
    }

    /// <summary>Free distance from <paramref name="from"/> in each face's texels, metres along the ray.</summary>
    private (float[][] Distance, Matrix4x4[] ViewProj) ProbeDepth(Vector3 from, ViewLight light, bool litOnly = false)
    {
        if (probeDepth == null)
        {
            probeDepth = device.CreateTexture2D(new Texture2DDescription(Format.R32_Typeless, ProbeSize, ProbeSize, 1, 1, BindFlags.DepthStencil));
            probeDsv = device.CreateDepthStencilView(probeDepth, new DepthStencilViewDescription(DepthStencilViewDimension.Texture2D, Format.D32_Float));
            probeStaging = device.CreateTexture2D(new Texture2DDescription(Format.R32_Typeless, ProbeSize, ProbeSize, 1, 1, BindFlags.None,
                                                                           ResourceUsage.Staging, CpuAccessFlags.Read));
            probeCb = device.CreateBuffer(new BufferDescription((uint)sizeof(ProbeConstants), BindFlags.ConstantBuffer));
        }

        // The light's own lamp, glass and bracket would hide everything: leave them out.
        var pc = new ProbeConstants();
        foreach (var b in OwnLamp(light))
        {
            var k = (int)pc.BoxCount++;
            pc.BoxMin[k * 4] = b.Min.X; pc.BoxMin[k * 4 + 1] = b.Min.Y; pc.BoxMin[k * 4 + 2] = b.Min.Z;
            pc.BoxMax[k * 4] = b.Max.X; pc.BoxMax[k * 4 + 1] = b.Max.Y; pc.BoxMax[k * 4 + 2] = b.Max.Z;
        }
        if (litOnly)
        {
            pc.Mode = 1;
            pc.LightPosRange = new Vector4(light.Position, light.Range);
            pc.LightRight = new Vector4(ViewLight.ClipAxis(light.Gpu.Right), 0);
            pc.LightUp = new Vector4(ViewLight.ClipAxis(light.Gpu.Up), 0);
            pc.LightForward = new Vector4(ViewLight.ClipAxis(light.Gpu.Forward), 0);
            pc.LightClipMin = new Vector4(light.Clip?.Min ?? Vector3.Zero, light.Clip != null ? 1 : 0);
            pc.LightClipMax = new Vector4(light.Clip?.Max ?? Vector3.Zero, 0);
        }
        context.UpdateSubresource(in pc, probeCb!);

        var proj = ReversedPerspective(MathF.PI / 2, 1f);
        var distance = new float[6][];
        var viewProjs = new Matrix4x4[6];
        context.RSSetViewport(new Viewport(0, 0, ProbeSize, ProbeSize));
        context.RSSetState(noCull);
        context.OMSetBlendState(opaque);
        // Nearest surface: reversed depth, greater wins. Farthest lit surface: less wins, from a cleared near plane.
        context.OMSetDepthStencilState(litOnly ? depthLess : depthGreater);
        context.VSSetConstantBuffers(0, [frameCb, drawCb]);
        context.PSSetConstantBuffers(0, [frameCb, drawCb, probeCb!]);
        context.PSSetSampler(0, sampler);
        for (var f = 0; f < 6; f++)
        {
            var (axis, up) = Faces[f];
            viewProjs[f] = Matrix4x4.CreateLookAt(from, from + axis, up) * proj;
            var frame = new FrameConstants { ViewProj = viewProjs[f], CameraPos = from };
            context.UpdateSubresource(in frame, frameCb);
            context.OMSetRenderTargets([], probeDsv);
            context.ClearDepthStencilView(probeDsv!, DepthStencilClearFlags.Depth, litOnly ? 1f : 0f, 0);
            DrawScene(probePs);
            context.CopyResource(probeStaging!, probeDepth);
            var map = context.Map(probeStaging!, 0, MapMode.Read);
            var d = new float[ProbeSize * ProbeSize];
            for (var y = 0; y < ProbeSize; y++)
                for (var x = 0; x < ProbeSize; x++)
                {
                    var z = *(float*)((byte*)map.DataPointer + y * map.RowPitch + x * 4);
                    // Reversed depth back to distance along the face axis, then along the texel's ray.
                    var w = z <= 0 ? Far : litOnly && z >= 1f ? 0f : Near * Far / (z * (Far - Near) + Near);
                    var nx = (x + 0.5f) / ProbeSize * 2 - 1;
                    var ny = 1 - (y + 0.5f) / ProbeSize * 2;
                    d[y * ProbeSize + x] = w * MathF.Sqrt(1 + nx * nx + ny * ny);
                }
            context.Unmap(probeStaging!, 0);
            distance[f] = d;
        }
        return (distance, viewProjs);
    }

    /// <summary>How far the view from <paramref name="from"/> along <paramref name="dir"/> is open: the nearest hit within a few degrees.</summary>
    private static float FreeDistance(float[][] distance, Matrix4x4[] viewProjs, Vector3 from, Vector3 dir)
    {
        var a = Vector3.Abs(dir);
        var f = a.X >= a.Y && a.X >= a.Z ? (dir.X > 0 ? 0 : 1) : a.Y >= a.Z ? (dir.Y > 0 ? 2 : 3) : (dir.Z > 0 ? 4 : 5);
        var clip = Vector4.Transform(new Vector4(from + dir, 1), viewProjs[f]);
        var cx = (int)((clip.X / clip.W * 0.5f + 0.5f) * ProbeSize);
        var cy = (int)((0.5f - clip.Y / clip.W * 0.5f) * ProbeSize);
        var best = float.MaxValue;
        for (var y = cy - 2; y <= cy + 2; y++)
            for (var x = cx - 2; x <= cx + 2; x++)
                best = MathF.Min(best, distance[f][Math.Clamp(y, 0, ProbeSize - 1) * ProbeSize + Math.Clamp(x, 0, ProbeSize - 1)]);
        return best;
    }

    /// <summary>A camera spot: looking at the light along yaw/pitch from <see cref="Distance"/> metres.</summary>
    internal readonly record struct ViewSpot(string Name, float Yaw, float Pitch, float Distance, float Open);

    /// <summary>
    /// Camera spots to judge light <paramref name="i"/> from: the best open view, the same from 90 degrees either side,
    /// and a close-up. Each stays in front of the first surface between it and the light. Render thread only.
    /// </summary>
    private List<ViewSpot> PlanViews(int i)
    {
        var l = lights[i];
        var want = Math.Clamp(l.Range * 0.9f, 2.5f, 10f);
        var (distance, viewProjs) = ProbeDepth(l.Position, l);
        Vector3 Look(float y, float p) => new(-MathF.Sin(y) * MathF.Cos(p), MathF.Sin(p), -MathF.Cos(y) * MathF.Cos(p));
        float Free(float y, float p) => FreeDistance(distance, viewProjs, l.Position, -Look(y, p));

        var candidates = (from yawDeg in Enumerable.Range(0, 24).Select(k => k * 15f)
                          from pitchDeg in new[] { -10f, -22f, -35f, -50f, -65f }
                          let y = yawDeg * MathF.PI / 180f
                          let p = pitchDeg * MathF.PI / 180f
                          select (Yaw: y, Pitch: p, Dir: -Look(y, p), Free: Free(y, p))).ToList();
        var open = candidates.Aggregate(Vector3.Zero, (s, c) => s + c.Dir * MathF.Min(c.Free, want));
        open = open.LengthSquared() > 1e-6f ? Vector3.Normalize(open) : Vector3.Zero;
        var best = candidates.MaxBy(c => MathF.Min(c.Free - 0.3f, want) / want
                                         + 0.35f * Vector3.Dot(c.Dir, open)
                                         - 0.15f * MathF.Abs(c.Pitch - (-25f * MathF.PI / 180f)) / (45f * MathF.PI / 180f));
        ViewSpot Spot(string name, float y, float p, float max)
        {
            var free = Free(y, p);
            return new ViewSpot(name, y, p, Math.Clamp(free - 0.3f, 0.6f, max), free);
        }
        var quarter = MathF.PI / 2;
        // Close enough to tell the light from its glowing part, far enough to see the whole part.
        var part = GlowsNear(l.Position, 1f).Select(x => MathF.Min((x.Glow.Max - x.Glow.Min).Length(), 6f)).DefaultIfEmpty(0.5f).First();
        var closeUp = Math.Clamp(part * 3f, 1.2f, 3f);
        return
        [
            Spot("best view", best.Yaw, best.Pitch, want),
            Spot("90 deg left of it", best.Yaw - quarter, -0.3f, want),
            Spot("90 deg right of it", best.Yaw + quarter, -0.3f, want),
            Spot("close-up", best.Yaw, best.Pitch, closeUp),
        ];
    }

    private void Apply(ViewSpot v, Vector3 target)
    {
        yaw = v.Yaw;
        pitch = v.Pitch;
        cameraPos = target - Forward() * v.Distance;
    }

    /// <summary>Puts the camera at the best spot to judge light <paramref name="i"/>. Render thread only.</summary>
    private string AutoView(int i)
    {
        var v = PlanViews(i)[0];
        Apply(v, lights[i].Position);
        return $"camera placed {v.Distance:0.0} m from the light (view open for {MathF.Min(v.Open, 999):0.0} m that way); " + CameraText();
    }

    public string CameraAuto(string key)
    {
        var i = Find(key);
        selected = i;
        stack.Clear();
        return AutoView(i);
    }
}
