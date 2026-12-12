using System;
using System.Collections.Generic;
using System.Numerics;
using FFXIVClientStructs.FFXIV.Client.Graphics.Scene;
using Object = FFXIVClientStructs.FFXIV.Client.Graphics.Scene.Object;
using FFXIVClientStructs.FFXIV.Client.System.Resource.Handle;
using FFXIVLumina.Features.EnvProbe;
using FFXIVLumina.Native;

namespace FFXIVLumina.Diagnostics;

/// <summary>
/// The BG objects (Scene::BGObject) around a point, with the fields the env cube's geometry filter reads
/// (<see cref="StaticFilter"/>): model path (BG+0x90), radius (mdl+0x294), scale (BG+0x70), skeleton (BG+0xB8 → +0x110),
/// moved model (mdl+0x233), moved instance (BG+0xB0), and what each filter test says about it from there. Main thread.
/// </summary>
internal static unsafe class BgObjects
{
    private const int MaxNodes = 200_000;

    /// <summary>The main camera's world position (row-vector view matrix: -T · Rᵀ), null without a camera.</summary>
    public static Vector3? CameraPosition()
    {
        var m = FFXIVClientStructs.FFXIV.Client.Graphics.Render.Manager.Instance();
        var camera = m == null ? null : m->MainCamera;
        if (camera == null)
            return null;
        var v = *(Matrix4x4*)&camera->ViewMatrix;
        return -new Vector3(v.M41 * v.M11 + v.M42 * v.M12 + v.M43 * v.M13,
                            v.M41 * v.M21 + v.M42 * v.M22 + v.M43 * v.M23,
                            v.M41 * v.M31 + v.M42 * v.M32 + v.M43 * v.M33);
    }

    /// <summary>The main camera's view direction (world; the view looks down -z), null without a camera.</summary>
    public static Vector3? CameraForward()
    {
        var m = FFXIVClientStructs.FFXIV.Client.Graphics.Render.Manager.Instance();
        var camera = m == null ? null : m->MainCamera;
        if (camera == null)
            return null;
        var v = *(Matrix4x4*)&camera->ViewMatrix;
        return -new Vector3(v.M13, v.M23, v.M33);
    }

    public static object Around(Vector3 centre, float radius, float near)
    {
        var world = World.Instance();
        if (world == null)
            return new { error = "no scene world" };
        var list = new List<(float Dist, object Row)>();
        var counts = new Dictionary<string, int>();
        var visited = 0;
        Visit((Object*)world, 0, ref visited, bg => Add((byte*)bg, centre, radius, near, list, counts));
        list.Sort((a, b) => a.Dist.CompareTo(b.Dist));
        var rows = new List<object>();
        foreach (var (_, row) in list)
            rows.Add(row);
        var fwd = CameraForward() ?? default;
        return new { centre = $"{centre.X:0.0} {centre.Y:0.0} {centre.Z:0.0}", forward = $"{fwd.X:0.00} {fwd.Y:0.00} {fwd.Z:0.00}", radius, near, visited, rejectedBy = counts, objects = rows };
    }

    private static int CullType(byte* entry)
    {
        byte type;
        return entry != null && ModuleInfo.TryRead((nint)entry + KernelOffsets.Culling.ObjectType, 1, &type) ? type : -1;
    }

    private static void Add(byte* bg, Vector3 centre, float radius, float near, List<(float, object)> list,
                            Dictionary<string, int> counts)
    {
        var o = (BgObject*)bg;
        var pos = *(Vector3*)&o->Position;
        var dist = Vector3.Distance(pos, centre);
        if (dist > radius)
            return;
        var mdl = (byte*)o->ModelResourceHandle;
        var path = mdl == null ? "" : ((ResourceHandle*)mdl)->FileName.ToString();
        var verdict = StaticFilter.Classify(bg, centre, near, out var why);
        var key = verdict == 0 ? "kept" : why;
        counts[key] = counts.GetValueOrDefault(key) + 1;
        var anim = o->LoadedAnimationData;
        var entry = *(byte**)(bg + KernelOffsets.Scenery.CullingEntry);
        var scale = *(Vector3*)&o->Scale;
        var r = mdl == null ? 0 : *(float*)(mdl + KernelOffsets.Scenery.ModelRadius);
        var sphere = StaticFilter.Sphere(bg);
        list.Add((dist, new
        {
            dist = MathF.Round(dist, 1),
            addr = $"0x{(nint)bg:X}",
            path,
            radius = MathF.Round(r, 2),
            scale = $"{scale.X:0.##} {scale.Y:0.##} {scale.Z:0.##}",
            sphere = $"{sphere.X:0.0} {sphere.Y:0.0} {sphere.Z:0.0} r {sphere.W:0.0}",
            skeleton = anim != null && anim->RenderSkeleton != null,
            animData = anim != null,
            movedModel = mdl == null ? -1 : *(mdl + KernelOffsets.Scenery.ModelMoved),
            movedInstance = *(nint*)(bg + KernelOffsets.Scenery.CachedTransform) != 0,
            cullType = CullType(entry),
            flags88 = $"0x{o->Flags:X2}",
            verdict = key,
        }));
    }

    private static readonly HashSet<nint> hidden = [];

    /// <summary>Hides (or shows again) the BG objects whose model file name contains <paramref name="match"/>, through
    /// the game's own visibility flag, so they leave every view (main, shadows, captures). Showing again only touches
    /// objects this hid and still finds in the live scene, so a zone change never leaves a stale pointer written.
    /// For profiling what those objects cost. Main thread.</summary>
    public static object Hide(string match, bool hide)
    {
        var world = World.Instance();
        if (world == null)
            return new { error = "no scene world" };
        var changed = 0;
        var visited = 0;
        Visit((Object*)world, 0, ref visited, bg =>
        {
            var o = (BgObject*)bg;
            if (hide)
            {
                var mdl = o->ModelResourceHandle;
                var name = mdl == null ? "" : ((ResourceHandle*)mdl)->FileName.ToString();
                if (o->DrawObject.IsVisible && name[(name.LastIndexOf('/') + 1)..].Contains(match, StringComparison.Ordinal))
                {
                    o->DrawObject.IsVisible = false;
                    hidden.Add((nint)bg);
                    changed++;
                }
            }
            else if (hidden.Contains((nint)bg))
            {
                o->DrawObject.IsVisible = true;
                changed++;
            }
        });
        if (!hide)
            hidden.Clear();
        return new { hide, match, changed, hiddenNow = hidden.Count };
    }

    private static void Visit(Object* parent, int depth, ref int visited, Action<nint> bg)
    {
        var first = parent->ChildObject;
        if (first == null || depth > 8)
            return;
        var o = first;
        do
        {
            if (++visited > MaxNodes)
                return;
            if (o->GetObjectType() == ObjectType.BgObject)
                bg((nint)o);
            Visit(o, depth + 1, ref visited, bg);
            o = o->NextSiblingObject;
        }
        while (o != null && o != first);
    }
}
