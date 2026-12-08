using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;
using RenderCamera = FFXIVClientStructs.FFXIV.Client.Graphics.Render.Camera;

namespace FFXIVLumina.Features.Hair;

/// <summary>
/// Hair light (Hair/hair.hlsl, where the technique and the reasoning are): sunlight through thin hair, added into the
/// game's LightDiffuse for hair (CHARA shader type 3) so its composite tints it with the hair's colour.
///
/// Thickness source: the sun cascades (RTM+0x128) do not hold the player at all (the character reads the ground
/// behind it there). The game shadows the character with its own per-character sun camera instead: a
/// Camera_SpecialShadow in ShadowManager+0x268[32] (orthographic, about 2.5 m wide around it, along the sun),
/// rendered into the shared special-shadow map RTM+0x138 (D16, standard Z) inside the sun's shadow function at C/3/0x28,
/// with a viewport of cam+0x298 × the map width. That map is
/// re-rendered for every light that uses it, so it is copied at C/3/0x2A, right after the sun's use. The cascades give
/// only whether scenery blocks the sun. Hair outside that camera's box (other characters) gets nothing.
///
/// Callbacks (type 0xE, Flags 0, state put back by D3D11State): the copy at C/3/0x2A; the opaque hair at C/3/0x5F0
/// (after the lights, the SSS blur, SSGI and Skylighting) into RTM+0x58; the soft-edge layer (semitransparent G-buffer
/// RTM+0x98.., view position +0x118) at C/5/0xFFFFF0, the end of stage 5, into RTM+0xD0.
/// Debug views (HAIR_DEBUG) draw into the scene colour at C/6/0xFFFFF5. That is the first point where it holds the lit
/// image, since the stage-6 composites overwrite anything drawn before.
/// </summary>
internal sealed unsafe class HairFeature : Feature
{
    private const string ShaderFile = "Hair/hair.hlsl";
    private const uint CopyKey = 0xC300002A;   // after the sun's shadow function (0x28), before the lights (0x32)
    private const uint OpaqueKey = 0xC30005F0, OpaqueBindKey = 0xC30005EF, OpaqueUnbindKey = 0xC30005F1;
    private const uint EdgeKey = 0xC5FFFFF0, EdgeBindKey = 0xC5FFFFEF, EdgeUnbindKey = 0xC5FFFFF1;
    // Debug view: end of stage 6, right after the composites that show this feature's light.
    // - Drawn earlier, it would be overwritten.
    // - It runs after the other G-buffer features' views (Skylighting is 0xC6FFFFF0), matching the pass order.
    private const uint DebugKey = 0xC6FFFFF5, DebugBindKey = 0xC6FFFFF4, DebugUnbindKey = 0xC6FFFFF6;

    // RenderTargetManager: opaque G0, G1, G2, G4, view position, LightDiffuse; the
    // semitransparent set; the cascade atlas; the special-shadow map; the scene colour; the render size
    private const int MaxCascades = 5;

    // ShadowManager: the per-character special-shadow cameras and their viewport share of the map
    private const int SpecialCameras = 32;

    private const uint FormatR16Unorm = 56;

    [StructLayout(LayoutKind.Sequential)]
    private struct Pipeline
    {
        public uint MapWidth, MapHeight;   // the copy's size (RTM+0x138's when built)
        public nint Vs, Apply, Debug, BlendAdd, BlendReplace, DepthOff, Rasterizer, Constants, MapCopy, MapCopySrv;
    }

    private const int PipelineHeader = 8;   // MapWidth and MapHeight come before the object pointers

    /// <summary>cbuffer HairFrame.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Constants
    {
        public Vector4 ViewRow0, ViewRow1, ViewRow2, SunView;
        public Matrix4x4 Shadow0, Shadow1, Shadow2, Shadow3, Shadow4;
        public Vector4 Range0, Range1, Size;
        public Matrix4x4 Special;
        public Vector4 SpecialInfo;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Layer
    {
        public KernelTexture* G0, G1, G2, G4, ViewPosition, Atlas, Target;
        public nint Map;             // the copy of the special-shadow map
        public uint Width, Height;   // the target's viewport
        public Constants Constants;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct CopyArg
    {
        public nint Destination;
        public KernelTexture* Source;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Arg
    {
        public Pipeline* Pipeline;
        public int Debug;   // 1: draw PSDebug with the replace blend, else PSApply with the add blend
        public Layer Layer;
    }


    private static nint shadowManagerSlot;   // found once per session

    private readonly HashSet<nint> readable = new();
    private readonly Matrix4x4[] shadow = new Matrix4x4[MaxCascades];
    private readonly float[] range = new float[MaxCascades];
    // The variant is the special-shadow map's size, packed as width << 16 | height. The pipeline holds a copy of it.
    private ShaderProgram<Pipeline> program = null!;
    private string state = "";
    private int debugMode;
    private int cascades;
    private int sunCharacterCameras;
    private float specialTexelMm, specialWidthM;
    private bool boxInView;

    protected override void Setup()
    {
        program = AddShaders<Pipeline>(ShaderFile, Build, offset: PipelineHeader);
        Host.Profiler.Add("hair", "C/3 Lumina hair map copy", CopyKey - 1, CopyKey + 1);
        Host.Profiler.Add("hair", "C/3 Lumina hair", OpaqueBindKey - 1, OpaqueUnbindKey + 1);
        Host.Profiler.Add("hair", "C/5 Lumina hair edges", EdgeBindKey - 1, EdgeUnbindKey + 1);
        Host.Profiler.Add("hair", "C/6 Lumina hair debug view", DebugBindKey - 1, DebugUnbindKey + 1);
    }

    public override string Id => "hair";
    public override string Title => "Hair light";
    // Sunlight shines through thin hair: backlit strands and the soft edges of a hairstyle glow in the hair's colour,
    // while thick hair, and hair with the head behind it, stays dark. The thickness comes from the game's own shadow
    // map of your character.
    public override string Summary => "Lets sunlight shine through thin hair.";

    public override string Status
    {
        get
        {
            if (!Enabled)
                return "off";
            if (program.Current == null)
                return program.Error == null ? "on; compiling the shaders" : $"on; shaders failed: {program.Error}";
            var text = $"on; {state}";
            return program.Error == null ? text : $"{text}; last recompile failed (old shaders kept): {program.Error}";
        }
    }

    public override object? DebugState => new
    {
        state,
        compileError = program.Error,
        debugMode,
        cascades,
        sunCharacterCameras,
        specialWidthM,
        specialTexelMm,
        boxInView,
        cascadeRangesM = string.Join(" ", range.Take(cascades).Select(r => r.ToString("0.0"))),
        keys = $"copy 0x{CopyKey:X8}, 0x{OpaqueKey:X8} 0x{EdgeKey:X8}" + (debugMode != 0 ? $" debug 0x{DebugKey:X8}" : ""),
    };

    protected override string? OnEnable()
    {
        state = "waiting for the first frame";
        if (shadowManagerSlot == 0)
        {
            try
            {
                var site = Plugin.SigScanner.ScanText(KernelOffsets.Signatures.ShadowManager);   // Dalamud's scanner: the module is already mapped
                shadowManagerSlot = site + 7 + *(int*)(site + 3);
            }
            catch (Exception e)
            {
                Log.Warning($"hair: ShadowManager signature not found ({e.Message})");
                return "the game's ShadowManager was not found (game patch?): hair light stays off";
            }
        }
        program.Request(SpecialMapSize());   // the base class rebuilds this size after shader changes
        return null;
    }

    // the special-shadow map's allocated size, packed as the pipeline's variant
    private static int SpecialMapSize()
    {
        var rtm = RenderTargetManager.Instance();
        var map = rtm == null ? null : *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.SpecialShadow);
        return map == null ? 0 : Pack(map->AllocatedWidth, map->AllocatedHeight);
    }

    private static int Pack(uint width, uint height) => (int)((width & 0xFFFF) << 16 | (height & 0xFFFF));

    public override void Record(nint context)
    {
        debugMode = Host.DebugMode(this, "HAIR_DEBUG");
        var pipeline = program.Current;
        if (pipeline == null)
            return;
        var rtm = RenderTargetManager.Instance();
        var m = Manager.Instance();
        var camera = m == null ? null : m->MainCamera;
        if (rtm == null || camera == null || camera->IsOrtho)
        {
            state = "waiting for the render targets and a perspective camera";
            return;
        }
        var atlas = *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.ShadowAtlas);
        var map = *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.SpecialShadow);
        if (!Ready(atlas) || atlas->AllocatedWidth == 0 || map == null || map->D3D11Texture2D == null)
        {
            state = "no sun shadow maps (shadows off?): nothing added";
            return;
        }
        if (map->AllocatedWidth != pipeline->MapWidth || map->AllocatedHeight != pipeline->MapHeight)
        {
            // the shadow resolution changed: a pipeline with a copy of the new size is built on a worker
            state = program.Request(Pack(map->AllocatedWidth, map->AllocatedHeight)) == BuildState.Building
                ? "resizing the map copy: nothing added" : "could not size the map copy: nothing added";
            return;
        }
        var tiles = (int)Math.Clamp(atlas->AllocatedHeight / atlas->AllocatedWidth, 1, MaxCascades);

        // the main view's rotation rows and position; everything relative to it
        var view = *(Matrix4x4*)&camera->ViewMatrix;
        var t = new Vector3(view.M41, view.M42, view.M43);
        var row0 = new Vector3(view.M11, view.M12, view.M13);
        var row1 = new Vector3(view.M21, view.M22, view.M23);
        var row2 = new Vector3(view.M31, view.M32, view.M33);
        var camPos = -new Vector3(Vector3.Dot(t, row0), Vector3.Dot(t, row1), Vector3.Dot(t, row2));
        var toCameraRelative = Matrix4x4.CreateTranslation(camPos);

        cascades = 0;
        sunCharacterCameras = 0;
        var special = Matrix4x4.Identity;
        var specialInfo = Vector4.Zero;
        ModuleInfo.BeginReadScope();
        try
        {
            var lightDir = Vector3.Zero;   // the sun's travel, from cascade 0
            for (var i = 0; i < tiles; i++)
            {
                var sc = m->Views[KernelOffsets.MainView].SubViews[i].Camera;
                if (sc == null || !Readable(sc))
                    break;
                var cv = *(Matrix4x4*)&sc->ViewMatrix;
                cv.M14 = 0; cv.M24 = 0; cv.M34 = 0; cv.M44 = 1;
                var cp = *(Matrix4x4*)&sc->ProjectionMatrix2;
                if (!(MathF.Abs(cp.M33) > 1e-6f) || !float.IsFinite(cp.M11 + cp.M22 + cp.M33 + cv.M41))
                    break;
                shadow[i] = toCameraRelative * (cv * cp);
                range[i] = 1f / MathF.Abs(cp.M33);
                if (i == 0)
                    lightDir = -new Vector3(cv.M13, cv.M23, cv.M33);
                cascades++;
            }

            // the sun's per-character camera: orthographic, looking along the cascades' light
            var sm = shadowManagerSlot == 0 ? null : *(byte**)shadowManagerSlot;
            RenderCamera* found = null;
            var cameraList = stackalloc nint[SpecialCameras];
            if (sm != null && cascades > 0
                && ModuleInfo.TryRead((nint)(sm + KernelOffsets.SpecialShadowCameras), SpecialCameras * 8, (byte*)cameraList))
            {
                for (var i = 0; i < SpecialCameras; i++)
                {
                    var sc = (RenderCamera*)cameraList[i];
                    if (sc == null || !Readable(sc))
                        continue;
                    var cp = *(Matrix4x4*)&sc->ProjectionMatrix2;
                    if (MathF.Abs(cp.M44 - 1f) > 1e-4f || MathF.Abs(cp.M34) > 1e-6f || !(MathF.Abs(cp.M33) > 1e-6f))
                        continue;
                    var cv = *(Matrix4x4*)&sc->ViewMatrix;
                    var dir = -new Vector3(cv.M13, cv.M23, cv.M33);
                    if (Vector3.Dot(dir, lightDir) < 0.999f)
                        continue;
                    sunCharacterCameras++;
                    found = sc;
                }
            }
            if (sunCharacterCameras == 1)
            {
                var cv = *(Matrix4x4*)&found->ViewMatrix;
                cv.M14 = 0; cv.M24 = 0; cv.M34 = 0; cv.M44 = 1;
                var cp = *(Matrix4x4*)&found->ProjectionMatrix2;
                var scale = *(float*)((byte*)found + KernelOffsets.SpecialShadowViewportScale);
                var box = cv * cp;
                if (scale is > 0.01f and <= 1f && float.IsFinite(box.M41 + box.M42 + box.M43))
                {
                    special = toCameraRelative * box;
                    specialInfo = new Vector4(scale, 1f / MathF.Abs(cp.M33), map->AllocatedWidth, 1);
                    specialWidthM = 2f / MathF.Abs(cp.M11);
                    specialTexelMm = specialWidthM * 1000f / (scale * map->AllocatedWidth);
                    boxInView = BoxInView(box, view * *(Matrix4x4*)&camera->ProjectionMatrix2);
                }
            }
        }
        finally
        {
            ModuleInfo.EndReadScope();
        }
        if (cascades == 0)
        {
            state = "no cascade cameras: nothing added";
            return;
        }
        if (specialInfo.W == 0)
        {
            state = sunCharacterCameras == 0
                ? "no per-character sun shadow this frame (character shadows off, or no sun): nothing added"
                : $"{sunCharacterCameras} per-character sun shadows share one map: nothing added";
            return;
        }
        if (!boxInView)
        {
            state = "the character's shadow box is off screen: nothing to do";
            return;
        }

        // the light in view space (toward it): w = Σ_j L_j · row_j
        var sun = GameEnvironment.ReadSunDirection();
        var sunView = Vector3.Zero;
        var haveSun = MathF.Abs(sun.Length() - 1f) < 0.05f;
        if (haveSun)
            sunView = Vector3.Normalize(sun.X * row0 + sun.Y * row1 + sun.Z * row2);

        var c = new Constants
        {
            ViewRow0 = new Vector4(row0, 0), ViewRow1 = new Vector4(row1, 0), ViewRow2 = new Vector4(row2, 0),
            SunView = new Vector4(sunView, haveSun ? 1 : 0),
            Shadow0 = shadow[0], Shadow1 = shadow[1], Shadow2 = shadow[2], Shadow3 = shadow[3], Shadow4 = shadow[4],
            Range0 = new Vector4(range[0], range[1], range[2], range[3]),
            Range1 = new Vector4(range[4], cascades, atlas->AllocatedWidth, 0),
            Special = special,
            SpecialInfo = specialInfo,
        };

        uint rw = rtm->Resolution_Width, rh = rtm->Resolution_Height;
        var copy = pipeline->MapCopySrv;
        var opaque = MakeLayer((byte*)rtm, KernelOffsets.RenderTargets.G0, KernelOffsets.RenderTargets.G1, KernelOffsets.RenderTargets.G2, KernelOffsets.RenderTargets.G4, rtm->ViewPosition, KernelOffsets.RenderTargets.Diffuse, atlas, copy, rw, rh, 0, c);
        var edge = MakeLayer((byte*)rtm, KernelOffsets.RenderTargets.EdgeG0, KernelOffsets.RenderTargets.EdgeG1, KernelOffsets.RenderTargets.EdgeG2, KernelOffsets.RenderTargets.EdgeG4, *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.EdgeViewPosition), KernelOffsets.RenderTargets.EdgeDiffuse, atlas,
                             copy, rw, rh, 1, c);
        if (opaque == null)
        {
            state = "waiting for the G-buffer";
            return;
        }

        if (!PushCopy(context, pipeline->MapCopy, map))
        {
            state = "command memory full";
            return;
        }
        var pushed = PushLayer(context, OpaqueBindKey, OpaqueKey, OpaqueUnbindKey, opaque.Value);
        var edges = edge != null && PushLayer(context, EdgeBindKey, EdgeKey, EdgeUnbindKey, edge.Value);
        if (!pushed)
        {
            state = "command memory full or the tunables buffer (LuminaParams) could not be bound";
            return;
        }

        if (debugMode != 0)
        {
            var scene = *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.SceneColor);
            var source = debugMode == 2 ? edge : opaque;
            if (source != null && Ready(scene) && Rtv(scene) != 0)
            {
                var d = source.Value;
                d.Target = scene;
                d.Constants.Size = new Vector4(d.Width, d.Height, rw != 0 ? rw : scene->ActualWidth,
                                               rh != 0 ? rh : scene->ActualHeight);
                d.Width = (uint)d.Constants.Size.Z;
                d.Height = (uint)d.Constants.Size.W;
                if (Host.Params.PushBind(context, DebugBindKey))
                {
                    RenderHook.PushCallback(context, DebugKey, &Run, new Arg { Pipeline = pipeline, Debug = 1, Layer = d });
                    Host.Params.PushUnbind(context, DebugUnbindKey);
                }
            }
        }
        state = $"{opaque.Value.Width}×{opaque.Value.Height}, character map {specialWidthM:0.0} m at " +
                $"{specialTexelMm:0.0} mm/texel, {cascades} cascades" +
                (edges ? $", soft edges {edge!.Value.Width}×{edge.Value.Height}" : ", no soft-edge layer") +
                (haveSun ? "" : ", no sun direction") + (debugMode != 0 ? $", debug view {debugMode}" : "");
    }

    /// <summary>Whether any of the box (clip of <paramref name="box"/> in 0..1 depth, ±1 xy) lies inside the main
    /// view's frustum: false only when all eight corners are outside one clip plane.</summary>
    private static bool BoxInView(Matrix4x4 box, Matrix4x4 viewProj)
    {
        if (!Matrix4x4.Invert(box, out var inv))
            return true;
        var outside = stackalloc int[5];
        for (var i = 0; i < 8; i++)
        {
            var w = Vector4.Transform(new Vector4((i & 1) != 0 ? 1 : -1, (i & 2) != 0 ? 1 : -1, (i & 4) != 0 ? 1 : 0, 1), inv);
            var p = Vector4.Transform(new Vector4(w.X / w.W, w.Y / w.W, w.Z / w.W, 1), viewProj);
            if (p.X < -p.W) outside[0]++;
            if (p.X > p.W) outside[1]++;
            if (p.Y < -p.W) outside[2]++;
            if (p.Y > p.W) outside[3]++;
            if (p.W < 0) outside[4]++;
        }
        for (var k = 0; k < 5; k++)
            if (outside[k] == 8)
                return false;
        return true;
    }

    /// <summary>One layer's inputs and viewport; null when its targets are not there or not of one size.</summary>
    private static Layer? MakeLayer(byte* rtm, int g0o, int g1o, int g2o, int g4o, KernelTexture* vp, int targeto,
                                    KernelTexture* atlas, nint map, uint renderW, uint renderH, int layer, Constants c)
    {
        var g0 = *(KernelTexture**)(rtm + g0o);
        var g1 = *(KernelTexture**)(rtm + g1o);
        var g2 = *(KernelTexture**)(rtm + g2o);
        var g4 = *(KernelTexture**)(rtm + g4o);
        var target = *(KernelTexture**)(rtm + targeto);
        if (!Ready(g0) || !Ready(g1) || !Ready(g2) || !Ready(g4) || !Ready(vp) || Rtv(target) == 0 || map == 0)
            return null;
        uint allocW = g0->AllocatedWidth, allocH = g0->AllocatedHeight;
        if (allocW == 0 || allocH == 0 || vp->AllocatedWidth != allocW || target->AllocatedWidth != allocW
            || g4->AllocatedWidth != allocW || g1->AllocatedWidth != allocW || g2->AllocatedWidth != allocW)
            return null;
        // the render size is the opaque set's; a smaller semitransparent set scales it
        var opaque = *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.G0);
        uint w = renderW, h = renderH;
        if (opaque != null && opaque->AllocatedWidth != 0 && opaque->AllocatedWidth != allocW)
        {
            w = (uint)((ulong)renderW * allocW / opaque->AllocatedWidth);
            h = (uint)((ulong)renderH * allocH / Math.Max(opaque->AllocatedHeight, 1u));
        }
        if (w == 0 || h == 0 || w > allocW || h > allocH)
            (w, h) = (Math.Min(g0->ActualWidth, allocW), Math.Min(g0->ActualHeight, allocH));
        if (w == 0 || h == 0)
            return null;
        c.Range1.W = layer;
        c.Size = new Vector4(w, h, w, h);
        return new Layer
        {
            G0 = g0, G1 = g1, G2 = g2, G4 = g4, ViewPosition = vp, Atlas = atlas, Target = target, Map = map,
            Width = w, Height = h, Constants = c,
        };
    }

    private bool PushLayer(nint context, uint bindKey, uint key, uint unbindKey, in Layer layer)
    {
        if (!Host.Params.PushBind(context, bindKey))
            return false;
        var ok = RenderHook.PushCallback(context, key, &Run, new Arg { Pipeline = program.Current, Layer = layer });
        Host.Params.PushUnbind(context, unbindKey);
        return ok;
    }

    private static bool PushCopy(nint context, nint destination, KernelTexture* source) =>
        RenderHook.PushCallback(context, CopyKey, &RunCopy, new CopyArg { Destination = destination, Source = source });

    /// <summary>A type-0xE callback with Flags 0: the engine neither saves nor resets state around it, so each body
    /// puts back what it changes (D3D11State). Not flag bit 0 (SetDefaultState around the callback, caches invalidated
    /// after it): with that flag anywhere between stage 4 and the water's stage-9 draws, even a callback that draws
    /// nothing turns the water's surface white (flag 1 at C/5/0x5F0, C/5/0xFFFFF0 or C/6/0x10 does; flag 0 at
    /// C/5/0xFFFFF0 does not).</summary>
    // camera objects found readable (cascade and special-shadow cameras live as long as the ShadowManager)
    private bool Readable(RenderCamera* camera)
    {
        if (readable.Contains((nint)camera))
            return true;
        var probe = stackalloc byte[KernelOffsets.SpecialShadowViewportScale + 4];
        if (!ModuleInfo.TryRead((nint)camera, KernelOffsets.SpecialShadowViewportScale + 4, probe))
            return false;
        if (readable.Count > 64)
            readable.Clear();
        readable.Add((nint)camera);
        return true;
    }

    private static bool Ready(KernelTexture* t) => t != null && t->D3D11ShaderResourceView != null;

    private static nint Srv(KernelTexture* t) => t == null ? 0 : (nint)t->D3D11ShaderResourceView;

    private static nint Rtv(KernelTexture* t)
    {
        var rtvs = t == null ? null : (nint*)t->MipRenderTargets;
        return rtvs == null ? 0 : rtvs[0];
    }

    // ---- render thread ----

    [UnmanagedCallersOnly]
    private static void Run(void* argument)
    {
        try
        {
            RunBody(argument);
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("hair", nameof(Run), e);
        }
    }

    /// <summary>The special-shadow map (D16, R16_TYPELESS) into our R16_UNORM copy: CopyResource (context vtable 47).</summary>
    [UnmanagedCallersOnly]
    private static void RunCopy(void* argument)
    {
        try
        {
            var a = (CopyArg*)argument;
            var ctx = RenderHook.D3DContext();
            var source = a->Source == null ? 0 : (nint)a->Source->D3D11Texture2D;
            if (ctx != 0 && source != 0 && a->Destination != 0)
                ((delegate* unmanaged<nint, nint, nint, void>)(*(void***)ctx)[47])(ctx, a->Destination, source);
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("hair", nameof(RunCopy), e);
        }
    }

    private static void RunBody(void* argument)
    {
        var a = (Arg*)argument;
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        var p = a->Pipeline;
        var l = &a->Layer;
        var rtv = Rtv(l->Target);
        var srv = stackalloc nint[7];
        srv[0] = Srv(l->G0); srv[1] = Srv(l->G1); srv[2] = Srv(l->G2); srv[3] = Srv(l->G4);
        srv[4] = Srv(l->ViewPosition); srv[5] = Srv(l->Atlas); srv[6] = l->Map;
        for (var i = 0; i < 7; i++)
            if (srv[i] == 0)
                return;
        if (rtv == 0)
            return;
        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            D3D11.UpdateSubresource(ctx, p->Constants, &l->Constants);
            D3D11State.SetRenderTarget(ctx, rtv);
            D3D11State.SetGraphicsShaders(ctx, p->Vs, a->Debug != 0 ? p->Debug : p->Apply);
            D3D11State.PsSetConstantBuffer(ctx, p->Constants);
            D3D11State.PsSetShaderResources(ctx, 7, srv);
            var viewport = new D3D11.Viewport { Width = l->Width, Height = l->Height, MaxDepth = 1 };
            D3D11State.SetDrawState(ctx, p->Rasterizer, a->Debug != 0 ? p->BlendReplace : p->BlendAdd, p->DepthOff,
                                    viewport);
            D3D11.Draw(ctx, 3, 0);
            for (var i = 0; i < 7; i++)
                srv[i] = 0;
            D3D11State.PsSetShaderResources(ctx, 7, srv);
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);
        }
    }

    // ---- main thread: creating and releasing ----

    // Runs on a worker thread, so it must not touch the feature or game memory. The map size comes in as the variant.
    private static void Build(ShaderBuilder s, Pipeline* p)
    {
        p->Vs = s.Vertex("VSFull", ("HAIR_PASS", "1"));
        p->Apply = s.Pixel("PSApply", ("HAIR_PASS", "1"));
        p->Debug = s.Pixel("PSDebug", ("HAIR_PASS", "2"));

        // LightDiffuse += ours (RGB; R11G11B10 has no alpha)
        var blend = new D3D11.BlendDesc
        {
            Rt0 = new D3D11.RenderTargetBlendDesc
            {
                BlendEnable = 1, SrcBlend = D3D11.BlendOne, DestBlend = D3D11.BlendOne, BlendOp = D3D11.BlendOpAdd,
                SrcBlendAlpha = D3D11.BlendZero, DestBlendAlpha = D3D11.BlendOne, BlendOpAlpha = D3D11.BlendOpAdd,
                WriteMask = 0x7,
            },
        };
        p->BlendAdd = s.Blend(blend);
        blend.Rt0 = new D3D11.RenderTargetBlendDesc
        {
            BlendEnable = 0, SrcBlend = D3D11.BlendOne, DestBlend = D3D11.BlendZero, BlendOp = D3D11.BlendOpAdd,
            SrcBlendAlpha = D3D11.BlendOne, DestBlendAlpha = D3D11.BlendZero, BlendOpAlpha = D3D11.BlendOpAdd,
            WriteMask = 0xF,
        };
        p->BlendReplace = s.Blend(blend);
        p->DepthOff = s.DepthStencil(new D3D11.DepthStencilDesc
        {
            DepthFunc = 8, StencilReadMask = 0xFF, StencilWriteMask = 0xFF,
            FrontFail = 1, FrontDepthFail = 1, FrontPass = 1, FrontFunc = 8,
            BackFail = 1, BackDepthFail = 1, BackPass = 1, BackFunc = 8,
        });
        p->Rasterizer = s.Rasterizer(new D3D11.RasterizerDesc { FillMode = 3, CullMode = 1, DepthClipEnable = 1 });
        p->Constants = s.ConstantBuffer((uint)sizeof(Constants));

        // the copy of the special-shadow map, at the size the variant gives (Record rebuilds when it changes)
        uint mapWidth = (uint)s.Variant >> 16, mapHeight = (uint)s.Variant & 0xFFFF;
        if (mapWidth != 0 && mapHeight != 0)
        {
            (p->MapCopy, p->MapCopySrv, _) = Gpu.Texture(mapWidth, mapHeight, FormatR16Unorm, uav: false);
            p->MapWidth = mapWidth;
            p->MapHeight = mapHeight;
        }
    }
}
