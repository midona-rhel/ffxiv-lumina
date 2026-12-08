using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;
using RenderCamera = FFXIVClientStructs.FFXIV.Client.Graphics.Render.Camera;

namespace FFXIVLumina.Features.Skylighting;

/// <summary>
/// Skylighting (Skylighting/skylighting.hlsl, where the technique and the reasoning are): sky visibility per BG pixel
/// from a probe grid around the camera that averages orthographic depth captures taken along sky directions
/// (TopDownCapture, shared with the bed map), written into the G-buffer's sky-visibility channel G3.b with a MIN blend,
/// so the game's own BG composite occludes its ambient light with it.
/// Captures are amortised: a burst of <see cref="BurstNew"/> on a new grid (first frame, teleport), <see cref="BurstMove"/>
/// each time the camera has moved <see cref="MoveDistance"/> yalms, none while it stays.
/// One type-0xE callback at C/3/0x5E8 (after the sun-mask pass at 0x14..0x28, which also reads G3.b, after SSGI at
/// 0x5D0 and the SSS blur at 0x5DC): probe update (only on frames with a shot or a grid move) → full-screen MIN into G3.
/// Pushed with flag bit 0: the engine resets its state cache after it.
/// Debug views (SKYLIGHT_DEBUG): 3 in the pass itself; the others replace the scene colour at C/6/0xFFFFF0, the first
/// point after the pass where the scene colour holds the lit image (the stage-6 composites overwrite it before then).
/// </summary>
internal sealed unsafe class SkylightingFeature : Feature
{
    private const string ShaderFile = "Skylighting/skylighting.hlsl";
    private const uint Key = 0xC30005E8;
    private const uint ParamsBindKey = 0xC30005E7, ParamsUnbindKey = 0xC30005E9;
    private const uint ProbesKey = 0xC30005E1;   // the probe update, its own profiler range
    // the debug views that show in the scene colour: end of stage 6, right after the composites that turn this pass's
    // G3.b into the lit image (drawn earlier, they would be overwritten); after Wetness's and Clustered lighting's
    // views and before Hair's, in the order the passes run
    private const uint DebugKey = 0xC6FFFFF0;
    private const uint DebugParamsBindKey = 0xC6FFFFEF, DebugParamsUnbindKey = 0xC6FFFFF1;

    // skylighting.hlsl GRID, CELL
    public const int GridX = 128, GridY = 32, GridZ = 128;
    public static readonly Vector3 CellSize = new(1.5f, 2f, 1.5f);
    private const float JumpDistance = 40f;   // camera moved further: the probes start over
    private const float MoveDistance = 6f;
    private const int BurstNew = 48, BurstMove = 8, MaxSamples = 64;

    private const int RtmG0 = 0x20, RtmG3 = 0x38, RtmSceneColour = 0x68, RtmViewPosition = 0x110, RtmRenderSize = 0x428;
    private const int TextureFormat = 0x58, TextureSrv = 0x70, TextureRtvs = 0x80;
    private const uint FormatRgba16F = 0x2460;
    private const uint DxgiR32Uint = 42;

    private const int RetireFrames = 4;
    private const long RetireMilliseconds = 500;

    [StructLayout(LayoutKind.Sequential)]
    private struct Pipeline
    {
        public nint Update, Vs, Apply, Debug, BlendMin, BlendReplace, DepthOff, Rasterizer, Constants;
    }

    private const int PipelineObjects = 9;

    /// <summary>The probe atlas (R32_UINT, (GridX·GridY) × (GridZ·3)).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Targets
    {
        public nint Probes, ProbesSrv, ProbesUav;
    }

    private const int TargetObjects = 3;

    /// <summary>cbuffer SkyFrame (256 bytes).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Constants
    {
        public Vector4 InvView0, InvView1, InvView2, ViewT;
        public Vector4 CapRight, CapUp, CapForward, CapEye, CapProj, CapDepth;
        public Vector4 Dir, Open;
        public int OriginX, OriginY, OriginZ, AddShot;
        public int OldOriginX, OldOriginY, OldOriginZ, ResetAll;
        public uint Width, Height, CaptureResolution, MaxSamples;
        public Vector4 Bed;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Arg
    {
        public Pipeline* Pipeline;
        public Targets* Targets;
        public KernelTexture* G0, G3, ViewPosition, SceneColour, Capture;
        public nint Bed;
        public int RunUpdate;
        public Constants Constants;
    }

    private readonly record struct Retired(nint Block, int Count, long Frame, long Tick);

    private readonly FeatureManager manager;
    private readonly IPluginLog log;
    private readonly List<Retired> retired = new();
    private readonly PipelineBuild build = new();   // compiles and creates on a worker (Core/PipelineBuild.cs)
    private Pipeline* pipeline;
    private Targets* targets;
    private string? compiledSource;   // the source the pipeline was built, or is being built, from
    private string? compileError;
    private string state = "";
    private int debugMode;
    private long frame;
    private long lastRecordTick;
    private TopDownCapture? capture;
    private string? captureError;

    // the grid as the GPU has it (origin of the last update pass) and as the next update makes it
    private bool haveGrid, resetPending;
    private int gx, gy, gz, nx, ny, nz;
    private Vector3 lastCamera, burstAt;
    private long shots;
    private TopDownCapture.SkyShot lastShot;
    private bool haveShot;

    public SkylightingFeature(FeatureManager manager, IPluginLog log)
    {
        this.manager = manager;
        this.log = log;
        manager.Profiler.Add("skylight", "C/3 Lumina skylighting", ParamsBindKey - 1, ParamsUnbindKey + 1);
        manager.Profiler.Add("skylight", "C/3 Lumina skylight probes", ProbesKey - 1, ProbesKey + 1);
        manager.Profiler.Add("skylight", "C/3 Lumina bed tile", 0xC30005E3, 0xC30005E5);
        manager.Profiler.Add("skylight", "C/6 Lumina skylighting debug view", DebugParamsBindKey - 1, DebugParamsUnbindKey + 1);
    }

    public override string Id => "skylight";
    public override string Title => "Skylighting";
    // Occludes the sky's ambient light under roofs, overhangs, trees and in canyons: depth captures of the scenery
    // taken from sky directions around the camera give each background pixel the share of the sky it sees, which goes
    // into the game's own sky-visibility channel. Background only (the game's character composite has no such
    // channel).
    public override string Summary => "Darkens the sky's light under roofs, trees and overhangs.";
    public override IReadOnlyList<string> TunableFiles => [ShaderFile];

    public override string Status
    {
        get
        {
            if (!Enabled)
                return "off";
            if (pipeline == null)
                return compileError == null ? "on; compiling the shaders" : $"on; shaders failed: {compileError}";
            var text = $"on; {state}";
            return compileError == null ? text : $"{text}; last recompile failed (old shaders kept): {compileError}";
        }
    }

    public override object? DebugState => new
    {
        state,
        compileError,
        captureError,
        debugMode,
        grid = haveGrid ? $"{gx},{gy},{gz}" : null,
        shots,
        pending = capture?.SkyPending,
        capture = capture?.State,
        captureRecordMs = capture?.CaptureRecordMs,
        bedTiles = capture?.BakedTiles,
        bedTerritory = capture?.Territory,
        bedReady = capture?.Bed.Ready,
        lastShot = haveShot ? $"dir {lastShot.Direction} proj {lastShot.Proj} depth {lastShot.DepthTerms}" : null,
        key = $"0x{Key:X8}",
    };

    protected override string? OnEnable()
    {
        compiledSource = null;
        compileError = null;
        haveGrid = false;
        haveShot = false;
        state = "waiting for the first frame";
        capture = TopDownCapture.Acquire(out captureError);
        if (capture == null)
            return captureError;
        try
        {
            StartBuild();
        }
        catch (Exception e)
        {
            log.Error($"skylight: {e.Message}");
            return FirstLine(e.Message);
        }
        return null;
    }

    protected override void OnDisable()
    {
        build.Cancel();
        Retire(ref pipeline);
        Retire(ref targets);
        compiledSource = null;
        compileError = null;
        haveGrid = false;
        haveShot = false;
        if (capture != null)
            capture.SkyPending = 0;
    }

    public override void ShadersChanged()
    {
        if (!Enabled)
            return;
        try
        {
            StartBuild();
        }
        catch (Exception e)
        {
            compileError = FirstLine(e.Message);
            log.Error($"skylight: cannot read the shaders, keeping the previous ones: {e.Message}");
        }
    }

    // compiles on a worker (PipelineBuild); the old pipeline, or none, is used until TakeBuild swaps the new one in
    private void StartBuild()
    {
        var path = manager.ShaderPath(ShaderFile);
        var source = ShaderSource.Load(path, manager.Values, manager.ParamLayout);
        if (source == compiledSource)
            return;
        compiledSource = source;
        var defines = manager.Defines.ToList();
        var device = Device3D();
        build.Start(device, () => (nint)Build(device, source, path, defines), b => ReleaseBlock(b, PipelineObjects));
    }

    private void TakeBuild()
    {
        if (!build.TryTake(out var built, out var error))
            return;
        if (error != null)
        {
            compileError = FirstLine(error);
            log.Error(pipeline == null ? $"skylight: shaders failed: {error}" : $"skylight: recompile failed, keeping the previous shaders: {error}");
            return;
        }
        if (!Enabled)
        {
            ReleaseBlock(built, PipelineObjects);
            return;
        }
        Retire(ref pipeline);
        pipeline = (Pipeline*)built;
        compileError = null;
    }

    private static Vector3 MainCameraPosition(RenderCamera* camera)
    {
        var view = *(Matrix4x4*)&camera->ViewMatrix;
        var t = new Vector3(view.M41, view.M42, view.M43);
        return -new Vector3(Vector3.Dot(t, new Vector3(view.M11, view.M12, view.M13)),
                            Vector3.Dot(t, new Vector3(view.M21, view.M22, view.M23)),
                            Vector3.Dot(t, new Vector3(view.M31, view.M32, view.M33)));
    }

    /// <summary>Main thread, before the game's render update: the grid's next origin and the shots it needs.</summary>
    public override void Update()
    {
        debugMode = manager.DebugMode(this, "SKYLIGHT_DEBUG");
        frame++;
        TakeBuild();
        var now = Environment.TickCount64;
        for (var i = retired.Count - 1; i >= 0; i--)
        {
            var r = retired[i];
            if (frame - r.Frame < RetireFrames || now - r.Tick < RetireMilliseconds)
                continue;
            ReleaseBlock(r.Block, r.Count);
            retired.RemoveAt(i);
        }
        if (!Enabled || pipeline == null || capture == null)
            return;
        var m = Manager.Instance();
        var camera = m == null ? null : m->MainCamera;
        if (camera != null && !camera->IsOrtho)
        {
            var cam = MainCameraPosition(camera);
            if (float.IsFinite(cam.X) && float.IsFinite(cam.Y) && float.IsFinite(cam.Z))
            {
                nx = (int)MathF.Floor(cam.X / CellSize.X) - GridX / 2;
                ny = (int)MathF.Floor(cam.Y / CellSize.Y) - GridY / 2;
                nz = (int)MathF.Floor(cam.Z / CellSize.Z) - GridZ / 2;
                if (!haveGrid || Vector3.Distance(cam, lastCamera) > JumpDistance)
                {
                    resetPending = true;
                    capture.SkyPending = BurstNew;
                    burstAt = cam;
                }
                else if (Vector3.Distance(cam, burstAt) > MoveDistance)
                {
                    capture.SkyPending = Math.Max(capture.SkyPending, BurstMove);
                    burstAt = cam;
                }
                lastCamera = cam;
                capture.SkyCentre = new Vector3((nx + GridX / 2) * CellSize.X, (ny + GridY / 2) * CellSize.Y,
                                                (nz + GridZ / 2) * CellSize.Z);
            }
        }
        capture.RequestSky();
        if (debugMode == 4)
            capture.RequestBed();
        capture.Update();
    }

    public override void Record(nint context)
    {
        if (pipeline == null || capture == null)
            return;
        capture.Record(context);
        var rtm = (byte*)RenderTargetManager.Instance();
        if (rtm == null)
        {
            state = "waiting for the render targets";
            return;
        }
        var g0 = *(KernelTexture**)(rtm + RtmG0);
        var g3 = *(KernelTexture**)(rtm + RtmG3);
        var position = *(KernelTexture**)(rtm + RtmViewPosition);
        var scene = *(KernelTexture**)(rtm + RtmSceneColour);
        if (!Ready(g0) || !Ready(g3) || !Ready(position) || Rtv(g3) == 0)
        {
            state = "waiting for the render targets";
            return;
        }
        var g3Format = *(uint*)((byte*)g3 + TextureFormat);
        var positionFormat = *(uint*)((byte*)position + TextureFormat);
        if (g3Format != FormatRgba16F || positionFormat != FormatRgba16F)
        {
            state = $"G3 format 0x{g3Format:X} / view position 0x{positionFormat:X}, expected 0x{FormatRgba16F:X}: not drawing";
            return;
        }
        uint allocW = g3->AllocatedWidth, allocH = g3->AllocatedHeight;
        if (allocW == 0 || allocH == 0 || position->AllocatedWidth != allocW || g0->AllocatedWidth != allocW)
        {
            state = "targets of different sizes (resizing?)";
            return;
        }
        uint w = *(uint*)(rtm + RtmRenderSize), h = *(uint*)(rtm + RtmRenderSize + 4);
        if (w == 0 || h == 0 || w > allocW || h > allocH)
            (w, h) = (Math.Min(g3->ActualWidth, allocW), Math.Min(g3->ActualHeight, allocH));
        if (w == 0 || h == 0)
            return;
        var manager3d = Manager.Instance();
        var camera = manager3d == null ? null : manager3d->MainCamera;
        if (camera == null || camera->IsOrtho)
        {
            state = "no perspective main camera";
            return;
        }
        if (targets == null)
        {
            try
            {
                targets = CreateTargets();
            }
            catch (Exception e)
            {
                state = $"could not create the probe atlas: {e.Message}";
                return;
            }
            resetPending = true;
        }

        var shot = capture.TakeSkyShot(out var s);
        if (shot)
        {
            lastShot = s;
            haveShot = true;
            shots++;
        }
        var reset = resetPending || !haveGrid;
        // a grid move alone waits for the next shot (the window lags by at most MoveDistance, far inside its fade)
        var runUpdate = shot || reset;
        var (ox, oy, oz) = haveGrid ? (gx, gy, gz) : (nx, ny, nz);
        if (runUpdate)
        {
            (gx, gy, gz) = (nx, ny, nz);
            haveGrid = true;
        }

        var view = *(Matrix4x4*)&camera->ViewMatrix;
        var maxZenith = TopDownCapture.SkyMaxZenith;
        var solidAngle = 2 * MathF.PI * (1 - MathF.Cos(maxZenith));
        var sin = MathF.Sin(maxZenith);
        var bed = capture.Bed;
        var arg = new Arg
        {
            Pipeline = pipeline,
            Targets = targets,
            G0 = g0, G3 = g3, ViewPosition = position,
            SceneColour = debugMode is 1 or 2 or 4 && Ready(scene) && Rtv(scene) != 0 ? scene : null,
            Capture = haveShot ? lastShot.Depth : null,
            Bed = bed.Srv,
            RunUpdate = runUpdate ? 1 : 0,
            Constants = new Constants
            {
                InvView0 = new Vector4(view.M11, view.M12, view.M13, 0),
                InvView1 = new Vector4(view.M21, view.M22, view.M23, 0),
                InvView2 = new Vector4(view.M31, view.M32, view.M33, 0),
                ViewT = new Vector4(view.M41, view.M42, view.M43, 0),
                CapRight = new Vector4(lastShot.Right, 0), CapUp = new Vector4(lastShot.Up, 0),
                CapForward = new Vector4(lastShot.Forward, 0), CapEye = new Vector4(lastShot.Eye, 1),
                CapProj = lastShot.Proj, CapDepth = lastShot.DepthTerms,
                Dir = new Vector4(lastShot.Direction, solidAngle),
                Open = new Vector4(0.282095f * solidAngle, 0, 0.488603f * MathF.PI * sin * sin, 0),
                OriginX = gx, OriginY = gy, OriginZ = gz, AddShot = shot ? 1 : 0,
                OldOriginX = ox, OldOriginY = oy, OldOriginZ = oz, ResetAll = reset ? 1 : 0,
                Width = w, Height = h, CaptureResolution = TopDownCapture.Resolution, MaxSamples = MaxSamples,
                Bed = bed.Transform,
            },
        };
        var bound = manager.Params.PushBind(context, ParamsBindKey) & manager.Params.PushBindCompute(context, ParamsBindKey);
        var pushed = bound && (!runUpdate || PushWrapped(context, ProbesKey, &RunProbes, arg))
                     && PushWrapped(context, Key, &Run, arg);
        manager.Params.PushUnbind(context, ParamsUnbindKey);
        manager.Params.PushUnbindCompute(context, ParamsUnbindKey);
        if (!bound || !pushed)
        {
            state = bound ? "command memory full" : "could not bind the tunables buffer (LuminaParams)";
            return;
        }
        resetPending = false;
        if (arg.SceneColour != null && manager.Params.PushBind(context, DebugParamsBindKey))
        {
            PushWrapped(context, DebugKey, &RunDebug, arg);
            manager.Params.PushUnbind(context, DebugParamsUnbindKey);
        }
        lastRecordTick = Environment.TickCount64;
        state = $"{w}×{h}, probes {GridX}×{GridY}×{GridZ}, {shots} shots ({capture.SkyPending} pending)" +
                (debugMode != 0 ? $", debug view {debugMode}" : "");
    }

    /// <summary>RenderHook.PushCallback with flag bit 0: the executor runs SetDefaultState around the callback and
    /// invalidates its state caches after it, so every later draw re-binds what it uses.</summary>
    private static bool PushWrapped<T>(nint context, uint key, delegate* unmanaged<void*, void> fn, in T arg)
        where T : unmanaged
    {
        var ctx = (Context*)context;
        ctx->SortKey = key;
        var a = (T*)ctx->AllocateCommand((ulong)sizeof(T));
        var cmd = (RenderCommandCallback*)ctx->AllocateCommand((ulong)sizeof(RenderCommandCallback));
        if (a == null || cmd == null)
            return false;
        *a = arg;
        cmd->Type = RenderCommandType.Callback;
        cmd->Function = fn;
        cmd->Argument = a;
        cmd->Flags = 1;
        ctx->PushBackCommand(cmd);
        return true;
    }

    private static bool Ready(KernelTexture* t) => t != null && *(nint*)((byte*)t + TextureSrv) != 0;

    private static nint Srv(KernelTexture* t) => t == null ? 0 : *(nint*)((byte*)t + TextureSrv);

    private static nint Rtv(KernelTexture* t)
    {
        var rtvs = t == null ? null : *(nint**)((byte*)t + TextureRtvs);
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
            NativeGuard.Fault("skylight", nameof(Run), e);
        }
    }

    private static void RunBody(void* argument)
    {
        var a = (Arg*)argument;
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        var p = a->Pipeline;
        nint g0 = Srv(a->G0), position = Srv(a->ViewPosition), g3Rtv = Rtv(a->G3);
        if (g0 == 0 || position == 0 || g3Rtv == 0)
            return;
        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            D3D11.UpdateSubresource(ctx, p->Constants, &a->Constants);
            Draw(ctx, a, p->Apply, p->BlendMin, g3Rtv);
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);
        }
    }

    /// <summary>The probe update: probes entering the window reset, this frame's shot (if any) added.</summary>
    [UnmanagedCallersOnly]
    private static void RunProbes(void* argument)
    {
        try
        {
            RunProbesBody(argument);
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("skylight", nameof(RunProbes), e);
        }
    }

    private static void RunProbesBody(void* argument)
    {
        var a = (Arg*)argument;
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        var p = a->Pipeline;
        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            if (a->Constants.AddShot != 0 && Srv(a->Capture) == 0)
                a->Constants.AddShot = 0;   // the capture's views went away (settings change): reset/scroll only
            D3D11.UpdateSubresource(ctx, p->Constants, &a->Constants);
            D3D11State.SetRenderTarget(ctx, 0);
            D3D11State.CsSetConstantBuffer(ctx, p->Constants);
            D3D11Views.CsSetShaderResource(ctx, 0, a->Constants.AddShot != 0 ? Srv(a->Capture) : 0);
            D3D11Views.CsSetUnorderedAccessView(ctx, 0, a->Targets->ProbesUav);
            D3D11State.CsSetShader(ctx, p->Update);
            D3D11.Dispatch(ctx, GridX * GridY / 8, GridZ / 8, 1);
            D3D11Views.CsSetUnorderedAccessView(ctx, 0, 0);
            D3D11Views.CsSetShaderResource(ctx, 0, 0);
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);
        }
    }

    [UnmanagedCallersOnly]
    private static void RunDebug(void* argument)
    {
        try
        {
            RunDebugBody(argument);
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("skylight", nameof(RunDebug), e);
        }
    }

    private static void RunDebugBody(void* argument)
    {
        var a = (Arg*)argument;
        var ctx = RenderHook.D3DContext();
        var rtv = Rtv(a->SceneColour);
        if (ctx == 0 || rtv == 0)
            return;
        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            D3D11.UpdateSubresource(ctx, a->Pipeline->Constants, &a->Constants);
            Draw(ctx, a, a->Pipeline->Debug, a->Pipeline->BlendReplace, rtv);
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);
        }
    }

    /// <summary>A full-screen triangle into <paramref name="rtv"/> reading G0, view position, probes, capture, bed.</summary>
    private static void Draw(nint ctx, Arg* a, nint ps, nint blend, nint rtv)
    {
        var p = a->Pipeline;
        D3D11State.SetRenderTarget(ctx, rtv);
        D3D11State.SetGraphicsShaders(ctx, p->Vs, ps);
        D3D11State.PsSetConstantBuffer(ctx, p->Constants);
        var srv = stackalloc nint[5];
        srv[0] = Srv(a->G0); srv[1] = Srv(a->ViewPosition); srv[2] = a->Targets->ProbesSrv; srv[3] = Srv(a->Capture);
        srv[4] = a->Bed;
        D3D11State.PsSetShaderResources(ctx, 5, srv);
        var viewport = new D3D11.Viewport { Width = a->Constants.Width, Height = a->Constants.Height, MaxDepth = 1 };
        D3D11State.SetDrawState(ctx, p->Rasterizer, blend, p->DepthOff, viewport);
        D3D11.Draw(ctx, 3, 0);
        srv[0] = srv[1] = srv[2] = srv[3] = srv[4] = 0;
        D3D11State.PsSetShaderResources(ctx, 5, srv);
    }

    // ---- main thread: creating and releasing ----

    private static nint Device3D()
    {
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            throw new InvalidOperationException("no D3D11 device");
        return (nint)device->D3D11Forwarder;
    }

    // worker thread (PipelineBuild): touches no feature or manager state
    private static Pipeline* Build(nint device, string source, string path, List<(string Name, string Value)> defines)
    {
        var p = (Pipeline*)NativeMemory.AllocZeroed((nuint)sizeof(Pipeline));
        try
        {
            p->Update = Shader(device, source, path, defines, 1, "CSUpdate", "cs_5_0", D3D11.CreateComputeShaderIndex);
            p->Vs = Shader(device, source, path, defines, 2, "VSFull", "vs_5_0", D3D11.CreateVertexShaderIndex);
            p->Apply = Shader(device, source, path, defines, 2, "PSApply", "ps_5_0", D3D11.CreatePixelShaderIndex);
            p->Debug = Shader(device, source, path, defines, 3, "PSDebug", "ps_5_0", D3D11.CreatePixelShaderIndex);

            // G3.b = min(G3.b, ours): blend op MIN (4) ignores the factors; only blue is written
            var blend = new D3D11.BlendDesc
            {
                Rt0 = new D3D11.RenderTargetBlendDesc
                {
                    BlendEnable = 1, SrcBlend = D3D11.BlendOne, DestBlend = D3D11.BlendOne, BlendOp = 4,
                    SrcBlendAlpha = D3D11.BlendOne, DestBlendAlpha = D3D11.BlendOne, BlendOpAlpha = 4,
                    WriteMask = 0x4,
                },
            };
            p->BlendMin = Check(D3D11.CreateBlendState(device, blend, out var hr), hr, "CreateBlendState");
            blend.Rt0 = new D3D11.RenderTargetBlendDesc
            {
                BlendEnable = 0, SrcBlend = D3D11.BlendOne, DestBlend = D3D11.BlendZero, BlendOp = D3D11.BlendOpAdd,
                SrcBlendAlpha = D3D11.BlendOne, DestBlendAlpha = D3D11.BlendZero, BlendOpAlpha = D3D11.BlendOpAdd,
                WriteMask = 0xF,
            };
            p->BlendReplace = Check(D3D11.CreateBlendState(device, blend, out hr), hr, "CreateBlendState");
            var depth = new D3D11.DepthStencilDesc
            {
                DepthFunc = 8, StencilReadMask = 0xFF, StencilWriteMask = 0xFF,
                FrontFail = 1, FrontDepthFail = 1, FrontPass = 1, FrontFunc = 8,
                BackFail = 1, BackDepthFail = 1, BackPass = 1, BackFunc = 8,
            };
            p->DepthOff = Check(D3D11.CreateDepthStencilState(device, depth, out hr), hr, "CreateDepthStencilState");
            var raster = new D3D11.RasterizerDesc { FillMode = 3, CullMode = 1, DepthClipEnable = 1 };
            p->Rasterizer = Check(D3D11.CreateRasterizerState(device, raster, out hr), hr, "CreateRasterizerState");
            p->Constants = Check(D3D11.CreateConstantBuffer(device, (uint)sizeof(Constants), out hr), hr, "CreateBuffer");
            return p;
        }
        catch
        {
            ReleaseBlock((nint)p, PipelineObjects);
            throw;
        }
    }

    private static nint Shader(nint device, string source, string path, List<(string Name, string Value)> features, int pass,
                               string entry, string target, int createIndex)
    {
        var defines = features.Append(("SKY_PASS", pass.ToString())).ToList();
        var code = D3DCompiler.Compile(source, path, entry, target, defines, out var messages)
                   ?? throw new InvalidOperationException($"{entry} (pass {pass}): {messages}");
        return Check(D3D11.CreateShader(device, createIndex, code, out var hr), hr, $"create {entry}");
    }

    private static nint Check(nint created, int hr, string what) =>
        created != 0 ? created : throw new InvalidOperationException($"{what}: hr 0x{hr:X8}");

    private static Targets* CreateTargets()
    {
        var device = Device3D();
        var t = (Targets*)NativeMemory.AllocZeroed((nuint)sizeof(Targets));
        try
        {
            (t->Probes, t->ProbesSrv, t->ProbesUav) = Texture(device, GridX * GridY, GridZ * 3, DxgiR32Uint);
            return t;
        }
        catch
        {
            ReleaseBlock((nint)t, TargetObjects);
            throw;
        }
    }

    private static (nint Texture, nint Srv, nint Uav) Texture(nint device, uint width, uint height, uint format)
    {
        var texture = D3D11.CreateTexture2D(device, width, height, format,
                                            D3D11.BindShaderResource | D3D11.BindUnorderedAccess, out var hr);
        if (texture == 0)
            throw new InvalidOperationException($"CreateTexture2D {width}×{height} format {format}: hr 0x{hr:X8}");
        var srv = D3D11.CreateShaderResourceView(device, texture, out hr);
        var uav = srv == 0 ? 0 : D3D11.CreateUnorderedAccessView(device, texture, out hr);
        if (srv == 0 || uav == 0)
        {
            D3DCompiler.Release(srv);
            D3DCompiler.Release(texture);
            throw new InvalidOperationException($"views of a {width}×{height} format {format} texture: hr 0x{hr:X8}");
        }
        return (texture, srv, uav);
    }

    private void Retire(ref Pipeline* p)
    {
        if (p != null)
            retired.Add(new Retired((nint)p, PipelineObjects, frame, Environment.TickCount64));
        p = null;
    }

    private void Retire(ref Targets* t)
    {
        if (t != null)
            retired.Add(new Retired((nint)t, TargetObjects, frame, Environment.TickCount64));
        t = null;
    }

    private static void ReleaseBlock(nint block, int count)
    {
        var objects = (nint*)block;
        for (var i = 0; i < count; i++)
            D3DCompiler.Release(objects[i]);
        NativeMemory.Free((void*)block);
    }

    private static string FirstLine(string text)
    {
        var lines = text.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        return lines.FirstOrDefault(l => l.Contains("error", StringComparison.OrdinalIgnoreCase)) ?? lines.FirstOrDefault() ?? text;
    }

    public override void Dispose()
    {
        build.Dispose();
        Retire(ref pipeline);
        Retire(ref targets);
        var since = Environment.TickCount64 - lastRecordTick;
        if (lastRecordTick != 0 && since < RetireMilliseconds)
            Thread.Sleep((int)(RetireMilliseconds - since));
        foreach (var r in retired)
            ReleaseBlock(r.Block, r.Count);
        retired.Clear();
        TopDownCapture.DisposeShared();
    }
}
