using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Game;
using FFXIVClientStructs.FFXIV.Client.Game.Control;
using FFXIVClientStructs.FFXIV.Client.Game.Object;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;
using RenderCamera = FFXIVClientStructs.FFXIV.Client.Graphics.Render.Camera;

namespace FFXIVLumina.Features.Skylighting;

/// <summary>
/// Samples sky occlusion around the camera and applies it to the scenery's ambient lighting.
/// Moving refreshes the probe grid from depth captures while preserving overlapping probes.
/// </summary>
internal sealed unsafe class SkylightingFeature : Feature
{
    private const string ShaderFile = "Skylighting/skylighting.hlsl";
    private const uint Key = 0xC30005E8;
    private const uint RestoreOcclusionKey = 0xC6FFFFE0;
    private const uint ParamsBindKey = 0xC30005E7, ParamsUnbindKey = 0xC30005E9;
    private const uint ProbesKey = 0xC30005E1;   // the probe update, its own profiler range
    // Draws the debug views into the scene colour at the end of stage 6.
    // - They must follow the composites that turn this pass's output (G-buffer 3, blue) into the lit image, or get overwritten.
    // - They run after the Wetness and Clustered lighting views and before Hair's, in pass order.
    private const uint DebugKey = 0xC6FFFFF0;
    private const uint DebugParamsBindKey = DebugKey - 1, DebugParamsUnbindKey = DebugKey + 1;

    // Keep GRID, CELL, NEAR_GRID and NEAR_CELL in skylighting.hlsl in sync with these values.
    // - The far grid covers a large area with coarse cells.
    // - The near grid follows the player with cells half as large, so small details like eaves stay sharp.
    public const int GridX = 128, GridY = 128, GridZ = 128;
    public const int NearGridX = 128, NearGridY = 64, NearGridZ = 128;
    private const int AtlasLayersPerRow = 32;
    private const int AtlasBands = 7;
    public static readonly Vector3 CellSize = new(3f, 2f, 3f);
    public static readonly Vector3 NearCellSize = new(1.5f, 1f, 1.5f);
    private const float MoveDistance = 18f;
    private const float CameraAnchorDistance = 30f;
    private const int ProbeFadeMilliseconds = 350;
    private const int InitialFadeMilliseconds = 75;

    private const uint DxgiR32Uint = 42;
    private const uint DxgiR24G8Typeless = 44, DxgiR24UnormX8Typeless = 46;


    [StructLayout(LayoutKind.Sequential)]
    private struct Pipeline
    {
        public nint Update, Vs, Apply, Debug, BlendVisibility, BlendReplace, DepthOff, Rasterizer, Constants, DepthSampler;
    }

    private const int PipelineObjects = 10;

    /// <summary>Probe storage, with vertical layers split across atlas rows.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Targets
    {
        public nint Probes, ProbesSrv, ProbesUav, OcclusionBackup, DebugDepth, DebugDepthSrv;
        public nint NearProbes, NearProbesSrv, NearProbesUav;
        public uint OcclusionWidth, OcclusionHeight;
    }

    private const int TargetObjects = 9;

    [StructLayout(LayoutKind.Sequential)]
    private struct Constants
    {
        public Vector4 InvView0, InvView1, InvView2, ViewT, Camera;
        public Vector4 CapRight, CapUp, CapForward, CapEye, CapProj, CapDepth;
        public Vector4 Dir, Open;
        public int OriginX, OriginY, OriginZ, AddShot;
        public int OldOriginX, OldOriginY, OldOriginZ, ResetAll;
        public uint Width, Height, MaxSamples, Padding;
        public Vector4 Bed, OcclusionPixelScale;
        public Vector4 CaptureCentre, PreviousCaptureCentre;
        public Vector4 ProbeUpdate;
        public Vector4 DebugOptions;
        public Matrix4x4 RoofViewProjection;
        public Vector4 RoofDepthOptions;
        public int NearOriginX, NearOriginY, NearOriginZ, NearPadding;
        public int NearOldOriginX, NearOldOriginY, NearOldOriginZ, NearOldPadding;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Arg
    {
        public Pipeline* Pipeline;
        public Targets* Targets;
        public KernelTexture* G0, ViewPosition, SceneColour, Capture, Occlusion;
        public nint Bed, SavedOcclusion, DebugDepthSrv, RoofDepthSrv;
        public uint OcclusionWidth, OcclusionHeight;
        public Constants Constants;
    }


    private readonly FeatureManager manager;
    private readonly IPluginLog log;
    private readonly GpuRetirement retired = new();
    private readonly RoofDepthCapture roof = new();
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

    // Current probe origin and the origin requested by the camera.
    private bool haveGrid, resetPending;
    private bool buildingProbes;
    private long publishedAt;
    private int publishedBatches;
    private long startedBatchAt, captureMilliseconds, initialCaptureMilliseconds;
    private uint observedTerritory;
    private long observedTerritoryAt, initialLightingMilliseconds;
    private int gx, gy, gz, nx, ny, nz;
    private int ngx, ngy, ngz, nnx, nny, nnz;   // the near grid's current and next origin
    private Vector3 burstAt, previousBurstAt;
    private uint territory;
    private long shots;
    private TopDownCapture.SkyShot lastShot;
    private TopDownCapture.SkyShot debugShot;
    private bool haveShot, haveDebugShot;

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
        nearGrid = haveGrid ? $"{ngx},{ngy},{ngz}" : null,
        publishedBatches,
        captureMilliseconds,
        initialCaptureMilliseconds,
        initialLightingMilliseconds,
        probeBlend = ProbeBlend(Environment.TickCount64),
        shots,
        pending = capture?.SkyPending,
        capture = capture?.State,
        captureRecordMs = capture?.CaptureRecordMs,
        bedTiles = capture?.BakedTiles,
        bedTerritory = capture?.Territory,
        bedReady = capture?.Bed.Ready,
        roofAttached = roof.Attached,
        roofDraws = roof.DrawCount,
        roofFlags = roof.Flags,
        lastShot = haveShot ? $"dir {lastShot.Direction} proj {lastShot.Proj} depth {lastShot.DepthTerms}" : null,
        key = $"0x{Key:X8}",
    };

    protected override string? OnEnable()
    {
        compiledSource = null;
        compileError = null;
        haveGrid = false;
        haveShot = false;
        haveDebugShot = false;
        buildingProbes = false;
        publishedAt = 0;
        publishedBatches = 0;
        captureMilliseconds = initialCaptureMilliseconds = 0;
        observedTerritory = 0;
        observedTerritoryAt = Environment.TickCount64;
        initialLightingMilliseconds = 0;
        shots = 0;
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
        capture?.CancelSky();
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
        build.Start(device, () => (nint)Build(device, source, path, defines), b => GpuRetirement.ReleaseBlock(b, PipelineObjects));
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
            GpuRetirement.ReleaseBlock(built, PipelineObjects);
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

    private static Vector3 ProbeAnchor(Vector3 camera)
    {
        var player = Control.GetLocalPlayer();
        if (player == null)
            return camera;
        var p = ((GameObject*)player)->Position;
        var position = new Vector3(p.X, p.Y, p.Z);
        // Camera orbit around the player can reuse the same world-space probes.
        return Vector3.DistanceSquared(camera, position) <= CameraAnchorDistance * CameraAnchorDistance ? position : camera;
    }

    private float ProbeBlend(long now) => publishedAt == 0 ? 1f
        : Math.Clamp((float)(now - publishedAt) / (publishedBatches == 1 ? InitialFadeMilliseconds : ProbeFadeMilliseconds), 0f, 1f);

    /// <summary>Main thread, before the game's render update: the grid's next origin and the shots it needs.</summary>
    public override void Update()
    {
        var nextDebugMode = manager.DebugMode(this, "SKYLIGHT_DEBUG");
        if (nextDebugMode != debugMode)
            haveDebugShot = false;
        debugMode = nextDebugMode;
        frame++;
        TakeBuild();
        retired.Collect(frame);
        var game = GameMain.Instance();
        var currentTerritory = game == null ? 0u : game->CurrentTerritoryTypeId;
        if (currentTerritory != 0 && currentTerritory != observedTerritory)
        {
            observedTerritory = currentTerritory;
            observedTerritoryAt = Environment.TickCount64;
            initialLightingMilliseconds = 0;
        }
        if (!Enabled || pipeline == null || capture == null)
            return;
        capture.RenderMainRoof = roof.Enable();
        var m = Manager.Instance();
        var camera = m == null ? null : m->MainCamera;
        if (camera != null && !camera->IsOrtho)
        {
            var cam = MainCameraPosition(camera);
            if (float.IsFinite(cam.X) && float.IsFinite(cam.Y) && float.IsFinite(cam.Z))
            {
                var anchor = ProbeAnchor(cam);
                int nextX = (int)MathF.Floor(anchor.X / CellSize.X) - GridX / 2;
                int nextY = (int)MathF.Floor(anchor.Y / CellSize.Y) - GridY / 2;
                int nextZ = (int)MathF.Floor(anchor.Z / CellSize.Z) - GridZ / 2;
                bool overlaps = Math.Abs(nextX - gx) < GridX && Math.Abs(nextY - gy) < GridY && Math.Abs(nextZ - gz) < GridZ;
                bool newScene = !haveGrid || currentTerritory != territory || !overlaps;
                bool moved = Vector3.DistanceSquared(anchor, burstAt) > MoveDistance * MoveDistance;
                // Finish at one capture centre even if the player keeps walking.
                if (newScene || (!buildingProbes && moved && ProbeBlend(Environment.TickCount64) == 1f))
                {
                    previousBurstAt = newScene ? anchor : burstAt;
                    burstAt = anchor;
                    (nx, ny, nz) = (nextX, nextY, nextZ);
                    nnx = (int)MathF.Floor(anchor.X / NearCellSize.X) - NearGridX / 2;
                    nny = (int)MathF.Floor(anchor.Y / NearCellSize.Y) - NearGridY / 2;
                    nnz = (int)MathF.Floor(anchor.Z / NearCellSize.Z) - NearGridZ / 2;
                    resetPending |= newScene;
                    if (newScene)
                    {
                        haveDebugShot = false;
                        publishedAt = 0;
                        publishedBatches = 0;
                        initialCaptureMilliseconds = 0;
                    }
                    buildingProbes = true;
                    startedBatchAt = Environment.TickCount64;
                    capture.SkyPending = TopDownCapture.SkySamples;
                }
                territory = currentTerritory;
                capture.SkyCentre = burstAt;
            }
        }
        if (debugMode == 2 && !haveDebugShot && !buildingProbes && capture.SkyPending == 0)
            capture.SkyPending = 1;
        capture.RequestSky(buildingProbes && publishedBatches == 0);
        if (debugMode == 4)
            capture.RequestBed();
        capture.Update();
    }

    public override void Record(nint context)
    {
        if (pipeline == null || capture == null)
            return;
        capture.Record(context);
        var rtm = RenderTargetManager.Instance();
        if (rtm == null)
        {
            state = "waiting for the render targets";
            return;
        }
        var g0 = *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.G0);
        var position = rtm->ViewPosition;
        var scene = *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.SceneColor);
        var occlusion = *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.AmbientOcclusion);
        if (!Ready(g0) || !Ready(position))
        {
            state = "waiting for the render targets";
            return;
        }
        var positionFormat = position->TextureFormat;
        if (positionFormat != TextureFormat.R16G16B16A16_FLOAT)
        {
            state = $"unsupported view position format 0x{(uint)positionFormat:X}";
            return;
        }
        uint allocW = position->AllocatedWidth, allocH = position->AllocatedHeight;
        if (allocW == 0 || allocH == 0 || g0->AllocatedWidth != allocW || g0->AllocatedHeight != allocH)
        {
            state = "targets of different sizes (resizing?)";
            return;
        }
        uint w = rtm->Resolution_Width, h = rtm->Resolution_Height;
        if (w == 0 || h == 0 || w > allocW || h > allocH)
            (w, h) = (Math.Min(position->ActualWidth, allocW), Math.Min(position->ActualHeight, allocH));
        if (w == 0 || h == 0)
            return;
        var manager3d = Manager.Instance();
        var camera = manager3d == null ? null : manager3d->MainCamera;
        if (camera == null || camera->IsOrtho)
        {
            state = "no perspective main camera";
            return;
        }
        uint aoAllocW = 0, aoAllocH = 0, aoW = 0, aoH = 0;
        if (Ready(occlusion) && Rtv(occlusion) != 0 && occlusion->AllocatedWidth > 4 && occlusion->AllocatedHeight > 4
            && occlusion->TextureFormat == TextureFormat.B8G8R8A8_UNORM)
        {
            aoAllocW = occlusion->AllocatedWidth;
            aoAllocH = occlusion->AllocatedHeight;
            aoW = Math.Min(occlusion->ActualWidth, aoAllocW);
            aoH = Math.Min(occlusion->ActualHeight, aoAllocH);
        }
        if (targets == null || targets->OcclusionWidth != aoAllocW || targets->OcclusionHeight != aoAllocH)
        {
            try
            {
                var nextTargets = CreateTargets(aoAllocW, aoAllocH, targets);
                resetPending |= targets == null;
                Retire(ref targets);
                targets = nextTargets;
            }
            catch (Exception e)
            {
                state = $"could not create skylight targets: {e.Message}";
                return;
            }
        }

        var shot = capture.TakeSkyShot(out var s);
        if (shot)
        {
            lastShot = s;
            haveShot = true;
            shots++;
        }
        var reset = resetPending || !haveGrid;
        bool addSample = shot && buildingProbes && Srv(s.Depth) != 0;
        if (shot && buildingProbes && !addSample)
            capture.SkyPending++;
        bool publish = addSample && capture.SkyPending == 0;
        bool firstSample = addSample && capture.SkyPending == TopDownCapture.SkySamples - 1;
        var runUpdate = addSample || reset;
        var (ox, oy, oz) = haveGrid ? (gx, gy, gz) : (nx, ny, nz);
        var (x, y, z) = runUpdate ? (nx, ny, nz) : (gx, gy, gz);
        var (nox, noy, noz) = haveGrid ? (ngx, ngy, ngz) : (nnx, nny, nnz);
        var (nearX, nearY, nearZ) = runUpdate ? (nnx, nny, nnz) : (ngx, ngy, ngz);

        var view = *(Matrix4x4*)&camera->ViewMatrix;
        var maxZenith = TopDownCapture.SkyMaxZenith;
        var solidAngle = 2 * MathF.PI * (1 - MathF.Cos(maxZenith));
        var sin = MathF.Sin(maxZenith);
        var bed = capture.Bed;
        var roofDepth = roof.Record(context, (byte*)rtm, out var roofViewProjection, out var roofReverseZ);
        lastRecordTick = Environment.TickCount64;
        var arg = new Arg
        {
            Pipeline = pipeline,
            Targets = targets,
            G0 = g0, ViewPosition = position,
            Occlusion = aoW > 0 && aoH > 0 ? occlusion : null,
            OcclusionWidth = aoW,
            OcclusionHeight = aoH,
            SceneColour = debugMode is 1 or 2 or 4 && Ready(scene) && Rtv(scene) != 0 ? scene : null,
            Capture = shot ? s.Depth : null,
            Bed = bed.Srv,
            RoofDepthSrv = roofDepth,
            Constants = new Constants
            {
                InvView0 = new Vector4(view.M11, view.M12, view.M13, 0),
                InvView1 = new Vector4(view.M21, view.M22, view.M23, 0),
                InvView2 = new Vector4(view.M31, view.M32, view.M33, 0),
                ViewT = new Vector4(view.M41, view.M42, view.M43, 0),
                Camera = new Vector4(MainCameraPosition(camera), 0),
                Dir = new Vector4(s.Direction, solidAngle),
                Open = new Vector4(0.282095f * solidAngle, 0, 0.488603f * MathF.PI * sin * sin, 0),
                OriginX = x, OriginY = y, OriginZ = z, AddShot = addSample ? 1 : 0,
                OldOriginX = ox, OldOriginY = oy, OldOriginZ = oz, ResetAll = reset ? 1 : 0,
                Width = w, Height = h, MaxSamples = TopDownCapture.SkySamples,
                Bed = bed.Transform,
                OcclusionPixelScale = aoW > 0 && aoH > 0 ? new Vector4((float)w / aoW, (float)h / aoH, 0, 0) : default,
                CaptureCentre = new Vector4(burstAt, 0),
                PreviousCaptureCentre = new Vector4(previousBurstAt, 0),
                ProbeUpdate = new Vector4(publish ? 0f : ProbeBlend(lastRecordTick), publish ? 1 : 0, firstSample ? 1 : 0, 0),
                DebugOptions = new Vector4(debugMode, 0, 0, 0),
                RoofViewProjection = roofViewProjection,
                RoofDepthOptions = new Vector4(roofDepth != 0 ? 1 : 0, roofReverseZ ? 1 : 0,
                    MathF.Max(1e-6f, MathF.Abs(roofViewProjection.M23) * 0.3f), 0),
                NearOriginX = nearX, NearOriginY = nearY, NearOriginZ = nearZ,
                NearOldOriginX = nox, NearOldOriginY = noy, NearOldOriginZ = noz,
            },
        };
        SetCapture(ref arg.Constants, s);
        var bound = manager.Params.PushBind(context, ParamsBindKey) & manager.Params.PushBindCompute(context, ParamsBindKey);
        var probesReady = bound && (!runUpdate || RenderHook.PushCallback(context, ProbesKey, &RunProbes, arg, resetState: true));
        if (probesReady && runUpdate)
        {
            resetPending = false;
            (gx, gy, gz) = (x, y, z);
            (ngx, ngy, ngz) = (nearX, nearY, nearZ);
            haveGrid = true;
            if (publish)
            {
                publishedAt = lastRecordTick;
                publishedBatches++;
                captureMilliseconds = publishedAt - startedBatchAt;
                if (publishedBatches == 1)
                {
                    initialCaptureMilliseconds = captureMilliseconds;
                    initialLightingMilliseconds = publishedAt - observedTerritoryAt + InitialFadeMilliseconds;
                }
                buildingProbes = false;
            }
        }
        else if (addSample)
            capture.SkyPending++;
        var pushed = probesReady && (arg.Occlusion == null || PushOcclusionPass(context, arg));
        manager.Params.PushUnbind(context, ParamsUnbindKey);
        manager.Params.PushUnbindCompute(context, ParamsUnbindKey);
        if (!bound || !pushed)
        {
            state = bound ? "command memory full" : "could not bind the tunables buffer (LuminaParams)";
            return;
        }
        if (arg.SceneColour != null && manager.Params.PushBind(context, DebugParamsBindKey))
        {
            // Hold the depth and its projection together while inspecting the capture.
            var saveDebugShot = debugMode == 2 && !haveDebugShot && shot;
            arg.Capture = saveDebugShot ? s.Depth : null;
            if (debugMode == 2 && (haveDebugShot || saveDebugShot))
            {
                arg.DebugDepthSrv = targets->DebugDepthSrv;
                SetCapture(ref arg.Constants, saveDebugShot ? s : debugShot);
            }
            if (RenderHook.PushCallback(context, DebugKey, &RunDebug, arg, resetState: true) && saveDebugShot)
            {
                debugShot = s;
                haveDebugShot = true;
            }
            manager.Params.PushUnbind(context, DebugParamsUnbindKey);
        }
        state = $"{w}×{h}, probes {GridX}×{GridY}×{GridZ} + near {NearGridX}×{NearGridY}×{NearGridZ}, {shots} shots ({capture.SkyPending} pending)" +
                (arg.Occlusion == null ? ", waiting for ambient occlusion" : "") +
                (debugMode != 0 ? $", debug view {debugMode}" : "");
    }

    private static void SetCapture(ref Constants constants, in TopDownCapture.SkyShot shot)
    {
        constants.CapRight = new Vector4(shot.Right, 0);
        constants.CapUp = new Vector4(shot.Up, 0);
        constants.CapForward = new Vector4(shot.Forward, 0);
        constants.CapEye = new Vector4(shot.Eye, 1);
        constants.CapProj = shot.Proj;
        constants.CapDepth = shot.DepthTerms;
    }

    private static bool PushOcclusionPass(nint context, in Arg arg)
    {
        // Allocate both commands together so the game's AO history always gets restored.
        var ctx = (Context*)context;
        var data = (Arg*)ctx->AllocateCommand((ulong)sizeof(Arg));
        var apply = (RenderCommandCallback*)ctx->AllocateCommand((ulong)sizeof(RenderCommandCallback));
        var restore = (RenderCommandCallback*)ctx->AllocateCommand((ulong)sizeof(RenderCommandCallback));
        if (data == null || apply == null || restore == null)
            return false;
        *data = arg;
        RenderHook.PushCallback(ctx, Key, apply, &Run, data, resetState: true);
        RenderHook.PushCallback(ctx, RestoreOcclusionKey, restore, &RestoreOcclusion, data, resetState: false);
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
        var ao = a->Occlusion;
        nint rtv = Rtv(ao);
        if (Srv(a->G0) == 0 || Srv(a->ViewPosition) == 0 || rtv == 0
            || ao->AllocatedWidth != a->Targets->OcclusionWidth || ao->AllocatedHeight != a->Targets->OcclusionHeight
            || ao->TextureFormat != TextureFormat.B8G8R8A8_UNORM)
            return;
        var resource = (nint)ao->D3D11Texture2D;
        if (resource == 0)
            return;
        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            D3D11State.SetRenderTarget(ctx, 0);
            D3D11.CopyTopLeft(ctx, a->Targets->OcclusionBackup, resource, a->OcclusionWidth, a->OcclusionHeight);
            a->SavedOcclusion = resource;
            D3D11.UpdateSubresource(ctx, p->Constants, &a->Constants);
            Draw(ctx, a, p->Apply, p->BlendVisibility, rtv, a->OcclusionWidth, a->OcclusionHeight);
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);
        }
    }

    [UnmanagedCallersOnly]
    private static void RestoreOcclusion(void* argument)
    {
        var a = (Arg*)argument;
        var ctx = RenderHook.D3DContext();
        if (ctx == 0 || a->SavedOcclusion == 0)
            return;
        // The game reuses this target as AO history. Restore it after the opaque composite.
        D3D11.CopyTopLeft(ctx, a->SavedOcclusion, a->Targets->OcclusionBackup, a->OcclusionWidth, a->OcclusionHeight);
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
            {
                a->Constants.AddShot = 0;
                a->Constants.ProbeUpdate.Y = 0;
            }
            D3D11.UpdateSubresource(ctx, p->Constants, &a->Constants);
            D3D11State.SetRenderTarget(ctx, 0);
            D3D11State.CsSetConstantBuffer(ctx, p->Constants);
            D3D11Views.CsSetSampler(ctx, 0, p->DepthSampler);
            D3D11Views.CsSetShaderResource(ctx, 0, a->Constants.AddShot != 0 ? Srv(a->Capture) : 0);
            D3D11Views.CsSetUnorderedAccessView(ctx, 0, a->Targets->ProbesUav);
            D3D11Views.CsSetUnorderedAccessView(ctx, 1, a->Targets->NearProbesUav);
            D3D11State.CsSetShader(ctx, p->Update);
            // One dispatch covers both grids: the far grid's layers, then the near grid's.
            D3D11.Dispatch(ctx, GridX / 8, GridZ / 8, GridY + NearGridY);
            D3D11Views.CsSetUnorderedAccessView(ctx, 0, 0);
            D3D11Views.CsSetUnorderedAccessView(ctx, 1, 0);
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
            if (a->Capture != null)
            {
                var resource = (nint)a->Capture->D3D11Texture2D;
                if (resource == 0)
                    return;
                D3D11State.SetRenderTarget(ctx, 0);
                D3D11.CopyResource(ctx, a->Targets->DebugDepth, resource);
            }
            D3D11.UpdateSubresource(ctx, a->Pipeline->Constants, &a->Constants);
            Draw(ctx, a, a->Pipeline->Debug, a->Pipeline->BlendReplace, rtv, a->Constants.Width, a->Constants.Height);
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);
        }
    }

    /// <summary>A full-screen triangle into <paramref name="rtv"/> reading G0, view position, probes, capture, bed.</summary>
    private static void Draw(nint ctx, Arg* a, nint ps, nint blend, nint rtv, uint width, uint height)
    {
        var p = a->Pipeline;
        D3D11State.SetRenderTarget(ctx, rtv);
        D3D11State.SetGraphicsShaders(ctx, p->Vs, ps);
        D3D11State.PsSetConstantBuffer(ctx, p->Constants);
        if (ps == p->Debug)
            D3D11Views.PsSetSampler(ctx, 0, p->DepthSampler);
        var srv = stackalloc nint[7];
        srv[0] = Srv(a->G0); srv[1] = Srv(a->ViewPosition); srv[2] = a->Targets->ProbesSrv; srv[3] = a->DebugDepthSrv;
        srv[4] = a->Bed;
        srv[5] = a->RoofDepthSrv;
        srv[6] = a->Targets->NearProbesSrv;
        D3D11State.PsSetShaderResources(ctx, 7, srv);
        var viewport = new D3D11.Viewport { Width = width, Height = height, MaxDepth = 1 };
        D3D11State.SetDrawState(ctx, p->Rasterizer, blend, p->DepthOff, viewport);
        D3D11.Draw(ctx, 3, 0);
        srv[0] = srv[1] = srv[2] = srv[3] = srv[4] = srv[5] = srv[6] = 0;
        D3D11State.PsSetShaderResources(ctx, 7, srv);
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

            // The opaque composite uses AO red to attenuate ambient light.
            var blend = new D3D11.BlendDesc
            {
                Rt0 = new D3D11.RenderTargetBlendDesc
                {
                    BlendEnable = 1, SrcBlend = D3D11.BlendZero, DestBlend = D3D11.BlendSrcColor, BlendOp = D3D11.BlendOpAdd,
                    SrcBlendAlpha = D3D11.BlendOne, DestBlendAlpha = D3D11.BlendZero, BlendOpAlpha = D3D11.BlendOpAdd,
                    WriteMask = 1,
                },
            };
            p->BlendVisibility = Check(D3D11.CreateBlendState(device, blend, out var hr), hr, "CreateBlendState");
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
            p->DepthSampler = Check(D3D11Views.CreateLinearClampSampler(device, comparison: 7), 0,
                "create skylight depth comparison sampler");
            return p;
        }
        catch
        {
            GpuRetirement.ReleaseBlock((nint)p, PipelineObjects);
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

    private static Targets* CreateTargets(uint aoWidth, uint aoHeight, Targets* previous)
    {
        var device = Device3D();
        var t = (Targets*)NativeMemory.AllocZeroed((nuint)sizeof(Targets));
        try
        {
            if (previous == null)
            {
                (t->Probes, t->ProbesSrv, t->ProbesUav) = Texture(device, GridX * AtlasLayersPerRow,
                    GridZ * (GridY / AtlasLayersPerRow) * AtlasBands, DxgiR32Uint);
                (t->NearProbes, t->NearProbesSrv, t->NearProbesUav) = Texture(device, NearGridX * AtlasLayersPerRow,
                    NearGridZ * (NearGridY / AtlasLayersPerRow) * AtlasBands, DxgiR32Uint);
                t->DebugDepth = Check(D3D11.CreateTexture2D(device, TopDownCapture.Resolution, TopDownCapture.Resolution,
                    DxgiR24G8Typeless, D3D11.BindShaderResource, out var captureHr), captureHr, "create debug depth");
                t->DebugDepthSrv = Check(D3D11.CreateShaderResourceView(device, t->DebugDepth, out captureHr,
                    DxgiR24UnormX8Typeless), captureHr, "create debug depth view");
            }
            else
            {
                // Only the AO backup follows screen size. Queued frames still own their references.
                t->Probes = previous->Probes;
                t->ProbesSrv = previous->ProbesSrv;
                t->ProbesUav = previous->ProbesUav;
                t->DebugDepth = previous->DebugDepth;
                t->DebugDepthSrv = previous->DebugDepthSrv;
                t->NearProbes = previous->NearProbes;
                t->NearProbesSrv = previous->NearProbesSrv;
                t->NearProbesUav = previous->NearProbesUav;
                D3DCompiler.AddRef(t->Probes);
                D3DCompiler.AddRef(t->ProbesSrv);
                D3DCompiler.AddRef(t->ProbesUav);
                D3DCompiler.AddRef(t->DebugDepth);
                D3DCompiler.AddRef(t->DebugDepthSrv);
                D3DCompiler.AddRef(t->NearProbes);
                D3DCompiler.AddRef(t->NearProbesSrv);
                D3DCompiler.AddRef(t->NearProbesUav);
            }
            if (aoWidth != 0 && aoHeight != 0)
            {
                t->OcclusionBackup = Check(D3D11.CreateTexture2D(device, aoWidth, aoHeight, D3D11.FormatB8G8R8A8Unorm, 0, out var hr),
                                           hr, "create ambient occlusion backup");
                t->OcclusionWidth = aoWidth;
                t->OcclusionHeight = aoHeight;
            }
            return t;
        }
        catch
        {
            GpuRetirement.ReleaseBlock((nint)t, TargetObjects);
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
            retired.Add((nint)p, PipelineObjects, frame);
        p = null;
    }

    private void Retire(ref Targets* t)
    {
        if (t != null)
            retired.Add((nint)t, TargetObjects, frame);
        t = null;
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
        retired.Drain(lastRecordTick);
        roof.Dispose();
        TopDownCapture.DisposeShared();
    }
}
