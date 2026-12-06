using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Environment;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Features.Skylighting;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;

namespace FFXIVLumina.Features.Rain;

/// <summary>
/// Falling rain (Rain/rain.hlsl, where the technique and its sources are): drops in two nested boxes around the
/// camera, each a refracting, reflecting sphere lit by the game's nearby lights (and the sun when its disc shows),
/// falling the way the game's own rain falls (GameRainGeometry), the farther drops as a sheet, splashes where they land,
/// and the rain's haze further out, over the stage-C image (RTM+0x4D0) in one callback at C/C/<see cref="Key"/>, after
/// Lumina's motion blur and before the VFX screen blur, bloom and tone map. The float tunables (cbuffer LuminaParams)
/// are bound around it for CS and PS (<see cref="ParamsBindKey"/>). Its shaders compile on a worker (PipelineBuild);
/// nothing is drawn until they are ready.
/// Inputs from other features, each through its own accessor with a reference held for 4 frames: the sky map
/// (SkyMapFeature.SkyMapSrvForRecord), the fog's constants (FogFeature.FogFrameForRecord).
/// Driven by the weather: GameEnvironment.State's rain (the environment's rain block, EnvManager+0x1C8 = EnvState+0x170,
/// as the game blends it over weather changes) and its wind, used as they come: no smoothing of its own. Nothing is
/// recorded or requested while it says no rain.
/// Roof occlusion: the TopDownCapture bed map (shared with Skylighting; requested only while it rains).
/// Shared with other features (main thread, <see cref="Shared"/>): intensity, wind drift, the splash-hit ring
/// buffer and the bed map with its transform.
/// </summary>
internal sealed unsafe class RainFeature : Feature
{
    private const string ShaderFile = "Rain/rain.hlsl";
    public const uint Key = 0xCC000110;
    private const uint ParamsBindKey = Key - 1, ParamsUnbindKey = Key + 1;

    // RenderTargetManager: opaque depth copy (with the water Z of stage A), render size,
    // the image of stage C (after the game's DoF / camera motion blur)
    private const int RtmDepthCopy = 0x88, RtmRenderSize = 0x428, RtmStageC = 0x4D0, RtmSceneColor = 0x68;
    private const int TextureFormat = 0x58, TextureD3D = 0x68, TextureSrv = 0x70;
    private const uint FormatRgba16F = 0x2460;
    // Render::Camera (MotionBlurFeature): view, jittered projection
    private const int CamView = 0x10, CamProj = 0x50;
    private const int EnvRain = 0x1C8;   // EnvManager + EnvState (0x58) + rain block (0x170): debug display only

    public const int Hits = 4096;               // RAIN_HITS in the shader
    private const int MaxCandidates = 1024;
    // the drop boxes (near, mid): cube half sizes (m) and how many drops each draws at most (the size cutoff is raised
    // until the Marshall-Palmer count in the box's volume is at most this); the near box reaches down to SmallestDrop
    private static readonly float[] LayerHalf = [1.5f, 8f];
    private static readonly float[] DropsPerLayer = [20000f, 24000f];
    private const float SmallestDrop = 0.5f;                           // mm
    public const int MaxDrops = 49152;                                 // MAX_DROPS in the shader: the drop list's capacity
    private const int DropBytes = 80;                                  // DROP_BYTES
    // the far drops (the sheet): two cylinders around the camera at these distances (m), each standing for the drops
    // of a shell this thick (m), of at least SheetDmin; the haze starts behind them
    private static readonly float[] SheetDistance = [10f, 16f];
    private static readonly float[] SheetShell = [5f, 7f];
    private const float SheetDmin = 1.0f, HazeStart = 14f;
    private const double MarshallPalmerN0 = 8000;                     // drops / m^3 / mm
    private const float RainRateAtOne = 5f;                            // mm/h at intensity 1 [unverified mapping]
    private const int RuCommonScale = 0x8DD8;                          // RendererUtility: g_CommonParameter[3].x = k
    private const string SigRendererUtility = "48 8B 05 ?? ?? ?? ?? F3 0F 11 44 24 44 F3 0F 10 80 D4 8D 00 00";
    private const int EnvSunDirection = 0x4F0, EnvSunColour = 0x500;   // EnvManager: the sun's (or moon's) light direction and colour
    private const float TimeWrap = 600f;
    private const uint DxgiRgba32F = 2, DxgiR32Uint = 42;

    private const int RetireFrames = 4;
    private const long RetireMilliseconds = 500;
    // how far around the camera the roof map must be baked before ours draws: the sheet's far cylinder and some
    // (beyond it an unbaked tile reads as open sky)
    private const float RoofReadyRadius = 32f;

    [StructLayout(LayoutKind.Sequential)]
    private struct Pipeline
    {
        public nint Quarter, Sixteenth, Splash, VsDrop, PsDrop, VsSplash, PsSplash, VsFull, PsHaze;
        public nint Blend, DepthOff, Rasterizer, Constants, Sampler, PsNone, SkyMean, Args, DropsCs;
    }

    private const int PipelineObjects = 18;

    /// <summary>The image at 1/4 and 1/16 of the render size (RGBA16F), made for one render size.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct LowRes
    {
        public uint Width, Height, QuarterW, QuarterH, SixteenthW, SixteenthH, Pad0, Pad1;
        public nint Quarter, QuarterSrv, QuarterUav, Sixteenth, SixteenthSrv, SixteenthUav;
    }

    private const int LowResHeader = 32, LowResObjects = 6;

    /// <summary>The splash-hit ring (RGBA32F Hits × 1) and its write counter (R32_UINT 1 × 1); the means (R32_UINT
    /// 12 × 1: sky, ground, the drops' colour and the sun disc); the drop list (raw, <see cref="MaxDrops"/> ×
    /// <see cref="DropBytes"/>) and its DrawInstancedIndirect arguments (raw, 4 uints).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct HitBuffers
    {
        public nint Hits, HitsSrv, HitsUav, Counter, CounterUav, Mean, MeanSrv, MeanUav;
        public nint DropList, DropListSrv, DropListUav, Args, ArgsUav;
    }

    private const int HitObjects = 13;

    /// <summary>cbuffer RainFrame (rain.hlsl).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Constants
    {
        public Matrix4x4 ViewProj, InvViewProj;
        public Vector4 Camera, Fall, FallSpread1, FallSpread2, Screen, BedMap, State, Haze, Drops, LayerHalf, LayerDmin, LayerEnd;
        public Vector4 CameraMod0, CameraMod1, CamRight, CamUp, SunDir, SunColour, Sheet, SheetDrop;
        public fixed float LightPos[32];
        public fixed float LightColour[32];
        public fixed float LightSpot[32];
        public fixed float LightExtra[32];
        public Vector4 Counts;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Arg
    {
        public Pipeline* Pipeline;
        public LowRes* Low;
        public HitBuffers* Hits;
        public KernelTexture* Image, Depth;
        public nint ImageRtv, Bed, Fog, Sky;
        public int Drops, Candidates, ClearHits, Pad;
        public Constants Constants;
    }

    /// <summary>What other features may read (main thread). Hits: Texture2D&lt;float4&gt; <see cref="Hits"/> × 1,
    /// xyz world position, w = <see cref="RainShared.Time"/> when it landed (0 = empty), written at C/C/<see cref="Key"/>.
    /// Occlusion: R32_FLOAT world height of the highest static surface, &lt; -9000 = nothing / not baked;
    /// uv = world.xz · OcclusionTransform.xy + OcclusionTransform.zw.</summary>
    public readonly record struct RainShared(float Intensity, Vector2 Wind, float Time, nint HitsSrv, nint OcclusionSrv,
                                             Vector4 OcclusionTransform, bool OcclusionReady);

    /// <summary>The rain's state for other features; Intensity 0 (and no resources needed) when it is not raining.</summary>
    public static RainShared Shared { get; private set; }

    private readonly record struct Retired(nint Block, int Offset, int Count, long Frame, long Tick);

    private readonly FeatureManager manager;
    private readonly IPluginLog log;
    private readonly List<Retired> retired = new();
    private readonly GameRainSwitch gameRain = new();
    private readonly GameRainGeometry gameFall = new();
    private readonly Stopwatch clock = Stopwatch.StartNew();
    private Pipeline* pipeline;
    private LowRes* low;
    private HitBuffers* hits;
    private nint imageRtv, imageRtvKey;
    private string? compiledSource;
    private readonly PipelineBuild build = new();   // the shaders compile and are created on a worker (Core/PipelineBuild.cs)
    private string? compileError;
    private string state = "";
    private long frame, lastRecordTick;
    private bool hitsCleared;
    private TopDownCapture? capture;
    private string? captureError;
    private readonly List<(nint Object, long Frame, long Tick)> held = new();   // other features' objects, AddRef'd
    private readonly RainLights lights = new();
    private readonly RainLights.Light[] lightList = new RainLights.Light[RainLights.Max];
    private int lightCount;
    private nint rendererUtility;      // the static holding RendererUtility*; 0 until found (or when it was not found)
    private readonly System.Threading.Tasks.Task<nint> rendererUtilitySearch;
    private float scale = 1f;          // k, the image's encoding scale
    private Vector3 sunDir, sunColour;
    private float rainRate, lambda, hazeSigma, freezeTime = -1;
    private readonly float[] layerDmin = new float[2], layerEnd = new float[2];
    private Vector3 fallDir = -Vector3.UnitY, fallSpread1, fallSpread2;   // the game's rain (the last one read)
    private bool fallFromGame;
    private float sheetSpeed;
    private readonly float[] sheetCell = new float[2];
    private bool skyBound, fogBound;

    // the weather and what is drawn from it
    private readonly float[] raw = new float[11];
    private float intensity;
    private Vector2 wind;
    private int drops, candidates;
    private bool gameRainHidden;
    private bool roofReady;   // Update: the bed map is baked within RoofReadyRadius of the camera

    public RainFeature(FeatureManager manager, IPluginLog log)
    {
        this.manager = manager;
        this.log = log;
        manager.Profiler.Add("rain", "C/C Lumina rain", Key - 2, Key + 2);
        // the signature search takes about 130 ms, so it runs once at load on a worker, over the loaded module (the site
        // is mid-function, where no hook writes); Record waits for it
        rendererUtilitySearch = System.Threading.Tasks.Task.Run(FindRendererUtility);
    }

    private nint FindRendererUtility()
    {
        try
        {
            var t0 = Stopwatch.GetTimestamp();
            var site = Plugin.SigScanner.ScanText(SigRendererUtility);
            var found = site + 7 + *(int*)(site + 3);
            log.Information($"rain: RendererUtility found in {(Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency:0.0} ms " +
                            $"on a worker (thread {Environment.CurrentManagedThreadId})");
            return found;
        }
        catch (Exception e)
        {
            log.Warning($"rain: RendererUtility not found ({e.Message}); the image scale is taken as 1");
            return 0;
        }
    }

    public override string Id => "rain";
    public override string Title => "Rain";
    public override string Summary =>
        "When the weather rains: drops falling around you that refract and reflect the scene and sky and catch the light " +
        "of nearby lights and the sun, splashes where they land, and the rain's haze in the distance. No rain under roofs " +
        "(top-down capture of the scenery). Costs nothing while it does not rain.";
    public override IReadOnlyList<string> TunableFiles => [ShaderFile];
    public override bool DefaultOn => true;   // nothing is recorded while it does not rain

    public override string Status
    {
        get
        {
            if (!Enabled)
                return "off";
            var text = $"on; {state}";
            return compileError == null ? text : $"{text}; last recompile failed (old shaders kept): {compileError}";
        }
    }

    public override object? DebugState => new
    {
        state,
        compileError,
        captureError,
        rainBlock = RainBlock(),
        weather = GameEnvironment.State,
        intensity,
        wind = $"{wind.X:0.##}, {wind.Y:0.##}",
        drops,
        rainRate = $"{rainRate:0.0} mm/h, Lambda {lambda:0.00}/mm, haze sigma {hazeSigma * 1000:0.00}/km",
        layers = $"half {LayerHalf[0]}/{LayerHalf[1]} m, smallest {layerDmin[0]:0.00}/{layerDmin[1]:0.00} mm, ends {layerEnd[0]:0}/{layerEnd[1]:0}",
        sheet = $"at {SheetDistance[0]}/{SheetDistance[1]} m, cells {sheetCell[0] * 100:0.0}/{sheetCell[1] * 100:0.0} cm, from {SheetDmin} mm at {sheetSpeed:0.0} m/s",
        fall = fallFromGame ? $"the game's: {fallDir.X:0.000} {fallDir.Y:0.000} {fallDir.Z:0.000}, spread {fallSpread1.Length():0.000}/{fallSpread2.Length():0.000}"
                            : "straight down (the game's rain not read yet)",
        candidates,
        imageScale = scale,
        sun = $"dir {sunDir.X:0.00} {sunDir.Y:0.00} {sunDir.Z:0.00}, colour {sunColour.X:0.###} {sunColour.Y:0.###} {sunColour.Z:0.###}",
        lights = $"{lightCount} used of {lights.Near} near, {lights.Known} light slots in the table",
        lightList = lightList.Take(lightCount).Select(l => $"{l.Position.X:0.0} {l.Position.Y:0.0} {l.Position.Z:0.0} R {l.Range:0.0} col {l.Colour.X:0.##} {l.Colour.Y:0.##} {l.Colour.Z:0.##} n {l.Exponent} spot {l.CosOuter:0.00}").ToArray(),
        bedReady = capture?.Bed.Ready,
        bedTiles = capture?.BakedTiles,
        fogFrame = fogBound,
        skyMap = skyBound,
        gameRain = gameRain.State,
        gameFall = new
        {
            gameFall.State,
            direction = gameFall.Valid ? $"{gameFall.Direction.X:0.000} {gameFall.Direction.Y:0.000} {gameFall.Direction.Z:0.000}" : "-",
            speed = $"{gameFall.Speed:0.00} m/s (cycles/s {gameFall.Rate0:0.000} + {gameFall.Rate3:0.000})",
            spread = gameFall.Spread,
            scale = $"{gameFall.Scale.X:G4} {gameFall.Scale.Y:G4} {gameFall.Scale.Z:G4}",
            fallWorld = $"{gameFall.FallWorld.X:G4} {gameFall.FallWorld.Y:G4} {gameFall.FallWorld.Z:G4}",
            g0 = $"{gameFall.G0.X:G5} {gameFall.G0.Y:G5} {gameFall.G0.Z:G5} {gameFall.G0.W:G5}",
            g1 = $"{gameFall.G1.X:G5} {gameFall.G1.Y:G5} {gameFall.G1.Z:G5} {gameFall.G1.W:G5}",
            g2 = $"{gameFall.G2.X:G5} {gameFall.G2.Y:G5} {gameFall.G2.Z:G5} {gameFall.G2.W:G5}",
            g3 = $"{gameFall.G3.X:G5} {gameFall.G3.Y:G5} {gameFall.G3.Z:G5} {gameFall.G3.W:G5}",
        },
        key = $"0x{Key:X8}",
    };

    protected override string? OnEnable()
    {
        compiledSource = null;
        compileError = null;
        state = "compiling the shaders";
        try
        {
            StartBuild();   // draws nothing until the shaders are ready (Update adopts them)
        }
        catch (Exception e)
        {
            log.Error($"rain: {e.Message}");
            return FirstLine(e.Message);
        }
        return null;
    }

    /// <summary>Main thread: a build of the current source on a worker, unless the pipeline is (being) built from it
    /// already. Throws when the source cannot be read.</summary>
    private void StartBuild()
    {
        var path = manager.ShaderPath(ShaderFile);
        var source = ShaderSource.Load(path, manager.Values, manager.ParamLayout);
        if (source == compiledSource)
            return;
        compiledSource = source;
        var defines = manager.Defines.ToList();
        var device = Device3D();
        build.Start(device, () => (nint)Build(device, source, path, defines), b => ReleaseBlock(b, 0, PipelineObjects));
    }

    /// <summary>Main thread (Update): adopts a finished build; the pipeline it replaces is retired.</summary>
    private void TakeBuild()
    {
        if (!build.TryTake(out var built, out var error))
            return;
        if (error != null)
        {
            compileError = FirstLine(error);
            log.Error(pipeline == null ? $"rain: shaders failed: {error}"
                                       : $"rain: recompile failed, keeping the previous shaders: {error}");
            return;
        }
        if (!Enabled)
        {
            ReleaseBlock(built, 0, PipelineObjects);
            return;
        }
        Retire(ref pipeline);
        pipeline = (Pipeline*)built;
        gameRain.SetShader(pipeline->PsNone);
        compileError = null;
    }

    protected override void OnDisable()
    {
        build.Cancel();
        gameRain.Update(false);
        Retire(ref pipeline);
        RetireLow();
        compiledSource = null;
        compileError = null;
        intensity = 0;
        Shared = default;
    }

    public override void ShadersChanged()
    {
        if (!Enabled)
            return;
        try
        {
            StartBuild();   // the current pipeline keeps drawing until the new one is ready
        }
        catch (Exception e)
        {
            compileError = FirstLine(e.Message);
            log.Error($"rain: cannot read the shaders, keeping the previous ones: {e.Message}");
        }
    }

    /// <summary>Main thread, before the game's render update: the weather's rain, the wind, the roof map's requests.</summary>
    public override void Update()
    {
        frame++;
        TakeBuild();
        var now = Environment.TickCount64;
        for (var i = retired.Count - 1; i >= 0; i--)
        {
            var r = retired[i];
            if (frame - r.Frame < RetireFrames || now - r.Tick < RetireMilliseconds)
                continue;
            ReleaseBlock(r.Block, r.Offset, r.Count);
            retired.RemoveAt(i);
        }
        for (var i = held.Count - 1; i >= 0; i--)
        {
            if (frame - held[i].Frame < RetireFrames || now - held[i].Tick < RetireMilliseconds)
                continue;
            D3DCompiler.Release(held[i].Object);
            held.RemoveAt(i);
        }
        if (!Enabled || pipeline == null)
            return;

        var time = clock.Elapsed.TotalSeconds;
        var weather = GameEnvironment.State;
        if (weather.Rain > 0)
            gameFall.Update(frame, time);   // how the game's own rain falls (its draws of the last frame)
        intensity = weather.Rain * Math.Clamp(Value("RAIN_AMOUNT", 1f), 0f, 3f);
        if (intensity <= 0)
        {
            HideGameRain(false);
            state = "no rain";
            Shared = Shared with { Intensity = 0 };
            return;
        }

        // wind (as the game blends it; as Waves reads it): blows along -(sin θ, cos θ); x sign unverified. The drops
        // drift with half of it, at most 6 m/s (the unit of the game's wind speed is not known).
        if (weather.Wind is { } w && float.IsFinite(w.Direction) && float.IsFinite(w.Speed))
            wind = new Vector2(-MathF.Sin(w.Direction), -MathF.Cos(w.Direction)) * MathF.Min(MathF.Max(w.Speed, 0) * 0.5f, 6f);

        if (capture == null && captureError == null)
            capture = TopDownCapture.Acquire(out captureError);
        if (capture != null)
        {
            capture.RequestBed();
            capture.Update();   // once per frame however many call it
        }
        // the game's own rain shows while ours is not drawn (the roof map near the camera not baked yet, or no capture
        // at all; Record)
        roofReady = capture != null && capture.BedBakedWithin(RoofReadyRadius);
        HideGameRain(roofReady);
    }

    private void HideGameRain(bool hide)
    {
        // re-asserted every 30 frames while hidden (a reloaded package) or while releases are pending; nothing while shown
        if (hide != gameRainHidden || frame % 30 == 0 && (hide || gameRain.Busy))
        {
            gameRain.Update(hide);
            gameRainHidden = hide;
        }
    }

    /// <summary>The environment's rain block as it is (meaning: native-fields.tsv), read when the debug state is asked
    /// for only; the rain drawn comes from GameEnvironment.State.</summary>
    private object RainBlock()
    {
        var env = (byte*)EnvManager.Instance();
        if (env != null)
        {
            var block = (float*)(env + EnvRain);
            for (var i = 0; i < raw.Length; i++)
                raw[i] = block[i];
        }
        else
            Array.Clear(raw);
        return new
        {
            amount = raw[0], intensity = raw[1], weight = raw[2], spread = raw[3], unknown10 = raw[4], size = raw[5],
            colour = $"{raw[6]:0.###} {raw[7]:0.###} {raw[8]:0.###}", unknown24 = raw[9], glow = raw[10],
        };
    }

    public override void Record(nint context)
    {
        if (pipeline == null || intensity <= 0)
            return;
        if (!rendererUtilitySearch.IsCompleted)
        {
            state = "finding the image scale";
            return;
        }
        capture?.Record(context);
        var rtm = (byte*)RenderTargetManager.Instance();
        if (rtm == null)
        {
            state = "waiting for the render targets";
            return;
        }
        var image = *(KernelTexture**)(rtm + RtmStageC);
        if (image == null)
            image = *(KernelTexture**)(rtm + RtmSceneColor);
        var depth = *(KernelTexture**)(rtm + RtmDepthCopy);
        if (!Ready(image) || !Ready(depth) || *(nint*)((byte*)image + TextureD3D) == 0)
        {
            state = "waiting for the render targets";
            return;
        }
        var format = *(uint*)((byte*)image + TextureFormat);
        if (format != FormatRgba16F)
        {
            state = $"image format 0x{format:X}, expected 0x{FormatRgba16F:X}: not drawing";
            return;
        }
        uint allocW = image->AllocatedWidth, allocH = image->AllocatedHeight;
        if (allocW == 0 || depth->AllocatedWidth != allocW || depth->AllocatedHeight != allocH)
        {
            state = "targets of different sizes (resizing?)";
            return;
        }
        uint w = *(uint*)(rtm + RtmRenderSize), h = *(uint*)(rtm + RtmRenderSize + 4);
        if (w == 0 || h == 0 || w > allocW || h > allocH)
            (w, h) = (Math.Min(image->ActualWidth, allocW), Math.Min(image->ActualHeight, allocH));
        if (w < 16 || h < 16)
            return;

        var renderManager = Manager.Instance();
        var camera = renderManager == null ? null : renderManager->MainCamera;
        if (camera == null || camera->IsOrtho)
        {
            state = "no perspective main camera";
            return;
        }
        var cam = (byte*)camera;
        if ((byte*)&camera->ViewMatrix - cam != CamView || (byte*)&camera->ProjectionMatrix2 - cam != CamProj)
        {
            state = "Render::Camera layout differs from the notes: not drawing";
            return;
        }

        try
        {
            if (low == null || low->Width != w || low->Height != h)
            {
                RetireLow();
                low = CreateLowRes(w, h);
            }
            if (hits == null)
            {
                hits = CreateHits();
                hitsCleared = false;
            }
            var key = *(nint*)((byte*)image + TextureD3D);
            if (imageRtvKey != key)
            {
                RetireRtv();
                imageRtv = CreateRtv(key, out var hr);
                imageRtvKey = imageRtv != 0 ? key : 0;
                if (imageRtv == 0)
                {
                    state = $"no render target view of the image: hr 0x{hr:X8}";
                    return;
                }
            }
        }
        catch (Exception e)
        {
            state = $"could not create the targets: {e.Message}";
            return;
        }

        var bed = capture?.Bed ?? default;
        var c = BuildConstants(cam, w, h, bed);
        if (!roofReady)
        {
            // no roof map yet (zone load, or no capture): ours is not drawn, rather than rain under the roofs; the
            // game's own rain shows instead (Update)
            Shared = new RainShared(intensity, wind, c.Camera.W, hits->HitsSrv, bed.Srv, bed.Transform, bed.Ready);
            state = $"raining {intensity:0.00}: the game's rain shown until the roof map near the camera is ready " +
                    $"({(bed.Srv != 0 ? "baking" : captureError ?? "no roof map yet")})";
            return;
        }
        // other features' objects for this frame, each with a reference of ours until 4 frames later
        var sky = (manager.Find("sky") as Sky.SkyMapFeature)?.SkyMapSrvForRecord() ?? 0;
        var fog = (manager.Find("fog") as Fog.FogFeature)?.FogFrameForRecord() ?? 0;
        if (sky != 0)
            held.Add((sky, frame, Environment.TickCount64));
        if (fog != 0)
            held.Add((fog, frame, Environment.TickCount64));
        skyBound = sky != 0;
        fogBound = fog != 0;
        var arg = new Arg
        {
            Pipeline = pipeline, Low = low, Hits = hits, Image = image, Depth = depth,
            ImageRtv = imageRtv, Bed = bed.Srv, Fog = fog, Sky = sky,
            Drops = drops, Candidates = candidates, ClearHits = hitsCleared ? 0 : 1,
            Constants = c,
        };
        arg.Constants.Haze.Z = arg.Fog != 0 ? 1 : 0;
        // the float tunables (RAIN_VISIBILITY …) for the compute and pixel shaders, around the callback
        var bound = manager.Params.PushBind(context, ParamsBindKey) & manager.Params.PushBindCompute(context, ParamsBindKey);
        var pushed = bound && PushWrapped(context, Key, &Run, arg);
        manager.Params.PushUnbind(context, ParamsUnbindKey);
        manager.Params.PushUnbindCompute(context, ParamsUnbindKey);
        if (!pushed)
        {
            state = bound ? "command memory full" : "could not bind the tunables buffer (LuminaParams)";
            return;
        }
        hitsCleared = true;
        lastRecordTick = Environment.TickCount64;
        Shared = new RainShared(intensity, wind, c.Camera.W, hits->HitsSrv, bed.Srv, bed.Transform, bed.Ready);
        state = $"raining {intensity:0.00} ({rainRate:0.0} mm/h): {drops} drops, {lightCount} lights, {candidates} splash tries/frame, {w}×{h}, " +
                $"roof map {(bed.Srv == 0 ? "none" : bed.Ready ? "ready" : "baking")}";
    }

    private Constants BuildConstants(byte* cam, uint w, uint h, TopDownCapture.BedInfo bed)
    {
        var view = Affine(Load(cam + CamView));
        var proj = Load(cam + CamProj);
        var camPos = Position(view);
        var vp = Mul(Rotation(view), proj);
        var invVp = Invert(vp);

        // time stops while RAIN_FREEZE is set: the drops hang where they are, with no motion blur and no new splashes
        var freeze = Value("RAIN_FREEZE", 0f) >= 0.5f;
        var now = (float)(clock.Elapsed.TotalSeconds % TimeWrap);
        if (freeze && freezeTime < 0)
            freezeTime = now;
        else if (!freeze)
            freezeTime = -1;
        var time = freeze ? freezeTime : now;

        // rain rate and the Marshall-Palmer distribution N(D) = N0 exp(-Lambda D), Lambda = 4.1 R^-0.21 /mm
        rainRate = MathF.Max(RainRateAtOne * intensity, 0.05f);
        lambda = 4.1f * MathF.Pow(rainRate, -0.21f);
        // extinction: twice the drops' cross-section, sum N(D) pi D^2 / 4 dD = pi N0 / (2 Lambda^3) (mm^2 / m^3)
        hazeSigma = (float)(Math.PI * MarshallPalmerN0 / Math.Pow(lambda, 3) * 1e-6);
        // per box: the smallest drawn size, so that N(> D) × volume is at most its DropsPerLayer
        var total = 0f;
        var above = (float)(MarshallPalmerN0 / lambda);   // N(> 0) per m^3
        for (var i = 0; i < 2; i++)
        {
            var outer = MathF.Pow(2 * LayerHalf[i], 3);
            var inner = i == 0 ? 0f : MathF.Pow(1.6f * LayerHalf[i - 1], 3);   // overlaps the inner box's fade band
            var volume = outer - inner;
            var dmin = MathF.Max(SmallestDrop, MathF.Log(above * volume / DropsPerLayer[i]) / lambda);
            layerDmin[i] = dmin;
            total += above * MathF.Exp(-lambda * dmin) * volume;
            layerEnd[i] = MathF.Floor(total);
        }
        total = MathF.Min(total, MaxDrops);
        drops = (int)MathF.Ceiling(total);
        // the sheet: one drop of at least SheetDmin per cell of its shell, N(> Dmin) × thickness per square metre; the
        // cell is made to divide the cylinder's circumference (no seam behind the camera)
        for (var i = 0; i < 2; i++)
        {
            var perArea = above * MathF.Exp(-lambda * SheetDmin) * SheetShell[i];
            var cell = 1f / MathF.Sqrt(MathF.Max(perArea, 1e-3f));
            var around = 2 * MathF.PI * SheetDistance[i];
            sheetCell[i] = around / MathF.Max(1f, MathF.Round(around / cell));
        }
        candidates = freeze ? 0 : Math.Min(MaxCandidates, (int)MathF.Ceiling(384 * intensity / 64f) * 64);

        var shutter = freeze ? 0f : Math.Clamp(Value("RAIN_SHUTTER", 3f), 0.5f, 20f) * 1e-3f;
        // the direction the game's own rain falls and how far its drops' directions spread (weather.shpk vs0's
        // g_GeometryParam: D = G0.xyz + G2.w (n.x G1.xyz + n.z G2.xyz)); the last reading kept, straight down before one.
        // Speeds stay the drops' own terminal speeds (the game's speed: debug state gameFall)
        if (gameFall.Valid && gameFall.FallWorld.LengthSquared() > 1e-8f)
        {
            // in world space (through the rain volume's transform): the spread axes relative to the fall's length
            var fall = gameFall.FallWorld;
            var k = gameFall.G2.W / fall.Length();
            fallDir = Vector3.Normalize(fall);
            fallSpread1 = gameFall.Axis1World * k;
            fallSpread2 = gameFall.Axis2World * k;
            fallFromGame = true;
        }
        sheetSpeed = 9.65f - 10.3f * MathF.Exp(-0.6f * (SheetDmin + 1f / lambda));
        Vector4 Mod3(float half)
        {
            var size = 2.0 * half;
            return new Vector4((float)Mod(camPos[0], size), (float)Mod(camPos[1], size), (float)Mod(camPos[2], size), 0);
        }

        // camera axes in the world: the unprojected screen's x and y at one depth
        Vector3 Unproject(double x, double y)
        {
            double[] v = [x, y, 0.5, 1];
            var r = new double[4];
            for (var j = 0; j < 4; j++)
                r[j] = v[0] * invVp[j] + v[1] * invVp[4 + j] + v[2] * invVp[8 + j] + v[3] * invVp[12 + j];
            return new Vector3((float)(r[0] / r[3]), (float)(r[1] / r[3]), (float)(r[2] / r[3]));
        }
        var o = Unproject(0, 0);
        var right = Vector3.Normalize(Unproject(1, 0) - o);
        var up = Vector3.Normalize(Unproject(0, 1) - o);

        ReadScaleAndSun();
        var k2 = scale * scale;
        var reach = LayerHalf[1] * 1.75f;
        lightCount = lights.Collect(new Vector3((float)camPos[0], (float)camPos[1], (float)camPos[2]), reach, lightList);

        var c = new Constants
        {
            ViewProj = ToMatrix(vp), InvViewProj = ToMatrix(invVp),
            Camera = new Vector4((float)camPos[0], (float)camPos[1], (float)camPos[2], time),
            Fall = new Vector4(fallDir, 1),
            FallSpread1 = new Vector4(fallSpread1, shutter),
            FallSpread2 = new Vector4(fallSpread2, 0),
            Screen = new Vector4(w, h, 1f / w, 1f / h),
            BedMap = bed.Transform,
            State = new Vector4(intensity, frame & 0xFFFFF, bed.Srv != 0 ? 1 : 0, (float)(0.5 * h * Math.Abs(proj[5]))),
            Haze = new Vector4(hazeSigma, HazeStart, 0, candidates),
            Drops = new Vector4(lambda, total, scale, Math.Clamp(Value("RAIN_APERTURE", 5f), 0f, 20f)),   // the VS's defocus
            LayerHalf = new Vector4(LayerHalf[0], LayerHalf[1], 0, 0),
            LayerDmin = new Vector4(layerDmin[0], layerDmin[1], 0, 0),
            LayerEnd = new Vector4(layerEnd[0], layerEnd[1], 0, 0),
            CameraMod0 = Mod3(LayerHalf[0]), CameraMod1 = Mod3(LayerHalf[1]),
            CamRight = new Vector4(right, 0), CamUp = new Vector4(up, 0),
            SunDir = new Vector4(sunDir, sunColour.X + sunColour.Y + sunColour.Z > 1e-5f ? 1 : 0),
            SunColour = new Vector4(sunColour * k2, 0),
            Sheet = new Vector4(SheetDistance[0], SheetDistance[1], sheetCell[0], sheetCell[1]),
            SheetDrop = new Vector4(SheetDmin, sheetSpeed, 0, 0),
            Counts = new Vector4(lightCount, 0, 0, 0),
        };
        for (var i = 0; i < lightCount; i++)
        {
            var l = lightList[i];
            var rel = new Vector3((float)(l.Position.X - camPos[0]), (float)(l.Position.Y - camPos[1]), (float)(l.Position.Z - camPos[2]));
            var col = l.Colour * k2;
            c.LightPos[i * 4] = rel.X; c.LightPos[i * 4 + 1] = rel.Y; c.LightPos[i * 4 + 2] = rel.Z; c.LightPos[i * 4 + 3] = l.Range;
            c.LightColour[i * 4] = col.X; c.LightColour[i * 4 + 1] = col.Y; c.LightColour[i * 4 + 2] = col.Z; c.LightColour[i * 4 + 3] = l.Exponent;
            c.LightSpot[i * 4] = l.Axis.X; c.LightSpot[i * 4 + 1] = l.Axis.Y; c.LightSpot[i * 4 + 2] = l.Axis.Z; c.LightSpot[i * 4 + 3] = l.CosOuter;
            c.LightExtra[i * 4] = l.InvFalloff; c.LightExtra[i * 4 + 1] = l.CosInner;
        }
        return c;
    }

    /// <summary>k, the image's scale (RendererUtility+0x8DD8 = g_CommonParameter[3].x; the pointer found once by
    /// signature at load), and the sun (or moon): EnvManager+0x4F0 the direction its light travels, +0x500 its colour.
    /// Values outside what they can be are not used.</summary>
    private void ReadScaleAndSun()
    {
        if (rendererUtility == 0 && rendererUtilitySearch.IsCompletedSuccessfully)
            rendererUtility = rendererUtilitySearch.Result;
        var k = 1f;
        if (rendererUtility != 0)
        {
            var ru = *(byte**)rendererUtility;
            if (ru != null)
            {
                var v = *(float*)(ru + RuCommonScale);
                if (v is >= 0.05f and <= 4f)
                    k = v;
            }
        }
        scale = k;
        sunColour = Vector3.Zero;
        var env = (byte*)EnvManager.Instance();
        if (env == null)
            return;
        var d = *(Vector3*)(env + EnvSunDirection);
        var col = *(Vector3*)(env + EnvSunColour);
        if (MathF.Abs(d.Length() - 1f) < 0.02f && col.X is >= 0 and < 100 && col.Y is >= 0 and < 100 && col.Z is >= 0 and < 100)
        {
            sunDir = d;
            sunColour = col;
        }
    }

    private float Value(string name, float fallback)
    {
        var t = manager.Tunables(this).FirstOrDefault(x => x.Name == name);
        return t == null ? fallback : manager.Value(this, t);
    }

    /// <summary>RenderHook.PushCallback with flag bit 0: the executor resets its state cache after the callback, so
    /// later draws re-bind what we changed (VS resources included, which D3D11State does not save).</summary>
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

    // ---- render thread ----

    private static void** Vtbl(nint com) => *(void***)com;

    [UnmanagedCallersOnly]
    private static void Run(void* argument)
    {
        try
        {
            RunBody(argument);
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("rain", nameof(Run), e);
        }
    }

    private static void RunBody(void* argument)
    {
        var a = (Arg*)argument;
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        var p = a->Pipeline;
        var l = a->Low;
        var hb = a->Hits;
        nint image = Srv(a->Image), depth = Srv(a->Depth);
        if (image == 0 || depth == 0 || a->ImageRtv == 0)
            return;
        var v = Vtbl(ctx);
        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            D3D11.UpdateSubresource(ctx, p->Constants, &a->Constants);
            D3D11State.SetRenderTarget(ctx, 0);
            D3D11State.CsSetConstantBuffer(ctx, p->Constants);
            D3D11Views.CsSetSampler(ctx, 0, p->Sampler);

            // the image at 1/4 and 1/16 size
            D3D11Views.CsSetShaderResource(ctx, 5, image);
            D3D11Views.CsSetUnorderedAccessView(ctx, 0, l->QuarterUav);
            D3D11State.CsSetShader(ctx, p->Quarter);
            D3D11.Dispatch(ctx, (l->QuarterW + 7) / 8, (l->QuarterH + 7) / 8, 1);
            D3D11Views.CsSetUnorderedAccessView(ctx, 0, 0);
            D3D11Views.CsSetShaderResource(ctx, 5, 0);
            D3D11Views.CsSetShaderResource(ctx, 2, l->QuarterSrv);
            D3D11Views.CsSetUnorderedAccessView(ctx, 0, l->SixteenthUav);
            D3D11State.CsSetShader(ctx, p->Sixteenth);
            D3D11.Dispatch(ctx, (l->SixteenthW + 7) / 8, (l->SixteenthH + 7) / 8, 1);
            D3D11Views.CsSetUnorderedAccessView(ctx, 0, 0);
            D3D11Views.CsSetShaderResource(ctx, 2, 0);

            if (a->ClearHits != 0)
            {
                D3D11Views.ClearUnorderedAccessViewFloat(ctx, hb->HitsUav, 0);
                D3D11Views.ClearUnorderedAccessViewFloat(ctx, hb->MeanUav, 0);
            }

            // the mean ground (and sky) radiance of the 1/16 image, the drops' mean colour, whether a sun disc shows
            D3D11Views.CsSetShaderResource(ctx, 0, depth);
            D3D11Views.CsSetShaderResource(ctx, 3, l->SixteenthSrv);
            if (a->Sky != 0)
                D3D11Views.CsSetShaderResource(ctx, TextureSlots.SkyMap, a->Sky);
            if (a->Fog != 0)
                CsSetConstantBuffer(ctx, TextureSlots.FogFrame, a->Fog);
            D3D11Views.CsSetUnorderedAccessView(ctx, 2, hb->MeanUav);
            D3D11State.CsSetShader(ctx, p->SkyMean);
            D3D11.Dispatch(ctx, 1, 1, 1);
            D3D11Views.CsSetUnorderedAccessView(ctx, 2, 0);
            D3D11Views.CsSetShaderResource(ctx, 3, 0);
            D3D11Views.CsSetShaderResource(ctx, 0, 0);
            if (a->Sky != 0)
                D3D11Views.CsSetShaderResource(ctx, TextureSlots.SkyMap, 0);
            if (a->Fog != 0)
                CsSetConstantBuffer(ctx, TextureSlots.FogFrame, 0);

            // new splash hits
            if (a->Candidates > 0)
            {
                D3D11Views.CsSetShaderResource(ctx, 0, depth);
                D3D11Views.CsSetShaderResource(ctx, 1, a->Bed);
                D3D11Views.CsSetUnorderedAccessView(ctx, 0, hb->HitsUav);
                D3D11Views.CsSetUnorderedAccessView(ctx, 1, hb->CounterUav);
                D3D11State.CsSetShader(ctx, p->Splash);
                D3D11.Dispatch(ctx, (uint)(a->Candidates + 63) / 64, 1, 1);
                D3D11Views.CsSetUnorderedAccessView(ctx, 0, 0);
                D3D11Views.CsSetUnorderedAccessView(ctx, 1, 0);
                D3D11Views.CsSetShaderResource(ctx, 0, 0);
                D3D11Views.CsSetShaderResource(ctx, 1, 0);
            }

            // every drop's streak, listed for one instanced draw (the means of CSSkyMean read: the drops' colour and
            // whether a sun disc shows); the sky map and the fog's constants for the off-screen directions
            var skySrv = a->Sky;   // ours: AddRef'd by SkyMapFeature.SkyMapSrvForRecord, released 4 frames later
            if (a->Drops > 0)
            {
                D3D11Views.CsSetUnorderedAccessView(ctx, 3, hb->ArgsUav);
                D3D11State.CsSetShader(ctx, p->Args);
                D3D11.Dispatch(ctx, 1, 1, 1);
                D3D11Views.CsSetShaderResource(ctx, 0, depth);
                D3D11Views.CsSetShaderResource(ctx, 1, a->Bed);
                D3D11Views.CsSetShaderResource(ctx, 3, l->SixteenthSrv);
                D3D11Views.CsSetShaderResource(ctx, 6, hb->MeanSrv);
                if (skySrv != 0)
                    D3D11Views.CsSetShaderResource(ctx, TextureSlots.SkyMap, skySrv);
                if (a->Fog != 0)
                    CsSetConstantBuffer(ctx, TextureSlots.FogFrame, a->Fog);
                D3D11Views.CsSetUnorderedAccessView(ctx, 4, hb->DropListUav);
                D3D11State.CsSetShader(ctx, p->DropsCs);
                D3D11.Dispatch(ctx, (uint)(a->Drops + 63) / 64, 1, 1);
                D3D11Views.CsSetUnorderedAccessView(ctx, 3, 0);
                D3D11Views.CsSetUnorderedAccessView(ctx, 4, 0);
                D3D11Views.CsSetShaderResource(ctx, 0, 0);
                D3D11Views.CsSetShaderResource(ctx, 1, 0);
                D3D11Views.CsSetShaderResource(ctx, 3, 0);
                D3D11Views.CsSetShaderResource(ctx, 6, 0);
                if (skySrv != 0)
                    D3D11Views.CsSetShaderResource(ctx, TextureSlots.SkyMap, 0);
                if (a->Fog != 0)
                    CsSetConstantBuffer(ctx, TextureSlots.FogFrame, 0);
            }
            D3D11State.CsSetShader(ctx, 0);

            // haze, streaks, splashes over the image
            D3D11State.SetRenderTarget(ctx, a->ImageRtv);
            var srv = stackalloc nint[8];
            srv[0] = depth; srv[1] = a->Bed; srv[2] = l->QuarterSrv; srv[3] = l->SixteenthSrv; srv[4] = hb->HitsSrv;
            srv[5] = 0; srv[6] = hb->MeanSrv; srv[7] = hb->DropListSrv;
            D3D11State.PsSetShaderResources(ctx, 8, srv);
            D3D11State.PsSetConstantBuffer(ctx, p->Constants);
            D3D11Views.PsSetSampler(ctx, 0, p->Sampler);
            if (a->Fog != 0)
                D3D11Views.PsSetConstantBuffer(ctx, TextureSlots.FogFrame, a->Fog);
            if (skySrv != 0)
            {
                D3D11Views.PsSetShaderResource(ctx, TextureSlots.SkyMap, skySrv);
                ((delegate* unmanaged<nint, uint, uint, nint*, void>)v[25])(ctx, TextureSlots.SkyMap, 1, &skySrv);
            }
            var cb = p->Constants;
            var sampler = p->Sampler;
            ((delegate* unmanaged<nint, uint, uint, nint*, void>)v[7])(ctx, 0, 1, &cb);          // VSSetConstantBuffers
            ((delegate* unmanaged<nint, uint, uint, nint*, void>)v[25])(ctx, 0, 8, srv);         // VSSetShaderResources
            ((delegate* unmanaged<nint, uint, uint, nint*, void>)v[26])(ctx, 0, 1, &sampler);    // VSSetSamplers
            var viewport = new D3D11.Viewport
            {
                Width = a->Constants.Screen.X, Height = a->Constants.Screen.Y, MaxDepth = 1,
            };
            D3D11State.SetDrawState(ctx, p->Rasterizer, p->Blend, p->DepthOff, viewport);
            if (a->Constants.Haze.X > 0)
            {
                D3D11State.SetGraphicsShaders(ctx, p->VsFull, p->PsHaze);
                D3D11.Draw(ctx, 3, 0);
            }
            if (a->Drops > 0)
            {
                D3D11State.SetGraphicsShaders(ctx, p->VsDrop, p->PsDrop);
                DrawInstancedIndirect(ctx, hb->Args, 0);   // the drops CSDrops listed
            }
            D3D11State.SetGraphicsShaders(ctx, p->VsSplash, p->PsSplash);
            D3D11.Draw(ctx, Hits * 6, 0);

            srv[0] = srv[1] = srv[2] = srv[3] = srv[4] = srv[5] = srv[6] = srv[7] = 0;
            ((delegate* unmanaged<nint, uint, uint, nint*, void>)v[25])(ctx, 0, 8, srv);
            D3D11State.PsSetShaderResources(ctx, 8, srv);
            if (a->Fog != 0)
                D3D11Views.PsSetConstantBuffer(ctx, TextureSlots.FogFrame, 0);
            if (skySrv != 0)
            {
                skySrv = 0;
                D3D11Views.PsSetShaderResource(ctx, TextureSlots.SkyMap, 0);
                ((delegate* unmanaged<nint, uint, uint, nint*, void>)v[25])(ctx, TextureSlots.SkyMap, 1, &skySrv);
            }
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);
        }
    }

    private static void DrawInstancedIndirect(nint ctx, nint args, uint offset) =>
        ((delegate* unmanaged<nint, nint, uint, void>)Vtbl(ctx)[40])(ctx, args, offset);

    /// <summary>ID3D11DeviceContext::CSSetConstantBuffers (71), one buffer at a slot.</summary>
    private static void CsSetConstantBuffer(nint ctx, uint slot, nint buffer) =>
        ((delegate* unmanaged<nint, uint, uint, nint*, void>)Vtbl(ctx)[71])(ctx, slot, 1, &buffer);

    // ---- main thread: creating and releasing ----

    private static nint Device3D()
    {
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            throw new InvalidOperationException("no D3D11 device");
        return (nint)device->D3D11Forwarder;
    }

    /// <summary>Worker (PipelineBuild): compiles and creates the pipeline from the snapshot it is given; touches no
    /// state of the feature or the manager.</summary>
    private static Pipeline* Build(nint device, string source, string path, List<(string Name, string Value)> defines)
    {
        var p = (Pipeline*)NativeMemory.AllocZeroed((nuint)sizeof(Pipeline));
        try
        {
            nint Make(string entry, string target, int index) => Shader(device, source, path, defines, entry, target, index);
            p->Quarter = Make("CSQuarter", "cs_5_0", D3D11.CreateComputeShaderIndex);
            p->Sixteenth = Make("CSSixteenth", "cs_5_0", D3D11.CreateComputeShaderIndex);
            p->Splash = Make("CSSplash", "cs_5_0", D3D11.CreateComputeShaderIndex);
            p->SkyMean = Make("CSSkyMean", "cs_5_0", D3D11.CreateComputeShaderIndex);
            p->Args = Make("CSArgs", "cs_5_0", D3D11.CreateComputeShaderIndex);
            p->DropsCs = Make("CSDrops", "cs_5_0", D3D11.CreateComputeShaderIndex);
            p->VsDrop = Make("VSDrop", "vs_5_0", D3D11.CreateVertexShaderIndex);
            p->PsDrop = Make("PSDrop", "ps_5_0", D3D11.CreatePixelShaderIndex);
            p->VsSplash = Make("VSSplash", "vs_5_0", D3D11.CreateVertexShaderIndex);
            p->PsSplash = Make("PSSplash", "ps_5_0", D3D11.CreatePixelShaderIndex);
            p->VsFull = Make("VSFull", "vs_5_0", D3D11.CreateVertexShaderIndex);
            p->PsHaze = Make("PSHaze", "ps_5_0", D3D11.CreatePixelShaderIndex);
            p->PsNone = Make("PSNone", "ps_5_0", D3D11.CreatePixelShaderIndex);

            // straight alpha over the image's colour; its alpha (the glare share) is kept
            var blend = new D3D11.BlendDesc
            {
                Rt0 = new D3D11.RenderTargetBlendDesc
                {
                    BlendEnable = 1, SrcBlend = 5 /* SRC_ALPHA */, DestBlend = 6 /* INV_SRC_ALPHA */, BlendOp = D3D11.BlendOpAdd,
                    SrcBlendAlpha = D3D11.BlendZero, DestBlendAlpha = D3D11.BlendOne, BlendOpAlpha = D3D11.BlendOpAdd,
                    WriteMask = 0x7,
                },
            };
            p->Blend = Check(D3D11.CreateBlendState(device, blend, out var hr), hr, "CreateBlendState");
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
            p->Sampler = D3D11Views.CreateLinearClampSampler(device);
            if (p->Sampler == 0)
                throw new InvalidOperationException("CreateSamplerState failed");
            return p;
        }
        catch
        {
            ReleaseBlock((nint)p, 0, PipelineObjects);
            throw;
        }
    }

    private static nint Shader(nint device, string source, string path, List<(string Name, string Value)> defines,
                               string entry, string target, int createIndex)
    {
        var code = D3DCompiler.Compile(source, path, entry, target, defines, out var messages)
                   ?? throw new InvalidOperationException($"{entry}: {messages}");
        return Check(D3D11.CreateShader(device, createIndex, code, out var hr), hr, $"create {entry}");
    }

    private static nint Check(nint created, int hr, string what) =>
        created != 0 ? created : throw new InvalidOperationException($"{what}: hr 0x{hr:X8}");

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

    private static LowRes* CreateLowRes(uint w, uint h)
    {
        var device = Device3D();
        var l = (LowRes*)NativeMemory.AllocZeroed((nuint)sizeof(LowRes));
        l->Width = w;
        l->Height = h;
        l->QuarterW = (w + 3) / 4;
        l->QuarterH = (h + 3) / 4;
        l->SixteenthW = (l->QuarterW + 3) / 4;
        l->SixteenthH = (l->QuarterH + 3) / 4;
        try
        {
            (l->Quarter, l->QuarterSrv, l->QuarterUav) = Texture(device, l->QuarterW, l->QuarterH, D3D11.FormatR16G16B16A16Float);
            (l->Sixteenth, l->SixteenthSrv, l->SixteenthUav) = Texture(device, l->SixteenthW, l->SixteenthH, D3D11.FormatR16G16B16A16Float);
            return l;
        }
        catch
        {
            ReleaseBlock((nint)l, LowResHeader, LowResObjects);
            throw;
        }
    }

    private static HitBuffers* CreateHits()
    {
        var device = Device3D();
        var b = (HitBuffers*)NativeMemory.AllocZeroed((nuint)sizeof(HitBuffers));
        try
        {
            (b->Hits, b->HitsSrv, b->HitsUav) = Texture(device, Hits, 1, DxgiRgba32F);
            nint srv;
            (b->Counter, srv, b->CounterUav) = Texture(device, 1, 1, DxgiR32Uint);
            D3DCompiler.Release(srv);
            (b->Mean, b->MeanSrv, b->MeanUav) = Texture(device, 12, 1, DxgiR32Uint);
            b->DropList = RawBuffer(device, (uint)(MaxDrops * DropBytes), D3D11.BindShaderResource | D3D11.BindUnorderedAccess,
                                    MiscBufferAllowRawViews);
            var words = (uint)(MaxDrops * DropBytes / 4);
            b->DropListSrv = Check(D3D11Views.CreateSrv(device, b->DropList, FormatR32Typeless, SrvBufferEx, 0, words, BufferRaw), -1, "drop list SRV");
            b->DropListUav = Check(D3D11Views.CreateUav(device, b->DropList, FormatR32Typeless, UavBuffer, 0, words, BufferRaw), -1, "drop list UAV");
            b->Args = RawBuffer(device, 16, D3D11.BindUnorderedAccess, MiscDrawIndirectArgs | MiscBufferAllowRawViews);
            b->ArgsUav = Check(D3D11Views.CreateUav(device, b->Args, FormatR32Typeless, UavBuffer, 0, 4, BufferRaw), -1, "arguments UAV");
            return b;
        }
        catch
        {
            ReleaseBlock((nint)b, 0, HitObjects);
            throw;
        }
    }

    // D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS, _BUFFER_ALLOW_RAW_VIEWS; DXGI_FORMAT_R32_TYPELESS; D3D11_UAV_DIMENSION_BUFFER,
    // D3D11_SRV_DIMENSION_BUFFEREX, their RAW flag (as MotionBlurFeature)
    private const uint MiscDrawIndirectArgs = 0x10, MiscBufferAllowRawViews = 0x20, FormatR32Typeless = 39;
    private const uint UavBuffer = 1, SrvBufferEx = 11, BufferRaw = 1;

    [StructLayout(LayoutKind.Sequential)]
    private struct BufferDesc
    {
        public uint ByteWidth, Usage, BindFlags, CpuAccessFlags, MiscFlags, StructureByteStride;
    }

    /// <summary>A DEFAULT-usage buffer (ID3D11Device::CreateBuffer, vtable 3).</summary>
    private static nint RawBuffer(nint device, uint bytes, uint bindFlags, uint miscFlags)
    {
        var desc = new BufferDesc { ByteWidth = bytes, BindFlags = bindFlags, MiscFlags = miscFlags };
        nint buffer = 0;
        var hr = ((delegate* unmanaged<nint, BufferDesc*, void*, nint*, int>)Vtbl(device)[3])(device, &desc, null, &buffer);
        return Check(hr < 0 ? 0 : buffer, hr, $"CreateBuffer ({bytes} bytes)");
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct RtvDesc
    {
        public uint Format, Dimension, Mip, Pad0, Pad1;
    }

    private static nint CreateRtv(nint texture, out int hr)
    {
        var device = Device3D();
        var desc = new RtvDesc { Format = D3D11.FormatR16G16B16A16Float, Dimension = 4 /* TEXTURE2D */ };
        nint rtv = 0;
        hr = ((delegate* unmanaged<nint, nint, RtvDesc*, nint*, int>)Vtbl(device)[9])(device, texture, &desc, &rtv);
        return hr < 0 ? 0 : rtv;
    }

    private void RetireLow()
    {
        if (low != null)
            retired.Add(new Retired((nint)low, LowResHeader, LowResObjects, frame, Environment.TickCount64));
        low = null;
    }

    private void RetireRtv()
    {
        if (imageRtv != 0)
        {
            var block = (nint*)NativeMemory.AllocZeroed((nuint)sizeof(nint));
            block[0] = imageRtv;
            retired.Add(new Retired((nint)block, 0, 1, frame, Environment.TickCount64));
        }
        imageRtv = imageRtvKey = 0;
    }

    private void Retire(ref Pipeline* p)
    {
        if (p != null)
            retired.Add(new Retired((nint)p, 0, PipelineObjects, frame, Environment.TickCount64));
        p = null;
    }

    private static void ReleaseBlock(nint block, int offset, int count)
    {
        var objects = (nint*)(block + offset);
        for (var i = 0; i < count; i++)
            D3DCompiler.Release(objects[i]);
        NativeMemory.Free((void*)block);
    }

    // ---- matrices (engine row-vector convention, double precision) ----

    private static double[] Load(byte* p)
    {
        var f = (float*)p;
        var m = new double[16];
        for (var i = 0; i < 16; i++)
            m[i] = f[i];
        return m;
    }

    /// <summary>The view matrix's fourth column is not kept by the engine: (0, 0, 0, 1).</summary>
    private static double[] Affine(double[] m)
    {
        m[3] = m[7] = m[11] = 0;
        m[15] = 1;
        return m;
    }

    private static double[] Rotation(double[] view)
    {
        var r = (double[])view.Clone();
        r[12] = r[13] = r[14] = 0;
        return r;
    }

    /// <summary>World position of a row-vector view matrix's camera.</summary>
    private static double[] Position(double[] v)
    {
        double tx = v[12], ty = v[13], tz = v[14];
        return
        [
            -(tx * v[0] + ty * v[1] + tz * v[2]),
            -(tx * v[4] + ty * v[5] + tz * v[6]),
            -(tx * v[8] + ty * v[9] + tz * v[10]),
        ];
    }

    private static double Mod(double x, double m) => x - Math.Floor(x / m) * m;

    private static double[] Mul(double[] a, double[] b)
    {
        var r = new double[16];
        for (var i = 0; i < 4; i++)
        for (var j = 0; j < 4; j++)
        {
            double s = 0;
            for (var k = 0; k < 4; k++)
                s += a[i * 4 + k] * b[k * 4 + j];
            r[i * 4 + j] = s;
        }
        return r;
    }

    /// <summary>Gauss-Jordan with partial pivoting; the identity if singular.</summary>
    private static double[] Invert(double[] a)
    {
        var m = (double[])a.Clone();
        var inv = new double[16];
        for (var i = 0; i < 4; i++)
            inv[i * 4 + i] = 1;
        for (var c = 0; c < 4; c++)
        {
            var pivot = c;
            for (var r = c + 1; r < 4; r++)
                if (Math.Abs(m[r * 4 + c]) > Math.Abs(m[pivot * 4 + c]))
                    pivot = r;
            if (Math.Abs(m[pivot * 4 + c]) < 1e-12)
            {
                var id = new double[16];
                for (var i = 0; i < 4; i++)
                    id[i * 4 + i] = 1;
                return id;
            }
            if (pivot != c)
                for (var k = 0; k < 4; k++)
                {
                    (m[c * 4 + k], m[pivot * 4 + k]) = (m[pivot * 4 + k], m[c * 4 + k]);
                    (inv[c * 4 + k], inv[pivot * 4 + k]) = (inv[pivot * 4 + k], inv[c * 4 + k]);
                }
            var d = m[c * 4 + c];
            for (var k = 0; k < 4; k++)
            {
                m[c * 4 + k] /= d;
                inv[c * 4 + k] /= d;
            }
            for (var r = 0; r < 4; r++)
            {
                if (r == c)
                    continue;
                var f = m[r * 4 + c];
                if (f == 0)
                    continue;
                for (var k = 0; k < 4; k++)
                {
                    m[r * 4 + k] -= f * m[c * 4 + k];
                    inv[r * 4 + k] -= f * inv[c * 4 + k];
                }
            }
        }
        return inv;
    }

    /// <summary>Row-vector matrix as stored: HLSL reads it column-major, so mul(M, v) there is v · M here.</summary>
    private static Matrix4x4 ToMatrix(double[] m) => new(
        (float)m[0], (float)m[1], (float)m[2], (float)m[3],
        (float)m[4], (float)m[5], (float)m[6], (float)m[7],
        (float)m[8], (float)m[9], (float)m[10], (float)m[11],
        (float)m[12], (float)m[13], (float)m[14], (float)m[15]);

    private static string FirstLine(string text)
    {
        var lines = text.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        return lines.FirstOrDefault(l => l.Contains("error", StringComparison.OrdinalIgnoreCase)) ?? lines.FirstOrDefault() ?? text;
    }

    public override void Dispose()
    {
        build.Dispose();
        gameRain.Dispose();
        Shared = default;
        Retire(ref pipeline);
        RetireLow();
        RetireRtv();
        var since = Environment.TickCount64 - lastRecordTick;
        if (lastRecordTick != 0 && since < RetireMilliseconds)
            Thread.Sleep((int)(RetireMilliseconds - since));
        foreach (var r in retired)
            ReleaseBlock(r.Block, r.Offset, r.Count);
        retired.Clear();
        foreach (var h in held)
            D3DCompiler.Release(h.Object);
        held.Clear();
        if (hits != null)
            ReleaseBlock((nint)hits, 0, HitObjects);
        hits = null;
    }
}
