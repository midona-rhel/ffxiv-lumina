using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Features.Rain;
using FFXIVLumina.Features.Skylighting;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;

namespace FFXIVLumina.Features.Wetness;

/// <summary>
/// Rain-wet surfaces (Wetness/wetness.hlsl, where the model, the sources and the reasoning are): Lagarde's physically
/// based wet surfaces on the background (characters keep the game's own wet look), on top of the game's own wet look
/// (the stronger of the two per property, wetness.hlsl Combine), dark blobs where the rain feature's drops land, drops
/// running down steep faces and beads on smooth ones (world-anchored), written into G0 (normal), G1 (specular,
/// roughness; the game's own wetness in G1.a kept) and G2 (albedo, multiplied) before any light reads the G-buffer.
/// Grass is left alone (shading ID test).
/// One type-0xE callback at C/3/0x10 (after the view-position pass at 0x0A, before the sun mask at 0x14 and the lights):
/// blob map update + splat (compute), copy G0, G1 and G2, full-screen draw. Nothing is recorded while dry: it costs nothing.
/// Driven by the game (GameEnvironment.State), with no clocks of its own: how soaked the background is follows the
/// game's own background wetness (g_WetnessParameter[0].x, which the game raises in rain and dries after it), running
/// water follows the game's rain as it blends it. The "testRain" debug setting raises both to a floor, to look at the
/// effect without waiting for rain.
/// </summary>
internal sealed unsafe class WetnessFeature : Feature
{
    private const string ShaderFile = "Wetness/wetness.hlsl";
    // one callback per part so each has its own GPU range (/perf): blob map, G0/G1 copies, G2 copy, then the apply draw
    private const uint MapKey = 0xC3000010, CopyKey = 0xC3000012, CopyG2Key = 0xC3000014;
    private const uint Key = 0xC3000017;
    private const uint ParamsBindKey = 0xC3000016, ParamsUnbindKey = 0xC3000018;
    // Debug views: end of stage 6, right after the composites that turn this pass's G-buffer into the lit image.
    // - Drawn earlier, they would be overwritten.
    // - First of the G-buffer features' views, because this pass runs first.
    // - PSDebug reads WET_DEBUG and the tunables, so the tunables buffer LuminaParams is bound around it.
    private const uint DebugBindKey = 0xC6FFFFE0, DebugKey = 0xC6FFFFE1, DebugUnbindKey = 0xC6FFFFE2;

    private const int RtmG0 = 0x20, RtmG1 = 0x28, RtmG2 = 0x30, RtmG3 = 0x38, RtmG4 = 0x40, RtmSceneColour = 0x68, RtmViewPosition = 0x110,
                      RtmRenderSize = 0x428;
    private const int TextureFormat = 0x58, TextureD3D = 0x68, TextureSrv = 0x70, TextureRtvs = 0x80;
    private const uint FormatBgra8 = 0x1450, FormatRgba16F = 0x2460;

    private const float TimeWrap = 3600f;

    // the blob map (wetness.hlsl MAP, CELL, VALUE_MAX, EDGE): R32_UINT, 1 cm texels around the camera, toroidal
    private const int MapSize = 2048, MapSnap = 256;
    private const float MapCell = 0.01f, MapValueMax = 4095f, MapEdge = 0.3f;
    private const int SpreadEvery = 4;          // frames between spread steps
    private const uint FormatR32Uint = 42;
    private const float RainClockWrap = 1e5f;
    private const float HitPeriod = 600f;      // the rain feature's clock wraps here

    private const int RetireFrames = 4;
    private const long RetireMilliseconds = 500;

    [StructLayout(LayoutKind.Sequential)]
    private struct Pipeline
    {
        public nint Vs, Apply, Debug, Map, Splat, BlendApply, BlendReplace, DepthOff, Rasterizer, Constants;
    }

    private const int PipelineObjects = 10;

    /// <summary>The blob map (MapSize², R32_UINT: value bits 20..31, world height bits 0..19).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct BlobMap
    {
        public nint Texture, Srv, Uav;
    }

    private const int BlobMapObjects = 3;

    // ---- G-buffer probe (diagnostic, the "probe" setting): the game's own G0..G4 at a grid of pixels, read at the start
    // of this pass (before it changes anything), written to dumps/wet_probe.tsv next to a screenshot taken with it ----
    private const int ProbeCols = 64, ProbeRows = 27, ProbePoints = ProbeCols * ProbeRows, ProbeTargets = 5;

    [StructLayout(LayoutKind.Sequential)]
    private struct Probe
    {
        public int Done;                      // 1: Values filled (render thread), 2: failed
        public uint Width, Height;            // render size the grid covers
        public fixed uint Format[ProbeTargets];
        public float* Values;                 // [target][point][4]
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct TextureDesc
    {
        public uint Width, Height, MipLevels, ArraySize, Format, SampleCount, SampleQuality, Usage, BindFlags,
                    CpuAccessFlags, MiscFlags;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Mapped
    {
        public byte* Data;
        public uint RowPitch, DepthPitch;
    }

    /// <summary>Copies of G0, G1 and G2 (B8G8R8A8, the game targets' allocated size). G2: the albedo, so the shader can
    /// take the stronger of the game's wet darkening and this model's per channel (wetness.hlsl Combine).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Targets
    {
        public nint G0, G0Srv, G1, G1Srv, G2, G2Srv;
        public uint Width, Height;
    }

    private const int TargetObjects = 6;

    /// <summary>cbuffer WetFrame.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Constants
    {
        public Vector4 InvView0, InvView1, InvView2, ViewT;
        public Vector4 Rain;                       // soak, running amount, time, pixel per depth
        public uint Width, Height, Decay, Flags;   // flags: 1 spread, 2 occlusion map, 4 blob map
        public int OriginX, OriginZ, LastX, LastZ;
        public Vector4 Bed;
        public Vector4 Hits;                       // from, span, hits bound
        public Vector4 Clock;                      // x rain clock
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Arg
    {
        public Pipeline* Pipeline;
        public Targets* Targets;
        public BlobMap* Map;
        public KernelTexture* G0, G1, G2, G3, G4, ViewPosition, SceneColour;
        public Probe* Probe;
        public nint Hits, Bed;
        public int ClearMap, Splat, StepMap;
        public Constants Constants;
    }

    private readonly record struct Retired(nint Block, int Count, long Frame, long Tick);

    private readonly FeatureManager manager;
    private readonly IPluginLog log;
    private readonly List<Retired> retired = new();
    private readonly PipelineBuild build = new();   // compiles and creates on a worker (Core/PipelineBuild.cs)
    private Pipeline* pipeline;
    private Targets* targets;
    private BlobMap* map;
    private string? compiledSource;   // the source the pipeline was built, or is being built, from
    private string? compileError;
    private string state = "";
    private bool drawing;              // the last Record drew: Status is built from the values below (no per-frame string)
    private uint drawnW, drawnH;
    private bool drawnRoof;
    private float rainNow;             // Rain() as of this frame's Update
    private int debugMode;
    private long frame;
    private long lastRecordTick;

    private float testRain;
    private float film, drops;
    private long lastTimestamp;
    private double time;
    private float rainClock;           // seconds of rain at intensity 1 since it was last dry (beads grow with it)
    private float decayCarry;          // blob drying not yet applied (value units)
    private bool mapFresh = true;      // the map holds nothing valid: clear it before use
    private int originX, originZ;      // the map's first cell at the last update
    private float hitTime1 = -1, hitTime2 = -1;   // the rain clock at the last two Records (hits land at these times)
    private int splatted;
    private Probe* probe;              // pending or finished probe (main thread owns it once Done != 0)
    private bool probeWanted;
    private string probeResult = "";

    public WetnessFeature(FeatureManager manager, IPluginLog log)
    {
        this.manager = manager;
        this.log = log;
        manager.Profiler.Add("wetness", "C/3 Lumina wetness map", MapKey - 1, MapKey + 1);
        manager.Profiler.Add("wetness", "C/3 Lumina wetness G0/G1 copy", CopyKey - 1, CopyKey + 1);
        manager.Profiler.Add("wetness", "C/3 Lumina wetness G2 copy", CopyG2Key - 1, CopyG2Key + 1);
        manager.Profiler.Add("wetness", "C/3 Lumina wetness", ParamsBindKey - 1, ParamsUnbindKey + 1);
        manager.Profiler.Add("wetness", "C/6 Lumina wetness debug view", DebugBindKey - 1, DebugUnbindKey + 1);
    }

    public override string Id => "wetness";
    public override string Title => "Wetness";
    public override string Summary =>
        "Rain-wet surfaces (Lagarde's physically based model): porous ones darken first, then gloss over with a water " +
        "film; smooth ones get the film quickly and bead up. Dark blobs where drops land, drops running down walls " +
        "with drying trails, fixed in the world. How wet, and when it dries, follows the game's own wetness; " +
        "characters wet as the game wets them. Grass stays as the game has it. Costs nothing while dry.";
    public override IReadOnlyList<string> TunableFiles => [ShaderFile];

    public override IReadOnlyDictionary<string, string>? Settings =>
        new Dictionary<string, string> { ["testRain"] = testRain.ToString("0.##", CultureInfo.InvariantCulture) };

    public override bool IsDebugSetting(string name) => name is "probe" or "testRain";

    public override string? SetSetting(string name, string value)
    {
        if (name == "probe")
        {
            probeWanted = value == "1";
            probeResult = probeWanted ? "requested" : "";
            return null;
        }
        if (name != "testRain")
            return $"{Id} has no setting {name} (testRain 0..1: rain and soak to use while the game gives less; " +
                   "probe 1: dump the G-buffer at a pixel grid)";
        if (!float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out var v) || v is < 0 or > 1)
            return "testRain takes 0..1";
        testRain = v;
        return null;
    }

    public override string Status
    {
        get
        {
            if (!Enabled)
                return "off";
            if (pipeline == null)
                return compileError == null ? "on; compiling the shaders" : $"on; shaders failed: {compileError}";
            var text = $"on; {StateText()}";
            return compileError == null ? text : $"{text}; last recompile failed (old shaders kept): {compileError}";
        }
    }

    /// <summary>The status line: built when read (UI, bridge), not every frame on the main thread.</summary>
    private string StateText() => drawing
        ? $"{drawnW}×{drawnH}, rain {rainNow:0.##}, soak {film:0.##}, drops {drops:0.##}, roof map {(drawnRoof ? "on" : "off")}" +
          (debugMode != 0 ? $", debug view {debugMode}" : "")
        : state;

    public override object? DebugState => new
    {
        state = StateText(),
        compileError,
        debugMode,
        rain = Rain(),
        gameRain = GameEnvironment.State.Rain,
        gameWetness = GameEnvironment.State.BackgroundWetness,
        gameWetnessSource = GameEnvironment.WetnessSource,
        testRain,
        film,
        drops,
        rainClock,
        splatted,
        blobMap = map != null,
        probe = probeResult,
        key = $"0x{Key:X8}",
    };

    /// <summary>The game's rain as it blends it (GameEnvironment.State.Rain, at most 1), or testRain.</summary>
    private float Rain() => Math.Clamp(Math.Max(GameEnvironment.State.Rain, testRain), 0f, 1f);

    /// <summary>How soaked the background is, 0..1: the game's own background wetness (0 until it is read in this
    /// zone), or testRain.</summary>
    private float Soak()
    {
        var game = GameEnvironment.State.BackgroundWetness;
        return Math.Clamp(Math.Max(float.IsFinite(game) ? game : 0f, testRain), 0f, 1f);
    }

    protected override string? OnEnable()
    {
        compiledSource = null;
        compileError = null;
        state = "dry";
        try
        {
            StartBuild();
        }
        catch (Exception e)
        {
            log.Error($"wetness: {e.Message}");
            return FirstLine(e.Message);
        }
        return null;
    }

    protected override void OnDisable()
    {
        build.Cancel();
        Retire(ref pipeline);
        Retire(ref targets);
        Retire(ref map);
        compiledSource = null;
        compileError = null;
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
            log.Error($"wetness: cannot read the shaders, keeping the previous ones: {e.Message}");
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
            log.Error(pipeline == null ? $"wetness: shaders failed: {error}" : $"wetness: recompile failed, keeping the previous shaders: {error}");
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

    /// <summary>Main thread: the soak and the running water from the game, the blobs' drying, the animation clock.</summary>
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
            ReleaseBlock(r.Block, r.Count);
            retired.RemoveAt(i);
        }
        var stamp = Stopwatch.GetTimestamp();
        var dt = lastTimestamp == 0 ? 0f : (float)Math.Min((stamp - lastTimestamp) / (double)Stopwatch.Frequency, 0.25);
        lastTimestamp = stamp;
        if (probe != null && probe->Done != 0)
            FinishProbe();
        // the game's own: how soaked (its background wetness, which it ramps up in rain and dries after) and the rain
        // running down walls (its rain, as it blends it over a weather change); kept while the feature is off
        var rain = rainNow = Rain();
        film = Soak();
        drops = rain < 0.001f ? 0 : rain;
        rainClock = film <= 0 ? 0 : (rainClock + dt * rain) % RainClockWrap;
        // the splash blobs are local marks, not the weather: they dry over WET_DRY_TIME
        decayCarry = Math.Min(decayCarry + dt * (1f - MapEdge) * MapValueMax / DryTime(), 4000f);
        time = (time + dt) % TimeWrap;
    }

    /// <summary>Main thread: the finished probe to dumps/wet_probe.tsv (x, y, then G0..G4 rgba).</summary>
    private void FinishProbe()
    {
        try
        {
            if (probe->Done != 1)
            {
                probeResult = "failed on the render thread";
                return;
            }
            var sb = new StringBuilder("# formats (DXGI) G0..G4:");
            for (var t = 0; t < ProbeTargets; t++)
                sb.Append(' ').Append(probe->Format[t]);
            sb.Append("\nx\ty");
            for (var t = 0; t < ProbeTargets; t++)
                sb.Append($"\tG{t}r\tG{t}g\tG{t}b\tG{t}a");
            sb.Append('\n');
            for (var i = 0; i < ProbePoints; i++)
            {
                var x = (uint)((i % ProbeCols + 0.5f) * probe->Width / ProbeCols);
                var y = (uint)((i / ProbeCols + 0.5f) * probe->Height / ProbeRows);
                sb.Append(x).Append('\t').Append(y);
                for (var c = 0; c < ProbeTargets * 4; c++)
                {
                    var t = c / 4;
                    var v = probe->Values[(t * ProbePoints + i) * 4 + c % 4];
                    sb.Append('\t').Append(v.ToString("0.####", CultureInfo.InvariantCulture));
                }
                sb.Append('\n');
            }
            var dir = Path.Combine(Plugin.PluginInterface.GetPluginConfigDirectory(), "dumps");
            Directory.CreateDirectory(dir);
            var path = Path.Combine(dir, "wet_probe.tsv");
            File.WriteAllText(path, sb.ToString());
            probeResult = $"written {path} ({probe->Width}×{probe->Height})";
        }
        catch (Exception e)
        {
            probeResult = $"failed: {e.Message}";
        }
        finally
        {
            NativeMemory.Free(probe->Values);
            NativeMemory.Free(probe);
            probe = null;
        }
    }

    private float DryTime()
    {
        var t = manager.Tunables(this).FirstOrDefault(x => x.Name == "WET_DRY_TIME");
        return t == null ? 120f : Math.Max(manager.Value(this, t), 1f);
    }

    public override void Record(nint context)
    {
        debugMode = manager.DebugMode(this, "WET_DEBUG");
        drawing = false;
        if (pipeline == null)
            return;
        if (film <= 0.001f && drops <= 0.001f)
        {
            state = "dry";
            if (map != null)
                Retire(ref map);
            mapFresh = true;
            hitTime1 = hitTime2 = -1;
            return;
        }
        var rtm = (byte*)RenderTargetManager.Instance();
        if (rtm == null)
        {
            state = "waiting for the render targets";
            return;
        }
        var g0 = *(KernelTexture**)(rtm + RtmG0);
        var g1 = *(KernelTexture**)(rtm + RtmG1);
        var g2 = *(KernelTexture**)(rtm + RtmG2);
        var g3 = *(KernelTexture**)(rtm + RtmG3);
        var position = *(KernelTexture**)(rtm + RtmViewPosition);
        var scene = *(KernelTexture**)(rtm + RtmSceneColour);
        if (!Ready(g0) || !Ready(g1) || !Ready(g2) || !Ready(g3) || !Ready(position) || Rtv(g0) == 0 || Rtv(g1) == 0
            || Rtv(g2) == 0 || D3D(g0) == 0 || D3D(g1) == 0 || D3D(g2) == 0)
        {
            state = "waiting for the render targets";
            return;
        }
        uint f0 = Format(g0), f1 = Format(g1), f2 = Format(g2), f3 = Format(g3), fp = Format(position);
        if (f0 != FormatBgra8 || f1 != FormatBgra8 || f2 != FormatBgra8 || f3 != FormatRgba16F || fp != FormatRgba16F)
        {
            state = $"G0 0x{f0:X} / G1 0x{f1:X} / G2 0x{f2:X} / G3 0x{f3:X} / view position 0x{fp:X} are not the " +
                    "formats described: not drawing";
            return;
        }
        uint allocW = g0->AllocatedWidth, allocH = g0->AllocatedHeight;
        if (allocW == 0 || allocH == 0 || g1->AllocatedWidth != allocW || g1->AllocatedHeight != allocH
            || g2->AllocatedWidth != allocW || g2->AllocatedHeight != allocH
            || g3->AllocatedWidth != allocW || position->AllocatedWidth != allocW)
        {
            state = "targets of different sizes (resizing?)";
            return;
        }
        uint w = *(uint*)(rtm + RtmRenderSize), h = *(uint*)(rtm + RtmRenderSize + 4);
        if (w == 0 || h == 0 || w > allocW || h > allocH)
            (w, h) = (Math.Min(g0->ActualWidth, allocW), Math.Min(g0->ActualHeight, allocH));
        if (w == 0 || h == 0)
            return;
        var manager3d = Manager.Instance();
        var camera = manager3d == null ? null : manager3d->MainCamera;
        if (camera == null || camera->IsOrtho)
        {
            state = "no perspective main camera";
            return;
        }
        if (targets == null || targets->Width != allocW || targets->Height != allocH)
        {
            Retire(ref targets);
            try
            {
                targets = CreateTargets(allocW, allocH);
            }
            catch (Exception e)
            {
                state = $"could not create the G-buffer copies: {e.Message}";
                return;
            }
        }
        if (map == null)
        {
            try
            {
                map = CreateMap();
                mapFresh = true;
            }
            catch (Exception e)
            {
                state = $"could not create the blob map: {e.Message}";
                return;
            }
        }

        var view = *(Matrix4x4*)&camera->ViewMatrix;
        var proj = (float*)&camera->ProjectionMatrix2;
        var m22 = MathF.Abs(proj[5]);
        var pixelPerDepth = m22 > 1e-4f ? 2f / (m22 * h) : 0.001f;

        // the blob map's window: the camera's cell, snapped to MapSnap so the map moves in steps; its old cells are
        // cleared by the update pass (Origin.zw = where it was), spreading waits while it moves
        var row0 = new Vector3(view.M11, view.M12, view.M13);
        var row1 = new Vector3(view.M21, view.M22, view.M23);
        var row2 = new Vector3(view.M31, view.M32, view.M33);
        var t = new Vector3(view.M41, view.M42, view.M43);
        float camX = -Vector3.Dot(t, row0), camZ = -Vector3.Dot(t, row2);
        int ox = FloorDiv((int)MathF.Floor(camX / MapCell), MapSnap) * MapSnap - MapSize / 2 + MapSnap / 2;
        int oz = FloorDiv((int)MathF.Floor(camZ / MapCell), MapSnap) * MapSnap - MapSize / 2 + MapSnap / 2;
        var clear = mapFresh;
        if (mapFresh)
            (originX, originZ) = (ox, oz);
        var moved = ox != originX || oz != originZ;
        // the map's dry/spread step (CSMap, 2048² texels) only every SpreadEvery-th frame, with the drying of the frames
        // between (decayCarry keeps it), or at once when it is fresh or recentres; this frame's splats land regardless
        var step = clear || moved || frame % SpreadEvery == 0;
        var decay = step ? (uint)decayCarry : 0u;
        decayCarry -= decay;
        uint flags = 4;
        if (!moved && frame % SpreadEvery == 0)
            flags |= 1;

        // roof map: the rain feature's while it rains, the shared capture's afterwards (same texture)
        var shared = RainFeature.Shared;
        var bed = TopDownCapture.Shared?.Bed ?? default;
        nint bedSrv = 0;
        var bedTransform = Vector4.Zero;
        if (shared.Intensity > 0 && shared.OcclusionReady && shared.OcclusionSrv != 0)
            (bedSrv, bedTransform) = (shared.OcclusionSrv, shared.OcclusionTransform);
        else if (bed.Ready && bed.Srv != 0)
            (bedSrv, bedTransform) = (bed.Srv, bed.Transform);
        if (bedSrv != 0)
            flags |= 2;

        // splash hits: the buffer this pass reads was written in the last frame (stage C runs after this one), so it
        // holds hits landed at the rain clock of the last Record; splat those after the one before (half a frame of
        // margin each side), once each
        var splat = 0;
        var hitWindow = Vector4.Zero;
        if (shared.Intensity > 0 && shared.HitsSrv != 0 && hitTime1 >= 0 && hitTime2 >= 0)
        {
            var span = Mod(hitTime1 - hitTime2, HitPeriod);
            if (span > 0 && span < 1f)
            {
                hitWindow = new Vector4(Mod(hitTime2 + span * 0.5f, HitPeriod), span, 1, 0);
                splat = 1;
            }
        }
        splatted = splat;
        hitTime2 = hitTime1;
        hitTime1 = shared.Intensity > 0 ? shared.Time : -1;

        Probe* probeArg = null;
        if (probeWanted && probe == null)
        {
            probe = (Probe*)NativeMemory.AllocZeroed((nuint)sizeof(Probe));
            probe->Values = (float*)NativeMemory.AllocZeroed((nuint)(ProbeTargets * ProbePoints * 4 * sizeof(float)));
            probe->Width = w;
            probe->Height = h;
            probeArg = probe;
            probeWanted = false;
            probeResult = "recording";
        }
        var arg = new Arg
        {
            Pipeline = pipeline,
            Targets = targets,
            Map = map,
            Probe = probeArg,
            G4 = probeArg != null ? *(KernelTexture**)(rtm + RtmG4) : null,
            G0 = g0, G1 = g1, G2 = g2, G3 = g3, ViewPosition = position,
            Hits = splat != 0 ? shared.HitsSrv : 0,
            Bed = bedSrv,
            ClearMap = clear ? 1 : 0,
            StepMap = step ? 1 : 0,
            Splat = splat,
            SceneColour = debugMode != 0 && Ready(scene) && Rtv(scene) != 0 ? scene : null,
            Constants = new Constants
            {
                InvView0 = new Vector4(view.M11, view.M12, view.M13, 0),
                InvView1 = new Vector4(view.M21, view.M22, view.M23, 0),
                InvView2 = new Vector4(view.M31, view.M32, view.M33, 0),
                ViewT = new Vector4(view.M41, view.M42, view.M43, 0),
                Rain = new Vector4(film, drops, (float)time, pixelPerDepth),
                Width = w, Height = h, Decay = decay, Flags = flags,
                OriginX = ox, OriginZ = oz, LastX = originX, LastZ = originZ,
                Bed = bedTransform,
                Hits = hitWindow,
                Clock = new Vector4(rainClock, 0, 0, 0),
            },
        };
        // the draw reads this frame's copies: push it only when the map and copy parts are in
        var parts = PushWrapped(context, MapKey, &RunMap, arg) && PushWrapped(context, CopyKey, &RunCopy, arg)
                    && PushWrapped(context, CopyG2Key, &RunCopyG2, arg);
        if (!parts)
        {
            state = "command memory full";
            return;
        }
        var bound = manager.Params.PushBind(context, ParamsBindKey);
        var pushed = bound && PushWrapped(context, Key, &Run, arg);
        manager.Params.PushUnbind(context, ParamsUnbindKey);
        if (!bound || !pushed)
        {
            state = bound ? "command memory full" : "could not bind the tunables buffer (LuminaParams)";
            return;
        }
        if (arg.SceneColour != null && manager.Params.PushBind(context, DebugBindKey))
        {
            PushWrapped(context, DebugKey, &RunDebug, arg);
            manager.Params.PushUnbind(context, DebugUnbindKey);
        }
        lastRecordTick = Environment.TickCount64;
        mapFresh = false;
        (originX, originZ) = (ox, oz);
        (drawing, drawnW, drawnH, drawnRoof) = (true, w, h, bedSrv != 0);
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

    private static int FloorDiv(int a, int b) => a >= 0 ? a / b : -((-a + b - 1) / b);

    private static float Mod(float a, float m) => ((a % m) + m) % m;

    private static bool Ready(KernelTexture* t) => t != null && *(nint*)((byte*)t + TextureSrv) != 0;

    private static uint Format(KernelTexture* t) => *(uint*)((byte*)t + TextureFormat);

    private static nint D3D(KernelTexture* t) => t == null ? 0 : *(nint*)((byte*)t + TextureD3D);

    private static nint Srv(KernelTexture* t) => t == null ? 0 : *(nint*)((byte*)t + TextureSrv);

    private static nint Rtv(KernelTexture* t)
    {
        var rtvs = t == null ? null : *(nint**)((byte*)t + TextureRtvs);
        return rtvs == null ? 0 : rtvs[0];
    }

    // ---- render thread ----

    /// <summary>OMSetRenderTargets (33): three targets, no depth.</summary>
    private static void SetRenderTargets(nint ctx, nint rtv0, nint rtv1, nint rtv2)
    {
        var rtv = stackalloc nint[3] { rtv0, rtv1, rtv2 };
        ((delegate* unmanaged<nint, uint, nint*, nint, void>)(*(void***)ctx)[33])(ctx, 3, rtv, 0);
    }

    /// <summary>ClearUnorderedAccessViewUint (51).</summary>
    private static void ClearUint(nint ctx, nint uav)
    {
        var v = stackalloc uint[4];
        ((delegate* unmanaged<nint, nint, uint*, void>)(*(void***)ctx)[51])(ctx, uav, v);
    }

    /// <summary>Blob map: clear if fresh, dry/spread/recentre (CSMap), start this frame's blobs (CSSplat).</summary>
    private static void UpdateMap(nint ctx, Arg* a)
    {
        var p = a->Pipeline;
        var m = a->Map;
        if (a->ClearMap != 0)
            ClearUint(ctx, m->Uav);
        D3D11State.CsSetConstantBuffer(ctx, p->Constants);
        var uav = m->Uav;
        D3D11State.CsSetUnorderedAccessViews(ctx, 1, &uav);
        if (a->StepMap != 0)
        {
            D3D11State.CsSetShader(ctx, p->Map);
            D3D11.Dispatch(ctx, MapSize / 8, MapSize / 8, 1);
        }
        if (a->Splat != 0 && a->Hits != 0)
        {
            var hits = a->Hits;
            D3D11State.CsSetShaderResources(ctx, 1, &hits);
            D3D11State.CsSetShader(ctx, p->Splat);
            D3D11.Dispatch(ctx, (uint)(RainFeature.Hits + 63) / 64, 1, 1);   // CSSplat checks the texture's real width
            hits = 0;
            D3D11State.CsSetShaderResources(ctx, 1, &hits);
        }
        uav = 0;
        D3D11State.CsSetUnorderedAccessViews(ctx, 1, &uav);   // the map is read as an SRV next
    }

    /// <summary>Render thread, before this pass draws: each probe pixel of G0..G4 into a staging row
    /// (CopySubresourceRegion 46), then Map (14, waits for the GPU: diagnostic only), decode, Unmap (15).</summary>
    private static void ReadProbe(nint ctx, Arg* a)
    {
        var pr = a->Probe;
        try
        {
            var device = Device3D();
            var sources = stackalloc nint[ProbeTargets] { D3D(a->G0), D3D(a->G1), D3D(a->G2), D3D(a->G3), D3D(a->G4) };
            var box = stackalloc uint[6];
            for (var t = 0; t < ProbeTargets; t++)
            {
                var src = sources[t];
                if (src == 0)
                    continue;
                TextureDesc desc;
                ((delegate* unmanaged<nint, TextureDesc*, void>)(*(void***)src)[10])(src, &desc);
                pr->Format[t] = desc.Format;
                if (desc.SampleCount != 1)
                    continue;
                desc.Width = ProbePoints; desc.Height = 1; desc.MipLevels = 1; desc.ArraySize = 1;
                desc.Usage = 3; desc.BindFlags = 0; desc.CpuAccessFlags = 0x20000; desc.MiscFlags = 0;
                nint staging = 0;
                var hr = ((delegate* unmanaged<nint, TextureDesc*, void*, nint*, int>)(*(void***)device)[5])(
                    device, &desc, null, &staging);
                if (hr < 0 || staging == 0)
                    continue;
                for (var i = 0; i < ProbePoints; i++)
                {
                    box[0] = (uint)((i % ProbeCols + 0.5f) * pr->Width / ProbeCols);
                    box[1] = (uint)((i / ProbeCols + 0.5f) * pr->Height / ProbeRows);
                    box[2] = 0; box[3] = box[0] + 1; box[4] = box[1] + 1; box[5] = 1;
                    ((delegate* unmanaged<nint, nint, uint, uint, uint, uint, nint, uint, uint*, void>)(*(void***)ctx)[46])(
                        ctx, staging, 0, (uint)i, 0, 0, src, 0, box);
                }
                Mapped m;
                hr = ((delegate* unmanaged<nint, nint, uint, uint, uint, Mapped*, int>)(*(void***)ctx)[14])(
                    ctx, staging, 0, 1, 0, &m);
                if (hr >= 0 && m.Data != null)
                {
                    for (var i = 0; i < ProbePoints; i++)
                        Decode(desc.Format, m.Data, i, pr->Values + (t * ProbePoints + i) * 4);
                    ((delegate* unmanaged<nint, nint, uint, void>)(*(void***)ctx)[15])(ctx, staging, 0);
                }
                D3DCompiler.Release(staging);
            }
            pr->Done = 1;
        }
        catch
        {
            pr->Done = 2;
        }
    }

    private static void Decode(uint format, byte* row, int i, float* o)
    {
        switch (format)
        {
            case 87 or 88 or 90 or 91:   // B8G8R8A8 (UNORM / X8 / TYPELESS / SRGB): raw bytes / 255
            {
                var b = row + i * 4;
                o[0] = b[2] / 255f; o[1] = b[1] / 255f; o[2] = b[0] / 255f; o[3] = b[3] / 255f;
                break;
            }
            case 27 or 28 or 29:         // R8G8B8A8
            {
                var b = row + i * 4;
                for (var c = 0; c < 4; c++)
                    o[c] = b[c] / 255f;
                break;
            }
            case 9 or 10:                // R16G16B16A16 FLOAT
                for (var c = 0; c < 4; c++)
                    o[c] = (float)((Half*)(row + i * 8))[c];
                break;
            case 23 or 24:               // R10G10B10A2 UNORM
            {
                var v = ((uint*)row)[i];
                o[0] = (v & 1023) / 1023f; o[1] = ((v >> 10) & 1023) / 1023f; o[2] = ((v >> 20) & 1023) / 1023f;
                o[3] = (v >> 30) / 3f;
                break;
            }
            case 1 or 2:                 // R32G32B32A32 FLOAT
                for (var c = 0; c < 4; c++)
                    o[c] = ((float*)(row + i * 16))[c];
                break;
            default:                     // unknown: the first 4 bytes as an integer in x
                o[0] = ((uint*)row)[i];
                break;
        }
    }

    [UnmanagedCallersOnly]
    private static void Run(void* argument)
    {
        try
        {
            RunBody(argument);
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("wetness", nameof(Run), e);
        }
    }

    [UnmanagedCallersOnly]
    private static void RunMap(void* argument) => Guard(argument, &RunMapBody, nameof(RunMap));

    [UnmanagedCallersOnly]
    private static void RunCopy(void* argument) => Guard(argument, &RunCopyBody, nameof(RunCopy));

    [UnmanagedCallersOnly]
    private static void RunCopyG2(void* argument) => Guard(argument, &RunCopyG2Body, nameof(RunCopyG2));

    private static void Guard(void* argument, delegate*<Arg*, nint, void> body, string site)
    {
        try
        {
            var ctx = RenderHook.D3DContext();
            if (ctx == 0)
                return;
            D3D11State saved;
            D3D11State.Capture(&saved, ctx);
            try
            {
                body((Arg*)argument, ctx);
            }
            finally
            {
                D3D11State.Restore(&saved, ctx);
            }
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("wetness", site, e);
        }
    }

    /// <summary>Part 1: the probe (before anything changes), the constants, the blob map.</summary>
    private static void RunMapBody(Arg* a, nint ctx)
    {
        if (a->Probe != null)
            ReadProbe(ctx, a);
        D3D11.UpdateSubresource(ctx, a->Pipeline->Constants, &a->Constants);
        UpdateMap(ctx, a);
    }

    /// <summary>Part 2: G0 and G1 copies (the apply draw reads them while it writes the originals).</summary>
    private static void RunCopyBody(Arg* a, nint ctx)
    {
        nint g0 = D3D(a->G0), g1 = D3D(a->G1);
        if (g0 == 0 || g1 == 0)
            return;
        uint w = a->Constants.Width, h = a->Constants.Height;
        D3D11.CopyTopLeft(ctx, a->Targets->G0, g0, w, h);
        D3D11.CopyTopLeft(ctx, a->Targets->G1, g1, w, h);
    }

    /// <summary>Part 3: the G2 copy (albedo, for the combine with the game's own wet look).</summary>
    private static void RunCopyG2Body(Arg* a, nint ctx)
    {
        var g2 = D3D(a->G2);
        if (g2 != 0)
            D3D11.CopyTopLeft(ctx, a->Targets->G2, g2, a->Constants.Width, a->Constants.Height);
    }

    /// <summary>Part 4: the apply draw, from the copies into G0/G1/G2.</summary>
    private static void RunBody(void* argument)
    {
        var a = (Arg*)argument;
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        var p = a->Pipeline;
        var t = a->Targets;
        nint g0Rtv = Rtv(a->G0), g1Rtv = Rtv(a->G1), g2Rtv = Rtv(a->G2), g0 = D3D(a->G0), g1 = D3D(a->G1), g2 = D3D(a->G2);
        nint g3 = Srv(a->G3), position = Srv(a->ViewPosition);
        if (g0Rtv == 0 || g1Rtv == 0 || g2Rtv == 0 || g0 == 0 || g1 == 0 || g2 == 0 || g3 == 0 || position == 0)
            return;
        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            uint w = a->Constants.Width, h = a->Constants.Height;
            var srv = stackalloc nint[8];
            for (var i = 0; i < 8; i++)
                srv[i] = 0;
            D3D11State.PsSetShaderResources(ctx, 8, srv);   // nothing may still be bound as input to our targets
            SetRenderTargets(ctx, g0Rtv, g1Rtv, g2Rtv);
            D3D11State.SetGraphicsShaders(ctx, p->Vs, p->Apply);
            D3D11State.PsSetConstantBuffer(ctx, p->Constants);
            srv[0] = t->G0Srv; srv[1] = t->G1Srv; srv[2] = g3; srv[3] = position; srv[5] = a->Bed; srv[6] = a->Map->Srv;
            srv[7] = t->G2Srv;
            D3D11State.PsSetShaderResources(ctx, 8, srv);
            var viewport = new D3D11.Viewport { Width = w, Height = h, MaxDepth = 1 };
            D3D11State.SetDrawState(ctx, p->Rasterizer, p->BlendApply, p->DepthOff, viewport);
            D3D11.Draw(ctx, 3, 0);
            for (var i = 0; i < 8; i++)
                srv[i] = 0;
            D3D11State.PsSetShaderResources(ctx, 8, srv);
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
            NativeGuard.Fault("wetness", nameof(RunDebug), e);
        }
    }

    private static void RunDebugBody(void* argument)
    {
        var a = (Arg*)argument;
        var ctx = RenderHook.D3DContext();
        var rtv = Rtv(a->SceneColour);
        if (ctx == 0 || rtv == 0)
            return;
        var p = a->Pipeline;
        var t = a->Targets;
        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            D3D11State.SetRenderTarget(ctx, rtv);
            D3D11State.SetGraphicsShaders(ctx, p->Vs, p->Debug);
            D3D11State.PsSetConstantBuffer(ctx, p->Constants);
            var srv = stackalloc nint[7];
            srv[0] = t->G0Srv; srv[1] = t->G1Srv; srv[2] = Srv(a->G3); srv[3] = Srv(a->ViewPosition);
            srv[4] = Srv(a->G1); srv[5] = a->Bed; srv[6] = a->Map->Srv;
            D3D11State.PsSetShaderResources(ctx, 7, srv);
            var viewport = new D3D11.Viewport { Width = a->Constants.Width, Height = a->Constants.Height, MaxDepth = 1 };
            D3D11State.SetDrawState(ctx, p->Rasterizer, p->BlendReplace, p->DepthOff, viewport);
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
            p->Vs = Shader(device, source, path, defines, 1, "VSFull", "vs_5_0", D3D11.CreateVertexShaderIndex);
            p->Apply = Shader(device, source, path, defines, 1, "PSApply", "ps_5_0", D3D11.CreatePixelShaderIndex);
            p->Debug = Shader(device, source, path, defines, 2, "PSDebug", "ps_5_0", D3D11.CreatePixelShaderIndex);
            p->Map = Shader(device, source, path, defines, 3, "CSMap", "cs_5_0", D3D11.CreateComputeShaderIndex);
            p->Splat = Shader(device, source, path, defines, 4, "CSSplat", "cs_5_0", D3D11.CreateComputeShaderIndex);

            // G0, G1: no blending (the shader writes final values from the copies); G0: rgb only (alpha is the shading
            // ID); G1: specular, roughness, wetness (r, g, a), metal/SSS (b) untouched; G2: rgb multiplied by the
            // shader's output (√albedo × √factor = √(albedo × factor)), alpha (characters' instance parameter) kept
            var blend = new D3D11.BlendDesc
            {
                IndependentBlendEnable = 1,
                Rt0 = Replace(0x7),
                Rt1 = Replace(0x1 | 0x2 | 0x8),
                Rt2 = new D3D11.RenderTargetBlendDesc
                {
                    BlendEnable = 1, SrcBlend = D3D11.BlendZero, DestBlend = BlendSrcColour, BlendOp = D3D11.BlendOpAdd,
                    SrcBlendAlpha = D3D11.BlendZero, DestBlendAlpha = D3D11.BlendOne, BlendOpAlpha = D3D11.BlendOpAdd,
                    WriteMask = 0x7,
                },
            };
            p->BlendApply = Check(D3D11.CreateBlendState(device, blend, out var hr), hr, "CreateBlendState");
            blend = new D3D11.BlendDesc { Rt0 = Replace(0xF) };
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

    private const int BlendSrcColour = 3;   // D3D11_BLEND_SRC_COLOR

    private static D3D11.RenderTargetBlendDesc Replace(byte mask) => new()
    {
        BlendEnable = 0, SrcBlend = D3D11.BlendOne, DestBlend = D3D11.BlendZero, BlendOp = D3D11.BlendOpAdd,
        SrcBlendAlpha = D3D11.BlendOne, DestBlendAlpha = D3D11.BlendZero, BlendOpAlpha = D3D11.BlendOpAdd,
        WriteMask = mask,
    };

    private static nint Shader(nint device, string source, string path, List<(string Name, string Value)> features, int pass,
                               string entry, string target, int createIndex)
    {
        var defines = features.Append(("WET_PASS", pass.ToString())).ToList();
        var code = D3DCompiler.Compile(source, path, entry, target, defines, out var messages)
                   ?? throw new InvalidOperationException($"{entry} (pass {pass}): {messages}");
        return Check(D3D11.CreateShader(device, createIndex, code, out var hr), hr, $"create {entry}");
    }

    private static nint Check(nint created, int hr, string what) =>
        created != 0 ? created : throw new InvalidOperationException($"{what}: hr 0x{hr:X8}");

    private static Targets* CreateTargets(uint width, uint height)
    {
        var device = Device3D();
        var t = (Targets*)NativeMemory.AllocZeroed((nuint)sizeof(Targets));
        try
        {
            (t->G0, t->G0Srv) = Texture(device, width, height);
            (t->G1, t->G1Srv) = Texture(device, width, height);
            (t->G2, t->G2Srv) = Texture(device, width, height);
            t->Width = width;
            t->Height = height;
            return t;
        }
        catch
        {
            ReleaseBlock((nint)t, TargetObjects);
            throw;
        }
    }

    private static BlobMap* CreateMap()
    {
        var device = Device3D();
        var m = (BlobMap*)NativeMemory.AllocZeroed((nuint)sizeof(BlobMap));
        try
        {
            m->Texture = D3D11.CreateTexture2D(device, MapSize, MapSize, FormatR32Uint,
                                               D3D11.BindShaderResource | D3D11.BindUnorderedAccess, out var hr);
            Check(m->Texture, hr, "CreateTexture2D (blob map)");
            m->Srv = Check(D3D11.CreateShaderResourceView(device, m->Texture, out hr), hr, "blob map SRV");
            m->Uav = Check(D3D11.CreateUnorderedAccessView(device, m->Texture, out hr), hr, "blob map UAV");
            return m;
        }
        catch
        {
            ReleaseBlock((nint)m, BlobMapObjects);
            throw;
        }
    }

    private static (nint Texture, nint Srv) Texture(nint device, uint width, uint height)
    {
        var texture = D3D11.CreateTexture2D(device, width, height, D3D11.FormatB8G8R8A8Unorm, D3D11.BindShaderResource,
                                            out var hr);
        if (texture == 0)
            throw new InvalidOperationException($"CreateTexture2D {width}×{height}: hr 0x{hr:X8}");
        var srv = D3D11.CreateShaderResourceView(device, texture, out hr);
        if (srv == 0)
        {
            D3DCompiler.Release(texture);
            throw new InvalidOperationException($"SRV of a {width}×{height} texture: hr 0x{hr:X8}");
        }
        return (texture, srv);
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

    private void Retire(ref BlobMap* m)
    {
        if (m != null)
            retired.Add(new Retired((nint)m, BlobMapObjects, frame, Environment.TickCount64));
        m = null;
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
        Retire(ref map);
        var since = Environment.TickCount64 - lastRecordTick;
        if (lastRecordTick != 0 && since < RetireMilliseconds)
            Thread.Sleep((int)(RetireMilliseconds - since));
        foreach (var r in retired)
            ReleaseBlock(r.Block, r.Count);
        retired.Clear();
    }
}
