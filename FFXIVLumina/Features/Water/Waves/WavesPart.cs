using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Features.Skylighting;
using FFXIVLumina.Features.Water.Shore;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;

namespace FFXIVLumina.Features.Water;

/// <summary>
/// The Water feature's waves: four FFT layers, each a Phillips spectrum (Tessendorf 2001) of its own amplitude, wind
/// multiplier and direction exponent, driven by the weather's wind (Water/Waves/ocean_fft.hlsl; the layers' values:
/// <see cref="Layer"/>). Their heights raise the water mesh through Lumina's hull/domain shaders
/// (Water/Waves/water_tess.hlsl, swapped in for WaterHS/WaterDS by <see cref="TessellationReplacer"/>), calmed in
/// shallow water; their slopes are the water surface's only normal (the water surface pixel shader and the water's
/// G-buffer one, Water/Waves/waves.hlsli). Needs the game's tessellation option on for the displacement.
///
/// Per frame, on the render thread (type-0xE callbacks, main view): end of stage 3, the compute passes (spectrum, FFT
/// rows, FFT columns, post, the mips by the LEAN reduction), then the field and cbuffer WavesFrame bound for HS/DS/PS
/// (<see cref="TextureSlots"/>: b12, t21 the field, t28 the zone bed map (<see cref="ZoneBakeService"/>), s15);
/// re-bound before the surface draws of stage 9 and the water Z draws of stage A, unbound after them. The water draws of
/// stage 4 (C4000000), 9 (C904070A..) and A (CA000000) all tessellate with the same DS, so depth, G-buffer and surface
/// agree. The stage-5 water lighting draws do not tessellate (VS only): they light the flat mesh.
/// Compute shaders are compiled on a worker and swapped in on the main thread (never a compile on the main thread).
/// </summary>
internal sealed unsafe class WavesPart : WaterPart
{
    private const string ComputeFile = "Water/Waves/ocean_fft.hlsl";

    private const int N = 256;          // ocean_params.hlsli OCEAN_N
    private const int Layers = 4;       // OCEAN_LAYERS
    private const uint Mips = 9;        // 256 → 1

    // Sort keys (subview C of the main view)
    private const uint ComputeKey = 0xC3FFFFF0;   // end of stage 3: before the water G-buffer draws at C4000000
    private const uint SurfaceKey = 0xC90403EC;   // with the Water feature's bind, before the surface draws C904070A..
    private const uint WaterZKey = 0xC9FFFFF0;    // before the water Z draws at CA000000
    private const uint UnbindKey = 0xCA0000F0;    // after them (CA000001 is the depth copy)

    // The layers: Lumina's chosen spectra. The three wind layers' reference tile (128, 256, 512 yards), amplitude A,
    // wind multiplier (Lw = (wind × multiplier)² / g) and direction exponent (cos^n spread) set the sea's look from
    // ripples to wind waves. Weight: each layer's share (1 = the reference layer's slopes and height).
    // Tiles: the reference tiles are powers of two of each other, so their summed sea would repeat exactly at the
    // largest tile; ours are 128 × (1, √3.5, √12) (no two in a rational ratio), close to the reference sizes. Angle: the
    // layer's read rotation (degrees, ocean_params.hlsli gRot), none a multiple of another or of 45°. Each layer's
    // amplitude is normalised (UpdateRms) so its rms slope is the reference layer's (reference tile, uncapped peak) at
    // the same wind.
    // The 4th layer is the swell: tile 128 √768 (8× the largest, irrational ratio), peak at 1/8 of it (Lw fixed, not the
    // local wind), direction exponent 8 (about ±25° of spread), damped above twice its peak; its height makes up the rms
    // height the slope matching took from the three (Record).
    private static readonly (float ReferenceTile, float Tile, float Amplitude, float WindMultiplier, float Exponent, float Angle, float Weight)[] Layer =
    [
        (128f, 128f, 42000f, 2, 1.8f, 17f, 1f),
        (256f, 239.4661f, 36000f, 5, 1.8f, 61f, 0.75f),
        (512f, 443.4050f, 16000f, 6, 1.8f, 103f, 0.5f),
        (0f, 3547.2153f, 1f, 0, 8f, 149f, 0f),
    ];
    private const int Swell = 3;
    private const double SwellPeakPerTile = 1.0 / 8;
    // the noise mask's largest weight factor (ocean.hlsli OceanMask: 0.6 to 1.4): the culling margin
    private const float MaskMax = 1.4f;
    // the spectrum's peak wavelength (2π√2 Lw) is held to at most this part of the layer's tile: a peak past the
    // tile puts most of the layer into its few longest modes (one cosine repeating every tile)
    private const double PeakPerTile = 0.25;
    private const float Gravity = 9.80665f;      // standard gravity
    private const double ReferenceFftN = 512;     // the FFT size the amplitudes are set for (ocean_params.hlsli REFERENCE_FFT_N)
    private const uint FieldSlices = 3;           // the packed FFT input: height, Dx, Dz (ocean_fft.hlsl)
    // the field array: 2 slices per layer (CSReduce re-mips these every frame) and the foam pattern (ocean_fft.hlsl
    // CSPattern, foam.hlsli), written and mipped once
    private const uint FieldSlicesAll = 2 * Layers + 1;
    private const float UnitsPerYard = 1f;        // a yalm is a yard
    private const double LoopSeconds = 2048;      // the sea repeats after this (ω quantised, ocean_fft.hlsl)
    private const float MaxSpectrumWind = 8f;     // guard: the spectra's wind (yards/s) is clamped to this
    private const float MaxTessFactor = 32f;
    // g_MaterialParameterDS.HeightMapScale of the open sea (Kozama'uka harbour, read live: 0.3; lagoons 0.1): the
    // material whose waves are the tunables' as set; others scale by |theirs| / this (capped, water_tess.hlsl)
    private const float MaterialReference = 0.3f;

    // the look, fixed: the waves' horizontal size × the layers' tiles (their heights follow, so their steepness stays);
    // the wind layers' directional spread (cos^n, the reference 1.8); their slope gain towards the reference layers'
    // steepness at the same wind (0 none, 1 the reference's); the short-wave cutoff wavelength (units, 0: every ripple);
    // the tessellated edge length on screen (pixels)
    private const float WaveScale = 0.2291f;
    private const float WaveSpread = 1.8f;
    private const float WaveSlopeMatch = 1f;
    private const float WaveCutoff = 0f;
    private const float TessPixels = 64f;

    private const int RetireFrames = 4;
    private const long RetireMilliseconds = 500;

    [StructLayout(LayoutKind.Sequential)]
    private struct Frame   // cbuffer WavesFrame, ocean_params.hlsli
    {
        public Vector4 Layer0, Layer1, Layer2, Layer3, Spectrum0, Spectrum1, Spectrum2, Spectrum3;
        public Vector4 Wind, Tess, Frustum, Time, Screen;
        public Vector4 Rot0, Rot1, Debug, Damp, Mesh, Bed;
        public Vector4 Foam;     // gFoam: x frame time (s), y bias, z growth, w decay
    }

    // Lumina's whitecap constants: bias, growth (/s), decay (/s) (ocean_fft.hlsl CSPost: foam grows where the
    // Jacobian < 1 + bias, so only on strongly squeezed crests, and fades in about a second)
    private const float FoamBias = -0.29f, FoamGrowth = 12f, FoamDecay = 0.9f;

    [StructLayout(LayoutKind.Sequential)]
    private struct Pipeline
    {
        public nint Spectrum, FftRows, FftColumns, Post, Sampler, Constants, Reduce, Pattern;
    }

    private const int PipelineObjects = 8;

    [StructLayout(LayoutKind.Sequential)]
    private struct Targets
    {
        public nint WorkA, WorkASrv, WorkAUav, WorkB, WorkBSrv, WorkBUav;   // RGBA32F 256² × 3 (height, Dx, Dz), the four layers packed
        public nint Field, FieldSrv, FieldUav;                               // RGBA16F, slices 0-3 slopes/height/variance, 4-7 choppy shift
                                                                             // and whitecap foam, 8 the foam pattern (FieldSlicesAll), mips
        public nint Foam, FoamUav;                                           // R32F 256² × 4: the whitecap foam, kept across frames
        // per mip m of the field: [m] an SRV of mip m alone, [Mips + m] a UAV of it (CSReduce: mip m - 1 → m)
        public fixed long MipViews[2 * (int)Mips];
        public int FoamCleared;
        public int PatternMade;   // the foam pattern (slice 8) written and mipped: once per field
    }

    private const int TargetObjects = 11 + 2 * (int)Mips;

    private enum Kind { Compute, BindSurface, BindWaterZ, Unbind }

    [StructLayout(LayoutKind.Sequential)]
    private struct Arg
    {
        public Pipeline* Pipeline;
        public Targets* Targets;
        public Kind Kind;
        public nint Bed;      // the zone bed map's SRV this frame (the zone bake's, else TopDownCapture's; 0 none), t28
        public Frame Frame;
    }

    private readonly record struct Retired(nint Block, int Count, long Frame, long Tick);

    private readonly FeatureManager manager;
    private readonly IPluginLog log;
    private readonly Func<string, float, float> tunable;   // the Water feature's tunables (WAVE_HEIGHT, WAVE_WIND)
    private readonly TessellationReplacer tess;
    private readonly List<Retired> retired = new();
    private readonly Stopwatch clock = Stopwatch.StartNew();
    private Pipeline* pipeline;
    private Targets* targets;
    private string? compiledKey;
    private string? compileError;
    private Task<(nint Pipeline, string? Error)>? building;
    private string? buildingKey;
    private long frame;
    private long lastRecordTick;
    private double time, lastSeconds;
    private float dt;
    private Vector2 wind;                // the game's wind as a vector (world x, z), game speed units
    private bool windValid;
    private GameEnvironment.Wind? gameWind;
    private Frame shown;
    private string bedSource = "none";
    private string drawState = "";
    private readonly Dictionary<string, int> materialDs = new();
    private readonly float[] layerHeight = new float[Layers];   // rms height (yards, the spectra's size) per layer as weighted (debug)

    public WavesPart(FeatureManager manager, IDataManager data, IPluginLog log, Func<string, float, float> tunable)
    {
        this.manager = manager;
        this.log = log;
        this.tunable = tunable;
        tess = new TessellationReplacer(manager, data, log);
        ZoneMaps = new ZoneBakeService(data, Plugin.Textures, log, Plugin.PluginInterface.GetPluginConfigDirectory());
        manager.Profiler.Add("water", "Waves FFT (compute + mips)", ComputeKey - 1, ComputeKey + 1);
    }

    /// <summary>The zone's static shore map (bed, waterline, bodies, shore distance, fetch), baked at territory load.</summary>
    public ZoneBakeService ZoneMaps { get; }

    private static float Cos(int c) => MathF.Cos(Layer[c].Angle * MathF.PI / 180);
    private static float Sin(int c) => MathF.Sin(Layer[c].Angle * MathF.PI / 180);

    /// <summary>
    /// The debug geometry (water_tess.hlsl WDBG_*, WavesFrame gDebug.y; the Water feature's WATER_VIEW): 0 off, 15 flat,
    /// 21 tessellation before the sliver fix, 22 no shore guard, 23 water deep everywhere (no shore fade, no guard,
    /// foam's shore depth too).
    /// </summary>
    public int Geometry { get; set; }

    public override string Name => "waves";

    public override string Status
    {
        get
        {
            if (!Enabled)
                return "off (flat water)";
            if (pipeline == null)
                return compileError != null ? $"compute shaders failed: {compileError}" : "on; compiling";
            var text = $"on; {tess.State}";
            if (tess.Error != null)
                text += $"; HS/DS: {FirstLine(tess.Error)}";
            if (compileError != null)
                text += $"; compute recompile failed (old kept): {compileError}";
            return text;
        }
    }

    // Diagnostics walk every draw with checked reads (a syscall each): only when the bridge asks, never per frame
    public override object DebugState => DebugSnapshot();

    private object DebugSnapshot()
    {
        if (Enabled)
        {
            ReadMaterialDs();
            grassWind = ReadGrassWind();
        }
        return DebugValues;
    }

    private object DebugValues => new
    {
        tessellation = tess.State,
        tessError = tess.Error,
        computeError = compileError,
        drawState,
        gameWind = gameWind is { } w ? new { w.Direction, w.Angle, w.Speed } : null,
        spectrumWind = shown.Wind.Z,
        windDirection = new { x = shown.Wind.X, z = shown.Wind.Y },
        layers = new[] { (shown.Layer0, shown.Spectrum0), (shown.Layer1, shown.Spectrum1), (shown.Layer2, shown.Spectrum2),
                         (shown.Layer3, shown.Spectrum3) }
            .Select((l, i) => new { tile = 1 / l.Item1.Y, weight = l.Item1.Z, lw = l.Item2.Y, amplitude = l.Item2.X, rmsHeightYards = layerHeight[i], gain = rms?.Gain[i] ?? 0, exponent = l.Item2.Z }),
        displacementMargin = shown.Tess.W,
        debugGeometry = Geometry,
        bedMap = new { source = bedSource, bound = shown.Bed.W > 0 },
        zoneBake = ZoneMaps.DebugState,
        shoreGuard = shown.Mesh.Y,
        renderSize = new { w = shown.Screen.X, h = shown.Screen.Y },
        time = shown.Wind.W,
        // g_MaterialParameterDS of the water draws: WaveTime, HeightMapScale, HeightMapUVScale (draws seen)
        materialDs,
        grassWind,
    };

    protected override string? OnEnable()
    {
        compileError = null;
        try
        {
            targets = CreateTargets();
        }
        catch (Exception e)
        {
            Retire(ref targets);
            log.Error($"waves: {e.Message}");
            return FirstLine(e.Message);
        }
        StartBuild();
        windValid = false;
        return null;
    }

    protected override void OnDisable()
    {
        tess.Stop();
        Retire(ref pipeline);
        Retire(ref targets);
        compiledKey = null;
        compileError = null;
    }

    public override void ShadersChanged()
    {
        if (!Enabled)
            return;
        tess.Recompile();
        StartBuild();
    }

    // ---- compute shaders: built on a worker ----

    private string BuildKey(out string source, out List<(string Name, string Value)> defines)
    {
        source = ShaderSource.Load(manager.ShaderPath(ComputeFile), manager.Values);
        defines = manager.Defines.Where(d => d.Name != "SLOT_WAVES_FRAME").Append(("SLOT_WAVES_FRAME", "b0")).ToList();
        return source + "\n" + string.Join(";", defines.Select(d => $"{d.Name}={d.Value}"));
    }

    /// <summary>Starts a build if the source or defines changed and none is running (Update re-checks when one ends).</summary>
    private void StartBuild()
    {
        string key, source;
        List<(string Name, string Value)> defines;
        try
        {
            key = BuildKey(out source, out defines);
        }
        catch (Exception e)
        {
            compileError = FirstLine(e.Message);
            return;
        }
        if (key == compiledKey || key == buildingKey || building is { IsCompleted: false })
            return;
        nint device;
        try
        {
            device = Device3D();
        }
        catch (Exception e)
        {
            compileError = e.Message;
            return;
        }
        var path = manager.ShaderPath(ComputeFile);
        buildingKey = key;
        building = Task.Run(() =>
        {
            try
            {
                return ((nint)Build(device, path, source, defines), (string?)null);
            }
            catch (Exception e)
            {
                return ((nint)0, (string?)e.Message);
            }
        });
    }

    private void PollBuild()
    {
        if (building is not { IsCompleted: true } task)
            return;
        var key = buildingKey;
        building = null;
        buildingKey = null;
        var (built, error) = task.Result;
        if (error != null)
        {
            compileError = FirstLine(error);
            compiledKey = key;   // not retried until the source changes
            log.Error($"waves: compute build failed{(pipeline != null ? ", keeping the previous shaders" : "")}: {error}");
        }
        else if (!Enabled)
            retired.Add(new Retired(built, PipelineObjects, frame, Environment.TickCount64));
        else
        {
            Retire(ref pipeline);
            pipeline = (Pipeline*)built;
            compiledKey = key;
            compileError = null;
        }
        if (Enabled)
            StartBuild();   // changed while it built
    }

    public override void Update()
    {
        frame++;
        PollBuild();
        var now = Environment.TickCount64;
        for (var i = retired.Count - 1; i >= 0; i--)
        {
            var r = retired[i];
            if (frame - r.Frame < RetireFrames || now - r.Tick < RetireMilliseconds)
                continue;
            ReleaseBlock(r.Block, r.Count);
            retired.RemoveAt(i);
        }

        var seconds = clock.Elapsed.TotalSeconds;
        dt = (float)Math.Clamp(seconds - lastSeconds, 0, 0.25);
        lastSeconds = seconds;
        time = (time + dt) % LoopSeconds;

        // The HS/DS are Lumina's only while the water pixel shader that reads the same field draws the surface.
        var wanted = Enabled && pipeline != null;
        if (wanted && !tess.Active && frame % 30 == 0)
            tess.Start();
        else if (!wanted && tess.Active)
            tess.Stop();
        tess.Update();

        if (Enabled)
            UpdateWind();
        // the zone's bed under the water: baked from the game's files on a worker at territory load
        // (Shore/ZoneBakeService.cs)
        ZoneMaps.Update(Enabled);
    }

    private void UpdateWind()
    {
        gameWind = GameEnvironment.State.Wind;
        if (gameWind is not { } w || !float.IsFinite(w.Direction) || !float.IsFinite(w.Speed))
            return;
        // Direction: radians; the grass's own wind (grass VS g_WindInfo[0].windDir, read live) is world (0, 0, 1) while
        // the environment says -π, so z = -cos θ. The sign of x is not verified; x = -sin θ, i.e. the wind blows along
        // -(sin θ, cos θ). Used as the game blends it over a weather change (EnvState.Wind), with no smoothing of its own.
        wind = new Vector2(-MathF.Sin(w.Direction), -MathF.Cos(w.Direction)) * MathF.Max(w.Speed, 0);
        windValid = true;
    }

    /// <summary>Lw = (wind × the layer's multiplier)² / g (yards), capped so the spectrum's peak wavelength 2π√2 Lw
    /// stays within <see cref="PeakPerTile"/> of the layer's tile.</summary>
    private static double LayerLw(int c, double spectrumWind) => c == Swell
        ? SwellPeakPerTile * Layer[c].Tile / (2 * Math.PI * Math.Sqrt(2))
        : Math.Min(ReferenceLw(c, spectrumWind), PeakPerTile * Layer[c].Tile / (2 * Math.PI * Math.Sqrt(2)));

    /// <summary>The spectrum's peak wavelength 2π√2 Lw at the wave scale (units; at least 0.01)</summary>
    private static float PeakUnits(float lw, float scale) => MathF.Max(2 * MathF.PI * MathF.Sqrt(2) * lw * scale * UnitsPerYard, 0.01f);

    /// <summary>The spectrum's high-k damping length (yards): P × e^{-(k d)²}; the swell's cuts it above twice
    /// its peak (k = 1 / (√2 Lw)), the others none.</summary>
    private static double LayerDamp(int c) => c == Swell ? Math.Sqrt(2) * LayerLw(c, 0) / 2 : 0;

    /// <summary>The short-wave cutoff's damping length (yards) for a cutoff wavelength (units) at the wave scale:
    /// e^{-(k d)²} is 1/e at that wavelength (k d = 1)</summary>
    private static double CutoffDamp(float cutoff, float scale) => cutoff / (2 * Math.PI * scale * UnitsPerYard);

    /// <summary>Lw = (wind × the layer's multiplier)² / g (yards), uncapped.</summary>
    private static double ReferenceLw(int c, double spectrumWind) => Math.Pow(spectrumWind * Layer[c].WindMultiplier, 2) / Gravity;

    /// <summary>Phillips spectrum of layer c at k (rad/yard), Lw (yards); wind along +x; × 0.07 against the wind
    /// (Tessendorf 2001).</summary>
    private static double Phillips(int c, double kx, double ky, double lw, double damp) =>
        Phillips(c, kx, ky, lw, damp, Layer[c].Exponent);

    private static double Phillips(int c, double kx, double ky, double lw, double damp, double exponent)
    {
        var k = Math.Sqrt(kx * kx + ky * ky);
        if (k < 0.001)
            return 0;
        var along = kx / k;
        var p = Layer[c].Amplitude * Math.Exp(-1 / (k * lw * k * lw) - k * k * damp * damp) / (k * k * k * k)
                * Math.Pow(Math.Abs(along), exponent);
        return along < 0 ? p * 0.07 : p;
    }

    /// <summary>rms height and rms slope (yards; dimensionless) of layer c's spectrum at its table amplitude on a tile
    /// (yards) with this Lw: √(Σ P / N⁴), √(Σ k² P / N⁴) over every mode the FFT holds (the slope needs them all).</summary>
    private static (double Height, double Slope) Rms(int c, double tile, double lw, double damp) =>
        Rms(c, tile, lw, damp, Layer[c].Exponent);

    private static (double Height, double Slope) Rms(int c, double tile, double lw, double damp, double exponent)
    {
        var dk = 2 * Math.PI / tile;
        double h = 0, s = 0;
        for (var y = -N / 2 + 1; y < N / 2; y++)
            for (var x = -N / 2 + 1; x < N / 2; x++)
            {
                var p = Phillips(c, x * dk, y * dk, lw, damp, exponent);
                h += p;
                s += p * (x * x + y * y) * dk * dk;
            }
        var n4 = Math.Pow(ReferenceFftN, 4);   // over the reference N² (the Hermitian average halves the power: ocean_fft.hlsl Height)
        return (Math.Sqrt(h / n4), Math.Sqrt(s / n4));
    }

    // per layer, for the wind, spread and cutoff (damping, yards) they were worked out for: the reference layer's rms
    // height (yards), ours (our tile, capped Lw, the spread and cutoff; amplitude as in the table), the gain that would
    // give ours the reference's rms slope (WaveSlopeMatch takes gain^match: amplitude × gain^2match); the swell's rms
    // height at amplitude 1
    private sealed record RmsTable(float Wind, float Spread, float Damp, float[] ReferenceHeight, float[] Height,
                                   float[] Gain, float SwellUnit);

    private RmsTable? rms;
    private Task<RmsTable>? rmsTask;

    private static RmsTable BuildRms(float spectrumWind, float spread, float damp)
    {
        var referenceHeight = new float[Layers];
        var height = new float[Layers];
        var gain = new float[Layers];
        for (var c = 0; c < Layers; c++)
        {
            if (c == Swell)
                continue;
            var reference = Rms(c, Layer[c].ReferenceTile, ReferenceLw(c, spectrumWind), 0);
            var ours = Rms(c, Layer[c].Tile, LayerLw(c, spectrumWind), damp, spread);
            gain[c] = ours.Slope > 1e-12 && reference.Slope > 0 ? (float)(reference.Slope / ours.Slope) : 1f;
            referenceHeight[c] = (float)reference.Height;
            height[c] = (float)ours.Height;
        }
        var swell = Rms(Swell, Layer[Swell].Tile, LayerLw(Swell, 0), LayerDamp(Swell));
        return new RmsTable(spectrumWind, spread, damp, referenceHeight, height, gain, (float)swell.Height);
    }

    /// <summary>Worked out on a worker when the wind changed by more than 2% (the first time here, once).</summary>
    private static bool Near(float a, float b) => MathF.Abs(a - b) <= 0.02f * MathF.Max(MathF.Abs(b), 0.05f);

    private void UpdateRms(float spectrumWind, float spread, float damp)
    {
        if (rmsTask is { IsCompleted: true } done)
        {
            rms = done.Result;
            rmsTask = null;
        }
        if (rms == null)
        {
            rms = BuildRms(spectrumWind, spread, damp);
            return;
        }
        if (rmsTask == null && !(Near(spectrumWind, rms.Wind) && Near(spread, rms.Spread) && Near(damp, rms.Damp)))
            rmsTask = Task.Run(() => BuildRms(spectrumWind, spread, damp));
    }

    public override void Record(nint context)
    {
        if (pipeline == null || targets == null)
            return;
        var renderManager = Manager.Instance();
        var camera = renderManager == null ? null : renderManager->MainCamera;
        var rtm = (byte*)RenderTargetManager.Instance();
        if (camera == null || camera->IsOrtho || rtm == null)
        {
            drawState = "no perspective main camera";
            return;
        }
        var proj = (float*)&camera->ProjectionMatrix2;
        uint rw = *(uint*)(rtm + KernelOffsets.RenderTargets.RenderSize), rh = *(uint*)(rtm + KernelOffsets.RenderTargets.RenderSize + 4);
        if (rh == 0)
            return;
        // the scene position target: passed as its Kernel texture, its view read on the render thread
        var position = *(KernelTexture**)(rtm + KernelOffsets.RenderTargets.ViewPosition);
        if (position != null && (rw > position->AllocatedWidth || rh > position->AllocatedHeight))
            (rw, rh) = (position->AllocatedWidth, position->AllocatedHeight);

        var height = tunable("WAVE_HEIGHT", 1f);   // the displacement scale only: the slopes never change with it
        // the waves' horizontal size × the layers' tiles: the tiles and the heights scale together (same steepness)
        var scale = WaveScale;
        var spectrumWind = Math.Clamp((windValid ? wind.Length() : 0) * tunable("WAVE_WIND", 0.25f), 0, MaxSpectrumWind);
        var dir = windValid && wind.LengthSquared() > 1e-8f ? Vector2.Normalize(wind) : new Vector2(1, 0);
        // the look's three: directional spread of the wind layers, their slope gain towards the reference layers' slope
        // (0 none), the short-wave cutoff (units: shorter waves fade, e^-1 at it)
        var spread = WaveSpread;
        var match = WaveSlopeMatch;
        var damp = (float)CutoffDamp(WaveCutoff, scale);
        UpdateRms(spectrumWind, spread, damp);
        var t = rms!;
        var layer = new Vector4[Layers];
        var spectrum = new Vector4[Layers];
        float variance = 0, deficit = 0;
        for (var c = 0; c < Layers; c++)
        {
            if (c == Swell)
                continue;
            var tile = Layer[c].Tile * UnitsPerYard * scale;
            var weight = Layer[c].Weight;
            var lw = (float)LayerLw(c, spectrumWind);
            // x: the shore fade's wavelength (units): the spectrum's peak (ocean.hlsli OceanShoreFade)
            layer[c] = new Vector4(PeakUnits(lw, scale), 1 / tile, weight, scale);
            var g = MathF.Pow(t.Gain[c], match);
            spectrum[c] = new Vector4(Layer[c].Amplitude * g * g, lw, spread, Layer[c].Tile);
            var h = t.Height[c] * g;
            variance += MathF.Pow(h * weight, 2);
            deficit += MathF.Pow(t.ReferenceHeight[c] * weight, 2) - MathF.Pow(h * weight, 2);
            layerHeight[c] = h * weight;
        }
        {
            // the swell: the rms height the three lost to the slope matching (at their weights), so the sea's total rms
            // height is the reference layers' at the same wind; its shore fade from its peak wavelength, not its tile
            var tile = Layer[Swell].Tile * UnitsPerYard * scale;
            var target = MathF.Sqrt(MathF.Max(deficit, 0));
            var amplitude = t.SwellUnit > 0 ? target * target / (t.SwellUnit * t.SwellUnit) : 0;
            layer[Swell] = new Vector4(PeakUnits((float)LayerLw(Swell, 0), scale), 1 / tile, target > 0 ? 1 : 0, scale);
            spectrum[Swell] = new Vector4(amplitude, (float)LayerLw(Swell, 0), Layer[Swell].Exponent, Layer[Swell].Tile);
            variance += target * target;
            layerHeight[Swell] = target;
        }
        // the shortest tessellated segment: a quarter of the shortest active layer's peak wavelength (the mips cut
        // the displacement at twice the spacing, so finer segments would carry nothing; water_tess.hlsl EdgeFactor)
        var shortest = float.MaxValue;
        for (var c = 0; c < Layers; c++)
            if (layer[c].Z > 0)
                shortest = MathF.Min(shortest, layer[c].X);
        var minSegment = shortest < float.MaxValue ? shortest / 4 : 0;
        // the mesh's largest move: 6 σ of the summed height (the choppy shift is of the same size), the material up to
        // 1.5× (water_tess.hlsl) and the noise mask up to MaskMax: the HS's culling margin and the DS's safety bound
        var margin = 1.5f * MaskMax * 6 * MathF.Sqrt(variance) * UnitsPerYard * height * scale + 0.25f;
        // the shore guard's depth (water_tess.hlsl): 3 σ of the summed height as displaced
        var guard = 3 * MathF.Sqrt(variance) * UnitsPerYard * height * scale;
        // the bed: the zone bake's once it is ready; until then TopDownCapture's if another feature (Rain, Skylighting)
        // keeps it for this territory (not asked for here); both in the same layout (2048² texels from world -2048, 2 yalms
        // each)
        var bedSrv = ZoneMaps.BedSrv;
        bedSource = "zone bake";
        if (bedSrv == 0)
        {
            var other = TopDownCapture.Shared?.Bed ?? default;
            bedSrv = other.Territory == ZoneMaps.Territory ? other.Srv : 0;
            bedSource = bedSrv != 0 ? "TopDownCapture" : "none";
        }
        const float bedScale = 1f / ZoneMap.Cell, bedOffset = -ZoneMap.Origin / ZoneMap.Cell;   // texel = world xz · scale + offset
        var f = new Frame
        {
            Layer0 = layer[0], Layer1 = layer[1], Layer2 = layer[2], Layer3 = layer[3],
            Spectrum0 = spectrum[0], Spectrum1 = spectrum[1], Spectrum2 = spectrum[2], Spectrum3 = spectrum[3],
            Wind = new Vector4(dir.X, dir.Y, spectrumWind, (float)time),
            Tess = new Vector4(proj[5] * rh * 0.5f, TessPixels, MaxTessFactor, margin),
            Frustum = new Vector4(proj[0], proj[5], 0, height),
            Time = new Vector4((float)(2 * Math.PI / LoopSeconds), (float)LoopSeconds, MaterialReference, 1),
            Screen = new Vector4(rw, rh, UnitsPerYard, Gravity),
            Rot0 = new Vector4(Cos(0), Sin(0), Cos(1), Sin(1)),
            Rot1 = new Vector4(Cos(2), Sin(2), Cos(3), Sin(3)),
            Debug = new Vector4(0, Geometry, 0, 0),
            Mesh = new Vector4(minSegment, guard, 0, 0),
            Bed = new Vector4(bedScale, bedScale, bedOffset, bedSrv != 0 ? 1 : 0),
            Damp = new Vector4(damp, damp, damp, (float)LayerDamp(Swell)),
        };
        f.Foam = new Vector4(dt, FoamBias, FoamGrowth, FoamDecay);
        shown = f;
        var arg = new Arg
        {
            Pipeline = pipeline, Targets = targets, Kind = Kind.Compute, Bed = bedSrv, Frame = f,
        };
        if (!RenderHook.PushCallback(context, ComputeKey, &Run, arg))
        {
            drawState = "command memory full";
            return;
        }
        arg.Kind = Kind.BindSurface;
        RenderHook.PushCallback(context, SurfaceKey, &Run, arg);
        arg.Kind = Kind.BindWaterZ;
        RenderHook.PushCallback(context, WaterZKey, &Run, arg);
        arg.Kind = Kind.Unbind;
        RenderHook.PushCallback(context, UnbindKey, &Run, arg);
        lastRecordTick = Environment.TickCount64;
        drawState = "recording";
    }

    // ---- render thread ----

    [UnmanagedCallersOnly]
    private static void Run(void* argument)
    {
        try
        {
            RunBody(argument);
        }
        catch (Exception e)
        {
            WaterGuard.Fault("waves Run", e);
        }
    }

    private static void RunBody(void* argument)
    {
        var a = (Arg*)argument;
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        var p = a->Pipeline;
        var t = a->Targets;
        switch (a->Kind)
        {
            case Kind.Compute:
                Compute(ctx, a);
                Bind(ctx, a, pixel: true, domain: true);
                break;
            case Kind.BindSurface:
                Bind(ctx, a, pixel: true, domain: true);
                break;
            case Kind.BindWaterZ:
                Bind(ctx, a, pixel: false, domain: true);
                break;
            default:
                OceanResources.BindDraw(ctx, TextureSlots.WavesFrame, TextureSlots.WavesDisplacement,
                                        TextureSlots.WavesSampler, 0, 0, 0, 0, 0, pixel: true, domain: true);
                OceanResources.BindExtra(ctx, TextureSlots.WavesBed, 0, pixel: true, domain: true);
                break;
        }
    }

    private static void Bind(nint ctx, Arg* a, bool pixel, bool domain)
    {
        OceanResources.BindDraw(ctx, TextureSlots.WavesFrame, TextureSlots.WavesDisplacement, TextureSlots.WavesSampler,
                                a->Pipeline->Constants, a->Targets->FieldSrv, 0, 0,
                                a->Pipeline->Sampler, pixel, domain);
        OceanResources.BindExtra(ctx, TextureSlots.WavesBed, a->Bed, pixel, domain);
    }

    private static void Compute(nint ctx, Arg* a)
    {
        var p = a->Pipeline;
        var t = a->Targets;
        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            // the field must not be bound as an input anywhere while it is written (left bound only on error paths)
            OceanResources.BindDraw(ctx, TextureSlots.WavesFrame, TextureSlots.WavesDisplacement, TextureSlots.WavesSampler,
                                    0, 0, 0, 0, 0, pixel: true, domain: true);
            D3D11.UpdateSubresource(ctx, p->Constants, &a->Frame);
            OceanResources.CsSetConstantBuffer(ctx, 0, p->Constants);
            var srv = stackalloc nint[1];
            var uav = stackalloc nint[1];
            const uint tiles = N / 8;

            srv[0] = 0;
            uav[0] = t->WorkAUav;
            Dispatch(ctx, p->Spectrum, srv, uav, tiles, tiles, 1);

            srv[0] = t->WorkASrv;
            uav[0] = t->WorkBUav;
            Dispatch(ctx, p->FftRows, srv, uav, N, FieldSlices, 1);

            srv[0] = t->WorkBSrv;
            uav[0] = t->WorkAUav;
            Dispatch(ctx, p->FftColumns, srv, uav, N, FieldSlices, 1);

            if (t->FoamCleared == 0)
            {
                OceanResources.ClearUav(ctx, t->FoamUav);
                t->FoamCleared = 1;
            }
            srv[0] = t->WorkASrv;
            var post = stackalloc nint[2];
            post[0] = t->FieldUav;
            post[1] = t->FoamUav;   // u1: the foam, read and written in place
            Dispatch(ctx, p->Post, srv, post, tiles, tiles, 1, 2);
            post[0] = post[1] = 0;
            D3D11State.CsSetUnorderedAccessViews(ctx, 2, post);

            // the foam pattern, once per field: slice 2 · Layers, then mipped with the rest this frame only
            uint slices = 2 * Layers;
            if (t->PatternMade == 0)
            {
                srv[0] = 0;
                uav[0] = t->FieldUav;
                Dispatch(ctx, p->Pattern, srv, uav, tiles, tiles, 1);
                slices = FieldSlicesAll;
                t->PatternMade = 1;
            }

            // the mips by the LEAN reduction (ocean_fft.hlsl CSReduce), one mip from the one above
            for (var m = 1; m < (int)Mips; m++)
            {
                var size = Math.Max((uint)N >> m, 1u);
                srv[0] = (nint)t->MipViews[m - 1];
                uav[0] = (nint)t->MipViews[(int)Mips + m];
                Dispatch(ctx, p->Reduce, srv, uav, (size + 7) / 8, (size + 7) / 8, slices);   // never the pattern again
            }

            srv[0] = 0;
            uav[0] = 0;
            D3D11State.CsSetShaderResources(ctx, 1, srv);
            D3D11State.CsSetUnorderedAccessViews(ctx, 1, uav);
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);
        }
    }

    /// <summary>Input off first (the previous pass's output is this one's input), then output, input, shader.</summary>
    private static void Dispatch(nint ctx, nint shader, nint* srv, nint* uav, uint x, uint y, uint z, uint uavs = 1)
    {
        var none = stackalloc nint[1];
        none[0] = 0;
        D3D11State.CsSetShaderResources(ctx, 1, none);
        D3D11State.CsSetUnorderedAccessViews(ctx, uavs, uav);
        D3D11State.CsSetShaderResources(ctx, 1, srv);
        D3D11State.CsSetShader(ctx, shader);
        D3D11.Dispatch(ctx, x, y, z);
    }

    // ---- creating (pipeline: worker; targets: main thread) and releasing (main thread) ----

    private static nint Device3D()
    {
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            throw new InvalidOperationException("no D3D11 device");
        return (nint)device->D3D11Forwarder;
    }

    /// <summary>On a worker: compiles every compute entry and creates the pipeline's objects (the device is
    /// free-threaded). Throws on failure, nothing leaked.</summary>
    private static Pipeline* Build(nint device, string path, string source, List<(string Name, string Value)> defines)
    {
        var p = (Pipeline*)NativeMemory.AllocZeroed((nuint)sizeof(Pipeline));
        try
        {
            p->Spectrum = Compute(device, path, source, defines, "CSSpectrum", ("PASS_SPECTRUM", "1"));
            p->FftRows = Compute(device, path, source, defines, "CSFFT", ("PASS_FFT", "1"), ("FFT_VERTICAL", "0"));
            p->FftColumns = Compute(device, path, source, defines, "CSFFT", ("PASS_FFT", "1"), ("FFT_VERTICAL", "1"));
            p->Post = Compute(device, path, source, defines, "CSPost", ("PASS_POST", "1"));
            p->Reduce = Compute(device, path, source, defines, "CSReduce", ("PASS_REDUCE", "1"));
            p->Pattern = Compute(device, path, source, defines, "CSPattern", ("PASS_PATTERN", "1"));
            p->Sampler = OceanResources.CreateWrapSampler(device);
            p->Constants = D3D11.CreateConstantBuffer(device, (uint)sizeof(Frame), out var hr);
            if (p->Constants == 0)
                throw new InvalidOperationException($"CreateBuffer: hr 0x{hr:X8}");
            return p;
        }
        catch
        {
            ReleaseBlock((nint)p, PipelineObjects);
            throw;
        }
    }

    /// <summary>A compute entry of ocean_fft.hlsl; its cbuffer is at b0 there (the draws use SLOT_WAVES_FRAME).</summary>
    private static nint Compute(nint device, string path, string source, List<(string Name, string Value)> defines,
                                string entry, params (string, string)[] extra)
    {
        var code = D3DCompiler.Compile(source, path, entry, "cs_5_0", defines.Concat(extra).ToList(), out var messages)
                   ?? throw new InvalidOperationException($"{entry}: {messages}");
        var shader = D3D11.CreateShader(device, D3D11.CreateComputeShaderIndex, code, out var hr);
        return shader != 0 ? shader : throw new InvalidOperationException($"create {entry}: hr 0x{hr:X8}");
    }

    private static Targets* CreateTargets()
    {
        var device = Device3D();
        var t = (Targets*)NativeMemory.AllocZeroed((nuint)sizeof(Targets));
        try
        {
            (t->WorkA, t->WorkASrv, t->WorkAUav) = OceanResources.CreateArray(device, N, FieldSlices, OceanResources.FormatRgba32F, 1, true);
            (t->WorkB, t->WorkBSrv, t->WorkBUav) = OceanResources.CreateArray(device, N, FieldSlices, OceanResources.FormatRgba32F, 1, true);
            (t->Field, t->FieldSrv, t->FieldUav) = OceanResources.CreateArray(device, N, FieldSlicesAll, OceanResources.FormatRgba16F, Mips, true);
            (t->Foam, _, t->FoamUav) = OceanResources.CreateArray(device, N, Layers, OceanResources.FormatR32F, 1, false);
            for (uint m = 0; m < Mips; m++)
            {
                var (srv, uav) = OceanResources.CreateMipViews(device, t->Field, OceanResources.FormatRgba16F, FieldSlicesAll, m);
                t->MipViews[m] = srv;
                t->MipViews[Mips + m] = uav;
            }
            return t;
        }
        catch
        {
            ReleaseBlock((nint)t, TargetObjects);
            throw;
        }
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

    // ---- diagnostics ----

    /// <summary>
    /// g_MaterialParameterDS {WaveTime, HeightMapScale, HeightMapUVScale} of this frame's water draws, for calibrating
    /// the per-material amplitude. The HS/DS block's [3] is taken as the DS's constant snapshot list (16-byte
    /// {src, u32 size, u32 id} entries in the order of the DS kernel's CB descriptors, as the PS list at +0x70 is);
    /// unverified, so everything is read with checks and only shown.
    /// </summary>
    private void ReadMaterialDs()
    {
        materialDs.Clear();
        var block = stackalloc nint[4];
        var entry = stackalloc ulong[2];
        var values = stackalloc float[4];
        foreach (var (key, cmd) in CommandLists.View(KernelOffsets.MainView))
        {
            if (((key >> 24) & 0xF) != 9 || materialDs.Count > 16)
                continue;
            var state = CommandLists.DrawState(cmd);
            if (state == null)
                continue;
            var hsds = *(nint*)(state + KernelOffsets.DrawStateHsDsBlock);
            if (hsds == 0 || !ModuleInfo.TryReadPointers(hsds, 4, block) || block[1] == 0 || block[3] == 0)
                continue;
            ushort count;
            nint descriptors;
            if (!ModuleInfo.TryRead(block[1] + KernelOffsets.ShaderConstantBufferCount, 2, &count)
                || !ModuleInfo.TryRead(block[1] + KernelOffsets.ShaderConstantBuffers, 8, &descriptors) || count > 8)
                continue;
            for (var i = 0; i < count; i++)
            {
                ulong desc;
                if (!ModuleInfo.TryRead(descriptors + i * 8, 8, &desc) || (desc & 0xFF) != 3
                    || !ModuleInfo.TryRead(block[3] + i * 16, 16, entry) || !ModuleInfo.TryRead((nint)entry[0], 16, values))
                    continue;
                var text = $"time {values[0]:0.###} scale {values[1]:0.####} uv {values[2]:0.####}";
                materialDs[text] = materialDs.GetValueOrDefault(text) + 1;
            }
        }
    }

    /// <summary>
    /// The grass's wind (VS b5 g_WindInfo[0].windDir, 12 float4 = 4 × WindInfo) from a grass draw of this frame, the
    /// ground truth for the wind direction convention. The VS constant snapshot list's place in the draw state is not
    /// in the notes: offsets 0x30..0x68 are tried for a list whose entries carry the VS descriptors' ids.
    /// </summary>
    private string ReadGrassWind()
    {
        var entry = stackalloc ulong[2];
        var values = stackalloc float[4];
        // the main view runs most of its draws in sub lists (other view indices): look at every view
        var commands = Enumerable.Range(0, KernelOffsets.ViewCount).SelectMany(CommandLists.View);
        foreach (var (_, cmd) in commands)
        {
            var state = CommandLists.DrawState(cmd);
            if (state == null)
                continue;
            var vs = *(nint*)(state + KernelOffsets.DrawStateVs);
            ushort count;
            nint descriptors;
            if (vs == 0 || !ModuleInfo.TryRead(vs + KernelOffsets.ShaderConstantBufferCount, 2, &count)
                || !ModuleInfo.TryRead(vs + KernelOffsets.ShaderConstantBuffers, 8, &descriptors) || count is 0 or > 8)
                continue;
            var wind = -1;
            var ids = stackalloc uint[8];
            for (var i = 0; i < count; i++)
            {
                ulong desc;
                if (!ModuleInfo.TryRead(descriptors + i * 8, 8, &desc))
                    break;
                ids[i] = (uint)(desc >> 32);
                if (((desc >> 16) & 0xFFFF) == 12)
                    wind = i;
            }
            if (wind < 0)
                continue;
            for (var offset = 0x30; offset <= 0x68; offset += 8)
            {
                var list = *(nint*)(state + offset);
                if (list == 0 || !ModuleInfo.TryRead(list + wind * 16, 16, entry) || (uint)(entry[1] >> 32) != ids[wind]
                    || !ModuleInfo.TryRead((nint)entry[0], 16, values))
                    continue;
                var angle = MathF.Atan2(values[2], values[0]);
                return $"windDir ({values[0]:0.###}, {values[1]:0.###}, {values[2]:0.###}) power {values[3]:0.###}; " +
                       $"atan2(z, x) = {angle:0.###} (state +0x{offset:X})";
            }
            return "grass VS found, constant list not";
        }
        // fallback report: the VS descriptors of the first draw at the grass key (C2400000 in the frame dump)
        foreach (var (key, cmd) in CommandLists.View(KernelOffsets.MainView))
        {
            if ((key & 0xFFFFFF00) != 0xC2400000)
                continue;
            var state = CommandLists.DrawState(cmd);
            if (state == null)
                continue;
            var vs = *(nint*)(state + KernelOffsets.DrawStateVs);
            ushort count = 0;
            nint descriptors = 0;
            ModuleInfo.TryRead(vs + KernelOffsets.ShaderConstantBufferCount, 2, &count);
            ModuleInfo.TryRead(vs + KernelOffsets.ShaderConstantBuffers, 8, &descriptors);
            var parts = new List<string>();
            for (var i = 0; i < Math.Min((int)count, 8); i++)
            {
                ulong desc = 0;
                ModuleInfo.TryRead(descriptors + i * 8, 8, &desc);
                parts.Add($"{desc:X16}");
            }
            return $"no grass wind found; C2400000 VS {vs:X} count {count}: {string.Join(" ", parts)}";
        }
        return "no grass draw this frame";
    }

    private string grassWind = "not read (diagnostic off)";

    private static string FirstLine(string text)
    {
        var lines = text.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        return lines.FirstOrDefault(l => l.Contains("error", StringComparison.OrdinalIgnoreCase)) ?? lines.FirstOrDefault() ?? text;
    }

    /// <summary>After SetEnabled(false): waits until the callbacks recorded last have run, then releases everything.</summary>
    public override void Dispose()
    {
        tess.Dispose();
        try
        {
            building?.Wait(5000);
        }
        catch (AggregateException)
        {
        }
        if (building is { IsCompletedSuccessfully: true } last && last.Result.Pipeline != 0)
            retired.Add(new Retired(last.Result.Pipeline, PipelineObjects, frame, 0));
        building = null;
        Retire(ref pipeline);
        Retire(ref targets);
        var since = Environment.TickCount64 - lastRecordTick;
        if (lastRecordTick != 0 && since < RetireMilliseconds)
            Thread.Sleep((int)(RetireMilliseconds - since));
        foreach (var r in retired)
            ReleaseBlock(r.Block, r.Count);
        retired.Clear();
        ZoneMaps.Dispose();
    }
}
