using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using Dalamud.Bindings.ImGui;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Diagnostics;
using FFXIVLumina.Features.EnvProbe;
using FFXIVLumina.Features.Water.Shore;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;

namespace FFXIVLumina.Features.Water;

/// <summary>
/// Lumina's water: the water.shpk pixel shaders of stage 9 (PASS_WATER) replaced by Water/water_surface.hlsl, and the
/// inputs the game never gives the water bound around stage 9: PS t<see cref="TextureSlots.SunMask"/> the sun-shadow
/// mask, RTM+0xC0 (R8, 1 = lit: cascades and the vertex visibility, no cloud shadow; written in the lighting pass), and
/// t<see cref="TextureSlots.CloudShadow"/> the cloud-shadow map, RTM+0x250, with its matrix in LuminaParams.
/// Also the stage-4 water.shpk pixel shader (PASS_G_SEMITRANSPARENCY, the game's water/ps1) by Water/water_gbuffer.hlsl:
/// the water's G-buffer with the FFT waves' normal and roughness, so the game's semitransparent lighting (stage 5) lights
/// the highlights the surface adds (its LightSpecular, as the game's water/ps10 does) on our waves.
/// The surface shader treats the water as a medium (its colour and clarity from each zone's material) with Fresnel, the
/// sun's highlight, refraction and foam; it reflects Lumina's SSR, the env cube behind it and the sky map, and lights
/// caustics on the bed. The waves move the mesh only with the game's tessellation option on. Shader variants are
/// compiled as the game draws them.
/// Its parts, switched with it and called in this order (each part's sort keys are its own):
/// <see cref="WavesPart"/> (FFT waves, the tessellated mesh, the bed map), <see cref="ReflectionsPart"/> (the SSR's depth
/// pyramid; the game's water reflection stopped), <see cref="EnvProbePart"/> (its hold on the shared env cube) and
/// <see cref="CausticsPart"/>. Foam is shader code only (Water/foam.hlsli).
/// A part that cannot start (or throws while recording) leaves the rest running; one that could not start is retried
/// every <see cref="RetryFrames"/> frames.
/// Debug: the setting "view" (WATER_VIEW, bridge `setting water view=N`; never restored on load), and "zonemap" (the
/// zone bake's top-down pictures, <see cref="ZoneBakeService.View"/>: shown in the Water tab and written to
/// dumps/zonebake/; never restored on load).
/// </summary>
internal sealed unsafe class WaterFeature : Feature
{
    private const int SunMaskOffset = 0xC0;
    private const int CloudShadowOffset = 0x250;   // RTM: the cloud-shadow map, 256² B8G8R8A8
    // [FFXIV] the directional light draw (directionallighting, a DrawIndexed at 0xC3000032; EnvProbeService reads it too):
    // g_CameraParameter b1 (rows 0..2 the view, world → view), g_LightParam b2 (25 float4), g_CloudShadowMatrix b4
    private const uint LightingFrom = 0xC3000032, LightingTo = 0xC3000033;
    private const int LightParamVec4 = 25;
    private const uint BindKey = 0xC90403EC;   // after the water reflection blur, before the surface (0x4070A…)
    private const uint UnbindKey = 0xC9FFFFFF; // end of stage 9
    private const int RetryFrames = 120;       // as FeatureManager's retry of a feature that could not start

    /// <summary>
    /// WATER_VIEW (water_surface.hlsl, which describes each): 0..11 drawn by the pixel shader; 12..15 the geometry views
    /// (the waves' gDebug.y, the pixel shader as 0); 16.. drawn by the pixel shader again.
    /// </summary>
    private static readonly string[] ViewNames =
    [
        "final", "waves normal", "Fresnel", "reflection", "SSR alone", "cube alone", "sky fallback alone",
        "reflection source", "SSR sky vs sky map", "foam coverage (left half)",
        "caustics added x10 (left half)", "caustics light x pattern (left half)", "flat", "no shore guard",
        "deep everywhere", "legacy tessellation", "highlights alone", "roughness", "game LightSpecular",
        "SSR hits vs cube", "sun glint alone (bands: green 1-10, yellow -100, red -1000, white more)", "foam sources (left half)",
    ];

    private const int LastPixelView = 11;
    private const int FirstLatePixelView = 16;   // 16.. are drawn by the pixel shader again (after the geometry views)

    private struct Arg
    {
        // the Kernel::Texture, not its view: a resize (graphics setting change) re-creates the D3D views inside the same
        // Kernel::Texture between recording and the render thread running this, so the view is read
        // when the command runs. 0: unbind
        public nint SunMask;
        public nint CloudShadow;   // the cloud-shadow map's Kernel::Texture, as SunMask
    }

    private readonly FeatureManager manager;
    private readonly IPluginLog log;
    private readonly ShaderReplacer surface;
    private readonly ShaderReplacer gbuffer;
    private readonly WavesPart waves;
    private readonly WaterPart[] parts;
    private readonly HashSet<WaterPart> faulted = new();       // threw while recording: not retried until switched again
    private readonly Dictionary<string, string> partErrors = new();
    private int view, pixelView;
    private long frame;
    private int retryFrame;

    public WaterFeature(FeatureManager manager, IDataManager data, IChatGui chat, IPluginLog log)
    {
        this.manager = manager;
        this.log = log;
        surface = new ShaderReplacer(manager, "water", "shader/sm5/shpk/water.shpk", 9, "Water/water_surface.hlsl",
                                     data, chat, log,
                                     () => [("WATER_VIEW", pixelView.ToString(CultureInfo.InvariantCulture))]);
        gbuffer = new ShaderReplacer(manager, "water G-buffer", "shader/sm5/shpk/water.shpk", 4, "Water/water_gbuffer.hlsl",
                                     data, chat, log);
        waves = new WavesPart(manager, data, log, Tunable);
        var probe = new EnvProbePart(manager);
        EnvProbe = probe.Probe;
        parts = [waves, new ReflectionsPart(manager), probe, new CausticsPart(log)];
    }

    /// <summary>The env cube (the bridge's /cubefaces reads its faces back).</summary>
    public EnvProbeService EnvProbe { get; }

    public override string Id => "water";
    public override string Title => "Water";
    public override string Summary => "Replaces the water with clearer, physically lit water and real waves.";
    public override IReadOnlyList<string> TunableFiles => ["Water/water_surface.hlsl"];

    public override string Status => !Enabled ? "off (the game's water)"
        : $"{surface.Status}; G-buffer: {gbuffer.Status}; " + string.Join("; ", parts.Select(p => $"{p.Name}: {(p.Enabled ? p.Status : PartOff(p))}"));

    private string PartOff(WaterPart p) =>
        faulted.Contains(p) ? "off (threw while recording)" : partErrors.TryGetValue(p.Name, out var e) ? $"off ({e})" : "off";

    public override IReadOnlyDictionary<string, string>? Settings => new Dictionary<string, string>
    {
        ["view"] = view.ToString(CultureInfo.InvariantCulture),
        ["zonemap"] = waves.ZoneMaps.View.ToString(CultureInfo.InvariantCulture),
    };

    public override bool IsDebugSetting(string name) => name is "view" or "zonemap";

    public override string? SetSetting(string name, string value)
    {
        if (name == "zonemap")
        {
            if (!int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out var m) || m < 0 || m >= ZoneBakeService.Views)
                return "zonemap: " + string.Join(", ", Enumerable.Range(0, ZoneBakeService.Views).Select(i => $"{i} {ZoneBakeService.ViewName(i)}"));
            waves.ZoneMaps.View = frame > 0 ? m : 0;   // a debug view: never restored on load
            return null;
        }
        if (name != "view")
            return $"{Id} has no setting {name}";
        if (!int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out var v) || v < 0 || v >= ViewNames.Length)
            return "view: " + string.Join(", ", ViewNames.Select((n, i) => $"{i} {n}"));
        // a debug view: never restored on load (the manager restores saved settings before the first frame)
        view = frame > 0 ? v : 0;
        waves.Geometry = view switch { 12 => 15, 13 => 22, 14 => 23, 15 => 21, _ => 0 };
        var ps = view <= LastPixelView || view >= FirstLatePixelView ? view : 0;
        if (ps != pixelView)
        {
            pixelView = ps;
            surface.Recompile();
        }
        return null;
    }

    public override object DebugState => new
    {
        surface = surface.Status, errors = surface.Errors, gbuffer = gbuffer.Status, gbufferErrors = gbuffer.Errors, view = $"{view} {ViewNames[view]}", materials = Materials(),
        updateMs = parts.Select((p, i) => $"{p.Name} {partUpdateMs[i]:0.0000}").Prepend($"cloud shadow read {cloudReadMs:0.0000}").Prepend($"gbuffer {gbufferUpdateMs:0.0000}").Prepend($"surface {surfaceUpdateMs:0.0000}"),
        cloudShadow = cloudState,
        gameLight = lightState,
        cloudMap = CloudMap(),
        sunMaskMap = SunMaskMap(),
        parts = parts.ToDictionary(p => p.Name, p => (object?)new { on = p.Enabled, status = p.Enabled ? p.Status : PartOff(p), state = p.DebugState }),
    };

    /// <summary>Debug: the zone bake's top-down pictures (the Waves' static shore map of this territory).</summary>
    public override void DrawSettings(Action<string, string> set)
    {
        var maps = waves.ZoneMaps;
        var current = maps.View;
        var kind = current >= 6 ? 6 : current;
        ImGui.SetNextItemWidth(320);
        if (ImGui.BeginCombo("Zone map (debug)", kind == 6 ? "fetch" : ZoneBakeService.ViewName(kind)))
        {
            for (var i = 0; i <= 6; i++)
                if (ImGui.Selectable(i == 6 ? "fetch" : ZoneBakeService.ViewName(i), i == kind))
                    set("zonemap", (i == 6 ? 6 + Math.Max(current - 6, 0) : i).ToString(CultureInfo.InvariantCulture));
            ImGui.EndCombo();
        }
        if (current == 0)
            return;
        if (kind == 6)
        {
            var direction = current - 6;
            ImGui.SetNextItemWidth(320);
            if (ImGui.SliderInt("Fetch direction (x 22.5 deg from east toward south)", ref direction, 0, ZoneMap.Directions - 1))
                set("zonemap", (6 + direction).ToString(CultureInfo.InvariantCulture));
        }
        ImGui.TextDisabled(maps.PictureError is { } error ? $"{maps.State}; picture: {error}" : maps.State);
        if (maps.PictureWrap is { } picture)
        {
            var width = Math.Min(ImGui.GetContentRegionAvail().X, 768f);
            ImGui.Image(picture.Handle, new System.Numerics.Vector2(width, width * picture.Height / picture.Width));
        }
    }

    /// <summary>A tunable of water_surface.hlsl as set (WAVE_HEIGHT, WAVE_WIND for the waves).</summary>
    private float Tunable(string name, float fallback)
    {
        var t = manager.Tunables(this).FirstOrDefault(x => x.Name == name);
        return t == null ? fallback : manager.Value(this, t);
    }

    /// <summary>
    /// The g_MaterialParameter (30 float4) of every water surface material drawn last frame, with the variants that
    /// draw it: what the shader reads per zone (colours, transparency distance, foam), for the debug bridge.
    /// </summary>
    private static List<object> Materials()
    {
        const uint materialId = 0x19;   // g_MaterialParameter name id
        const int vec4 = 30;
        var labels = PointerLabels.Build();
        var found = new Dictionary<nint, SortedSet<string>>();
        foreach (var (_, cmd) in CommandLists.View(KernelOffsets.MainView))
        {
            var state = CommandLists.DrawState(cmd);
            if (state == null || !labels.TryShader(*(nint*)(state + KernelOffsets.DrawStatePs), out var name)
                || !name.StartsWith("water/ps"))
                continue;
            foreach (var e in CommandLists.PsConstants(state) ?? [])
                if (e.Id == materialId && e.DeclaredVec4 == vec4 && e.RecordedVec4 == vec4)
                {
                    if (!found.TryGetValue(e.Source, out var names))
                        found[e.Source] = names = new SortedSet<string>();
                    names.Add(name);
                }
        }
        var result = new List<object>();
        foreach (var (src, names) in found)
        {
            var values = new float[vec4 * 4];
            fixed (float* v = values)
                if (!ModuleInfo.TryRead(src, vec4 * 16, v))
                    continue;
            var rows = new string[vec4];
            for (var i = 0; i < vec4; i++)
                rows[i] = string.Create(CultureInfo.InvariantCulture, $"[{i}] {values[i * 4]:G4} {values[i * 4 + 1]:G4} {values[i * 4 + 2]:G4} {values[i * 4 + 3]:G4}");
            result.Add(new { at = $"0x{src:X}", shaders = string.Join(" ", names), rows });
        }
        return result;
    }

    protected override string? OnEnable()
    {
        var steps = new List<(string Step, double Ms)>();
        var t = System.Diagnostics.Stopwatch.GetTimestamp();
        if (surface.Start() is { } error)
            return error;
        steps.Add(("surface", System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalMilliseconds));
        t = System.Diagnostics.Stopwatch.GetTimestamp();
        if (gbuffer.Start() is { } gbufferError)
        {
            surface.Stop();
            return gbufferError;
        }
        steps.Add(("gbuffer", System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalMilliseconds));
        faulted.Clear();
        retryFrame = 0;
        foreach (var p in parts)
        {
            t = System.Diagnostics.Stopwatch.GetTimestamp();
            StartPart(p);
            steps.Add((p.Name, System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalMilliseconds));
        }
        LogEnableSteps(steps);
        return null;
    }

    // the enable's main-thread cost by step, one line when the whole is slow (FeatureManager logs the total)
    private void LogEnableSteps(List<(string Step, double Ms)> steps)
    {
        if (steps.Sum(s => s.Ms) > 50)
            log.Warning("slow on: water steps: " + string.Join(", ", steps.Select(s => $"{s.Step} {s.Ms:0}")) + " ms");
    }

    private void StartPart(WaterPart p)
    {
        string? error;
        try
        {
            error = p.Start();
        }
        catch (Exception e)
        {
            error = e.Message.Split('\n')[0];
            log.Error(e, $"water: {p.Name} failed to start");
        }
        if (error == null)
        {
            partErrors.Remove(p.Name);
            return;
        }
        if (!partErrors.TryGetValue(p.Name, out var last) || last != error)
            log.Warning($"water: {p.Name} could not start: {error}");
        partErrors[p.Name] = error;
    }

    protected override void OnDisable()
    {
        for (var i = parts.Length - 1; i >= 0; i--)
        {
            try
            {
                parts[i].Stop();
            }
            catch (Exception e)
            {
                log.Error(e, $"water: {parts[i].Name} failed to stop");
            }
        }
        gbuffer.Stop();
        surface.Stop();
    }

    public override void Update()
    {
        frame++;
        var t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        surface.Update();
        Time(ref surfaceUpdateMs, t0, "CPU water surface");
        var tg = System.Diagnostics.Stopwatch.GetTimestamp();
        gbuffer.Update();
        Time(ref gbufferUpdateMs, tg, "CPU water gbuffer");
        var tc = System.Diagnostics.Stopwatch.GetTimestamp();
        ModuleInfo.BeginReadScope();   // the validation frames' guarded reads share VirtualQuery results
        try
        {
            ReadDirectionalLight();
        }
        finally
        {
            ModuleInfo.EndReadScope();
        }
        Time(ref cloudReadMs, tc, "CPU water light read");
        if (Enabled && ++retryFrame >= RetryFrames)
        {
            retryFrame = 0;
            foreach (var p in parts)
                if (!p.Enabled && !faulted.Contains(p))
                    StartPart(p);
        }
        partTimingNames ??= parts.Select(p => "CPU water " + p.Name).ToArray();
        for (var i = 0; i < parts.Length; i++)
        {
            var p = parts[i];
            var t = System.Diagnostics.Stopwatch.GetTimestamp();
            try
            {
                p.Update();
            }
            catch (Exception e)
            {
                log.Error(e, $"water: {p.Name} update failed");
            }
            Time(ref partUpdateMs[i], t, partTimingNames[i]);
        }
    }

    // main-thread Update cost per part (debug), smoothed
    private double surfaceUpdateMs, gbufferUpdateMs, cloudReadMs;
    private readonly DrawConstants constants = new();
    private string cloudState = "not read yet", lightState = "not read yet";

    /// <summary>Debug: the sun mask's live size and format (RTM+0xC0: full or the translucent targets' size).</summary>
    private static string SunMaskMap()
    {
        var rtm = (byte*)RenderTargetManager.Instance();
        var map = rtm == null ? null : *(Texture**)(rtm + SunMaskOffset);
        return map == null ? "none" : $"{map->ActualWidth}x{map->ActualHeight} format {map->TextureFormat}";
    }

    /// <summary>Debug: the cloud-shadow map's live size and format (expected 256×256 B8G8R8A8).</summary>
    private static string CloudMap()
    {
        var rtm = (byte*)RenderTargetManager.Instance();
        var map = rtm == null ? null : *(Texture**)(rtm + CloudShadowOffset);
        return map == null ? "none" : $"{map->ActualWidth}x{map->ActualHeight} format {map->TextureFormat}";
    }

    /// <summary>
    /// The game's directional light as its directional lighting used it (the same draw's g_LightParam, b2): [2] diffuse
    /// and [3] specular colour and [4] the distance fade into LuminaParams (<see cref="ParamBuffer.LightIndex"/>), for the
    /// sun glint and the water body's sun: they follow the weather and the time of day exactly as the game's own lighting
    /// of land does. No directional light draw: 0 (no direct sun). A failed read keeps the last values.
    /// Also the game's cloud shadow, as its directional lighting computes it (directionallighting ps2):
    /// uv = (M0·P, M1·P) / (M3·P) with M = g_CloudShadowMatrix (b4, view → map) and P the view position, on when
    /// g_LightParam[24].x > 0. Read from the last published frame's directional light draw (<see cref="DrawConstants"/>)
    /// and turned into world → map (M × that draw's own view, b1), so the frame's lag does not move the shadows as the
    /// camera turns. Into LuminaParams (<see cref="ParamBuffer.CloudIndex"/>); not found or off: LUMINA_CLOUD_ON.x 0.
    /// </summary>
    private void ReadDirectionalLight()
    {
        var on = false;
        var light = stackalloc System.Numerics.Vector4[LightParamVec4];
        var cloud = stackalloc System.Numerics.Vector4[4];
        var view = stackalloc System.Numerics.Vector4[3];
        var p = manager.Params;
        var draw = default(DrawConstants.Draw);
        bool found = constants.BeginFrame() && constants.Find(LightingFrom, LightingTo, 2, LightParamVec4, out draw);
        bool read = found && constants.Read(draw, 2, LightParamVec4, light) && float.IsFinite(
            light[2].X + light[2].Y + light[2].Z + light[3].X + light[3].Y + light[3].Z + light[4].X + light[4].Y + light[4].Z + light[4].W);
        if (!found)
        {
            for (var k = 0; k < 12; k++)
                p.Set(ParamBuffer.LightIndex + k, 0);
            lightState = "no directional light draw: no direct sun";
        }
        else if (read)
        {
            for (var r = 0; r < 3; r++)
            {
                var v = light[2 + r];
                p.Set(ParamBuffer.LightIndex + 4 * r, v.X);
                p.Set(ParamBuffer.LightIndex + 4 * r + 1, v.Y);
                p.Set(ParamBuffer.LightIndex + 4 * r + 2, v.Z);
                p.Set(ParamBuffer.LightIndex + 4 * r + 3, v.W);
            }
            lightState = FormattableString.Invariant(
                $"diffuse {light[2].X:0.###} {light[2].Y:0.###} {light[2].Z:0.###}; specular {light[3].X:0.###} {light[3].Y:0.###} {light[3].Z:0.###}; fade {light[4].X:0.####} {light[4].Y:0.####} {light[4].Z:0.###} {light[4].W:0.###}");
        }
        if (!found)
            cloudState = "no directional light draw";
        else if (!read || !(light[24].X > 0))
            cloudState = "off (g_LightParam[24].x <= 0)";
        else if (!constants.Read(draw, 4, 4, cloud) || !constants.Read(draw, 1, 3, view))
            cloudState = "no g_CloudShadowMatrix";
        else
        {
            Span<int> rows = [0, 1, 3];
            var finite = true;
            for (var r = 0; r < 3; r++)
            {
                var m = cloud[rows[r]];
                // row of M × V, V = (view rows 0..2; 0 0 0 1)
                var w = m.X * view[0] + m.Y * view[1] + m.Z * view[2] + new System.Numerics.Vector4(0, 0, 0, m.W);
                finite &= float.IsFinite(w.X + w.Y + w.Z + w.W);
                p.Set(ParamBuffer.CloudIndex + 4 * r, w.X);
                p.Set(ParamBuffer.CloudIndex + 4 * r + 1, w.Y);
                p.Set(ParamBuffer.CloudIndex + 4 * r + 2, w.Z);
                p.Set(ParamBuffer.CloudIndex + 4 * r + 3, w.W);
            }
            on = finite;
            cloudState = finite ? "on" : "not finite";
        }
        manager.Params.Set(ParamBuffer.CloudIndex + 12, on ? 1 : 0);
    }
    private readonly double[] partUpdateMs = new double[4];

    // the same timings for /perf while it is on (its peak list shows the longest single frame of each)
    private string[]? partTimingNames;

    /// <summary>Smooths a timed block's main-thread cost into <paramref name="ms"/> and reports it to /perf while on.</summary>
    private void Time(ref double ms, long start, string name)
    {
        var now = (System.Diagnostics.Stopwatch.GetTimestamp() - start) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        ms = ms == 0 ? now : ms * 0.98 + now * 0.02;
        if (manager.Profiler.Enabled)
            manager.Profiler.CpuAdd(name, now);
    }

    public override void ShadersChanged()
    {
        surface.Recompile();
        gbuffer.Recompile();
        foreach (var p in parts)
        {
            try
            {
                p.ShadersChanged();
            }
            catch (Exception e)
            {
                log.Error(e, $"water: {p.Name} recompile failed");
            }
        }
    }

    public override void Record(nint context)
    {
        RecordSurface(context);
        foreach (var p in parts)
        {
            if (!p.Enabled)
                continue;
            try
            {
                p.Record(context);
            }
            catch (Exception e)
            {
                log.Error(e, $"water: {p.Name} recording failed; switched off");
                faulted.Add(p);
                p.Stop();
            }
        }
    }

    private void RecordSurface(nint context)
    {
        manager.Params.PushBind(context, BindKey);
        manager.Params.PushUnbind(context, UnbindKey);
        var rtm = (byte*)RenderTargetManager.Instance();
        var mask = rtm == null ? null : *(Texture**)(rtm + SunMaskOffset);
        if (mask == null)
            return;
        var cloud = *(Texture**)(rtm + CloudShadowOffset);
        RenderHook.PushCallback(context, BindKey, &OnCommand, new Arg { SunMask = (nint)mask, CloudShadow = (nint)cloud });
        RenderHook.PushCallback(context, UnbindKey, &OnCommand, new Arg());
    }

    [System.Runtime.InteropServices.UnmanagedCallersOnly]
    private static void OnCommand(void* argument)
    {
        try
        {
            OnCommandBody(argument);
        }
        catch (Exception e)
        {
            WaterGuard.Fault("water OnCommand", e);
        }
    }

    private static void OnCommandBody(void* argument)
    {
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        var mask = (Texture*)((Arg*)argument)->SunMask;
        var view = mask == null ? 0 : (nint)mask->D3D11ShaderResourceView;
        ((delegate* unmanaged<nint, uint, uint, nint*, void>)(*(nint**)ctx)[8])(ctx, TextureSlots.SunMask, 1, &view); // PSSetShaderResources
        var cloud = (Texture*)((Arg*)argument)->CloudShadow;
        view = cloud == null ? 0 : (nint)cloud->D3D11ShaderResourceView;
        ((delegate* unmanaged<nint, uint, uint, nint*, void>)(*(nint**)ctx)[8])(ctx, TextureSlots.CloudShadow, 1, &view);
    }

    public override void Dispose()
    {
        for (var i = parts.Length - 1; i >= 0; i--)
        {
            try
            {
                parts[i].Dispose();
            }
            catch (Exception e)
            {
                log.Error(e, $"water: {parts[i].Name} dispose failed");
            }
        }
        gbuffer.Dispose();
        surface.Dispose();
    }
}
