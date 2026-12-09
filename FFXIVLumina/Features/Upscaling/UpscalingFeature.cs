using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using System.Runtime.InteropServices;
using Dalamud.Bindings.ImGui;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.PostEffect;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Native;

namespace FFXIVLumina.Features.Upscaling;

/// <summary>
/// Fixed upscaler quality modes for the upscaler chosen in the game's settings (FSR or DLSS), instead of the game's
/// frame-time driven dynamic resolution. With FSR, FSR 4 replaces the game's FSR 1 (FSR 3.1 on GPUs
/// without FSR 4; <see cref="FsrUpscaler"/>), at the same render scale and sharpening. Nothing here is saved to the game's configuration: the fields below are held
/// in memory every frame while on, and given back when switched off (unless the game changed them in the meantime).
///
/// How the game drives them (game build 2026.11.25; the code finds every address by signature, the addresses below
/// are that build's):
/// - GraphicsConfig+0x54 = upscaler (1 FSR 1, 2 DLSS); +0x4C = 3D resolution scale; +0x44 dynamic resolution option;
///   +0x45 "dynamic allowed in this scene" (written from a scene flag at 0x1417CB614, cleared and saved around
///   0x1400EBA2E); +0x55 DLSS quality selector, no config option, set to 4 (Balanced) on every upscaler change.
/// - Dlss::UpdateSettings (0x1403758A0, every frame from the PEM update 0x14035F6BC) maps +0x55 to an NGX quality only
///   when +0x45 is set; otherwise it asks NGX for DLAA. So in scenes without +0x45 DLSS runs as DLAA at full size, and
///   elsewhere as Balanced with the render height moved by frame time between NGX's min and max (UpdateRenderHeight
///   0x1402DA6D0 steps RTM+0x702 by 9/18 px inside [RTM+0x706, RTM+0x704]).
/// - FSR: RTM+0x71C follows GraphicsConfig+0x4C (0x1402DAC27, which also triggers the resize that recomputes the range),
///   and the FSR 1 pass runs while it is below 1 (0x1402DACAC). Max height = display × scale, min = 2/3 of it
///   (SetupRenderHeightRange 0x1402DB7D0); the height only moves while +0x44 and +0x45 are set.
/// - DLSS preset: the feature creation (0x140375FE9) sets DLSS.Hint.Render.Preset.{DLAA,Quality,Balanced,Performance,
///   UltraPerformance} all to Requested+0x24, and UpdateSettings writes that as the constant 3 (preset C) at 0x140375A84.
/// </summary>
internal sealed unsafe partial class UpscalingFeature(IPluginLog log) : Feature
{
    /// <summary>Custom renders at <see cref="CustomScale"/> × the output size with FSR; at 1 that is Lumina's FSR as
    /// anti-aliasing (FSR 1 then does nothing). DLSS only has fixed modes, so Custom picks the nearest one (DLAA at 1).</summary>
    public enum QualityMode { Quality, Balanced, Performance, UltraPerformance, Custom }

    /// <summary>NVSDK_NGX_DLSS_Hint_Render_Preset values; Game = leave the game's constant (C).</summary>
    public enum DlssPreset : uint { Game = uint.MaxValue, Default = 0, J = 10, K = 11, L = 12, M = 13 }

    public override string Id => "upscaling";
    public override string Title => "Upscaling";
    // Fixed quality mode for the upscaler picked in the game's settings (DLSS or FSR): Quality, Balanced, Performance,
    // Ultra Performance or a custom render scale, instead of the game's dynamic resolution. Nothing is saved to
    // the game's settings; off gives the game's values back.
    public override string Summary => "Locks the upscaler to a fixed quality mode.";

    /// <summary>The mode held while on (setting "mode").</summary>
    public QualityMode Mode { get; set; } = QualityMode.Quality;

    /// <summary>The render scale of <see cref="QualityMode.Custom"/> (setting "customScale"), kept within 0.5 to 1:
    /// the game crashes rendering at 0.</summary>
    public float CustomScale
    {
        get => customScale;
        set => customScale = float.IsFinite(value) ? Math.Clamp(value, MinCustomScale, 1) : 1;
    }

    private float customScale = 1;

    /// <summary>The DLSS model preset requested from NGX; takes effect when the game recreates its DLSS feature.</summary>
    public DlssPreset Preset { get; set; } = DlssPreset.Game;

    /// <summary>
    /// FSR 1 RCAS sharpening in stops (0 = sharpest, higher = softer); null = the game's. The game always runs RCAS
    /// (GraphicsConfig+0x60 = 1) at a fixed 0.25 (+0x5C) with no option for it; the pass at 0x140372D38 reads both
    /// and uploads exp2(-sharpness).
    /// </summary>
    public float? FsrSharpness { get; set; }

    // DLSS: GraphicsConfig+0x55 value and NGX PerfQualityValue per mode (the switch at 0x140375904; 1 / 5 = DLAA).
    // The last entry is DLAA, which Custom uses at scale 1.
    private static readonly byte[] DlssSelector = [3, 4, 5, 6, 1];
    private static readonly int[] NgxMode = [2, 1, 0, 3, NgxDlaa];
    // FSR: the render scale of each fixed mode (AMD's ratios 1.5, 1.7, 2.0, 3.0).
    private static readonly float[] FsrScale = [1 / 1.5f, 1 / 1.7f, 0.5f, 1 / 3f];
    private const float MinCustomScale = 0.5f;

    private float RenderScale => Mode == QualityMode.Custom ? CustomScale : FsrScale[(int)Mode];

    private const byte UpscalerFsr = 1;
    private const byte UpscalerDlss = 2;
    private const int NgxDlaa = 5;

    // ---- held fields ----

    private readonly Held<byte> dlssSelector = new();
    private readonly Held<bool> dynamicActive = new();
    private readonly Held<ushort> heightTarget = new(), heightMax = new(), heightMin = new();
    private readonly Held<float> rezoScale = new();
    private readonly Held<byte> dynamicEnable = new();
    private readonly Held<float> fsrSharpness = new();

    private FsrUpscaler fsr = null!;
    private nint presetPatch;
    private uint presetOriginal;
    private string? reason = "off";   // null: FSR, described by FsrStatus when asked (no string per frame)

    protected override string? OnEnable()
    {
        if (GraphicsConfig.Instance() == null || RenderTargetManager.Instance() == null || Device.Instance() == null)
            return "the renderer is not up yet";
        FindPresetPatch();
        reason = "starting";
        return null;
    }

    protected override void OnDisable()
    {
        fsr.Stop();
        ReleaseDlss();
        ReleaseFsr();
        WritePreset(presetOriginal);
        reason = "off";
    }

    public override void Dispose()
    {
        if (Enabled)
            OnDisable();
        fsr.Dispose();
    }

    protected override void Setup() =>
        fsr = new FsrUpscaler(Host, Log, AddShaders<FsrUpscaler.PackShader>(FsrUpscaler.ShaderFile, FsrUpscaler.BuildPack));

    public override void BeforeMainView() => fsr.BeforeMainView();

    public override void Record(nint context)
    {
        var gc = GraphicsConfig.Instance();
        if (gc == null || gc->GraphicsRezoUpscaleType != UpscalerFsr)
        {
            fsr.Stop();
            return;
        }
        // the game's FSR 1 RCAS settings (held by ApplyFsr when set here): stops, 0 = sharpest; FFX sharpness = 1 − stops / 2
        var g = (byte*)gc;
        fsr.Record(context, g[KernelOffsets.GameConfigFsrSharpen] != 0,
            Math.Clamp(1 - *(float*)(g + KernelOffsets.GameConfigFsrSharpness) / 2, 0, 1));
    }

    public override void Update()
    {
        fsr.Update();
        if (!Enabled)
            return;
        var gc = GraphicsConfig.Instance();
        var rtm = RenderTargetManager.Instance();
        var device = Device.Instance();
        if (gc == null || rtm == null || device == null || device->Height == 0)
        {
            reason = "no renderer";
            return;
        }
        switch (gc->GraphicsRezoUpscaleType)
        {
            case UpscalerDlss:
                ReleaseFsr();
                ApplyDlss(gc, rtm, device);
                break;
            case UpscalerFsr:
                ReleaseDlss();
                ApplyFsr(gc);
                break;
            default:
                ReleaseDlss();
                ReleaseFsr();
                reason = $"unknown upscaler {gc->GraphicsRezoUpscaleType}";
                break;
        }
    }

    private void ApplyDlss(GraphicsConfig* gc, RenderTargetManager* rtm, Device* device)
    {
        var dlss = PostEffectManager.Instance() is var pem && pem != null ? pem->Dlss : null;
        if (dlss == null || !device->IsDlssSupported)
        {
            ReleaseDlss();
            reason = "DLSS selected but not available";
            return;
        }
        var mode = Mode == QualityMode.Custom ? NearestDlssMode(CustomScale) : Mode;
        var ngx = NgxMode[(int)mode];
        // An unsupported mode makes UpdateSettings fail, and the game then switches the upscaler to FSR
        // (0x14035F6E4 writes +0x54 = 1, +0x55 = 4).
        if ((dlss->QualityModes[ngx].Flags & Dlss.QualityModeFlags.Supported) == 0)
        {
            ReleaseDlss();
            reason = $"DLSS {DlssLabel(mode)} not supported by NGX";
            return;
        }
        dlssSelector.Hold((byte*)&gc->DlssQuality, DlssSelector[(int)mode]);
        dynamicActive.Hold(&gc->DynamicRezoActive, true);

        // NGX's own optimal height for the mode (cached per mode for the queried output size), else the mode's ratio
        var height = (ushort)MathF.Round(device->Height * DlssRatio(mode));
        if (dlss->QueriedOutputHeight == device->Height && NgxSettings(dlss, ngx) is { } s && s.OptimalHeight > 0)
            height = (ushort)s.OptimalHeight;
        // min = max = target: the frame-time stepping (0x1402DA6D0) is clamped into an empty range
        heightMax.Hold(&rtm->MaxRenderHeight, height);
        heightMin.Hold(&rtm->MinRenderHeight, height);
        heightTarget.Hold(&rtm->RenderHeight, height);

        WritePreset(Preset == DlssPreset.Game ? presetOriginal : (uint)Preset);
        reason = $"DLSS {DlssLabel(mode)}, {Resolutions(rtm, device)}";
    }

    private void ApplyFsr(GraphicsConfig* gc)
    {
        // The game's own 3D-resolution-scale path: RTM+0x71C follows +0x4C and the range is recomputed natively.
        rezoScale.Hold(&gc->GraphicsRezoScale, RenderScale);
        dynamicEnable.Hold(&gc->DynamicRezoEnable, 0);
        if (FsrSharpness is { } sharpness)
            fsrSharpness.Hold((float*)((byte*)gc + KernelOffsets.GameConfigFsrSharpness), Math.Clamp(sharpness, 0, 2));
        else
            fsrSharpness.Release();
        reason = null;
    }

    private void ReleaseDlss()
    {
        var wasHeld = heightMax.Active;
        dlssSelector.Release();
        dynamicActive.Release();
        heightTarget.Release();
        heightMax.Release();
        heightMin.Release();
        WritePreset(presetOriginal);
        if (wasHeld)
            RestoreDlssRange();
    }

    private void ReleaseFsr()
    {
        rezoScale.Release();
        dynamicEnable.Release();
        fsrSharpness.Release();
    }

    /// <summary>
    /// The range the game itself would set for its own mode now (SetupRenderHeightRange takes NGX's min/max of the
    /// mode UpdateSettings picks), so a resize while on does not leave the forced mode's range behind.
    /// </summary>
    private static void RestoreDlssRange()
    {
        var gc = GraphicsConfig.Instance();
        var rtm = RenderTargetManager.Instance();
        var device = Device.Instance();
        var pem = PostEffectManager.Instance();
        if (gc == null || rtm == null || device == null || pem == null || pem->Dlss == null
            || gc->GraphicsRezoUpscaleType != UpscalerDlss || pem->Dlss->QueriedOutputHeight != device->Height)
            return;
        var ngx = gc->DynamicRezoActive ? GameNgxMode((byte)gc->DlssQuality, device) : NgxDlaa;
        if (NgxSettings(pem->Dlss, ngx) is not { MaxHeight: > 0 } s)
            return;
        rtm->MaxRenderHeight = (ushort)s.MaxHeight;
        rtm->MinRenderHeight = (ushort)s.MinHeight;
        rtm->RenderHeight = (ushort)s.MaxHeight;
    }

    /// <summary>The game's selector → NGX mode, as UpdateSettings does it (0x140375904; 0 = by output pixels).</summary>
    private static int GameNgxMode(byte selector, Device* device)
    {
        var pixels = (long)device->Width * device->Height;
        return selector switch
        {
            0 => pixels < 1920 * 1080 ? NgxDlaa : pixels <= 2560 * 1440 ? 2 : pixels <= 3840 * 2160 ? 0 : 3,
            1 => NgxDlaa,
            2 => 4,
            3 => 2,
            4 => 1,
            5 => 0,
            6 => 3,
            _ => NgxDlaa,
        };
    }

    /// <summary>NGX's render ratio of a mode; Custom stands for DLAA here.</summary>
    private static float DlssRatio(QualityMode mode) => mode switch
    {
        QualityMode.Quality => 2 / 3f,
        QualityMode.Balanced => 0.58f,
        QualityMode.Performance => 0.5f,
        QualityMode.Custom => 1,
        _ => 1 / 3f,
    };

    private static QualityMode NearestDlssMode(float scale) =>
        Enum.GetValues<QualityMode>().MinBy(m => MathF.Abs(DlssRatio(m) - scale));

    private static string DlssLabel(QualityMode mode) => mode == QualityMode.Custom ? "DLAA" : Label(mode);

    private static Dlss.RenderSettings? NgxSettings(Dlss* dlss, int ngx)
    {
        Dlss.RenderSettings* s = null;
        return dlss->RenderSettingsByMode.TryGetValuePointer(ngx, out s) && s != null ? *s : null;
    }

    // ---- DLSS preset (code patch of one immediate) ----

    private void FindPresetPatch()
    {
        if (presetPatch != 0)
            return;
        try
        {
            var at = Plugin.SigScanner.ScanText(KernelOffsets.Signatures.DlssPreset) + KernelOffsets.DlssPresetImmediate;
            var value = *(uint*)at;
            // only the constant the game ships (3 = C); anything else means the code is not what was analysed, or
            // a previous load left it patched
            if (value != 3)
            {
                log.Warning($"[upscaling] preset constant at {at:X} is {value}, expected 3; preset override disabled");
                return;
            }
            presetPatch = at;
            presetOriginal = value;
        }
        catch (Exception e)
        {
            log.Warning($"[upscaling] DLSS preset site not found ({e.Message}); preset override disabled");
        }
    }

    private void WritePreset(uint value)
    {
        if (presetPatch == 0 || *(uint*)presetPatch == value)
            return;
        if (!VirtualProtect(presetPatch, 4, PageExecuteReadWrite, out var old))
            return;
        *(uint*)presetPatch = value;
        VirtualProtect(presetPatch, 4, old, out _);
        FlushInstructionCache(GetCurrentProcess(), presetPatch, 4);
    }

    private const uint PageExecuteReadWrite = 0x40;

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool VirtualProtect(nint address, nint size, uint protect, out uint old);

    [LibraryImport("kernel32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool FlushInstructionCache(nint process, nint address, nint size);

    [LibraryImport("kernel32.dll")]
    private static partial nint GetCurrentProcess();

    // ---- settings (saved by the manager, set from the window and the bridge) ----

    private const string ModeSetting = "mode", ScaleSetting = "customScale", PresetSetting = "preset", SharpnessSetting = "fsrSharpness";

    public override IReadOnlyDictionary<string, string>? Settings => new Dictionary<string, string>
    {
        [ModeSetting] = Mode.ToString(),
        [ScaleSetting] = CustomScale.ToString("0.##", CultureInfo.InvariantCulture),
        [PresetSetting] = Preset.ToString(),
        [SharpnessSetting] = FsrSharpness is { } v ? v.ToString("0.##", CultureInfo.InvariantCulture) : "game",
    };

    public override string? SetSetting(string name, string value)
    {
        switch (name)
        {
            case ModeSetting when Enum.TryParse<QualityMode>(value, true, out var mode):
                Mode = mode;
                return null;
            case ModeSetting when value.Equals("NativeAA", StringComparison.OrdinalIgnoreCase):   // the old name
                Mode = QualityMode.Custom;
                CustomScale = 1;
                return null;
            case ModeSetting:
                return $"mode: {string.Join(", ", Enum.GetNames<QualityMode>())}";
            case ScaleSetting when float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out var scale):
                CustomScale = scale;
                return null;
            case ScaleSetting:
                return "customScale: 0.5 to 1";
            case PresetSetting when Enum.TryParse<DlssPreset>(value, true, out var preset) && Enum.IsDefined(preset):
                Preset = preset;
                return null;
            case PresetSetting:
                return $"preset: {string.Join(", ", Enum.GetNames<DlssPreset>())}";
            case SharpnessSetting when value.Equals("game", StringComparison.OrdinalIgnoreCase):
                FsrSharpness = null;
                return null;
            case SharpnessSetting when float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out var v)
                                       && float.IsFinite(v):
                FsrSharpness = Math.Clamp(v, 0, 2);
                return null;
            case SharpnessSetting:
                return "fsrSharpness: game, or 0 (sharpest) to 2 stops";
            default:
                return $"{Id} has no setting {name}";
        }
    }

    public override void DrawSettings(Action<string, string> set)
    {
        Combo("Mode", Mode, v => set(ModeSetting, v), Label);
        if (Mode == QualityMode.Custom)
        {
            var scale = CustomScale;
            ImGui.SetNextItemWidth(220);
            if (ImGui.SliderFloat("Render scale", ref scale, MinCustomScale, 1, "%.2fx", ImGuiSliderFlags.AlwaysClamp))
                CustomScale = scale;   // live while dragging or typing; saved once on release
            if (ImGui.IsItemDeactivatedAfterEdit())
                set(ScaleSetting, scale.ToString("0.##", CultureInfo.InvariantCulture));
            if (ImGui.IsItemHovered())
                ImGui.SetTooltip("How much of the output resolution the game renders. 1x is anti-aliasing only; DLSS uses its nearest mode.");
        }
        Combo("DLSS preset", Preset, v => set(PresetSetting, v));
        if (ImGui.IsItemHovered())
            ImGui.SetTooltip("Picks the DLSS model.");   // requested from NGX; Game = the game's preset C; takes effect when the game recreates DLSS
        var game = FsrSharpness == null;
        if (ImGui.Button(game ? " " : "↺", new System.Numerics.Vector2(22, 0)) && !game)
            set(SharpnessSetting, "game");
        if (ImGui.IsItemHovered() && !game)
            ImGui.SetTooltip("Resets to the game's sharpening.");   // 0.25
        ImGui.SameLine();
        var sharpness = FsrSharpness ?? 0.25f;
        ImGui.SetNextItemWidth(220);
        if (ImGui.SliderFloat("FSR sharpening", ref sharpness, 0, 2, game ? "game (%.2f)" : "%.2f stops", ImGuiSliderFlags.AlwaysClamp))
            FsrSharpness = sharpness;   // live while dragging; saved once on release
        if (ImGui.IsItemDeactivatedAfterEdit())
            set(SharpnessSetting, sharpness.ToString("0.##", CultureInfo.InvariantCulture));
        if (ImGui.IsItemHovered())
            ImGui.SetTooltip("Changes how sharp FSR makes the image.");   // FSR 1 RCAS stops: 0 = sharpest, higher = softer
    }

    private static void Combo<T>(string label, T current, Action<string> set, Func<T, string>? name = null) where T : struct, Enum
    {
        name ??= v => v.ToString();
        ImGui.SetNextItemWidth(220);
        if (!ImGui.BeginCombo(label, name(current)))
            return;
        foreach (var v in Enum.GetValues<T>())
            if (ImGui.Selectable(name(v), v.Equals(current)))
                set(v.ToString());
        ImGui.EndCombo();
    }

    // ---- state ----

    public override string Status => !Enabled ? "off" : reason ?? FsrStatus();

    private string FsrStatus() =>
        FormattableString.Invariant($"{(fsr.Running ? $"FSR {Native.FidelityFx.Version}" : "FSR 1")} {Label(Mode)}, ")
        + Resolutions(RenderTargetManager.Instance(), Device.Instance())
        + (fsr.Running ? "" : $" (Lumina FSR: {fsr.Status})");

    /// <summary>"688x288 to 3440x1440": what the game renders now and the output it is upscaled to.</summary>
    private static string Resolutions(RenderTargetManager* rtm, Device* device) =>
        rtm == null || device == null
            ? "no renderer"
            : $"{rtm->Resolution_Width}x{rtm->Resolution_Height} to {device->Width}x{device->Height}";

    /// <summary>The name the window shows for a mode: plain words, not the enum's code name.</summary>
    private static string Label(QualityMode mode) => mode switch
    {
        QualityMode.UltraPerformance => "Ultra performance",
        QualityMode.Custom => "Custom",
        _ => mode.ToString(),
    };

    public override object? DebugState
    {
        get
        {
            var gc = GraphicsConfig.Instance();
            var rtm = RenderTargetManager.Instance();
            var device = Device.Instance();
            var pem = PostEffectManager.Instance();
            var dlss = pem == null ? null : pem->Dlss;
            if (gc == null || rtm == null || device == null)
                return new { error = "renderer not up" };
            var g = (byte*)gc;
            return new
            {
                state = Status,
                mode = Mode.ToString(),
                customScale = CustomScale,
                preset = Preset.ToString(),
                upscaler = gc->GraphicsRezoUpscaleType switch { UpscalerFsr => "FSR 1", UpscalerDlss => "DLSS", var v => v.ToString() },
                output = $"{device->Width}x{device->Height}",
                render = $"{rtm->Resolution_Width}x{rtm->Resolution_Height}",
                heights = new
                {
                    current = *(ushort*)((byte*)rtm + KernelOffsets.RenderTargets.CurrentHeight), target = rtm->RenderHeight,
                    max = rtm->MaxRenderHeight, min = rtm->MinRenderHeight, upscalerScale = rtm->UpscalerRenderScale,
                },
                graphicsConfig = new
                {
                    rezoScale = gc->GraphicsRezoScale, dynamicEnable = gc->DynamicRezoEnable,
                    dynamicActive = gc->DynamicRezoActive, dynamicThreshold = gc->DynamicRezoThreshold,
                    dlssSelector = (byte)gc->DlssQuality, antiAliasing = gc->AntiAliasing,
                    fsrSharpen = g[KernelOffsets.GameConfigFsrSharpen], fsrSharpness = *(float*)(g + KernelOffsets.GameConfigFsrSharpness), jitter = gc->JitterMultiplier,
                },
                held = new
                {
                    dlssSelector = dlssSelector.Describe(), dynamicActive = dynamicActive.Describe(),
                    heightTarget = heightTarget.Describe(), heightMax = heightMax.Describe(), heightMin = heightMin.Describe(),
                    rezoScale = rezoScale.Describe(), dynamicEnable = dynamicEnable.Describe(),
                    fsrSharpness = fsrSharpness.Describe(),
                },
                fsr = fsr.DebugState,
                dlss = dlss == null ? null : DescribeDlss(dlss, device),
                presetPatch = presetPatch == 0 ? "not found" : $"{Native.ModuleInfo.Rva(presetPatch)} = {*(uint*)presetPatch} (game {presetOriginal})",
                modules = NgxModules(),
            };
        }
    }

    private static object DescribeDlss(Dlss* dlss, Device* device)
    {
        object Describe(Dlss.Settings* s)
        {
            var preset = *(uint*)((byte*)s + KernelOffsets.DlssRequestedPreset);
            return new
            {
                ngxMode = s->Mode, preset, output = $"{s->OutputWidth}x{s->OutputHeight}",
                optimal = $"{s->OptimalWidth}x{s->OptimalHeight}", min = $"{s->MinWidth}x{s->MinHeight}",
                max = $"{s->MaxWidth}x{s->MaxHeight}",
            };
        }
        var modes = Enumerable.Range(0, 6).Select(i =>
        {
            var q = dlss->QualityModes[i];
            var s = NgxSettings(dlss, i);
            return new
            {
                ngxMode = i, flags = q.Flags.ToString(),
                optimal = s == null ? null : $"{s.Value.OptimalWidth}x{s.Value.OptimalHeight}",
                min = s == null ? null : $"{s.Value.MinWidth}x{s.Value.MinHeight}",
                max = s == null ? null : $"{s.Value.MaxWidth}x{s.Value.MaxHeight}",
            };
        }).ToList();
        return new
        {
            supported = device->IsDlssSupported,
            queried = $"{dlss->QueriedOutputWidth}x{dlss->QueriedOutputHeight}",
            requested = Describe(&dlss->Requested),
            applied = Describe(&dlss->Applied),
            flags = $"0x{(byte)dlss->Flags:X2}",
            feature = dlss->NgxFeature != null,
            modes,
        };
    }

    /// <summary>NGX/DLSS/Streamline/FidelityFX modules loaded in the game (path and file version).</summary>
    private static object NgxModules()
    {
        try
        {
            return Process.GetCurrentProcess().Modules.Cast<ProcessModule>()
                .Where(m => m.ModuleName.Contains("ngx", StringComparison.OrdinalIgnoreCase)
                            || m.ModuleName.StartsWith("sl.", StringComparison.OrdinalIgnoreCase)
                            || m.ModuleName.Contains("fidelityfx", StringComparison.OrdinalIgnoreCase)
                            || m.FileName.Contains(@"\NGX\models\", StringComparison.OrdinalIgnoreCase))
                .Select(m => $"{m.FileName} {m.FileVersionInfo.FileVersion}").ToList();
        }
        catch (Exception e)
        {
            return e.Message;
        }
    }

    /// <summary>
    /// A game field held at a value every frame. Remembers the game's own value: what was there before the first
    /// write, or what the game wrote since our last write. Release puts that back unless the game changed it since.
    /// </summary>
    private sealed class Held<T> where T : unmanaged, IEquatable<T>
    {
        private T* address;
        private T game, written;

        public bool Active { get; private set; }

        public void Hold(T* at, T value)
        {
            if (Active && at != address)
                Active = false;
            if (!Active || !(*at).Equals(written))
                game = *at;
            address = at;
            *at = value;
            written = value;
            Active = true;
        }

        public void Release()
        {
            if (Active && (*address).Equals(written))
                *address = game;
            Active = false;
        }

        public string Describe() => Active ? $"{written} (game {game})" : "-";
    }
}
