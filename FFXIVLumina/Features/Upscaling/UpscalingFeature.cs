using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using Dalamud.Bindings.ImGui;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.PostEffect;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;

namespace FFXIVLumina.Features.Upscaling;

/// <summary>
/// Controls FFXIV's upscaler in memory without touching the game's saved configuration:
/// - Locks DLSS or FSR to a fixed quality mode instead of frame-time dynamic resolution.
/// - Replaces FSR 1 with FSR 3.1 / FSR 4 via <see cref="FsrUpscaler"/>.
/// - Skips pre-upscale edge smoothing (CMAA2/TSCMAA) and aligns projection jitter for DLSS.
/// - Restores all modified game fields when disabled or unloaded.
/// </summary>
internal sealed unsafe partial class UpscalingFeature(IPluginLog log) : Feature
{
    public enum UpscalerChoice { Game, Fsr, Dlss }

    public enum QualityMode { Native, Quality, Balanced, Performance, UltraPerformance, Custom }

    /// <summary>DLSS model family. Each resolves to the NVIDIA preset matched to the active mode and DLL version.</summary>
    public enum DlssModel { Game, Cnn, Transformer }

    /// <summary>FSR provider choice when the AMD driver offers FSR 4.</summary>
    public enum FsrVersionChoice { Fsr4, Fsr3 }

    public override string Id => "upscaling";
    public override string Title => "Upscaling";
    public override string Summary => "Controls the upscaler, fixed quality modes, DLSS model, and FSR 3.1/4 replacement.";

    public UpscalerChoice Upscaler
    {
        get => upscaler;
        set
        {
            if (upscaler == value)
                return;
            upscaler = value;
            dlssRejected = false;
        }
    }

    public QualityMode Mode
    {
        get => mode;
        set
        {
            if (mode == value)
                return;
            mode = value;
            dlssRejected = false;
        }
    }

    public float CustomScale
    {
        get => customScale;
        set => customScale = float.IsFinite(value) ? Math.Clamp(value, MinCustomScale, 1) : 1;
    }

    public DlssModel Model
    {
        get => model;
        set
        {
            if (model == value)
                return;
            model = value;
            dlssRejected = false;
        }
    }

    public FsrVersionChoice FsrVersion { get; set; } = FsrVersionChoice.Fsr4;

    /// <summary>FSR sharpening in stops (0 = sharpest, 2 = softest); null keeps the game's default (0.25).</summary>
    public float? FsrSharpness { get; set; }

    private UpscalerChoice upscaler = UpscalerChoice.Game;
    private QualityMode mode = QualityMode.Quality;
    private DlssModel model = DlssModel.Game;
    private float customScale = 1;

    // DLSS mode mapping: game GraphicsConfig.DlssQuality selector and NGX PerfQualityValue
    private static readonly byte[] DlssSelector = [1, 3, 4, 5, 6];
    private static readonly int[] NgxMode = [NgxDlaa, 2, 1, 0, 3];
    // Standard AMD FSR ratios (1.0x native AA, 1.5x, 1.7x, 2.0x, 3.0x)
    private static readonly float[] FsrScale = [1f, 1 / 1.5f, 1 / 1.7f, 0.5f, 1 / 3f];
    private const float MinCustomScale = 0.5f;

    private const byte UpscalerFsr = 1;
    private const byte UpscalerDlss = 2;
    private const int NgxDlaa = 5;
    private const uint UpscalerDirtyMask = 0x0A; // GraphicsConfig+0x08 dirty bits set on upscaler switch
    // NVSDK_NGX_DLSS_Hint_Render_Preset values
    private const uint PresetC = 3, PresetE = 5, PresetF = 6, PresetJ = 10, PresetK = 11, PresetL = 12, PresetM = 13;

    private float RenderScale => Mode == QualityMode.Custom ? CustomScale : FsrScale[(int)Mode];
    private QualityMode EffectiveDlssMode => Mode == QualityMode.Custom ? QualityMode.Quality : Mode;

    // Game fields held in memory every frame while active and restored on disable
    private readonly Held<byte> upscalerType = new();
    private readonly Held<byte> dlssSelector = new();
    private readonly Held<bool> dynamicActive = new();
    private readonly Held<byte> dynamicStep = new();
    private readonly Held<ushort> heightTarget = new();
    private readonly Held<float> jitterMultiplier = new();
    private readonly Held<float> rezoScale = new();
    private readonly Held<byte> dynamicEnable = new();
    private readonly Held<float> fsrSharpness = new();

    private FsrUpscaler fsr = null!;
    private nint presetPatch;
    private uint presetOriginal;
    private Version? dlssVersion;
    private bool dlssVersionFromLoadedModule, dlssDiskChecked;
    private string? reason = "off";
    private bool dlssActive;
    private bool dlssRejected; // prevents retrying DLSS every frame if NGX bounces the game back to FSR

    protected override void Setup() =>
        fsr = new FsrUpscaler(Host, Log, AddShaders<FsrUpscaler.PackShader>(FsrUpscaler.ShaderFile, FsrUpscaler.BuildPack));

    protected override string? OnEnable()
    {
        if (GraphicsConfig.Instance() == null || RenderTargetManager.Instance() == null || Device.Instance() == null)
            return "the renderer is not up yet";
        FindPresetPatch();
        dlssRejected = false;
        reason = "starting";
        return null;
    }

    protected override void OnDisable()
    {
        fsr.Stop();
        ReleaseDlss();
        ReleaseFsr();
        ReleaseUpscaler(GraphicsConfig.Instance());
        WritePreset(presetOriginal);
        dlssRejected = false;
        reason = "off";
    }

    public override void Dispose()
    {
        if (Enabled)
            OnDisable();
        fsr.Dispose();
    }

    // ---- per-frame update and command-list recording ----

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

        // Apply the user's upscaler override (FSR or DLSS) if requested, or follow the game's setting
        if (!ApplyUpscalerChoice(gc, device))
            return;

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

    public override void Record(nint context)
    {
        var gc = GraphicsConfig.Instance();
        if (gc == null)
        {
            fsr.Stop();
            return;
        }
        if (gc->GraphicsRezoUpscaleType == UpscalerDlss)
        {
            fsr.Stop();
            if (dlssActive)
                SkipPreDlssAa((Context*)context);
            return;
        }
        if (gc->GraphicsRezoUpscaleType != UpscalerFsr)
        {
            fsr.Stop();
            return;
        }
        // Convert the game's RCAS stops (0 = sharpest, 2 = softest) to FFX sharpness (0..1)
        var g = (byte*)gc;
        var sharpen = g[KernelOffsets.GameConfigFsrSharpen] != 0;
        var sharpness = Math.Clamp(1 - *(float*)(g + KernelOffsets.GameConfigFsrSharpness) / 2, 0, 1);
        fsr.PreferFsr3 = FsrVersion == FsrVersionChoice.Fsr3;
        fsr.Record(context, sharpen, sharpness);
    }

    /// <summary>
    /// Holds GraphicsConfig.GraphicsRezoUpscaleType when the user explicitly selects FSR or DLSS.
    /// Returns false if DLSS was rejected by NGX so we stop retrying until the user changes settings.
    /// </summary>
    private bool ApplyUpscalerChoice(GraphicsConfig* gc, Device* device)
    {
        var want = Upscaler switch
        {
            UpscalerChoice.Fsr => UpscalerFsr,
            UpscalerChoice.Dlss when device->IsDlssSupported => UpscalerDlss,
            _ => (byte)0,
        };

        if (want == 0)
        {
            ReleaseUpscaler(gc);
            return true;
        }

        // If we held DLSS last frame and the game bounced it back to FSR, NGX rejected this mode/preset
        if (want == UpscalerDlss && upscalerType.Active && upscalerType.WrittenValue == UpscalerDlss
            && gc->GraphicsRezoUpscaleType != UpscalerDlss)
            dlssRejected = true;

        if (dlssRejected && want == UpscalerDlss)
        {
            ReleaseDlss();
            ReleaseUpscaler(gc);
            reason = $"DLSS failed to start for {Label(EffectiveDlssMode, dlss: true)} ({Model})";
            return false;
        }

        var before = gc->GraphicsRezoUpscaleType;
        upscalerType.Hold(&gc->GraphicsRezoUpscaleType, want);
        if (before != want)
            MarkUpscalerChanged(gc);
        return true;
    }

    private void ReleaseUpscaler(GraphicsConfig* gc)
    {
        if (!upscalerType.Active || gc == null)
        {
            upscalerType.Release();
            return;
        }
        var before = gc->GraphicsRezoUpscaleType;
        upscalerType.Release();
        if (gc->GraphicsRezoUpscaleType != before)
            MarkUpscalerChanged(gc);
    }

    private static void MarkUpscalerChanged(GraphicsConfig* gc) =>
        *(uint*)((byte*)gc + KernelOffsets.GameConfigDirtyFlags) |= UpscalerDirtyMask;

    /// <summary>
    /// Locks DLSS to the requested quality mode and optimal render height, disables dynamic height stepping,
    /// and compensates the game's projection jitter attenuation so DLSS receives 1:1 sub-pixel jitter.
    /// </summary>
    private void ApplyDlss(GraphicsConfig* gc, RenderTargetManager* rtm, Device* device)
    {
        dlssActive = false;
        var pem = PostEffectManager.Instance();
        var dlss = pem == null ? null : pem->Dlss;
        if (dlss == null || !device->IsDlssSupported)
        {
            ReleaseDlss();
            reason = "DLSS is not available on this GPU";
            return;
        }

        var dlssMode = EffectiveDlssMode;
        var ngx = NgxMode[(int)dlssMode];
        if ((dlss->QualityModes[ngx].Flags & Dlss.QualityModeFlags.Supported) == 0)
        {
            ReleaseDlss();
            reason = $"DLSS {Label(dlssMode, dlss: true)} is not supported by NGX";
            return;
        }

        // Select the NGX quality mode and disable frame-time +/- 9/18 px stepping
        dlssSelector.Hold((byte*)&gc->DlssQuality, DlssSelector[(int)dlssMode]);
        dynamicActive.Hold(&gc->DynamicRezoActive, true);
        dynamicStep.Hold((byte*)gc + KernelOffsets.GameConfigDynamicStep, 0);

        // Lock RenderHeight to NGX's optimal height (do not overwrite MaxRenderHeight, which triggers resets)
        var height = (ushort)MathF.Round(device->Height * DlssRatio(dlssMode));
        if (dlss->QueriedOutputHeight == device->Height && NgxSettings(dlss, ngx) is { OptimalHeight: > 0 } s)
            height = (ushort)Math.Clamp(s.OptimalHeight, s.MinHeight > 0 ? s.MinHeight : 1u, s.MaxHeight > 0 ? s.MaxHeight : device->Height);
        heightTarget.Hold(&rtm->RenderHeight, height);

        // Cancel FFXIV's (CurrentHeight / MaxRenderHeight * GraphicsRezoScale)^2 jitter attenuation so
        // projection jitter matches the unscaled Halton offset passed to NGX
        var currentH = *(ushort*)((byte*)rtm + KernelOffsets.RenderTargets.CurrentHeight);
        if (rtm->MaxRenderHeight > 0 && currentH > 0)
        {
            var scale = currentH / (float)rtm->MaxRenderHeight * gc->GraphicsRezoScale;
            if (scale > 0)
                jitterMultiplier.Hold(&gc->JitterMultiplier, 0.001f + 0.999f / (scale * scale));
        }

        WritePreset(ResolveDlssPreset(Model, dlssMode, GetDlssVersion(dlss)));
        dlssActive = true;
        reason = null;
    }

    /// <summary>Sets the fixed 3D resolution scale and optional RCAS sharpening for FSR.</summary>
    private void ApplyFsr(GraphicsConfig* gc)
    {
        dlssActive = false;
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
        var wasHeld = heightTarget.Active;
        dlssActive = false;
        dlssSelector.Release();
        dynamicActive.Release();
        dynamicStep.Release();
        heightTarget.Release();
        jitterMultiplier.Release();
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
    /// Walks the main-view post-effect commands and nops pre-DLSS CMAA2/TSCMAA dispatches and history copies while
    /// keeping the ToneMapped -> SceneColor copy, so DLSS gets clean input without modifying AntiAliasing.
    /// </summary>
    private static void SkipPreDlssAa(Context* ctx)
    {
        var rtm = RenderTargetManager.Instance();
        var pem = PostEffectManager.Instance();
        var dlss = pem == null ? null : pem->Dlss;
        if (rtm == null || dlss == null)
            return;

        // Read main-view command list header safely in case of a game patch
        const uint postKey = 0xCDFFFFFF;
        const int first = KernelOffsets.ViewCommands.First, size = KernelOffsets.ViewCommands.ChunkCount + 4 - first;
        var header = stackalloc byte[size];
        if (!ModuleInfo.TryRead((nint)ctx + KernelOffsets.MainView * KernelOffsets.ViewCommands.ViewStride + first, size, header))
            return;
        byte* head = *(byte**)header, write = *(byte**)(header + KernelOffsets.ViewCommands.Write - first);
        var chunks = *(int*)(header + KernelOffsets.ViewCommands.ChunkCount - first);
        if (head == null || write == null || chunks <= 0 || chunks > 4096)
            return;

        var scene = *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.SceneColor);
        var toneMapped = *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.ToneMapped);
        var scratch = *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.UpscaleInput);

        // Collect all AA commands between Copy(SceneColor <- ToneMapped) and the DLSS evaluate callback
        var aaCmds = stackalloc nint[16];
        var aaCount = 0;
        var overflow = false;
        var inAa = false;
        var foundDlss = false;
        var chunk = head;
        for (var c = 0; c < chunks && chunk != null && !foundDlss; c++)
        {
            var last = write >= chunk && write < chunk + KernelOffsets.ViewCommands.ChunkBytes;
            var end = last ? (int)((write - chunk) / KernelOffsets.ViewCommands.EntrySize) : KernelOffsets.ViewCommands.EntriesPerChunk;
            for (var i = 0; i < end; i++)
            {
                var e = chunk + i * KernelOffsets.ViewCommands.EntrySize;
                var cmd = *(RenderCommandType**)(e + 8);
                if (*(uint*)e != postKey || cmd == null)
                    continue;

                if (*cmd == RenderCommandType.CopySubresourceRegion)
                {
                    var dst = *(KernelTexture**)((byte*)cmd + KernelOffsets.ViewCommands.CopyDestination);
                    var src = *(KernelTexture**)((byte*)cmd + KernelOffsets.ViewCommands.CopySource);
                    if (dst == scene && src == toneMapped)
                    {
                        inAa = true;
                        aaCount = 0;
                        overflow = false;
                    }
                    else if (inAa && scratch != null && dst == scratch && src == scene)
                    {
                        if (aaCount < 16)
                            aaCmds[aaCount++] = (nint)cmd;
                        else
                            overflow = true;
                    }
                }
                else if (inAa && *cmd is RenderCommandType.Dispatch or RenderCommandType.DispatchIndirect or RenderCommandType.Draw)
                {
                    if (aaCount < 16)
                        aaCmds[aaCount++] = (nint)cmd;
                    else
                        overflow = true;
                }
                else if (*cmd == RenderCommandType.Callback)
                {
                    var cb = (RenderCommandCallback*)cmd;
                    if (cb->Argument != null && *(nint*)((byte*)cb->Argument + KernelOffsets.DlssArgOwner) == (nint)dlss)
                    {
                        foundDlss = true;
                        break;
                    }
                }
            }
            if (last)
                break;
            chunk = *(byte**)(chunk + KernelOffsets.ViewCommands.NextChunk);
        }

        if (!foundDlss || overflow)
            return;
        for (var i = 0; i < aaCount; i++)
            *(RenderCommandType*)aaCmds[i] = RenderCommandType.None;
    }

    /// <summary>Restores the game's native DLSS render-height range after releasing our height lock.</summary>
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

    private static float DlssRatio(QualityMode mode) => mode switch
    {
        QualityMode.Native => 1f,
        QualityMode.Quality => 2 / 3f,
        QualityMode.Balanced => 0.58f,
        QualityMode.Performance => 0.5f,
        _ => 1 / 3f,
    };

    private static Dlss.RenderSettings? NgxSettings(Dlss* dlss, int ngx)
    {
        Dlss.RenderSettings* s = null;
        return dlss->RenderSettingsByMode.TryGetValuePointer(ngx, out s) && s != null ? *s : null;
    }

    // ---- DLSS version detection and preset resolution ----

    private Version? GetDlssVersion(Dlss* dlss)
    {
        var loaded = dlss != null && dlss->NgxFeature != null;
        if (dlssVersion != null && (dlssVersionFromLoadedModule || !loaded))
            return dlssVersion;
        try
        {
            // Prefer the loaded module so NVIDIA App OTA overrides are detected without enumerating all modules
            var handle = GetModuleHandleW("nvngx_dlss.dll");
            if (handle != 0)
            {
                var buffer = stackalloc char[512];
                var len = GetModuleFileNameW(handle, buffer, 512);
                if (len > 0 && len < 512)
                {
                    var info = FileVersionInfo.GetVersionInfo(new string(buffer, 0, (int)len));
                    dlssVersion = new Version(info.FileMajorPart, info.FileMinorPart, info.FileBuildPart, info.FilePrivatePart);
                    dlssVersionFromLoadedModule = true;
                    return dlssVersion;
                }
            }
            if (!dlssDiskChecked && dlssVersion == null)
            {
                dlssDiskChecked = true;
                if (Environment.ProcessPath is { } exe)
                {
                    var path = Path.Combine(Path.GetDirectoryName(exe)!, "nvngx_dlss.dll");
                    if (File.Exists(path))
                    {
                        var info = FileVersionInfo.GetVersionInfo(path);
                        dlssVersion = new Version(info.FileMajorPart, info.FileMinorPart, info.FileBuildPart, info.FilePrivatePart);
                    }
                }
            }
        }
        catch { }
        return dlssVersion;
    }

    private static bool HasPresetE(Version? v) => v != null && (v.Major > 3 || (v.Major == 3 && v.Minor >= 7));
    private static bool HasTransformer(Version? v) => v != null && (v.Major > 310 || (v.Major == 310 && v.Minor >= 1));
    private static bool HasPresetK(Version? v) => v != null && (v.Major > 310 || (v.Major == 310 && v.Minor >= 2));
    private static bool HasTransformerV2(Version? v) => v != null && (v.Major > 310 || (v.Major == 310 && v.Minor >= 5));

    /// <summary>
    /// Maps (model, mode, installed DLL version) to the exact NGX preset designed for that mode:
    /// - CNN: F for DLAA / Ultra performance; E for Quality / Balanced / Performance (C on stock DLSS 3.5).
    /// - Transformer (310.1+): K for DLAA / Quality / Balanced, M for Performance (310.5+), L for Ultra performance (310.5+).
    /// </summary>
    private uint ResolveDlssPreset(DlssModel choice, QualityMode dlssMode, Version? v)
    {
        if (choice == DlssModel.Transformer && !HasTransformer(v))
            choice = DlssModel.Cnn;
        return choice switch
        {
            DlssModel.Game => presetOriginal != 0 ? presetOriginal : PresetC,
            DlssModel.Cnn => dlssMode is QualityMode.Native or QualityMode.UltraPerformance
                ? PresetF
                : HasPresetE(v) ? PresetE : PresetC,
            DlssModel.Transformer => dlssMode switch
            {
                QualityMode.UltraPerformance => HasTransformerV2(v) ? PresetL : HasPresetK(v) ? PresetK : PresetJ,
                QualityMode.Performance => HasTransformerV2(v) ? PresetM : HasPresetK(v) ? PresetK : PresetJ,
                _ => HasPresetK(v) ? PresetK : PresetJ,
            },
            _ => presetOriginal != 0 ? presetOriginal : PresetC,
        };
    }

    private static string PresetLetter(uint preset) => preset switch
    {
        PresetC => "C",
        PresetE => "E",
        PresetF => "F",
        PresetJ => "J",
        PresetK => "K",
        PresetL => "L",
        PresetM => "M",
        _ => preset.ToString(CultureInfo.InvariantCulture),
    };

    // ---- DLSS preset code patch ----

    private void FindPresetPatch()
    {
        if (presetPatch != 0)
            return;
        try
        {
            var at = Plugin.SigScanner.ScanText(KernelOffsets.Signatures.DlssPreset) + KernelOffsets.DlssPresetImmediate;
            var value = *(uint*)at;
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

    [LibraryImport("kernel32.dll", StringMarshalling = StringMarshalling.Utf16)]
    private static partial nint GetModuleHandleW(string moduleName);

    [LibraryImport("kernel32.dll")]
    private static partial uint GetModuleFileNameW(nint module, char* filename, uint size);

    // ---- settings and UI ----

    private const string UpscalerSetting = "upscaler", ModeSetting = "mode", ScaleSetting = "customScale",
        ModelSetting = "dlssModel", LegacyPresetSetting = "preset", FsrVersionSetting = "fsrVersion", SharpnessSetting = "fsrSharpness";
    private const float ControlWidth = 220;

    public override IReadOnlyDictionary<string, string>? Settings => new Dictionary<string, string>
    {
        [UpscalerSetting] = Upscaler.ToString(),
        [ModeSetting] = Mode.ToString(),
        [ScaleSetting] = CustomScale.ToString("0.##", CultureInfo.InvariantCulture),
        [ModelSetting] = Model.ToString(),
        [FsrVersionSetting] = FsrVersion.ToString(),
        [SharpnessSetting] = FsrSharpness is { } v ? v.ToString("0.##", CultureInfo.InvariantCulture) : "game",
    };

    public override string? SetSetting(string name, string value)
    {
        switch (name)
        {
            case UpscalerSetting when Enum.TryParse<UpscalerChoice>(value, true, out var choice):
                Upscaler = choice;
                return null;
            case UpscalerSetting:
                return $"upscaler: {string.Join(", ", Enum.GetNames<UpscalerChoice>())}";
            case ModeSetting when value.Equals("dlaa", StringComparison.OrdinalIgnoreCase):
                Mode = QualityMode.Native;
                return null;
            case ModeSetting when Enum.TryParse<QualityMode>(value, true, out var q):
                Mode = q;
                return null;
            case ModeSetting:
                return $"mode: {string.Join(", ", Enum.GetNames<QualityMode>())}";
            case ScaleSetting when float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out var scale):
                CustomScale = scale;
                return null;
            case ScaleSetting:
                return "customScale: 0.5 to 1";
            case ModelSetting when Enum.TryParse<DlssModel>(value, true, out var m):
                Model = m;
                return null;
            case ModelSetting:
                return $"dlssModel: {string.Join(", ", Enum.GetNames<DlssModel>())}";
            case LegacyPresetSetting:
                // Migrate legacy per-letter preset settings cleanly without logging config warnings
                Model = value.ToUpperInvariant() switch
                {
                    "J" or "K" or "L" or "M" => DlssModel.Transformer,
                    "DEFAULT" => DlssModel.Cnn,
                    _ => DlssModel.Game,
                };
                return null;
            case FsrVersionSetting when Enum.TryParse<FsrVersionChoice>(value, true, out var fv):
                FsrVersion = fv;
                return null;
            case FsrVersionSetting:
                return $"fsrVersion: {string.Join(", ", Enum.GetNames<FsrVersionChoice>())}";
            case SharpnessSetting when value.Equals("game", StringComparison.OrdinalIgnoreCase):
                FsrSharpness = null;
                return null;
            case SharpnessSetting when float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out var v) && float.IsFinite(v):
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
        var gc = GraphicsConfig.Instance();
        var device = Device.Instance();
        var pem = PostEffectManager.Instance();
        var dlss = pem == null ? null : pem->Dlss;
        var dlssSupported = device != null && device->IsDlssSupported;
        var gameType = gc == null ? UpscalerFsr : (upscalerType.Active ? upscalerType.GameValue : gc->GraphicsRezoUpscaleType);

        // Determine which upscaler controls to show based on user choice and GPU support
        var showingDlss = dlssSupported && (Upscaler == UpscalerChoice.Dlss || (Upscaler == UpscalerChoice.Game && gameType == UpscalerDlss));

        if (dlssSupported)
        {
            var gameLabel = gameType == UpscalerDlss ? "Game (DLSS)" : "Game (FSR)";
            Combo("Upscaler", Upscaler, v => set(UpscalerSetting, v), v => v switch
            {
                UpscalerChoice.Game => gameLabel,
                UpscalerChoice.Fsr => "FSR",
                UpscalerChoice.Dlss => "DLSS",
                _ => v.ToString(),
            });
            if (ImGui.IsItemHovered())
                ImGui.SetTooltip("Chooses FSR or DLSS directly, or follows the game's System Configuration.");
        }

        if (showingDlss)
        {
            DrawDlssModeCombo(dlss, set);
            DrawDlssModelCombo(dlss, set);
        }
        else
        {
            if (Native.FidelityFx.DriverSupported)
            {
                Combo("FSR version", FsrVersion, v => set(FsrVersionSetting, v), v => v == FsrVersionChoice.Fsr4 ? "FSR 4" : "FSR 3.1");
                if (ImGui.IsItemHovered())
                    ImGui.SetTooltip("Switches between the AMD driver's FSR 4 and bundled FSR 3.1.");
            }
            Combo("Mode", Mode, v => set(ModeSetting, v), m => Label(m, dlss: false));
            if (Mode == QualityMode.Custom)
            {
                var scale = CustomScale;
                ImGui.SetNextItemWidth(ControlWidth);
                if (ImGui.SliderFloat("Render scale", ref scale, MinCustomScale, 1, "%.2fx", ImGuiSliderFlags.AlwaysClamp))
                    CustomScale = scale;
                if (ImGui.IsItemDeactivatedAfterEdit())
                    set(ScaleSetting, scale.ToString("0.##", CultureInfo.InvariantCulture));
                if (ImGui.IsItemHovered())
                    ImGui.SetTooltip("Changes render resolution as a fraction of display resolution (1.00x is anti-aliasing only).");
            }
            DrawFsrSharpness(set);
        }
    }

    private void DrawDlssModeCombo(Dlss* dlss, Action<string, string> set)
    {
        var current = EffectiveDlssMode;
        ImGui.SetNextItemWidth(ControlWidth);
        if (!ImGui.BeginCombo("Mode", Label(current, dlss: true)))
            return;
        for (var i = 0; i < DlssSelector.Length; i++)
        {
            var q = (QualityMode)i;
            if (dlss != null && (dlss->QualityModes[NgxMode[i]].Flags & Dlss.QualityModeFlags.Supported) == 0)
                continue;
            if (ImGui.Selectable(Label(q, dlss: true), q == current))
                set(ModeSetting, q.ToString());
        }
        ImGui.EndCombo();
    }

    private void DrawDlssModelCombo(Dlss* dlss, Action<string, string> set)
    {
        var v = GetDlssVersion(dlss);
        var dlssMode = EffectiveDlssMode;
        var hasTransformer = HasTransformer(v);
        var current = Model == DlssModel.Transformer && !hasTransformer ? DlssModel.Cnn : Model;

        string ModelLabel(DlssModel m)
        {
            var letter = PresetLetter(ResolveDlssPreset(m, dlssMode, v));
            return m switch
            {
                DlssModel.Game => $"Game (Preset {letter})",
                DlssModel.Cnn => $"CNN (Preset {letter})",
                DlssModel.Transformer => $"Transformer (Preset {letter})",
                _ => m.ToString(),
            };
        }

        ImGui.SetNextItemWidth(ControlWidth);
        if (ImGui.BeginCombo("DLSS model", ModelLabel(current)))
        {
            foreach (var m in Enum.GetValues<DlssModel>())
            {
                if (m == DlssModel.Transformer && !hasTransformer)
                    continue;
                if (ImGui.Selectable(ModelLabel(m), m == current))
                    set(ModelSetting, m.ToString());
            }
            ImGui.EndCombo();
        }

        if (ImGui.IsItemHovered())
        {
            var dllInfo = v == null ? "unknown" : $"{v.Major}.{v.Minor}.{v.Build}";
            var extra = hasTransformer ? "" : "\nUpdate nvngx_dlss.dll to 310.x (or enable NVIDIA App override) for Transformer.";
            ImGui.SetTooltip($"Chooses CNN or Transformer DLSS using the preset designed for the active mode.\nDLSS DLL: {dllInfo}{extra}");
        }
    }

    private void DrawFsrSharpness(Action<string, string> set)
    {
        var isGame = FsrSharpness == null;
        var sharpness = FsrSharpness ?? 0.25f;
        ImGui.SetNextItemWidth(ControlWidth);
        if (ImGui.SliderFloat("FSR sharpening", ref sharpness, 0, 2, isGame ? "game (%.2f)" : "%.2f stops", ImGuiSliderFlags.AlwaysClamp))
            FsrSharpness = sharpness;
        if (ImGui.IsItemDeactivatedAfterEdit())
            set(SharpnessSetting, sharpness.ToString("0.##", CultureInfo.InvariantCulture));
        if (ImGui.IsItemHovered())
            ImGui.SetTooltip("Changes FSR sharpening strength in stops (0 is sharpest, higher is softer).");
        if (!isGame)
        {
            ImGui.SameLine();
            if (ImGui.Button("Reset"))
                set(SharpnessSetting, "game");
            if (ImGui.IsItemHovered())
                ImGui.SetTooltip("Returns sharpening to the game's default (0.25 stops).");
        }
    }

    private static void Combo<T>(string label, T current, Action<string> set, Func<T, string>? name = null) where T : struct, Enum
    {
        name ??= v => v.ToString();
        ImGui.SetNextItemWidth(ControlWidth);
        if (!ImGui.BeginCombo(label, name(current)))
            return;
        foreach (var v in Enum.GetValues<T>())
            if (ImGui.Selectable(name(v), v.Equals(current)))
                set(v.ToString());
        ImGui.EndCombo();
    }

    // ---- status and debug state ----

    public override string Status => !Enabled ? "off" : reason ?? (dlssActive ? DlssStatus() : FsrStatus());

    private string DlssStatus()
    {
        var rtm = RenderTargetManager.Instance();
        var device = Device.Instance();
        var pem = PostEffectManager.Instance();
        var dlss = pem == null ? null : pem->Dlss;
        var dlssMode = EffectiveDlssMode;
        var letter = PresetLetter(ResolveDlssPreset(Model, dlssMode, GetDlssVersion(dlss)));
        return dlssMode == QualityMode.Native
            ? $"DLAA ({letter}), {(device == null ? "no renderer" : $"{device->Width}x{device->Height}")}"
            : $"DLSS {Label(dlssMode, dlss: true)} ({letter}), {Resolutions(rtm, device)}";
    }

    private string FsrStatus() =>
        FormattableString.Invariant($"{(fsr.Running ? $"FSR {Native.FidelityFx.Version}" : "FSR 1")} {Label(Mode, dlss: false)}, ")
        + Resolutions(RenderTargetManager.Instance(), Device.Instance())
        + (fsr.Running ? "" : $" (Lumina FSR: {fsr.Status})");

    private static string Resolutions(RenderTargetManager* rtm, Device* device) =>
        rtm == null || device == null
            ? "no renderer"
            : $"{rtm->Resolution_Width}x{rtm->Resolution_Height} to {device->Width}x{device->Height}";

    private static string Label(QualityMode mode, bool dlss) => mode switch
    {
        QualityMode.Native => dlss ? "DLAA" : "Native AA",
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
                upscalerChoice = Upscaler.ToString(),
                mode = Mode.ToString(),
                customScale = CustomScale,
                dlssModel = Model.ToString(),
                dlssDll = GetDlssVersion(dlss)?.ToString(),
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
                    fsrSharpen = g[KernelOffsets.GameConfigFsrSharpen], fsrSharpness = *(float*)(g + KernelOffsets.GameConfigFsrSharpness),
                    jitter = gc->JitterMultiplier,
                },
                held = new
                {
                    upscalerType = upscalerType.Describe(), dlssSelector = dlssSelector.Describe(),
                    dynamicActive = dynamicActive.Describe(), dynamicStep = dynamicStep.Describe(),
                    heightTarget = heightTarget.Describe(), jitterMultiplier = jitterMultiplier.Describe(),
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
        object Describe(Dlss.Settings* s) => new
        {
            ngxMode = s->Mode,
            preset = *(uint*)((byte*)s + KernelOffsets.DlssRequestedPreset),
            output = $"{s->OutputWidth}x{s->OutputHeight}",
            optimal = $"{s->OptimalWidth}x{s->OptimalHeight}",
            min = $"{s->MinWidth}x{s->MinHeight}",
            max = $"{s->MaxWidth}x{s->MaxHeight}",
        };

        var modes = Enumerable.Range(0, 6).Select(i =>
        {
            var q = dlss->QualityModes[i];
            var s = NgxSettings(dlss, i);
            return new
            {
                ngxMode = i,
                flags = q.Flags.ToString(),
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
    /// Holds a game field at a target value every frame and restores the game's value on release,
    /// unless the game changed the field in the meantime.
    /// </summary>
    private sealed class Held<T> where T : unmanaged, IEquatable<T>
    {
        private T* address;
        private T game, written;

        public bool Active { get; private set; }
        public T GameValue => game;
        public T WrittenValue => written;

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
