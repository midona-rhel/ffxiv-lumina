using System;
using System.Numerics;
using System.Runtime.InteropServices;
using Dalamud.Hooking;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.PostEffect;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;

namespace FFXIVLumina.Core;

/// <summary>
/// Unified display-resolution linear HDR post-processing pipeline (#67 + #70).
/// Owns a display-resolution RGBA16F linear HDR surface and runs:
///   Scene HDR (RTM+0x68) -> Upscaling (FSR 3.1/4 or DLSS IsHDR=1) or Decode -> Motion Blur (HDR) -> Bloom/Glare (HDR) -> Tone Map + Saturate + ColorFilter -> UiComposite (RTM+0x4E0).
/// Without an upscaler, at full render size, the tone map writes ToneMapped (RTM+0x258) instead, and the game's own
/// passes after its colour filter (chromatic aberration, letterbox, AA, the copy to UiComposite, vignette) run after it.
/// When Lumina's master switch is off, all hooks and Stage D intercepts step out so the game runs vanilla.
/// </summary>
internal sealed unsafe class HdrPostPipeline : IDisposable
{
    private const string ShaderFile = "Core/hdrpost.hlsl";
    private const uint PostKey = 0xCDFFFFFF;
    private const uint ArmDlssKey = 0xCDFFFFFE;
    private const uint DecodeKey = 0xCE000000;
    /// <summary>Stage E: after the game's stage E binder (same key, recorded first), before the UI draws (0xCE000002).</summary>
    public const uint StageEKey = 0xCE000000;

    /// <summary>The owner of this pipeline's own passes in the timings (not a feature id).</summary>
    public const string ProfilerOwner = "hdrpost";
    private static readonly string[] StageEOwners = { "motionblur", "bloom" };   // by StageEPass
    private const uint FinalKey = StageEKey;
    /// <summary>The game's passes after its colour filter, then its stage E binder, when they run after the tone map.</summary>
    private const uint GamePostKey = 0xCE000001;
    private const int MaxGamePost = 48, MaxGameBinder = 4;
    private const uint DlssFlagIsHdr = 1 << 0;
    private const uint DlssFlagAutoExposure = 1 << 6;
    private const uint UpscalerDirtyMask = 0x0A;
    private const int DlssEvalCallOffset = 0x168;
    private const int DlssCreateFlagsOffset = 0x14;
    private const int MaxDlssRetries = 3;

    /// <summary>The HDR passes that run in stage E, in the order they run.</summary>
    public enum StageEPass { MotionBlur, Bloom }

    private static readonly string[] StageDShaders = ["ToneMapping.shcd", "Saturate.shcd", "ColorFilter_DarkBlend.shcd",
        "ChromaticAberration.shcd", "LetterBox.shcd", "Vignetting.shcd"];

    [StructLayout(LayoutKind.Sequential)]
    private struct Pipeline
    {
        public nint DecodeCs, FinalVs, FinalPs, DecodeCb, FinalCb, Sampler;
    }

    private const int PipelineObjects = 6;

    [StructLayout(LayoutKind.Sequential)]
    private struct HdrTarget
    {
        public nint Texture, Srv, Uav, Rtv;
        public uint Width, Height;
    }

    private const int HdrTargetObjects = 4;

    [StructLayout(LayoutKind.Sequential)]
    private struct DecodeTarget
    {
        public nint Texture, Srv, Uav;
        public uint Width, Height;
    }

    private const int DecodeTargetObjects = 3;

    [StructLayout(LayoutKind.Sequential)]
    private struct DecodeParams
    {
        public uint DstW, DstH, SrcW, SrcH;
        public float SrcRegionX, SrcRegionY, InvScale;
        public uint ExactLoad;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct FinalParams
    {
        public Vector4 ToneMap0, ToneMap1;
        public Vector4 Filter0, Filter1, Filter2;
        public Vector4 DarkFilter0, DarkFilter1, DarkFilter2;
        public Vector4 LutParam, DarkParam;
        public float ExposureEv;
        public uint TonemapOn, TonemapDebug, HasColorFilter;
        public float BloomStrength, GlareStrength, InvScale;
        public uint BloomFlags;
        // The game's chromatic aberration (ChromaticAberration.shcd: cb0, then cb1 = a float2x3 UV transform per
        // colour, one row a register) and letterbox (LetterBox.shcd: cDynamicViewportResolutionParam[0], cLetterBoxParam).
        public Vector4 CaDistance, CaDonut0, CaDonut1;
        public Vector4 CaTransform0, CaTransform1, CaTransform2, CaTransform3, CaTransform4, CaTransform5;
        public Vector4 LetterBoxViewport, LetterBox;
        public Vector2 RenderRegion;
        public uint GamePost;
        public uint SceneAlpha;   // 1: the output's alpha is the scene's, as the game's tone map passes it on
    }

    private const uint GamePostChromaticAberration = 1, GamePostLetterBox = 2;

    [StructLayout(LayoutKind.Sequential)]
    private struct DecodeArg
    {
        public Pipeline* Pipeline;
        public HeldTexture* Scene;
        public nint DstUav;
        public DecodeParams Params;
        public uint OnlyIfUpscalerFailed;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct FinalArg
    {
        public Pipeline* Pipeline;
        public HeldTexture* ToneMapLut, ColorFilterLut, Target, Scene;
        public nint HdrSrv, BloomSrv, GlareSrv, TargetRtv, TargetTexture;
        public BackBuffer Display;
        public uint Width, Height;
        public FinalParams Params;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct DlssArmArg
    {
        public Pipeline* Pipeline;
        public HeldTexture* Scene;
        public nint LinearTexture, LinearUav, HdrTexture;
        public DecodeParams Params;
    }

    private delegate byte DlssCreateDelegate(nint arg);
    private delegate int NgxEvalDlssDelegate(nint ctx, nint handle, nint parameters, nint evalParams);

    private readonly FeatureManager manager;
    private readonly IPluginLog log;
    private readonly PipelineBuild build = new();
    private Pipeline* pipeline;
    private HdrTarget* hdr;
    private DecodeTarget* linearInput;
    private CachedRtv uiRtv, toneMappedRtv; // referenced off-screen textures only
    private BackBuffer backBuffer;
    // A failed callback invalidates preflight even if DXGI reuses the same address.
    private static int failedDisplay;
    private readonly DrawConstants gameConstants = new();   // the chromatic aberration and letterbox draws' constants
    private Hook<DlssCreateDelegate>? dlssCreateHook;
    private Hook<NgxEvalDlssDelegate>? dlssEvalHook;
    private volatile bool dlssHdrEnabled;
    private volatile bool dlssFeatureIsHdr;
    private bool dlssHooked;
    private bool buildFailed;
    private long dlssRetryFrame;
    private int dlssRetries;
    private volatile bool dlssHdrRefused;
    private readonly Action<nint>?[] stageE = new Action<nint>?[2];
    private Feature? tonemapFeature, bloomFeature;
    private (uint W, uint H, int Mode) statusKey;
    private int cachedShaderGen = -1;
    private nint cachedTmPs, cachedSatPs, cachedCfPs, cachedCaPs, cachedLbPs, cachedVigPs;
    private int stageDMissFrames;
    private nint lastUiTex, lastToneMappedTex;
    private uint lastUiFormat, lastToneMappedFormat;

    // Render-thread CPU timings (Stopwatch ticks, written on RT when /perf is enabled, consumed on main thread)
    private static volatile bool rtProfiling;
    private static long rtDecodeTicks, rtDlssNgxTicks, rtFinalTicks;
    public static void SetProfiling(bool enabled) => rtProfiling = enabled;
    public double TakeRtDecodeMs() => System.Threading.Interlocked.Exchange(ref rtDecodeTicks, 0) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
    public double TakeRtDlssNgxMs() => System.Threading.Interlocked.Exchange(ref rtDlssNgxTicks, 0) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
    public double TakeRtFinalMs() => System.Threading.Interlocked.Exchange(ref rtFinalTicks, 0) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
    // Render-thread-only state armed by ArmDlssEval (at 0xCDFFFFFE) and consumed/cleared by OnNgxEvalDlss (at 0xCDFFFFFF).
    // Eliminates all cross-thread races between main-thread recording and render-thread DLSS execution.
    [ThreadStatic] private static DlssArmArg armedDlss;
    [ThreadStatic] private static bool hasArmedDlss;
    // Set on the render thread when FSR copied its output into the HDR image this frame. The fallback decode skips
    // itself when this is set, and RunFinal clears it.
    [ThreadStatic] private static bool upscalerWroteHdrThisFrame;

    /// <summary>Render thread: FSR wrote this frame's HDR image.</summary>
    public static void MarkHdrWrittenOnRenderThread() => upscalerWroteHdrThisFrame = true;

    // Per-frame state populated in Prepare() and consumed by Upscaling, MotionBlur, Bloom, Tonemap, Finish()
    public bool Active { get; private set; }
    public nint HdrTexture => hdr == null ? 0 : hdr->Texture;
    public nint HdrSrv => hdr == null ? 0 : hdr->Srv;
    public nint HdrUav => hdr == null ? 0 : hdr->Uav;
    public nint HdrRtv => hdr == null ? 0 : hdr->Rtv;
    public uint Width => hdr == null ? 0 : hdr->Width;
    public uint Height => hdr == null ? 0 : hdr->Height;
    public float InvScale { get; private set; } = 1f;
    public bool UpscalerWroteHdr { get; private set; }
    public bool DlssInFrame { get; private set; }
    public string Status { get; private set; } = "starting";

    // Captured Stage D state for Finish()
    private HeldTexture* frameScene;
    private HeldTexture* frameToneMapLut;
    private HeldTexture* frameColorFilterLut;
    private HeldTexture* frameUiComposite, frameToneMapped;
    private FinalParams frameFinal;
    private uint frameRenderW, frameRenderH, frameDisplayW, frameDisplayH;
    private nint frameBloomSrv, frameGlareSrv;
    private bool frameBloomIsolate;
    private nint[] nopList = new nint[32];
    private int nopCount;
    private nint[] postToneMapNops = new nint[32];
    private int postToneMapNopCount;
    private nint sceneCopyNop;
    // The game's commands that can move to GamePostKey, in record order: every one after the colour filter in stage D,
    // and its stage E binder, which binds UiComposite with the scene depth that the world-space UI draws test against.
    // Commands, not entries: the FSR upscaler moves entries between Prepare and Finish.
    private readonly nint[] gamePost = new nint[MaxGamePost], gameBinder = new nint[MaxGameBinder];
    private int gamePostCount, gameBinderCount, gamePostWorkEnd, vignetteFrom;
    private bool gamePostOverflow;
    // The entries found for them in Finish: their slots in record order, and their contents in the order they run.
    private readonly nint[] moveSlots = new nint[MaxGamePost + MaxGameBinder];
    private readonly Int128[] moveEntries = new Int128[MaxGamePost + MaxGameBinder];
    private int moveCount;

    public HdrPostPipeline(FeatureManager manager, IPluginLog log)
    {
        this.manager = manager;
        this.log = log;
        InstallDlssHooks();
        StartBuild();
    }

    public void MarkUpscalerWroteHdr() => UpscalerWroteHdr = true;

    /// <summary>Sets a status other than "on" and forgets the last "on" status.</summary>
    /// <remarks>Finish only rewrites the "on" status when the size or mode changes, so without this a short
    /// "waiting..." message would stay in the window after the pipeline runs again.</remarks>
    private void SetStatus(string text)
    {
        Status = text;
        statusKey = default;
    }

    /// <summary>Queues a stage E pass (motion blur, bloom) that reads or writes the HDR image this frame.</summary>
    /// <remarks>
    /// These passes and RunFinal all use <see cref="StageEKey"/>, so they run in the order they are pushed.
    /// Finish pushes them in <see cref="StageEPass"/> order, then RunFinal, so the order no longer depends on
    /// the order of the feature list.
    /// </remarks>
    public void QueueStageE(StageEPass pass, Action<nint> push) => stageE[(int)pass] = push;

    public void SetBloom(nint bloomSrv, nint glareSrv, bool isolate)
    {
        frameBloomSrv = bloomSrv;
        frameGlareSrv = glareSrv;
        frameBloomIsolate = isolate;
    }

    public void ReloadShaders()
    {
        buildFailed = false;
        StartBuild();
    }

    public void Update()
    {
        if (pipeline == null && !build.Pending && !buildFailed && Gpu.Ready)
            StartBuild();

        if (build.TryTake(out var built, out var error))
        {
            if (built != 0)
            {
                manager.Retirement.Add(ref pipeline, PipelineObjects, manager.Frame);
                pipeline = (Pipeline*)built;
                buildFailed = false;
            }
            else if (error != null)
            {
                buildFailed = true;
                SetStatus($"shader failed: {error}");
                log.Error($"hdrpost: {error}");
            }
        }

        var wantDlssHdr = manager.Running && pipeline != null && dlssHooked;
        if (wantDlssHdr != dlssHdrEnabled)
        {
            dlssHdrEnabled = wantDlssHdr;
            dlssHdrRefused = false;
            dlssRetries = 0;
            dlssRetryFrame = manager.Frame;
            TriggerDlssRecreate();
        }
        else if (dlssHdrEnabled && !dlssFeatureIsHdr && !dlssHdrRefused && dlssRetries < MaxDlssRetries
                 && manager.Frame - dlssRetryFrame >= 60)
        {
            // Only for when the game did not rebuild DLSS after the first request. A few tries, then stop.
            dlssRetries++;
            dlssRetryFrame = manager.Frame;
            TriggerDlssRecreate();
        }
    }

    /// <summary>Called at the start of main-view recording before features record.</summary>
    public void Prepare(nint context)
    {
        Active = false;
        UpscalerWroteHdr = false;
        DlssInFrame = false;
        frameBloomSrv = frameGlareSrv = 0;
        frameBloomIsolate = false;
        ClearStageDScan();
        Array.Clear(stageE);

        if (!manager.Running || pipeline == null)
        {
            SetStatus(!manager.LuminaOn ? "off (master switch)" : !manager.Running ? "off (not logged in)" : "compiling shaders");
            return;
        }

        var rt = manager.Targets;
        var device = Device.Instance();
        if (!rt.Ready || device == null || !Gpu.Ready)
        {
            SetStatus("waiting for renderer");
            return;
        }

        uint displayW = device->Width, displayH = device->Height;
        var (renderW, renderH) = manager.Geometry.RenderSize;
        var scene = rt.StageDOrSceneColor;
        var toneMapped = rt.ToneMapped;
        var upscaleInput = rt.UpscaleInput;
        var uiComposite = rt.UiComposite;
        if (displayW == 0 || displayH == 0 || renderW == 0 || renderH == 0
            || !Gpu.HasShaderView(scene) || uiComposite == null || uiComposite->D3D11Texture2D == null)
        {
            SetStatus("waiting for render targets");
            return;
        }

        // Resolve Stage D shader pointers only on startup or after ShcdShaders invalidation (zero per-frame cache/lock cost)
        var shaderGen = ShcdShaders.Generation;
        if (shaderGen != cachedShaderGen || cachedTmPs == 0 || cachedSatPs == 0 || cachedCfPs == 0)
        {
            cachedTmPs = cachedSatPs = cachedCfPs = cachedCaPs = cachedLbPs = cachedVigPs = 0;
            foreach (var (path, shader) in ShcdShaders.Find(StageDShaders))
            {
                if (path.EndsWith("ToneMapping.shcd", StringComparison.OrdinalIgnoreCase)) cachedTmPs = shader;
                else if (path.EndsWith("Saturate.shcd", StringComparison.OrdinalIgnoreCase)) cachedSatPs = shader;
                else if (path.EndsWith("ColorFilter_DarkBlend.shcd", StringComparison.OrdinalIgnoreCase)) cachedCfPs = shader;
                else if (path.EndsWith("ChromaticAberration.shcd", StringComparison.OrdinalIgnoreCase)) cachedCaPs = shader;
                else if (path.EndsWith("LetterBox.shcd", StringComparison.OrdinalIgnoreCase)) cachedLbPs = shader;
                else if (path.EndsWith("Vignetting.shcd", StringComparison.OrdinalIgnoreCase)) cachedVigPs = shader;
            }
            cachedShaderGen = ShcdShaders.Generation;
        }
        if (cachedTmPs == 0)
        {
            SetStatus("waiting for ToneMapping.shcd");
            return;
        }

        // Walk 0xCDFFFFFF to capture ToneMapping / ColorFilter constants + LUTs and identify commands to suppress
        if (!InspectStageD((Context*)context, scene, toneMapped, upscaleInput, uiComposite,
                out var invScale, out var tmLut, out var cfLut, out var finalParams, out var foundDlss))
        {
            // The game can reload its tone map shader without a change Lumina hears about: look it up again about once a second.
            if (stageDMissFrames++ % 60 == 0)
                cachedShaderGen = -1;
            SetStatus("Stage D ToneMapping not in frame");
            return;
        }
        stageDMissFrames = 0;

        if (foundDlss && (!dlssHooked || !dlssFeatureIsHdr))
        {
            SetStatus(!dlssHooked ? "DLSS HDR hooks unavailable"
                : dlssHdrRefused ? "DLSS refused HDR input; using the game's DLSS"
                : "recreating DLSS for HDR");
            return;
        }

        if (!EnsureTargets(displayW, displayH, renderW, renderH, foundDlss))
            return;
        if (System.Threading.Interlocked.Exchange(ref failedDisplay, 0) != 0)
            backBuffer = default;
        var ready = uiComposite->Referenced
            ? EnsureRtv(ref uiRtv, uiComposite, ref lastUiTex, ref lastUiFormat)
            : backBuffer.Prepare(manager, uiComposite, displayW, displayH);
        if (!ready)
        {
            SetStatus("UiComposite RTV unavailable");
            return;
        }

        InvScale = invScale;
        frameScene = scene;
        frameToneMapLut = tmLut;
        frameColorFilterLut = cfLut;
        frameUiComposite = uiComposite;
        frameToneMapped = toneMapped;
        frameFinal = finalParams;
        frameRenderW = renderW;
        frameRenderH = renderH;
        frameDisplayW = displayW;
        frameDisplayH = displayH;
        DlssInFrame = foundDlss && dlssHooked && dlssFeatureIsHdr && linearInput != null;

        if (DlssInFrame)
            UpscalerWroteHdr = true;

        Active = true;
    }

    /// <summary>Called at the end of main-view recording after all features have recorded.</summary>
    public void Finish(nint context)
    {
        try
        {
            RecordFinish((Context*)context);
        }
        finally
        {
            Array.Clear(stageE);
        }
    }

    private void RecordFinish(Context* ctx)
    {
        if (!Active || pipeline == null || hdr == null || frameToneMapLut == null || frameUiComposite == null)
            return;
        var context = (nint)ctx;

        // Reserve RunFinal's command memory first, then push it last.
        // - If the memory is not there, nothing is pushed: DLSS is not redirected and the game's frame runs as usual.
        // - Once DLSS is armed, RunFinal is always pushed, so the HDR image DLSS writes is always shown.
        ctx->SortKey = FinalKey;
        var finalArg = (FinalArg*)ctx->AllocateCommand((ulong)sizeof(FinalArg));
        var finalCmd = (RenderCommandCallback*)ctx->AllocateCommand((ulong)sizeof(RenderCommandCallback));
        if (finalArg == null || finalCmd == null)
        {
            SetStatus("could not record (command memory)");
            return;
        }

        // The game's passes after its colour filter still belong in the frame, after the tone map:
        // - Without an upscaler, at full render size, all of them (chromatic aberration, letterbox, AA, the copy to
        //   UiComposite, vignette): the tone map writes where the colour filter wrote.
        // - Otherwise the vignette, which the game draws into UiComposite after upscaling. The final pass applies the
        //   chromatic aberration and letterbox itself, with the game's values.
        var keepGamePost = !DlssInFrame && !UpscalerWroteHdr && frameRenderW == frameDisplayW && frameRenderH == frameDisplayH
            && FindGamePost(ctx, 0)
            && EnsureRtv(ref toneMappedRtv, frameToneMapped, ref lastToneMappedTex, ref lastToneMappedFormat);
        if (!keepGamePost)
            FindGamePost(ctx, vignetteFrom);
        var target = keepGamePost ? frameToneMapped : frameUiComposite;

        if (DlssInFrame)
        {
            if (linearInput == null || !RenderHook.PushCallback(context, ArmDlssKey, &ArmDlssEval, new DlssArmArg
            {
                Pipeline = pipeline,
                Scene = frameScene,
                LinearTexture = linearInput->Texture,
                LinearUav = linearInput->Uav,
                HdrTexture = hdr->Texture,
                Params = MakeDecodeParams(frameRenderW, frameRenderH, frameRenderW, frameRenderH, frameScene, InvScale),
            }))
            {
                SetStatus("could not record (command memory)");
                return;
            }
        }
        else
        {
            // Direct decode, or the fallback for FSR: if FSR gives up on the render thread, this fills the HDR
            // image instead, so the frame does not show last frame's image.
            var pushed = RenderHook.PushCallback(context, DecodeKey, &RunDecode, new DecodeArg
            {
                Pipeline = pipeline,
                Scene = frameScene,
                DstUav = hdr->Uav,
                Params = MakeDecodeParams(frameDisplayW, frameDisplayH, frameRenderW, frameRenderH, frameScene, InvScale),
                OnlyIfUpscalerFailed = UpscalerWroteHdr ? 1u : 0u,
            });
            if (!pushed && !UpscalerWroteHdr)
            {
                SetStatus("could not record (command memory)");
                return;
            }
        }

        // Stage E passes that work on the HDR image, in a fixed order, before RunFinal.
        for (var i = 0; i < stageE.Length; i++)
        {
            if (stageE[i] is not { } push)
                continue;
            var previous = GpuProfiler.SetOwner(StageEOwners[i]);   // the feature's pass, timed as its own
            try
            {
                push(context);
            }
            finally
            {
                GpuProfiler.SetOwner(previous);
            }
        }

        // Fill Tonemap and Bloom feature settings (cached references, zero per-frame LINQ)
        tonemapFeature ??= manager.Find("tonemap");
        bloomFeature ??= manager.Find("bloom");
        var p = frameFinal;
        p.TonemapOn = tonemapFeature is { Enabled: true } ? 1u : 0u;
        p.ExposureEv = TunableValue(tonemapFeature, "TM_EXPOSURE_EV", 0f);
        p.TonemapDebug = tonemapFeature is { Enabled: true } ? (uint)manager.DebugMode(tonemapFeature, "TM_DEBUG") : 0u;
        p.BloomStrength = TunableValue(bloomFeature, "BLOOM_STRENGTH", 0.15f);
        p.GlareStrength = TunableValue(bloomFeature, "BLOOM_GLARE_STRENGTH", 15f);
        p.InvScale = InvScale;
        p.RenderRegion = frameToneMapped != null && frameToneMapped->AllocatedWidth > 0 && frameToneMapped->AllocatedHeight > 0
            ? new Vector2((float)frameRenderW / frameToneMapped->AllocatedWidth, (float)frameRenderH / frameToneMapped->AllocatedHeight)
            : Vector2.One;
        uint bloomFlags = frameBloomSrv != 0 ? 1u : 0u;
        if (frameBloomIsolate)
            bloomFlags |= 2u;
        if (bloomFeature is { Enabled: true })
            bloomFlags |= ((uint)manager.DebugMode(bloomFeature, "BLOOM_DEBUG") & 3u) << 2;
        p.BloomFlags = bloomFlags;
        // The game's tone map, saturate and colour filter pass the scene's alpha on, and its AA reads it (TSCMAA's edge
        // detection weights edges by (1 - alpha)^2): with alpha 1 it finds no edges and the camera jitter stays.
        if (keepGamePost)
        {
            p.GamePost = 0;
            p.SceneAlpha = 1;
        }

        *finalArg = new FinalArg
        {
            Pipeline = pipeline,
            ToneMapLut = frameToneMapLut,
            ColorFilterLut = frameColorFilterLut,
            Target = target,
            Scene = frameScene,
            HdrSrv = hdr->Srv,
            BloomSrv = frameBloomSrv,
            GlareSrv = frameGlareSrv,
            TargetRtv = keepGamePost ? toneMappedRtv.View : target->Referenced ? uiRtv.View : 0,
            TargetTexture = (nint)target->D3D11Texture2D,
            Display = target->Referenced ? default : backBuffer,
            Width = frameDisplayW,
            Height = frameDisplayH,
            Params = p,
        };
        RenderHook.PushCallback(ctx, FinalKey, finalCmd, &RunFinal, finalArg, false);

        // Suppress Stage D ToneMapping, Saturate and ColorFilter_DarkBlend.
        for (var i = 0; i < nopCount; i++)
            *(RenderCommandType*)nopList[i] = RenderCommandType.None;

        MoveGamePost();
        if (!keepGamePost)
        {
            // Suppress the SceneColor <- ToneMapped copy that starts the game's AA.
            if (sceneCopyNop != 0)
                *(RenderCommandType*)sceneCopyNop = RenderCommandType.None;
            // For DLSS HDR or direct decode, also suppress pre-upscale AA / FSR1 / UiComposite <- ToneMapped copy.
            if (DlssInFrame || !UpscalerWroteHdr)
            {
                for (var i = 0; i < postToneMapNopCount; i++)
                    *(RenderCommandType*)postToneMapNops[i] = RenderCommandType.None;
            }
        }

        var mode = DlssInFrame ? 1 : UpscalerWroteHdr ? 2 : keepGamePost ? 3 : 0;
        var nextKey = (frameDisplayW, frameDisplayH, mode);
        if (nextKey != statusKey)
        {
            statusKey = nextKey;
            var label = mode == 1 ? "DLSS HDR" : mode == 2 ? "FSR HDR" : mode == 3 ? "direct decode, game post" : "direct decode";
            Status = $"on; {frameDisplayW}x{frameDisplayH} RGBA16F ({label})";
        }
    }

    /// <summary>A render target view of a game target, made again only when its texture changes.</summary>
    private bool EnsureRtv(ref CachedRtv rtv, HeldTexture* target, ref nint lastTexture, ref uint lastFormat)
    {
        var texture = target == null || !target->Referenced ? 0 : (nint)target->D3D11Texture2D;
        if (texture == 0)
            return false;
        if (texture != lastTexture)
        {
            lastTexture = texture;
            lastFormat = D3D11.GetDesc(texture).Format;
        }
        return rtv.Ensure(manager, texture, lastFormat);
    }

    /// <summary>
    /// Finds the entries of the game's post commands from <paramref name="from"/> on, and of its stage E binder, for
    /// <see cref="MoveGamePost"/>. False when there is nothing to move or not every one is found.
    /// </summary>
    private bool FindGamePost(Context* ctx, int from)
    {
        moveCount = 0;
        if (from < 0 || from >= gamePostCount || gameBinderCount == 0 || gamePostOverflow
            || !RecordedCommands.TryOpen((nint)ctx, KernelOffsets.MainView, true, out var all))
            return false;
        var tail = all.Tail(3, out var tailIsAll);
        return FindGamePost(tail, from) || (!tailIsAll && FindGamePost(all, from));
    }

    private bool FindGamePost(RecordedCommands.Entries entries, int from)
    {
        // Both lists are in record order, so each is matched in order.
        var post = gamePostCount - from;
        int p = 0, b = 0;
        moveCount = 0;
        foreach (var e in entries)
        {
            var cmd = *(nint*)(e + 2);
            if (p < post && *e == PostKey && cmd == gamePost[from + p])
                moveEntries[p++] = *(Int128*)e;
            else if (b < gameBinderCount && *e == StageEKey && cmd == gameBinder[b])
                moveEntries[post + b++] = *(Int128*)e;
            else
                continue;
            moveSlots[moveCount++] = (nint)e;
        }
        var found = p == post && b == gameBinderCount;
        if (!found)
            moveCount = 0;
        return found;
    }

    /// <summary>
    /// Moves the entries <see cref="FindGamePost(Context*, int)"/> found to <see cref="GamePostKey"/>: after the tone
    /// map and the other stage E passes, before the UI. Equal keys run in record order, so the game's post entries
    /// and then its binder are written into their slots in that order.
    /// </summary>
    private void MoveGamePost()
    {
        for (var i = 0; i < moveCount; i++)
        {
            *(Int128*)moveSlots[i] = moveEntries[i];
            *(uint*)moveSlots[i] = GamePostKey;
        }
        moveCount = 0;
    }

    private void ClearStageDScan()
    {
        nopCount = 0;
        postToneMapNopCount = 0;
        sceneCopyNop = 0;
        gamePostCount = gameBinderCount = gamePostWorkEnd = moveCount = 0;
        vignetteFrom = -1;
        gamePostOverflow = false;
    }

    private bool InspectStageD(Context* ctx,
        HeldTexture* scene, HeldTexture* toneMapped, HeldTexture* upscaleInput, HeldTexture* uiComposite,
        out float invScale, out HeldTexture* tmLut, out HeldTexture* cfLut, out FinalParams fp, out bool foundDlss)
    {
        invScale = 0;
        tmLut = null;
        cfLut = null;
        fp = default;
        foundDlss = false;

        if (!RecordedCommands.TryOpen((nint)ctx, KernelOffsets.MainView, true, out var all))
            return false;

        // Stage D (0xCDFFFFFF) is recorded at the end of the main view: scan the last 3 chunks first, and if
        // ToneMapping wasn't there, reset and scan the full list from head so a straddling Stage D is never split.
        var tail = all.Tail(3, out var tailIsAll);

        var pem = PostEffectManager.Instance();
        var dlss = pem == null ? null : pem->Dlss;
        var foundTm = false;
        var afterColorFilter = false;

        // Pass 0: last <= 3 chunks. Pass 1 (rare fallback): full walk from head if ToneMapping wasn't in the tail.
        for (var pass = 0; pass < 2; pass++)
        {
            if (pass == 1)
            {
                if (foundTm || tailIsAll)
                    break;
                foundDlss = false;
                afterColorFilter = false;
                ClearStageDScan();
                invScale = 0;
                tmLut = null;
                cfLut = null;
                fp = default;
            }

            foreach (var e in pass == 0 ? tail : all)
            {
                if (*e != PostKey && *e != StageEKey)
                    continue;
                var cmd = *(RenderCommandType**)(e + 2);
                if (cmd == null)
                    continue;

                var type = *cmd;
                if (*e == StageEKey)
                {
                    if (type != RenderCommandType.Callback)
                        AddGameCommand((nint)cmd, true);
                    continue;
                }

                var state = type == RenderCommandType.Draw ? CommandLists.DrawState((nint)cmd) : null;
                var ps = state != null ? *(nint*)(state + KernelOffsets.DrawStatePs) : 0;
                if (foundTm && type != RenderCommandType.Callback)
                {
                    // The vignette is drawn into the final target after the upscaler: it moves from the state
                    // commands that lead up to it.
                    if (ps != 0 && ps == cachedVigPs && vignetteFrom < 0)
                        vignetteFrom = gamePostWorkEnd;
                    AddGameCommand((nint)cmd, false);
                    if (type is RenderCommandType.Draw or RenderCommandType.Dispatch or RenderCommandType.DispatchIndirect
                        or RenderCommandType.CopySubresourceRegion)
                        gamePostWorkEnd = gamePostCount;
                }
                // Once the vignette is found, nothing after it is suppressed: it moves after the tone map instead.
                var suppressPost = afterColorFilter && vignetteFrom < 0;

                if (type == RenderCommandType.Draw)
                {
                    if (state != null)
                    {
                        if (ps == cachedTmPs)
                        {
                            if (!ReadToneMapState(state, out invScale, out fp.ToneMap0, out fp.ToneMap1, out tmLut))
                                return false;
                            foundTm = true;
                            RestartGamePost();
                            AddNop((nint)cmd);
                            continue;
                        }
                        if (foundTm && cachedSatPs != 0 && ps == cachedSatPs)
                        {
                            RestartGamePost();
                            AddNop((nint)cmd);
                            afterColorFilter = true;
                            continue;
                        }
                        if (foundTm && cachedCfPs != 0 && ps == cachedCfPs)
                        {
                            if (ReadColorFilterState(state, ref fp, out cfLut))
                                fp.HasColorFilter = 1;
                            RestartGamePost();
                            AddNop((nint)cmd);
                            afterColorFilter = true;
                            continue;
                        }
                        if (afterColorFilter && cachedCaPs != 0 && ps == cachedCaPs && ReadChromaticAberrationState(state, ref fp))
                            fp.GamePost |= GamePostChromaticAberration;
                        else if (afterColorFilter && cachedLbPs != 0 && ps == cachedLbPs && ReadLetterBoxState(state, ref fp))
                            fp.GamePost |= GamePostLetterBox;
                    }
                    if (suppressPost)
                        AddPostNop((nint)cmd);
                }
                else if (foundTm && type == RenderCommandType.CopySubresourceRegion)
                {
                    var dst = *(KernelTexture**)((byte*)cmd + KernelOffsets.ViewCommands.CopyDestination);
                    var src = *(KernelTexture**)((byte*)cmd + KernelOffsets.ViewCommands.CopySource);
                    if (HeldTexture.Is(scene, dst) && HeldTexture.Is(toneMapped, src))
                    {
                        sceneCopyNop = (nint)cmd;
                        afterColorFilter = true;
                    }
                    else if (suppressPost && ((upscaleInput != null && HeldTexture.Is(upscaleInput, dst)) || HeldTexture.Is(uiComposite, dst)))
                    {
                        AddPostNop((nint)cmd);
                    }
                }
                else if (suppressPost && type is RenderCommandType.Dispatch or RenderCommandType.DispatchIndirect)
                {
                    AddPostNop((nint)cmd);
                }
                else if (type == RenderCommandType.Callback && dlss != null)
                {
                    var cb = (RenderCommandCallback*)cmd;
                    if (cb->Argument != null && *(nint*)((byte*)cb->Argument + KernelOffsets.DlssArgOwner) == (nint)dlss)
                        foundDlss = true;
                }
            }
        }

        return foundTm && invScale > 0 && float.IsFinite(invScale) && Gpu.HasShaderView(tmLut);
    }

    /// <summary>Remembers a game command that can move to <see cref="GamePostKey"/>.</summary>
    private void AddGameCommand(nint cmd, bool binder)
    {
        if (binder ? gameBinderCount >= gameBinder.Length : gamePostCount >= gamePost.Length)
            gamePostOverflow = true;
        else if (binder)
            gameBinder[gameBinderCount++] = cmd;
        else
            gamePost[gamePostCount++] = cmd;
    }

    /// <summary>A tone map pass: only the game's commands after the last one belong to its post.</summary>
    private void RestartGamePost()
    {
        gamePostCount = gamePostWorkEnd = 0;
        vignetteFrom = -1;
    }

    private void AddNop(nint cmd)
    {
        if (nopCount < nopList.Length)
            nopList[nopCount++] = cmd;
    }

    private void AddPostNop(nint cmd)
    {
        if (postToneMapNopCount < postToneMapNops.Length)
            postToneMapNops[postToneMapNopCount++] = cmd;
    }

    private static bool ReadToneMapState(byte* state, out float invScale, out Vector4 p0, out Vector4 p1, out HeldTexture* lut)
    {
        invScale = 0;
        p0 = p1 = default;
        lut = null;
        var cbList = *(nint*)(state + KernelOffsets.DrawStatePsConstants);
        var resList = *(nint*)(state + KernelOffsets.DrawStatePsResources);
        if (cbList == 0 || resList == 0)
            return false;
        // ToneMapping.shcd: cb0 = cCommonTexParam (1 vec4), cb1 = cToneMapParam (2 vec4), t1 = ToneMapLut
        // The constant buffers are read through ModuleInfo.TryRead.
        // - A bad pointer would crash the game, and .NET cannot catch an access violation.
        // - Record runs inside a read scope, so each memory region is only checked once a frame.
        var cb0Src = *(nint*)cbList;
        var cb1Src = *(nint*)(cbList + 16);
        Vector4 common;
        var tmParams = stackalloc Vector4[2];
        if (!ModuleInfo.TryRead(cb0Src, 16, &common) || !ModuleInfo.TryRead(cb1Src, 32, tmParams))
            return false;
        invScale = common.Y;
        p0 = tmParams[0];
        p1 = tmParams[1];
        var t0 = *(KernelTexture**)(resList + KernelOffsets.ResourceEntryTexture);
        var t1 = *(KernelTexture**)(resList + KernelOffsets.ResourceEntrySize + KernelOffsets.ResourceEntryTexture);
        lut = GameTextures.Hold(t1 != null && t1->AllocatedHeight == 1 ? t1 : t0 != null && t0->AllocatedHeight == 1 ? t0 : t1);
        return true;
    }

    private static bool ReadColorFilterState(byte* state, ref FinalParams fp, out HeldTexture* lut)
    {
        lut = null;
        var cbList = *(nint*)(state + KernelOffsets.DrawStatePsConstants);
        var resList = *(nint*)(state + KernelOffsets.DrawStatePsResources);
        if (cbList == 0 || resList == 0)
            return false;
        // ColorFilter_DarkBlend.shcd: cb0 = cFilter (3 vec4), cb1 = cFilterForDark (3 vec4), cb2 = cLutParam (1 vec4), cb3 = cDarkFilterParam (1 vec4), t1 = sLut
        var cb0 = *(nint*)cbList;
        var cb1 = *(nint*)(cbList + 16);
        var cb2 = *(nint*)(cbList + 32);
        var cb3 = *(nint*)(cbList + 48);
        // Guarded reads, as in ReadToneMapState.
        var m0 = stackalloc Vector4[3];
        var m1 = stackalloc Vector4[3];
        Vector4 lutParam, darkParam;
        if (!ModuleInfo.TryRead(cb0, 48, m0) || !ModuleInfo.TryRead(cb1, 48, m1)
            || !ModuleInfo.TryRead(cb2, 16, &lutParam) || !ModuleInfo.TryRead(cb3, 16, &darkParam))
            return false;
        fp.Filter0 = m0[0]; fp.Filter1 = m0[1]; fp.Filter2 = m0[2];
        fp.DarkFilter0 = m1[0]; fp.DarkFilter1 = m1[1]; fp.DarkFilter2 = m1[2];
        fp.LutParam = lutParam;
        fp.DarkParam = darkParam;
        var t0 = *(KernelTexture**)(resList + KernelOffsets.ResourceEntryTexture);
        var t1 = *(KernelTexture**)(resList + KernelOffsets.ResourceEntrySize + KernelOffsets.ResourceEntryTexture);
        lut = GameTextures.Hold(t1 != null && t1->AllocatedHeight == 1 ? t1 : t0 != null && t0->AllocatedHeight == 1 ? t0 : t1);
        return Gpu.HasShaderView(lut);
    }

    /// <summary>A draw's pixel shader constants, through the shared reader (each cbuffer found by its slot).</summary>
    private static DrawConstants.Draw GameDraw(byte* state) =>
        new(*(nint*)(state + KernelOffsets.DrawStatePs), *(nint*)(state + KernelOffsets.DrawStatePsConstants), true);

    private bool ReadChromaticAberrationState(byte* state, ref FinalParams fp)
    {
        // ChromaticAberration.shcd: b0 = g_ChromaticAberrationParameter (3 float4), b1 = g_ChromaticAberrationColors
        // (3 row-major float2x3: 6 registers).
        var draw = GameDraw(state);
        var parameter = stackalloc Vector4[3];
        var colors = stackalloc Vector4[6];
        if (draw.Entries == 0 || !gameConstants.Read(draw, 0, 3, parameter) || !gameConstants.Read(draw, 1, 6, colors))
            return false;
        fp.CaDistance = parameter[0]; fp.CaDonut0 = parameter[1]; fp.CaDonut1 = parameter[2];
        fp.CaTransform0 = colors[0]; fp.CaTransform1 = colors[1]; fp.CaTransform2 = colors[2];
        fp.CaTransform3 = colors[3]; fp.CaTransform4 = colors[4]; fp.CaTransform5 = colors[5];
        return true;
    }

    private bool ReadLetterBoxState(byte* state, ref FinalParams fp)
    {
        // LetterBox.shcd: b0 = cDynamicViewportResolutionParam (xy of the first float4), b1 = cLetterBoxParam.
        var draw = GameDraw(state);
        Vector4 viewport, letterBox;
        if (draw.Entries == 0 || !gameConstants.Read(draw, 0, 1, &viewport) || !gameConstants.Read(draw, 1, 1, &letterBox))
            return false;
        fp.LetterBoxViewport = viewport;
        fp.LetterBox = letterBox;
        return true;
    }

    private static DecodeParams MakeDecodeParams(uint dstW, uint dstH, uint srcW, uint srcH, HeldTexture* scene, float invScale) => new()
    {
        DstW = dstW,
        DstH = dstH,
        SrcW = srcW,
        SrcH = srcH,
        SrcRegionX = scene->AllocatedWidth > 0 ? (float)srcW / scene->AllocatedWidth : 1f,
        SrcRegionY = scene->AllocatedHeight > 0 ? (float)srcH / scene->AllocatedHeight : 1f,
        InvScale = invScale,
        ExactLoad = dstW == srcW && dstH == srcH ? 1u : 0u,
    };

    private bool EnsureTargets(uint displayW, uint displayH, uint renderW, uint renderH, bool needLinearInput)
    {
        if (hdr == null || hdr->Width != displayW || hdr->Height != displayH)
        {
            try
            {
                var (tex, srv, uav, rtv) = CreateHdrTexture(displayW, displayH);
                var next = (HdrTarget*)NativeMemory.AllocZeroed((nuint)sizeof(HdrTarget));
                *next = new HdrTarget { Texture = tex, Srv = srv, Uav = uav, Rtv = rtv, Width = displayW, Height = displayH };
                manager.Retirement.Add(ref hdr, HdrTargetObjects, manager.Frame);
                hdr = next;
            }
            catch (Exception e)
            {
                SetStatus($"HDR target failed: {e.Message}");
                return false;
            }
        }
        if (needLinearInput && (linearInput == null || linearInput->Width != renderW || linearInput->Height != renderH))
        {
            try
            {
                var (tex, srv, uav) = Gpu.Texture(renderW, renderH, D3D11.FormatR16G16B16A16Float);
                var next = (DecodeTarget*)NativeMemory.AllocZeroed((nuint)sizeof(DecodeTarget));
                *next = new DecodeTarget { Texture = tex, Srv = srv, Uav = uav, Width = renderW, Height = renderH };
                manager.Retirement.Add(ref linearInput, DecodeTargetObjects, manager.Frame);
                linearInput = next;
            }
            catch (Exception e)
            {
                SetStatus($"DLSS linear input failed: {e.Message}");
                return false;
            }
        }
        return true;
    }

    private float TunableValue(Feature? feature, string name, float fallback)
    {
        if (feature == null)
            return fallback;
        foreach (var t in manager.Tunables(feature))
            if (t.Name == name)
                return manager.Value(feature, t);
        return fallback;
    }

    private static (nint Texture, nint Srv, nint Uav, nint Rtv) CreateHdrTexture(uint width, uint height)
    {
        const uint bindRenderTarget = 0x20;
        var device = Gpu.Device();
        var tex = D3D11.CreateTexture2D(device, width, height, D3D11.FormatR16G16B16A16Float,
            D3D11.BindShaderResource | D3D11.BindUnorderedAccess | bindRenderTarget, out var hr);
        if (tex == 0)
            throw new InvalidOperationException($"HDR texture {width}x{height} (hr 0x{hr:X8})");
        var srv = D3D11.CreateShaderResourceView(device, tex, out hr);
        var uav = srv == 0 ? 0 : D3D11.CreateUnorderedAccessView(device, tex, out hr);
        var rtv = uav == 0 ? 0 : D3D11.CreateRenderTargetView(device, tex, D3D11.FormatR16G16B16A16Float, out hr);
        if (srv == 0 || uav == 0 || rtv == 0)
        {
            D3DCompiler.Release(rtv);
            D3DCompiler.Release(uav);
            D3DCompiler.Release(srv);
            D3DCompiler.Release(tex);
            throw new InvalidOperationException($"HDR views {width}x{height} (hr 0x{hr:X8})");
        }
        return (tex, srv, uav, rtv);
    }

    // ---- DLSS HDR hooks ----

    private void InstallDlssHooks()
    {
        try
        {
            if (Plugin.SigScanner.TryScanText(KernelOffsets.Signatures.DlssCreateFeatureCb, out var createAddr)
                && Plugin.SigScanner.TryScanText(KernelOffsets.Signatures.DlssEvaluateCb, out var evalCbAddr)
                && *(byte*)(evalCbAddr + DlssEvalCallOffset) == 0xE8)
            {
                var rel = *(int*)(evalCbAddr + DlssEvalCallOffset + 1);
                var ngxEvalAddr = evalCbAddr + DlssEvalCallOffset + 5 + rel;
                dlssCreateHook = Plugin.Interop.HookFromAddress<DlssCreateDelegate>(createAddr, OnDlssCreateFeature);
                dlssEvalHook = Plugin.Interop.HookFromAddress<NgxEvalDlssDelegate>(ngxEvalAddr, OnNgxEvalDlss);
                dlssCreateHook.Enable();
                dlssEvalHook.Enable();
                dlssHooked = true;
            }
        }
        catch (Exception e)
        {
            log.Warning($"hdrpost: DLSS HDR hooks unavailable ({e.Message})");
        }
    }

    private byte OnDlssCreateFeature(nint arg)
    {
        if (!dlssHdrEnabled || dlssHdrRefused || arg == 0)
        {
            dlssFeatureIsHdr = false;
            return dlssCreateHook!.OriginalDisposeSafe(arg);
        }

        // Ask for HDR input, then put the game's own flags back.
        // - The flags are only read while the feature is created.
        // - Putting them back means a later create without HDR never keeps our bits by accident.
        var flags = (uint*)(arg + DlssCreateFlagsOffset);
        var gameFlags = *flags;
        *flags = gameFlags | DlssFlagIsHdr | DlssFlagAutoExposure;
        var ok = dlssCreateHook!.OriginalDisposeSafe(arg);
        *flags = gameFlags;
        if (ok != 0)
        {
            dlssFeatureIsHdr = true;
            return ok;
        }

        // DLSS refused HDR input. Create it the game's way so the game still has DLSS,
        // and stop asking until Lumina is switched off and on again.
        dlssHdrRefused = true;
        dlssFeatureIsHdr = false;
        log.Warning("hdrpost: DLSS could not be created with HDR input; using the game's DLSS");
        return dlssCreateHook.OriginalDisposeSafe(arg);
    }

    private int OnNgxEvalDlss(nint ctx, nint handle, nint parameters, nint evalParams)
    {
        var timing = rtProfiling;
        if (hasArmedDlss)
        {
            hasArmedDlss = false;
            var f = armedDlss;
            if (f.Pipeline != null && f.Scene != null && f.LinearTexture != 0 && f.HdrTexture != 0 && evalParams != 0)
            {
                try
                {
                    var t0 = timing ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                    RunDecodeOnContext(ctx, f.Pipeline, f.Scene, f.LinearUav, &f.Params);
                    if (timing)
                        System.Threading.Volatile.Write(ref rtDecodeTicks, System.Diagnostics.Stopwatch.GetTimestamp() - t0);
                    *(nint*)evalParams = f.LinearTexture;
                    *(nint*)(evalParams + 8) = f.HdrTexture;
                }
                catch (Exception e)
                {
                    NativeGuard.Fault("hdrpost", nameof(OnNgxEvalDlss), e);
                }
            }
        }
        var tNgx = timing ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        var hr = dlssEvalHook!.OriginalDisposeSafe(ctx, handle, parameters, evalParams);
        if (timing)
            System.Threading.Volatile.Write(ref rtDlssNgxTicks, System.Diagnostics.Stopwatch.GetTimestamp() - tNgx);
        return hr;
    }

    private static void TriggerDlssRecreate()
    {
        var gc = GraphicsConfig.Instance();
        if (gc != null && gc->GraphicsRezoUpscaleType == 2)
            *(uint*)((byte*)gc + KernelOffsets.GameConfigDirtyFlags) |= UpscalerDirtyMask;
    }

    // ---- render-thread callbacks ----

    [UnmanagedCallersOnly]
    private static void ArmDlssEval(void* argument)
    {
        armedDlss = *(DlssArmArg*)argument;
        hasArmedDlss = true;
    }

    [UnmanagedCallersOnly]
    private static void RunDecode(void* argument)
    {
        try
        {
            var a = (DecodeArg*)argument;
            var ctx = RenderHook.D3DContext();
            var upscaled = upscalerWroteHdrThisFrame;
            upscalerWroteHdrThisFrame = false;
            if (a->OnlyIfUpscalerFailed != 0 && upscaled)
                return;
            if (ctx == 0 || a->Pipeline == null || a->Scene == null || a->DstUav == 0)
                return;
            var timing = rtProfiling;
            var t0 = timing ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            RunDecodeOnContext(ctx, a->Pipeline, a->Scene, a->DstUav, &a->Params);
            if (timing)
                System.Threading.Volatile.Write(ref rtDecodeTicks, System.Diagnostics.Stopwatch.GetTimestamp() - t0);
        }
        catch (Exception e)
        {
            NativeGuard.Fault("hdrpost", nameof(RunDecode), e);
        }
    }

    private static void RunDecodeOnContext(nint ctx, Pipeline* p, HeldTexture* scene, nint dstUav, DecodeParams* dp)
    {
        var srv = (nint)scene->D3D11ShaderResourceView;
        if (srv == 0)
            return;
        D3D11State saved;
        D3D11State.CaptureCompute(&saved, ctx);
        try
        {
            D3D11.UpdateSubresource(ctx, p->DecodeCb, dp);
            D3D11State.SetRenderTarget(ctx, 0);
            D3D11State.CsSetConstantBuffer(ctx, p->DecodeCb);
            D3D11Views.CsSetSampler(ctx, 0, p->Sampler);
            D3D11State.DispatchCompute(ctx, p->DecodeCs, &srv, 1, &dstUav, 1, (dp->DstW + 7) / 8, (dp->DstH + 7) / 8);
        }
        finally
        {
            D3D11State.RestoreCompute(&saved, ctx);
        }
    }

    [UnmanagedCallersOnly]
    private static void RunFinal(void* argument)
    {
        // End of this frame's HDR work: drop anything a skipped step left behind.
        // - An arm that DLSS never used must not fire next frame with this frame's targets.
        hasArmedDlss = false;
        upscalerWroteHdrThisFrame = false;
        try
        {
            var a = (FinalArg*)argument;
            var ctx = RenderHook.D3DContext();
            var p = a->Pipeline;
            if (ctx == 0 || p == null || a->HdrSrv == 0 || a->ToneMapLut == null
                || a->Target == null || (nint)a->Target->D3D11Texture2D != a->TargetTexture)
                return;
            var tmLutSrv = (nint)a->ToneMapLut->D3D11ShaderResourceView;
            if (tmLutSrv == 0)
                return;
            var cfLutSrv = a->ColorFilterLut != null ? (nint)a->ColorFilterLut->D3D11ShaderResourceView : 0;
            using var display = a->Display.Open();
            var view = a->Target->Referenced ? a->TargetRtv : display.Rtv;
            if (view == 0)
            {
                if (!a->Target->Referenced)
                    System.Threading.Volatile.Write(ref failedDisplay, 1);
                return;
            }
            var timing = rtProfiling;
            var tFinal = timing ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            D3D11State saved;
            D3D11State.Capture(&saved, ctx);
            try
            {
                D3D11.UpdateSubresource(ctx, p->FinalCb, &a->Params);
                D3D11State.SetRenderTarget(ctx, view);
                D3D11State.SetDrawState(ctx, 0, 0, 0, new D3D11.Viewport { Width = a->Width, Height = a->Height, MaxDepth = 1 });
                D3D11State.SetGraphicsShaders(ctx, p->FinalVs, p->FinalPs);
                D3D11State.PsSetConstantBuffer(ctx, p->FinalCb);
                D3D11Views.PsSetSampler(ctx, 0, p->Sampler);
                var sceneSrv = a->Params.SceneAlpha != 0 ? (nint)a->Scene->D3D11ShaderResourceView : 0;
                var srvs = stackalloc nint[6] { a->HdrSrv, tmLutSrv, cfLutSrv, a->BloomSrv, a->GlareSrv, sceneSrv };
                D3D11State.PsSetShaderResources(ctx, 6, srvs);
                D3D11.Draw(ctx, 3, 0);
            }
            finally
            {
                D3D11State.Restore(&saved, ctx);
                if (timing)
                    System.Threading.Volatile.Write(ref rtFinalTicks, System.Diagnostics.Stopwatch.GetTimestamp() - tFinal);
            }
        }
        catch (Exception e)
        {
            NativeGuard.Fault("hdrpost", nameof(RunFinal), e);
        }
    }

    // ---- shader build & dispose ----

    private void StartBuild()
    {
        if (!Gpu.Ready)
            return;
        var device = Gpu.Device();
        var path = System.IO.Path.Combine(manager.ShaderDirectory, ShaderFile);
        string source;
        try
        {
            source = System.IO.File.ReadAllText(path);
        }
        catch (Exception e)
        {
            SetStatus($"shader read failed: {e.Message}");
            log.Error($"hdrpost: {Status}");
            return;
        }
        build.Start(device, () =>
        {
            var decodeStage = new ShaderBuilder(device, source, path, [("HDR_PASS", "1")], 0);
            var finalStage = new ShaderBuilder(device, source, path, [("HDR_PASS", "2")], 0);
            var p = (Pipeline*)NativeMemory.AllocZeroed((nuint)sizeof(Pipeline));
            try
            {
                p->DecodeCs = decodeStage.Compute("CSDecode");
                p->FinalVs = finalStage.Vertex("VSCopy");
                p->FinalPs = finalStage.Pixel("PSFinal");
                p->DecodeCb = decodeStage.ConstantBuffer((uint)sizeof(DecodeParams));
                p->FinalCb = finalStage.ConstantBuffer((uint)sizeof(FinalParams));
                p->Sampler = finalStage.LinearClampSampler();
                return (nint)p;
            }
            catch
            {
                GpuRetirement.ReleaseBlock((nint)p, PipelineObjects);
                throw;
            }
        }, ptr => GpuRetirement.ReleaseBlock(ptr, PipelineObjects));
    }

    public void Dispose()
    {
        var wasHdr = dlssHdrEnabled;
        dlssHdrEnabled = false;
        dlssCreateHook?.Dispose();
        dlssEvalHook?.Dispose();
        if (wasHdr)
            TriggerDlssRecreate();
        build.Dispose();
        manager.Retirement.Add(ref pipeline, PipelineObjects, manager.Frame);
        manager.Retirement.Add(ref hdr, HdrTargetObjects, manager.Frame);
        manager.Retirement.Add(ref linearInput, DecodeTargetObjects, manager.Frame);
        uiRtv.Retire(manager);
        toneMappedRtv.Retire(manager);
    }
}
