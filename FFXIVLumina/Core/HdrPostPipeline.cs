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
/// When Lumina's master switch is off, all hooks and Stage D intercepts step out so the game runs vanilla.
/// </summary>
internal sealed unsafe class HdrPostPipeline : IDisposable
{
    private const string ShaderFile = "Core/hdrpost.hlsl";
    private const uint PostKey = 0xCDFFFFFF;
    private const uint ArmDlssKey = 0xCDFFFFFE;
    private const uint DecodeKey = 0xCE000000;
    private const uint FinalKey = 0xCE000001;
    private const uint DlssFlagIsHdr = 1 << 0;
    private const uint DlssFlagAutoExposure = 1 << 6;
    private const uint UpscalerDirtyMask = 0x0A;
    private const int DlssEvalCallOffset = 0x168;

    private static readonly string[] StageDShaders = ["ToneMapping.shcd", "Saturate.shcd", "ColorFilter_DarkBlend.shcd"];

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
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct DecodeArg
    {
        public Pipeline* Pipeline;
        public KernelTexture* Scene;
        public nint DstUav;
        public DecodeParams Params;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct FinalArg
    {
        public Pipeline* Pipeline;
        public KernelTexture* ToneMapLut, ColorFilterLut, UiComposite;
        public nint HdrSrv, BloomSrv, GlareSrv, UiRtv, UiTexture;
        public uint Width, Height;
        public FinalParams Params;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct DlssArmArg
    {
        public Pipeline* Pipeline;
        public KernelTexture* Scene;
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
    private CachedRtv uiRtv;
    private Hook<DlssCreateDelegate>? dlssCreateHook;
    private Hook<NgxEvalDlssDelegate>? dlssEvalHook;
    private volatile bool dlssHdrEnabled;
    private volatile bool dlssFeatureIsHdr;
    private bool dlssHooked;
    private bool buildFailed;
    private long dlssRetryFrame;
    private Feature? tonemapFeature, bloomFeature;
    private (uint W, uint H, int Mode) statusKey;
    private int cachedShaderGen = -1;
    private nint cachedTmPs, cachedSatPs, cachedCfPs;
    private nint lastUiTex;
    private uint lastUiFormat;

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
    private KernelTexture* frameScene;
    private KernelTexture* frameToneMapLut;
    private KernelTexture* frameColorFilterLut;
    private KernelTexture* frameUiComposite;
    private nint frameUiTexture;
    private FinalParams frameFinal;
    private uint frameRenderW, frameRenderH, frameDisplayW, frameDisplayH;
    private nint frameBloomSrv, frameGlareSrv;
    private bool frameBloomIsolate;
    private nint[] nopList = new nint[32];
    private int nopCount;
    private nint[] postToneMapNops = new nint[32];
    private int postToneMapNopCount;

    public HdrPostPipeline(FeatureManager manager, IPluginLog log)
    {
        this.manager = manager;
        this.log = log;
        InstallDlssHooks();
        StartBuild();
    }

    public void MarkUpscalerWroteHdr() => UpscalerWroteHdr = true;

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
                Status = $"shader failed: {error}";
                log.Error($"hdrpost: {error}");
            }
        }

        var wantDlssHdr = manager.LuminaOn && pipeline != null && dlssHooked;
        if (wantDlssHdr != dlssHdrEnabled)
        {
            dlssHdrEnabled = wantDlssHdr;
            dlssRetryFrame = manager.Frame;
            TriggerDlssRecreate();
        }
        else if (dlssHdrEnabled && !dlssFeatureIsHdr && manager.Frame - dlssRetryFrame >= 60)
        {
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
        nopCount = 0;
        postToneMapNopCount = 0;

        if (!manager.LuminaOn || pipeline == null)
        {
            Status = !manager.LuminaOn ? "off (master switch)" : "compiling shaders";
            return;
        }

        var rt = manager.Targets;
        var device = Device.Instance();
        if (!rt.Ready || device == null || !Gpu.Ready)
        {
            Status = "waiting for renderer";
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
            Status = "waiting for render targets";
            return;
        }

        // Resolve Stage D shader pointers only on startup or after ShcdShaders invalidation (zero per-frame cache/lock cost)
        var shaderGen = ShcdShaders.Generation;
        if (shaderGen != cachedShaderGen || cachedTmPs == 0 || cachedSatPs == 0 || cachedCfPs == 0)
        {
            cachedTmPs = cachedSatPs = cachedCfPs = 0;
            foreach (var (path, shader) in ShcdShaders.Find(StageDShaders))
            {
                if (path.EndsWith("ToneMapping.shcd", StringComparison.OrdinalIgnoreCase)) cachedTmPs = shader;
                else if (path.EndsWith("Saturate.shcd", StringComparison.OrdinalIgnoreCase)) cachedSatPs = shader;
                else if (path.EndsWith("ColorFilter_DarkBlend.shcd", StringComparison.OrdinalIgnoreCase)) cachedCfPs = shader;
            }
            cachedShaderGen = ShcdShaders.Generation;
        }
        if (cachedTmPs == 0)
        {
            Status = "waiting for ToneMapping.shcd";
            return;
        }

        // Walk 0xCDFFFFFF to capture ToneMapping / ColorFilter constants + LUTs and identify commands to suppress
        if (!InspectStageD((Context*)context, cachedTmPs, cachedSatPs, cachedCfPs, scene, toneMapped, upscaleInput, uiComposite,
                out var invScale, out var tmLut, out var cfLut, out var finalParams, out var foundDlss))
        {
            Status = "Stage D ToneMapping not in frame";
            return;
        }

        if (foundDlss && (!dlssHooked || !dlssFeatureIsHdr))
        {
            Status = dlssHooked ? "recreating DLSS for HDR" : "DLSS HDR hooks unavailable";
            return;
        }

        if (!EnsureTargets(displayW, displayH, renderW, renderH, foundDlss))
            return;
        var uiTex = (nint)uiComposite->D3D11Texture2D;
        if (uiTex != lastUiTex)
        {
            lastUiTex = uiTex;
            lastUiFormat = D3D11.GetDesc(uiTex).Format;
        }
        if (!uiRtv.Ensure(manager, uiTex, lastUiFormat))
        {
            Status = "UiComposite RTV unavailable";
            return;
        }

        InvScale = invScale;
        frameScene = scene;
        frameToneMapLut = tmLut;
        frameColorFilterLut = cfLut;
        frameUiComposite = uiComposite;
        frameUiTexture = uiTex;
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
        if (!Active || pipeline == null || hdr == null || frameToneMapLut == null || frameUiComposite == null)
            return;

        // Push all required render-thread callbacks BEFORE suppressing Stage D so command-memory exhaustion never blanks the frame.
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
                return;
        }
        else if (!UpscalerWroteHdr)
        {
            if (!RenderHook.PushCallback(context, DecodeKey, &RunDecode, new DecodeArg
            {
                Pipeline = pipeline,
                Scene = frameScene,
                DstUav = hdr->Uav,
                Params = MakeDecodeParams(frameDisplayW, frameDisplayH, frameRenderW, frameRenderH, frameScene, InvScale),
            }))
                return;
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
        uint bloomFlags = frameBloomSrv != 0 ? 1u : 0u;
        if (frameBloomIsolate)
            bloomFlags |= 2u;
        if (bloomFeature is { Enabled: true })
            bloomFlags |= ((uint)manager.DebugMode(bloomFeature, "BLOOM_DEBUG") & 3u) << 2;
        p.BloomFlags = bloomFlags;

        if (!RenderHook.PushCallback(context, FinalKey, &RunFinal, new FinalArg
        {
            Pipeline = pipeline,
            ToneMapLut = frameToneMapLut,
            ColorFilterLut = frameColorFilterLut,
            UiComposite = frameUiComposite,
            HdrSrv = hdr->Srv,
            BloomSrv = frameBloomSrv,
            GlareSrv = frameGlareSrv,
            UiRtv = uiRtv.View,
            UiTexture = frameUiTexture,
            Width = frameDisplayW,
            Height = frameDisplayH,
            Params = p,
        }))
            return;

        // Suppress Stage D ToneMapping, Saturate, ColorFilter_DarkBlend, and SceneColor <- ToneMapped copy.
        for (var i = 0; i < nopCount; i++)
            *(RenderCommandType*)nopList[i] = RenderCommandType.None;

        // For DLSS HDR or direct decode, also suppress pre-upscale AA / FSR1 / UiComposite <- ToneMapped copy.
        if (DlssInFrame || !UpscalerWroteHdr)
        {
            for (var i = 0; i < postToneMapNopCount; i++)
                *(RenderCommandType*)postToneMapNops[i] = RenderCommandType.None;
        }

        var mode = DlssInFrame ? 1 : UpscalerWroteHdr ? 2 : 0;
        var nextKey = (frameDisplayW, frameDisplayH, mode);
        if (nextKey != statusKey)
        {
            statusKey = nextKey;
            var label = mode == 1 ? "DLSS HDR" : mode == 2 ? "FSR HDR" : "direct decode";
            Status = $"on; {frameDisplayW}x{frameDisplayH} RGBA16F ({label})";
        }
    }

    private bool InspectStageD(Context* ctx, nint tmPs, nint satPs, nint cfPs,
        KernelTexture* scene, KernelTexture* toneMapped, KernelTexture* upscaleInput, KernelTexture* uiComposite,
        out float invScale, out KernelTexture* tmLut, out KernelTexture* cfLut, out FinalParams fp, out bool foundDlss)
    {
        invScale = 0;
        tmLut = null;
        cfLut = null;
        fp = default;
        foundDlss = false;

        var viewHeader = (byte*)ctx + KernelOffsets.MainView * KernelOffsets.ViewCommands.ViewStride;
        byte* head = *(byte**)(viewHeader + KernelOffsets.ViewCommands.First);
        byte* write = *(byte**)(viewHeader + KernelOffsets.ViewCommands.Write);
        var chunks = *(int*)(viewHeader + KernelOffsets.ViewCommands.ChunkCount);
        if (head == null || write == null || chunks <= 0 || chunks > 4096)
            return false;

        // Stage D (0xCDFFFFFF) is recorded at the end of the main view. Track a 3-chunk sliding window to the tail
        // so we handle up to 4096 chunks with zero fixed-cap truncation; scan the last 3 chunks first, and if
        // ToneMapping wasn't there, reset and scan the full list from head so a straddling Stage D is never split.
        byte* tail0 = null, tail1 = null, tail2 = null;
        var totalChunks = 0;
        var chunk = head;
        for (var c = 0; c < chunks && chunk != null; c++)
        {
            tail0 = tail1;
            tail1 = tail2;
            tail2 = chunk;
            totalChunks++;
            if (write >= chunk && write < chunk + KernelOffsets.ViewCommands.ChunkBytes)
                break;
            chunk = *(byte**)(chunk + KernelOffsets.ViewCommands.NextChunk);
        }
        if (totalChunks == 0)
            return false;

        var pem = PostEffectManager.Instance();
        var dlss = pem == null ? null : pem->Dlss;
        var foundTm = false;
        var afterColorFilter = false;

        // Pass 0: last <= 3 chunks. Pass 1 (rare fallback): full walk from head if ToneMapping wasn't in the tail.
        var tail = stackalloc byte*[3] { tail0, tail1, tail2 };
        for (var pass = 0; pass < 2; pass++)
        {
            if (pass == 1)
            {
                if (foundTm || totalChunks <= 3)
                    break;
                foundDlss = false;
                afterColorFilter = false;
                nopCount = 0;
                postToneMapNopCount = 0;
                invScale = 0;
                tmLut = null;
                cfLut = null;
                fp = default;
            }

            var walkChunk = head;
            var limit = pass == 0 ? 3 : totalChunks;
            for (var c = 0; c < limit; c++)
            {
                byte* cur;
                if (pass == 0)
                {
                    cur = tail[c];
                    if (cur == null)
                        continue;
                }
                else
                {
                    cur = walkChunk;
                    if (cur == null)
                        break;
                }

                var last = write >= cur && write < cur + KernelOffsets.ViewCommands.ChunkBytes;
                var end = last ? (int)((write - cur) / KernelOffsets.ViewCommands.EntrySize) : KernelOffsets.ViewCommands.EntriesPerChunk;
                for (var i = 0; i < end; i++)
                {
                    var e = cur + i * KernelOffsets.ViewCommands.EntrySize;
                    if (*(uint*)e != PostKey)
                        continue;
                    var cmd = *(RenderCommandType**)(e + 8);
                    if (cmd == null)
                        continue;

                    var type = *cmd;
                    if (type == RenderCommandType.Draw)
                    {
                        var state = CommandLists.DrawState((nint)cmd);
                        if (state != null)
                        {
                            var ps = *(nint*)(state + KernelOffsets.DrawStatePs);
                            if (ps == tmPs)
                            {
                                if (!ReadToneMapState(state, out invScale, out fp.ToneMap0, out fp.ToneMap1, out tmLut))
                                    return false;
                                foundTm = true;
                                AddNop((nint)cmd);
                                continue;
                            }
                            if (foundTm && satPs != 0 && ps == satPs)
                            {
                                AddNop((nint)cmd);
                                afterColorFilter = true;
                                continue;
                            }
                            if (foundTm && cfPs != 0 && ps == cfPs)
                            {
                                if (ReadColorFilterState(state, ref fp, out cfLut))
                                    fp.HasColorFilter = 1;
                                AddNop((nint)cmd);
                                afterColorFilter = true;
                                continue;
                            }
                        }
                        if (afterColorFilter)
                            AddPostNop((nint)cmd);
                    }
                    else if (foundTm && type == RenderCommandType.CopySubresourceRegion)
                    {
                        var dst = *(KernelTexture**)((byte*)cmd + KernelOffsets.ViewCommands.CopyDestination);
                        var src = *(KernelTexture**)((byte*)cmd + KernelOffsets.ViewCommands.CopySource);
                        if (dst == scene && src == toneMapped)
                        {
                            AddNop((nint)cmd);
                            afterColorFilter = true;
                        }
                        else if (afterColorFilter && ((upscaleInput != null && dst == upscaleInput) || dst == uiComposite))
                        {
                            AddPostNop((nint)cmd);
                        }
                    }
                    else if (afterColorFilter && type is RenderCommandType.Dispatch or RenderCommandType.DispatchIndirect)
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

                if (pass == 1)
                {
                    if (last)
                        break;
                    walkChunk = *(byte**)(cur + KernelOffsets.ViewCommands.NextChunk);
                }
            }
        }

        return foundTm && invScale > 0 && float.IsFinite(invScale) && Gpu.HasShaderView(tmLut);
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

    private static bool ReadToneMapState(byte* state, out float invScale, out Vector4 p0, out Vector4 p1, out KernelTexture* lut)
    {
        invScale = 0;
        p0 = p1 = default;
        lut = null;
        var cbList = *(nint*)(state + KernelOffsets.DrawStatePsConstants);
        var resList = *(nint*)(state + KernelOffsets.DrawStatePsResources);
        if (cbList == 0 || resList == 0)
            return false;
        // ToneMapping.shcd: cb0 = cCommonTexParam (1 vec4), cb1 = cToneMapParam (2 vec4), t1 = ToneMapLut
        var cb0Src = *(nint*)cbList;
        var cb1Src = *(nint*)(cbList + 16);
        if (cb0Src < 0x10000 || cb1Src < 0x10000)
            return false;
        invScale = ((Vector4*)cb0Src)->Y;
        p0 = *(Vector4*)cb1Src;
        p1 = *((Vector4*)cb1Src + 1);
        var t0 = *(KernelTexture**)(resList + KernelOffsets.ResourceEntryTexture);
        var t1 = *(KernelTexture**)(resList + KernelOffsets.ResourceEntrySize + KernelOffsets.ResourceEntryTexture);
        lut = t1 != null && t1->AllocatedHeight == 1 ? t1 : t0 != null && t0->AllocatedHeight == 1 ? t0 : t1;
        return true;
    }

    private static bool ReadColorFilterState(byte* state, ref FinalParams fp, out KernelTexture* lut)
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
        if (cb0 < 0x10000 || cb1 < 0x10000 || cb2 < 0x10000 || cb3 < 0x10000)
            return false;
        var m0 = (Vector4*)cb0;
        var m1 = (Vector4*)cb1;
        fp.Filter0 = m0[0]; fp.Filter1 = m0[1]; fp.Filter2 = m0[2];
        fp.DarkFilter0 = m1[0]; fp.DarkFilter1 = m1[1]; fp.DarkFilter2 = m1[2];
        fp.LutParam = *(Vector4*)cb2;
        fp.DarkParam = *(Vector4*)cb3;
        var t0 = *(KernelTexture**)(resList + KernelOffsets.ResourceEntryTexture);
        var t1 = *(KernelTexture**)(resList + KernelOffsets.ResourceEntrySize + KernelOffsets.ResourceEntryTexture);
        lut = t1 != null && t1->AllocatedHeight == 1 ? t1 : t0 != null && t0->AllocatedHeight == 1 ? t0 : t1;
        return Gpu.HasShaderView(lut);
    }

    private static DecodeParams MakeDecodeParams(uint dstW, uint dstH, uint srcW, uint srcH, KernelTexture* scene, float invScale) => new()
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
                Status = $"HDR target failed: {e.Message}";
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
                Status = $"DLSS linear input failed: {e.Message}";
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
        if (dlssHdrEnabled && arg != 0)
        {
            *(uint*)(arg + 0x14) |= DlssFlagIsHdr | DlssFlagAutoExposure;
            var ok = dlssCreateHook!.OriginalDisposeSafe(arg);
            dlssFeatureIsHdr = ok != 0;
            return ok;
        }
        dlssFeatureIsHdr = false;
        return dlssCreateHook!.OriginalDisposeSafe(arg);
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

    private static void RunDecodeOnContext(nint ctx, Pipeline* p, KernelTexture* scene, nint dstUav, DecodeParams* dp)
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
        try
        {
            var a = (FinalArg*)argument;
            var ctx = RenderHook.D3DContext();
            var p = a->Pipeline;
            if (ctx == 0 || p == null || a->HdrSrv == 0 || a->ToneMapLut == null
                || a->UiComposite == null || (nint)a->UiComposite->D3D11Texture2D != a->UiTexture || a->UiRtv == 0)
                return;
            var tmLutSrv = (nint)a->ToneMapLut->D3D11ShaderResourceView;
            if (tmLutSrv == 0)
                return;
            var cfLutSrv = a->ColorFilterLut != null ? (nint)a->ColorFilterLut->D3D11ShaderResourceView : 0;
            var timing = rtProfiling;
            var tFinal = timing ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            D3D11State saved;
            D3D11State.Capture(&saved, ctx);
            try
            {
                D3D11.UpdateSubresource(ctx, p->FinalCb, &a->Params);
                D3D11State.SetRenderTarget(ctx, a->UiRtv);
                D3D11State.SetDrawState(ctx, 0, 0, 0, new D3D11.Viewport { Width = a->Width, Height = a->Height, MaxDepth = 1 });
                D3D11State.SetGraphicsShaders(ctx, p->FinalVs, p->FinalPs);
                D3D11State.PsSetConstantBuffer(ctx, p->FinalCb);
                D3D11Views.PsSetSampler(ctx, 0, p->Sampler);
                var srvs = stackalloc nint[5] { a->HdrSrv, tmLutSrv, cfLutSrv, a->BloomSrv, a->GlareSrv };
                D3D11State.PsSetShaderResources(ctx, 5, srvs);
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
            Status = $"shader read failed: {e.Message}";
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
    }
}
