using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using Dalamud.Hooking;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;

namespace FFXIVLumina.Features.Upscaling;

/// <summary>
/// Replaces FFXIV's FSR 1 pass with FSR 3.1 / FSR 4 via a shared D3D12 device (<see cref="FsrPass"/>).
/// Captures the un-blurred tone-mapped scene before native edge smoothing/upscaling, runs FSR on D3D12,
/// and copies the result straight into the UI composite target while skipping the game's AA and FSR 1 passes.
/// </summary>
internal sealed unsafe class FsrUpscaler : IDisposable
{
    public const string ShaderFile = "Upscaling/fsrpack.hlsl";
    private const string SdkDll = "amd_fidelityfx_dx12.dll";
    private const uint CaptureKey = 0xCDFFFFFF;
    private const int MaxNativeDispatches = 16;
    private const uint TemporalAa = 2;

    private delegate void FillCameraConstants(Camera* camera);

    [StructLayout(LayoutKind.Sequential)]
    private struct PackConstants
    {
        public uint Width, Height;
        public float InvScale;
        public uint Pad;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct PackShader
    {
        public nint Shader, Constants;
    }

    public static void BuildPack(ShaderBuilder shaders, PackShader* p)
    {
        p->Shader = shaders.Compute("main");
        p->Constants = shaders.ConstantBuffer((uint)sizeof(PackConstants));
    }

    /// <summary>D3D12 FSR pass and the D3D11 UAVs used by fsrpack.hlsl to populate its shared inputs.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Block
    {
        public nint ColorUav, DepthUav, MotionUav;
        public FsrPass.Pass* Pass;
        public uint OutputFormat, Flags;
        public byte Fsr3Only;
    }

    private const int BlockObjects = 3;

    [StructLayout(LayoutKind.Sequential)]
    private struct Arg
    {
        public Block* Block;
        public PackShader* Shader;
        public KernelTexture* Color, Depth, Velocity, Display;
        public nint HdrOutput; // when non-zero, FSR writes display-res linear HDR here instead of Display (UiComposite)
        public PackConstants Pack;
        public Native.FidelityFx.DispatchUpscale Dispatch;
        // Native AA / FSR 1 commands to nop on the render thread once FSR succeeds
        public nint NativeAaCopy, NativeInputCopy, NativeOutput;
        public int NativeDispatchCount;
        public fixed long NativeDispatches[MaxNativeDispatches];
    }

    private static long lastCpuTicks;
    private static readonly List<nint> MovedEntries = new();
    private static readonly nint RunFunction = (nint)(delegate* unmanaged<void*, void>)&Run;

    private readonly FeatureManager host;
    private readonly IPluginLog log;
    private readonly ShaderProgram<PackShader> pack;
    private readonly PipelineBuild build = new();
    private Block* block;
    private (uint W, uint H, uint Format, uint Flags, bool Fsr3Only)? pending, failed;

    private enum State
    {
        Off, WaitingForRenderer, CompilingPack, PackFailed, RenderSizeMismatch, DisplayFormat, DisplayTooSmall, Loading,
        BuildFailed, Stopped, CameraHookFailed, Starting, NoJitter, NoUpscalePass, NoCommandMemory, On,
    }

    private State state;
    private string? buildError;
    private (uint RenderW, uint RenderH, uint DisplayW, uint DisplayH, uint Format) seen;
    private bool active;
    private double cpuMicroseconds;
    private Hook<FillCameraConstants>? cameraHook;
    private bool cameraHookAttempted;
    private int startingFrames;
    private long lastRecordTimestamp;
    private bool jitterApplied, reset = true;
    private (uint W, uint H) render;
    private (float X, float Y) jitter, mvScale, velocityScalePrev;
    private (uint W, uint H) velocityTex;

    public FsrUpscaler(FeatureManager host, IPluginLog log, ShaderProgram<PackShader> pack)
    {
        this.host = host;
        this.log = log;
        this.pack = pack;
        host.Profiler.Add("upscaling", "C/D post chain and Lumina FSR", CaptureKey - 1, CaptureKey + 1);
    }

    public bool Running { get; private set; }
    public bool PreferFsr3 { get; set; }

    public string Status => $"{StateText()}; render thread {cpuMicroseconds:0} µs";

    private string StateText() => state switch
    {
        State.Off => "off",
        State.WaitingForRenderer => "waiting for the renderer",
        State.CompilingPack => "compiling the pack shader",
        State.PackFailed => $"pack shader: {pack.Error}",
        State.RenderSizeMismatch => $"render size {seen.RenderW}x{seen.RenderH} does not fit the display",
        State.DisplayFormat => $"the display image is DXGI format {seen.Format}, which FSR cannot write here",
        State.DisplayTooSmall => $"the display image is {seen.DisplayW}x{seen.DisplayH}, smaller than the display",
        State.Loading => "loading FSR and creating the D3D12 side",
        State.BuildFailed => buildError ?? "failed",
        State.Stopped when block != null => $"stopped: 0x{block->Pass->Failed:X8}" + ((block->Pass->Failed & 0x7F000000) == 0x7F000000
            ? $" (FSR dispatch: {Native.FidelityFx.ReturnCode(block->Pass->Failed & 0xFFFF)})" : ""),
        State.Stopped => "stopped",
        State.CameraHookFailed => "camera jitter hook signature not found",
        State.Starting => "starting",
        State.NoJitter => "camera jitter hook did not fire for the main camera",
        State.NoUpscalePass => "the game's upscale pass was not found in this frame",
        State.NoCommandMemory => "could not record (command memory)",
        _ => $"on: FSR {Native.FidelityFx.Version}, {seen.RenderW}x{seen.RenderH} → {seen.DisplayW}x{seen.DisplayH}",
    };

    public object DebugState => new
    {
        state = StateText(),
        provider = Native.FidelityFx.Version,
        driverFsr4 = Native.FidelityFx.DriverError ?? "yes",
        render = $"{render.W}x{render.H}",
        display = block == null ? null : $"{block->Pass->DisplayWidth}x{block->Pass->DisplayHeight}",
        flags = block == null ? null : $"0x{block->Flags:X}",
        jitter = $"{jitter.X:0.###}, {jitter.Y:0.###}",
        appliedM31M32 = AppliedJitter(),
        velocityTex = $"{velocityTex.W}x{velocityTex.H}",
        rtm728 = $"{velocityScalePrev.X:0.####}, {velocityScalePrev.Y:0.####}",
        mvScale = $"{mvScale.X:0.#}, {mvScale.Y:0.#}",
        fenceValue = block == null ? 0 : block->Pass->Value,
        d3d12GpuMs = block == null ? 0 : Math.Round(block->Pass->GpuMilliseconds, 3),
        failed = block == null || block->Pass->Failed == 0 ? null : $"0x{block->Pass->Failed:X8}",
        cpuMicroseconds,
    };

    // ---- lifecycle ----

    public void Stop()
    {
        active = Running = false;
        jitterApplied = false;
        startingFrames = 0;
        build.Cancel();
        pending = failed = null;
        Retire();
        state = State.Off;
    }

    public void Update()
    {
        TakeBuild();
        var ticks = Volatile.Read(ref lastCpuTicks);
        if (ticks > 0)
            cpuMicroseconds += (ticks * 1e6 / Stopwatch.Frequency - cpuMicroseconds) * 0.05;
    }

    public void Dispose()
    {
        cameraHook?.Dispose();
        build.Dispose();
        Retire();
    }

    // ---- camera jitter hook ----

    /// <summary>
    /// Temporarily enables FFXIV's native Halton jitter while the main camera fills its projection constants,
    /// compensating for scale attenuation so FSR receives full half-pixel sub-pixel jitter and matching motion vectors.
    /// </summary>
    private void FillCamera(Camera* camera)
    {
        var original = cameraHook!.OriginalDisposeSafe;
        var config = GraphicsConfig.Instance();
        var rtm = RenderTargetManager.Instance();
        if (!active || block == null || block->Pass->Failed != 0 || camera != MainCamera()
            || *((byte*)camera + KernelOffsets.Camera.PreUpdate) != 0
            || config == null || rtm == null || rtm->MaxRenderHeight == 0)
        {
            original(camera);
            return;
        }

        var currentH = *(ushort*)((byte*)rtm + KernelOffsets.RenderTargets.CurrentHeight);
        var scale = currentH / (float)rtm->MaxRenderHeight * config->GraphicsRezoScale;
        var previousAa = config->AntiAliasing;
        var previousMultiplier = config->JitterMultiplier;
        try
        {
            config->AntiAliasing = TemporalAa;
            if (scale > 0)
                config->JitterMultiplier = 0.001f + 0.999f / (scale * scale);
            original(camera);
            jitterApplied = true;
        }
        finally
        {
            config->AntiAliasing = previousAa;
            config->JitterMultiplier = previousMultiplier;
        }
    }

    private static Camera* MainCamera()
    {
        var m = Manager.Instance();
        var camera = m == null ? null : m->MainCamera;
        return camera == null || camera->IsOrtho ? null : camera;
    }

    private string? AppliedJitter()
    {
        var camera = MainCamera();
        if (camera == null)
            return null;
        var p = (float*)&camera->ProjectionMatrix2;
        return p[11] == 0 ? null : $"{p[8] / p[11]:0.#####}, {p[9] / p[11]:0.#####}";
    }

    // ---- main thread: schedule FSR into the post-effect command list ----

    public void Record(nint context, bool sharpen, float sharpness)
    {
        active = true;
        Running = false;
        var jitterWasApplied = jitterApplied;
        jitterApplied = false;

        // Validate renderer state, shaders, and required render targets
        var rt = host.Targets;
        var camera = host.PerspectiveCamera;
        if (!rt.Ready || !Gpu.Ready || camera == null)
        {
            state = State.WaitingForRenderer;
            return;
        }
        if (pack.Current == null)
        {
            state = pack.Error != null ? State.PackFailed : State.CompilingPack;
            return;
        }

        var (displayW, displayH) = host.Geometry.DisplaySize;
        var (renderW, renderH) = host.Geometry.RenderSize;
        seen = (renderW, renderH, displayW, displayH, 0);
        if (renderW == 0 || renderH == 0 || renderW > displayW || renderH > displayH)
        {
            state = State.RenderSizeMismatch;
            return;
        }

        var hdrPost = host.HdrPost;
        var hdrMode = hdrPost.Active && hdrPost.HdrTexture != 0;
        var toneMapped = rt.ToneMapped;
        var color = hdrMode ? rt.StageDOrSceneColor : toneMapped;
        var depth = rt.DepthCopy;
        var velocity = rt.Velocity;
        var display = rt.UiComposite;
        if (!Gpu.HasShaderView(color) || !Gpu.HasShaderView(depth) || !Gpu.HasShaderView(velocity) || display == null || D3D(display) == 0)
        {
            state = State.WaitingForRenderer;
            return;
        }

        var displayDesc = D3D11.GetDesc(D3D(display));
        var velocityDesc = D3D11.GetDesc(D3D(velocity));
        velocityTex = (velocityDesc.Width, velocityDesc.Height);
        var scale = host.Geometry.PreviousVelocityScale;
        velocityScalePrev = (scale.X, scale.Y);
        mvScale = host.Geometry.VelocityInPixels(velocityDesc.Width, velocityDesc.Height);
        uint outputFormat = hdrMode ? D3D11.FormatR16G16B16A16Float : displayDesc.Format;
        uint outputW = displayDesc.Width, outputH = displayDesc.Height;
        seen.Format = outputFormat;
        if (FsrPass.FfxFormat(outputFormat) == 0)
        {
            state = State.DisplayFormat;
            return;
        }
        if (outputW < displayW || outputH < displayH)
        {
            (seen.DisplayW, seen.DisplayH) = (outputW, outputH);
            state = State.DisplayTooSmall;
            return;
        }

        // Build or rebuild the D3D12 FSR context whenever display size, format, depth flags, or FSR version changes
        var proj = camera.ProjectionMatrix;
        var flags = Native.FidelityFx.CreateDepthInverted | Native.FidelityFx.CreateDynamicResolution
            | (proj.M33 == 0 ? Native.FidelityFx.CreateDepthInfinite : 0)
            | (hdrMode ? Native.FidelityFx.CreateHighDynamicRange | Native.FidelityFx.CreateAutoExposure : 0);
        var fsr3 = PreferFsr3;
        var want = (W: displayW, H: displayH, Format: outputFormat, Flags: flags, Fsr3Only: fsr3);
        if (block != null && (block->Pass->DisplayWidth, block->Pass->DisplayHeight, block->OutputFormat, block->Flags, block->Fsr3Only != 0) != want)
            Retire();
        if (block == null)
        {
            if (pending != want && failed != want)
                StartBuild(want);
            return;
        }
        if (block->Pass->Failed != 0)
        {
            state = State.Stopped;
            return;
        }

        // Reset temporal history on resolution change and ensure camera jitter ran this frame
        if ((renderW, renderH) != render)
        {
            render = (renderW, renderH);
            reset = true;
        }
        if (cameraHook == null && !cameraHookAttempted)
        {
            cameraHookAttempted = true;
            try
            {
                var fill = Plugin.SigScanner.ScanText(KernelOffsets.Signatures.FillCameraConstants);
                cameraHook = Plugin.Interop.HookFromAddress<FillCameraConstants>(fill, FillCamera);
                cameraHook.Enable();
            }
            catch (Exception e)
            {
                log.Warning($"[upscaling] FSR camera jitter hook not found: {e.Message}");
            }
        }
        if (cameraHook == null)
        {
            state = State.CameraHookFailed;
            return;
        }
        if (!jitterWasApplied)
        {
            reset = true;
            startingFrames++;
            state = startingFrames > 30 ? State.NoJitter : State.Starting;
            return;
        }
        startingFrames = 0;

        // Package dispatch parameters and push our render-thread callback into the main-view command list
        jitter = (proj.M31 / proj.M34 * renderW * 0.5f, -proj.M32 / proj.M34 * renderH * 0.5f);
        var now = Stopwatch.GetTimestamp();
        var dt = lastRecordTimestamp == 0 ? 16.7f : (float)((now - lastRecordTimestamp) * 1000.0 / Stopwatch.Frequency);
        lastRecordTimestamp = now;
        float m33 = proj.M33, m34 = proj.M34, m43 = proj.M43;
        var near = MathF.Abs(m43 / (m34 - m33));
        var far = m33 == 0 ? 1e6f : MathF.Abs(m43 / m33);

        var arg = new Arg
        {
            Block = block,
            Shader = pack.Current,
            Color = color,
            Depth = depth,
            Velocity = velocity,
            Display = display,
            HdrOutput = hdrMode ? hdrPost.HdrTexture : 0,
            Pack = new PackConstants { Width = renderW, Height = renderH, InvScale = hdrMode ? hdrPost.InvScale : 0f },
            Dispatch = new Native.FidelityFx.DispatchUpscale
            {
                // ScreenSpaceVelocity.shcd multiplies render-UV velocity by RTM+0x728, so dividing render size by
                // RTM+0x728 always recovers exact render-pixel motion regardless of texture allocation size
                JitterX = jitter.X,
                JitterY = jitter.Y,
                MotionVectorScaleX = mvScale.X,
                MotionVectorScaleY = mvScale.Y,
                RenderWidth = renderW,
                RenderHeight = renderH,
                UpscaleWidth = displayW,
                UpscaleHeight = displayH,
                FrameTimeDelta = Math.Clamp(dt, 1, 200),
                PreExposure = 1,
                Reset = (byte)(reset ? 1 : 0),
                EnableSharpening = (byte)(sharpen ? 1 : 0),
                Sharpness = sharpness,
                CameraNear = near,
                CameraFar = far,
                CameraFovAngleVertical = 2 * MathF.Atan(1 / proj.M22),
                ViewSpaceToMetersFactor = 1,
            },
        };
        if (!RenderHook.PushCallback(context, CaptureKey, (delegate* unmanaged<void*, void>)RunFunction, arg))
        {
            state = State.NoCommandMemory;
            return;
        }

        // Move our callback right before native AA/upscaling and record the fallback commands to skip on success
        var scene = rt.SceneColor;
        var scratch = rt.UpscaleInput;
        if (!PlaceCapture((Context*)context, scene, toneMapped, scratch, display, renderW < displayW || renderH < displayH))
        {
            state = State.NoUpscalePass;
            return;
        }

        if (hdrMode)
            hdrPost.MarkUpscalerWroteHdr();
        reset = false;
        Running = true;
        state = State.On;
    }

    /// <summary>
    /// Locates the game's AA and FSR 1 commands, moves our callback ahead of them, and stores their pointers in Arg
    /// so the render thread can nop them only if FSR succeeds (leaving native FSR 1 intact as a fallback).
    /// </summary>
    private static bool PlaceCapture(Context* ctx, KernelTexture* scene, KernelTexture* toneMapped,
        KernelTexture* scratch, KernelTexture* display, bool upscaling)
    {
        const int first = KernelOffsets.ViewCommands.First, size = KernelOffsets.ViewCommands.ChunkCount + 4 - first;
        var header = stackalloc byte[size];
        if (!ModuleInfo.TryRead((nint)ctx + KernelOffsets.MainView * KernelOffsets.ViewCommands.ViewStride + first, size, header))
            return false;
        byte* head = *(byte**)header, write = *(byte**)(header + KernelOffsets.ViewCommands.Write - first);
        var chunks = *(int*)(header + KernelOffsets.ViewCommands.ChunkCount - first);
        if (head == null || write == null || chunks <= 0 || chunks > 4096)
            return false;

        var moved = MovedEntries;
        moved.Clear();
        var dispatches = stackalloc nint[MaxNativeDispatches];
        var count = 0;
        RenderCommandType* aaCopy = null, inputCopy = null, output = null;
        KernelTexture* input = null, lastColor = null;
        var writingDisplay = false;
        var nativeUpscaleDispatches = 0;
        RenderCommandCallback* capture = null;

        var chunk = head;
        for (var c = 0; c < chunks && chunk != null && capture == null; c++)
        {
            var last = write >= chunk && write < chunk + KernelOffsets.ViewCommands.ChunkBytes;
            var end = last ? (int)((write - chunk) / KernelOffsets.ViewCommands.EntrySize) : KernelOffsets.ViewCommands.EntriesPerChunk;
            for (var i = 0; i < end; i++)
            {
                var e = chunk + i * KernelOffsets.ViewCommands.EntrySize;
                var cmd = *(RenderCommandType**)(e + 8);
                if (*(uint*)e == CaptureKey && cmd != null)
                {
                    if (*cmd == RenderCommandType.Callback && (nint)((RenderCommandCallback*)cmd)->Function == RunFunction)
                    {
                        capture = (RenderCommandCallback*)cmd;
                        moved.Add((nint)e);
                        break;
                    }
                    if (*cmd == RenderCommandType.SetTarget)
                    {
                        var target = (RenderCommandSetTarget*)cmd;
                        var rt = target->RenderTargetCount == 1 ? target->RenderTargets[0].Value : null;
                        writingDisplay = rt == display;
                        if (aaCopy == null && inputCopy == null && (rt == toneMapped || rt == scene))
                            lastColor = rt;
                    }
                    else if (*cmd == RenderCommandType.CopySubresourceRegion)
                    {
                        var dst = *(KernelTexture**)((byte*)cmd + KernelOffsets.ViewCommands.CopyDestination);
                        var src = *(KernelTexture**)((byte*)cmd + KernelOffsets.ViewCommands.CopySource);
                        if (dst == scene && src == toneMapped)
                        {
                            // Start capture before CMAA2/TSCMAA so FSR reads clean tone-mapped input
                            moved.Clear();
                            aaCopy = cmd;
                            inputCopy = null;
                            output = null;
                            input = src;
                            writingDisplay = false;
                            count = 0;
                            nativeUpscaleDispatches = 0;
                        }
                        else if (scratch != null && dst == scratch && (src == scene || src == toneMapped))
                        {
                            // Start of FSR 1 input copy (when no CMAA2 copy preceded it, e.g. AA off or FXAA)
                            if (aaCopy == null || src != scene)
                            {
                                moved.Clear();
                                aaCopy = null;
                                input = src;
                                writingDisplay = false;
                                count = 0;
                            }
                            inputCopy = cmd;
                            output = null;
                            nativeUpscaleDispatches = 0;
                        }
                        else if (dst == display && (src == toneMapped || src == scene))
                        {
                            output = cmd;
                            if (aaCopy == null && inputCopy == null)
                                input = src;
                        }
                    }
                    else if (*cmd == RenderCommandType.Draw && writingDisplay && !upscaling && output == null)
                    {
                        // At 1.0x (Native AA) with AA off or FXAA, the game draws directly to display instead of copying
                        output = cmd;
                        if (aaCopy == null && inputCopy == null && count == 0)
                            input = lastColor != null ? lastColor : toneMapped;
                    }
                    else if (output == null && (*cmd is RenderCommandType.Dispatch or RenderCommandType.DispatchIndirect))
                    {
                        // When AA is Off, FSR 1 starts directly with its 3 compute dispatches (no preceding copy)
                        if (aaCopy == null && inputCopy == null && count == 0)
                            input = lastColor != null ? lastColor : toneMapped;
                        if (count < MaxNativeDispatches)
                            dispatches[count] = (nint)cmd;
                        count++;
                        nativeUpscaleDispatches++;
                    }
                    else if ((aaCopy != null || inputCopy != null) && output == null && *cmd == RenderCommandType.Draw && !writingDisplay)
                    {
                        if (count < MaxNativeDispatches)
                            dispatches[count] = (nint)cmd;
                        count++;
                    }
                }
                if (aaCopy != null || inputCopy != null || count > 0 || output != null)
                    moved.Add((nint)e);
            }
            if (last)
                break;
            chunk = *(byte**)(chunk + KernelOffsets.ViewCommands.NextChunk);
        }

        if (capture == null)
            return false;
        if (output == null || !Gpu.HasShaderView(input) || count > MaxNativeDispatches
            || (upscaling && nativeUpscaleDispatches == 0))
        {
            capture->Type = RenderCommandType.None;
            return false;
        }

        // Record fallback commands and rotate our callback to the front of the captured range
        var arg = (Arg*)capture->Argument;
        if (arg->HdrOutput == 0)
            arg->Color = input;
        arg->NativeAaCopy = (nint)aaCopy;
        arg->NativeInputCopy = (nint)inputCopy;
        arg->NativeOutput = (nint)output;
        arg->NativeDispatchCount = count;
        for (var i = 0; i < count; i++)
            arg->NativeDispatches[i] = dispatches[i];

        var ours = *(Int128*)moved[^1];
        for (var i = moved.Count - 1; i > 0; i--)
            *(Int128*)moved[i] = *(Int128*)moved[i - 1];
        *(Int128*)moved[0] = ours;
        return true;
    }

    private static nint D3D(KernelTexture* t) => (nint)t->D3D11Texture2D;
    private static nint Srv(KernelTexture* t) => (nint)t->D3D11ShaderResourceView;

    // ---- asynchronous D3D12 resource creation and retirement ----

    private void StartBuild((uint W, uint H, uint Format, uint Flags, bool Fsr3Only) want)
    {
        var device = Gpu.Device();
        var sdkDll = Path.Combine(Path.GetDirectoryName(host.ShaderDirectory)!, SdkDll);
        pending = want;
        state = State.Loading;
        build.Start(device, () => (nint)Create(device, want.W, want.H, want.Format, want.Flags, want.Fsr3Only, sdkDll), Release);
    }

    /// <summary>Creates the shared D3D12 FSR pass and D3D11 UAVs on a background worker thread.</summary>
    private static Block* Create(nint device, uint width, uint height, uint format, uint flags, bool fsr3Only, string sdkDll)
    {
        var b = (Block*)NativeMemory.AllocZeroed((nuint)sizeof(Block));
        b->OutputFormat = format;
        b->Flags = flags;
        b->Fsr3Only = (byte)(fsr3Only ? 1 : 0);
        try
        {
            // Shared inputs are sized to the full display so dynamic resolution can grow up to 100%
            Native.FidelityFx.Fsr3Only = fsr3Only;
            b->Pass = FsrPass.Create(device, width, height, width, height, format, flags, sdkDll);
            b->ColorUav = Gpu.Check(D3D11.CreateUnorderedAccessView(device, b->Pass->Color11, out var hr), hr, "UAV (colour)");
            b->DepthUav = Gpu.Check(D3D11.CreateUnorderedAccessView(device, b->Pass->Depth11, out hr), hr, "UAV (depth)");
            b->MotionUav = Gpu.Check(D3D11.CreateUnorderedAccessView(device, b->Pass->Motion11, out hr), hr, "UAV (motion)");
            return b;
        }
        catch
        {
            Release((nint)b);
            throw;
        }
    }

    private void TakeBuild()
    {
        if (!build.TryTake(out var built, out var error))
            return;
        var want = pending;
        pending = null;
        if (error != null)
        {
            failed = want;
            buildError = error;
            state = State.BuildFailed;
            log.Warning($"[upscaling] FSR unavailable, falling back to FSR 1: {error}");
            return;
        }
        if (!active)
        {
            Release(built);
            return;
        }
        block = (Block*)built;
        reset = true;
        log.Info($"[upscaling] FSR {Native.FidelityFx.Version}, {block->Pass->DisplayWidth}x{block->Pass->DisplayHeight}, flags 0x{block->Flags:X}");
    }

    private void Retire()
    {
        jitterApplied = false;
        host.Retirement.Add((nint)block, Release, host.Frame);
        block = null;
    }

    private static void Release(nint address)
    {
        var b = (Block*)address;
        if (b == null)
            return;
        FsrPass.Release(b->Pass);
        var objects = (nint*)b;
        for (var i = BlockObjects - 1; i >= 0; i--)
            D3DCompiler.Release(objects[i]);
        NativeMemory.Free(b);
    }

    // ---- render thread execution ----

    [UnmanagedCallersOnly]
    private static void Run(void* argument)
    {
        try
        {
            RunBody((Arg*)argument);
        }
        catch (Exception e)
        {
            NativeGuard.Fault("upscaling", nameof(Run), e);
        }
    }

    private static void RunBody(Arg* a)
    {
        if (a->NativeOutput == 0)
            return;
        var ctx = RenderHook.D3DContext();
        var b = a->Block;
        var sh = a->Shader;
        var p = b->Pass;
        nint color = Srv(a->Color), depth = Srv(a->Depth), velocity = Srv(a->Velocity), display = D3D(a->Display);
        if (ctx == 0 || color == 0 || depth == 0 || velocity == 0 || display == 0 || p->Failed != 0)
            return;

        // Abort if the destination target resized or changed format between recording and execution
        var dst = a->HdrOutput != 0 ? a->HdrOutput : display;
        var d = D3D11.GetDesc(dst);
        if (d.Format != b->OutputFormat || d.Width < p->DisplayWidth || d.Height < p->DisplayHeight
            || a->Pack.Width > p->RenderWidth || a->Pack.Height > p->RenderHeight)
            return;

        var start = Stopwatch.GetTimestamp();

        // Record the D3D12 FSR command list up front so CPU recording does not sit between D3D11 pack and fence handoff
        var slot = FsrPass.Record(p, &a->Dispatch);
        if (slot < 0)
            return;

        // Pack scene color, depth, and velocity into the shared D3D11/D3D12 input textures
        D3D11State saved;
        D3D11State.CaptureCompute(&saved, ctx);
        try
        {
            D3D11.UpdateSubresource(ctx, sh->Constants, &a->Pack);
            D3D11State.SetRenderTarget(ctx, 0);
            D3D11State.CsSetConstantBuffer(ctx, sh->Constants);
            var s = stackalloc nint[3] { color, depth, velocity };
            var u = stackalloc nint[3] { b->ColorUav, b->DepthUav, b->MotionUav };
            D3D11State.DispatchCompute(ctx, sh->Shader, s, 3, u, 3, (a->Pack.Width + 7) / 8, (a->Pack.Height + 7) / 8);
        }
        finally
        {
            D3D11State.RestoreCompute(&saved, ctx);
        }

        // Submit the D3D12 upscale, copy the output into HdrPostPipeline (or UiComposite in SDR fallback), and skip native fallback commands
        if (FsrPass.Submit(p, slot))
        {
            if (a->HdrOutput != 0)
                D3D11.CopyResource(ctx, a->HdrOutput, p->Output11);
            else if (d.Width == p->DisplayWidth && d.Height == p->DisplayHeight)
                D3D11.CopyResource(ctx, display, p->Output11);
            else
                D3D11.CopyTopLeft(ctx, display, p->Output11, p->DisplayWidth, p->DisplayHeight);
            if (a->NativeAaCopy != 0)
                *(RenderCommandType*)a->NativeAaCopy = RenderCommandType.None;
            if (a->NativeInputCopy != 0)
                *(RenderCommandType*)a->NativeInputCopy = RenderCommandType.None;
            for (var i = 0; i < a->NativeDispatchCount; i++)
                *(RenderCommandType*)a->NativeDispatches[i] = RenderCommandType.None;
            *(RenderCommandType*)a->NativeOutput = RenderCommandType.None;
        }

        Volatile.Write(ref lastCpuTicks, Stopwatch.GetTimestamp() - start);
    }
}
