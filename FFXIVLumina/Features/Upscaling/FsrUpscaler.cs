using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;

namespace FFXIVLumina.Features.Upscaling;

/// <summary>
/// Replaces the game's FSR 1 with FSR 4 (FSR 3.1 on GPUs without it; see <see cref="Native.FidelityFx"/>), for
/// <see cref="UpscalingFeature"/> while the game's upscaler is set to FSR.
/// Below 100% 3D resolution it upscales; at 100% it is anti-aliasing only.
/// - Jitter: the game doesn't jitter with FSR 1, so FSR's offset goes into the projection before the main view is
///   recorded. The game's velocity already has the jitter removed.
/// - Input: FSR 1 overwrites the render-size image, so our callback is moved in front of it (<see cref="PlaceCapture"/>).
///   The callback packs colour/depth/velocity, runs FSR, and only then turns FSR 1 into no-ops; a frame FSR could not
///   do keeps the game's FSR 1.
/// - Output: copied over the display image just before the UI draws, for frames FSR did.
/// Turn edge smoothing off: with FXAA, FSR gets an already blurred image.
/// </summary>
internal sealed unsafe class FsrUpscaler : IDisposable
{
    public const string ShaderFile = "Upscaling/fsrpack.hlsl";
    private const string SdkDll = "amd_fidelityfx_dx12.dll";   // AMD's signed FidelityFX dll, in the plugin folder
    // our capture (the post chain's key, next to the game's FSR 1), our copy (before the UI)
    private const uint CaptureKey = 0xCDFFFFFF, Key = 0xCE000001;
    private const int MaxGameUpscale = 16;

    /// <summary>cbuffer FsrPack.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct PackConstants
    {
        public uint Width, Height, Pad0, Pad1;
    }

    /// <summary>The pack shader (fsrpack.hlsl), built and freed by the owning feature's ShaderProgram.</summary>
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

    /// <summary>The D3D12 pass and the views the pack shader writes its inputs through.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Block
    {
        public nint ColorUav, DepthUav, MotionUav;
        public FsrPass.Pass* Pass;
        public uint OutputFormat, Flags;
        public int Ran;   // render thread: FSR ran this frame, so the copy shows it (the game's FSR 1 ran otherwise)
    }

    private const int BlockObjects = 3;

    [StructLayout(LayoutKind.Sequential)]
    private struct Arg
    {
        public Block* Block;
        public PackShader* Shader;
        public KernelTexture* Color, Depth, Velocity, Display;   // D3D views read in the callback (resizes re-create them)
        public PackConstants Pack;
        public Native.FidelityFx.DispatchUpscale Dispatch;
        public fixed long GameUpscale[MaxGameUpscale];   // the game's upscale commands, turned off once FSR has run
        public int GameUpscaleCount;
    }

    private static long lastCpuTicks;   // render thread → main
    private static readonly List<nint> MovedEntries = new();   // PlaceCapture, main thread
    // Run's address, taken once: PlaceCapture finds our callback by it, and two takes need not be equal
    private static readonly nint RunFunction = (nint)(delegate* unmanaged<void*, void>)&Run;

    private readonly FeatureManager host;
    private readonly IPluginLog log;
    private readonly ShaderProgram<PackShader> pack;
    private readonly PipelineBuild build = new();
    private Block* block;
    private (uint W, uint H, uint Format, uint Flags)? pending, failed;

    /// <summary>What FSR is doing; <see cref="StateText"/> formats it only when asked, so recording a frame allocates
    /// nothing.</summary>
    private enum State
    {
        Off, WaitingForRenderer, CompilingPack, PackFailed, RenderSizeMismatch, DisplayFormat, DisplayTooSmall, Loading,
        BuildFailed, Stopped, Starting, NoUpscalePass, NoCommandMemory, On,
    }

    private State state;
    private string? buildError;                                        // State.BuildFailed
    private (uint RenderW, uint RenderH, uint DisplayW, uint DisplayH, uint Format) seen;   // sizes the state text names
    private bool active;
    private double cpuMicroseconds;
    private long jitterIndex, lastRecordTimestamp;
    private bool jitterOn, reset = true;
    private (uint W, uint H) render;
    private (float X, float Y) jitter;

    /// <param name="pack">The pack shader, registered by the owning feature (<see cref="ShaderFile"/>, <see cref="BuildPack"/>).</param>
    public FsrUpscaler(FeatureManager host, IPluginLog log, ShaderProgram<PackShader> pack)
    {
        this.host = host;
        this.log = log;
        this.pack = pack;
        host.Profiler.Add("upscaling", "D+E post chain and Lumina FSR", CaptureKey - 1, Key + 1);
    }

    /// <summary>FSR ran in the frame last recorded (the game's FSR 1 is off then).</summary>
    public bool Running { get; private set; }

    /// <summary>What FSR runs, or why it does not.</summary>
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
        State.Starting => "starting",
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
        fenceValue = block == null ? 0 : block->Pass->Value,
        d3d12GpuMs = block == null ? 0 : Math.Round(block->Pass->GpuMilliseconds, 3),
        failed = block == null || block->Pass->Failed == 0 ? null : $"0x{block->Pass->Failed:X8}",
        cpuMicroseconds,
    };

    // ---- lifecycle ----

    /// <summary>Back to the game's FSR 1: the pass is released once the GPU is done with it.</summary>
    public void Stop()
    {
        active = Running = false;
        jitterOn = false;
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

    // ---- main thread: jitter, then recording ----

    /// <summary>This frame's Halton offset into the jittered projection, while FSR ran last frame (the game has no
    /// jitter of its own with FSR 1, so M31 / M32 are 0 before this).</summary>
    public void BeforeMainView()
    {
        if (!jitterOn || render.W == 0 || block == null)
            return;
        var camera = MainCamera();
        if (camera == null)
            return;
        jitter = Native.FidelityFx.Jitter(jitterIndex++, render.W, block->Pass->DisplayWidth);
        var proj = (float*)&camera->ProjectionMatrix2;   // the jittered projection
        proj[8] = 2 * jitter.X / render.W * proj[11];
        proj[9] = -2 * jitter.Y / render.H * proj[11];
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

    /// <summary>Main thread, after the main view is recorded, while the game's upscaler is FSR: Lumina's FSR in place of its
    /// FSR 1 this frame if it can, else the game's own. <paramref name="sharpness"/>: FFX RCAS sharpness, 0..1.</summary>
    public void Record(nint context, bool sharpen, float sharpness)
    {
        active = true;
        Running = false;
        var wasOn = jitterOn;
        jitterOn = false;
        var rtm = RenderTargetManager.Instance();
        var device = Device.Instance();
        var camera = MainCamera();
        if (rtm == null || device == null || !Gpu.Ready || camera == null)
        {
            state = State.WaitingForRenderer;
            return;
        }
        if (pack.Current == null)
        {
            state = pack.Error != null ? State.PackFailed : State.CompilingPack;
            return;
        }
        uint displayW = device->Width, displayH = device->Height;
        uint renderW = rtm->Resolution_Width, renderH = rtm->Resolution_Height;
        seen = (renderW, renderH, displayW, displayH, 0);
        if (renderW == 0 || renderH == 0 || renderW > displayW || renderH > displayH)
        {
            state = State.RenderSizeMismatch;
            return;
        }

        var color = *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.ToneMapped);
        var depth = *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.DepthCopy);
        var velocity = rtm->Velocity;
        var display = rtm->ToneAdjustSource;   // the display image the UI draws on
        if (!Ready(color) || !Ready(depth) || !Ready(velocity) || display == null || D3D(display) == 0)
        {
            state = State.WaitingForRenderer;
            return;
        }
        var displayDesc = D3D11.GetDesc(D3D(display));
        uint outputFormat = displayDesc.Format, outputW = displayDesc.Width, outputH = displayDesc.Height;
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

        var proj = (float*)&camera->ProjectionMatrix2;
        var flags = Native.FidelityFx.CreateDepthInverted | Native.FidelityFx.CreateDynamicResolution | (proj[10] == 0 ? Native.FidelityFx.CreateDepthInfinite : 0);
        var want = (W: displayW, H: displayH, Format: outputFormat, Flags: flags);
        if (block != null && (block->Pass->DisplayWidth, block->Pass->DisplayHeight, block->OutputFormat, block->Flags) != want)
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

        if ((renderW, renderH) != render)
        {
            render = (renderW, renderH);
            reset = true;
        }
        if (!wasOn)   // no jitter went into this frame: the next one starts the sequence
        {
            jitterOn = true;
            reset = true;
            state = State.Starting;
            return;
        }

        var now = Stopwatch.GetTimestamp();
        var dt = lastRecordTimestamp == 0 ? 16.7f : (float)((now - lastRecordTimestamp) * 1000.0 / Stopwatch.Frequency);
        lastRecordTimestamp = now;
        // reverse Z: depth = (z·M33 + M43) / (z·M34): 1 at near, 0 at far (infinite when M33 = 0)
        float m33 = proj[10], m34 = proj[11], m43 = proj[14];
        var near = MathF.Abs(m43 / (m34 - m33));
        var far = m33 == 0 ? 1e6f : MathF.Abs(m43 / m33);
        var arg = new Arg
        {
            Block = block, Shader = pack.Current, Color = color, Depth = depth, Velocity = velocity, Display = display,
            Pack = new PackConstants { Width = renderW, Height = renderH },
            Dispatch = new Native.FidelityFx.DispatchUpscale
            {
                JitterX = jitter.X, JitterY = jitter.Y, MotionVectorScaleX = renderW, MotionVectorScaleY = renderH,
                RenderWidth = renderW, RenderHeight = renderH, UpscaleWidth = displayW, UpscaleHeight = displayH,
                FrameTimeDelta = Math.Clamp(dt, 1, 200), PreExposure = 1, Reset = (byte)(reset ? 1 : 0),
                EnableSharpening = (byte)(sharpen ? 1 : 0), Sharpness = sharpness,
                CameraNear = near, CameraFar = far, CameraFovAngleVertical = 2 * MathF.Atan(1 / proj[5]),
                ViewSpaceToMetersFactor = 1,
            },
        };
        if (!RenderHook.PushCallback(context, CaptureKey, (delegate* unmanaged<void*, void>)RunFunction, arg)
            || !RenderHook.PushCallback(context, Key, &Copy, arg))
        {
            state = State.NoCommandMemory;
            return;
        }
        if (!PlaceCapture((Context*)context, renderW < displayW || renderH < displayH))
        {
            state = State.NoUpscalePass;
            return;
        }
        jitterOn = true;
        reset = false;
        Running = true;
        state = State.On;
    }

    /// <summary>
    /// Moves our capture callback, just recorded at the end of the main view's commands
    /// (<see cref="KernelOffsets.ViewCommands"/>), in front of the game's upscale: its dispatches and copies at
    /// <see cref="CaptureKey"/> after its last draw there (FSR 1 and the copy of its result), which overwrite the image
    /// we capture. They stay where they are and are noted in the callback's <see cref="Arg"/>, for it to turn off once FSR
    /// has run. False if that cannot be done (no upscale found while <paramref name="upscaling"/>, too many commands, or
    /// our callback not found); our callback is turned off then and the game's FSR 1 runs as usual.
    /// </summary>
    private static bool PlaceCapture(Context* ctx, bool upscaling)
    {
        // the header is read through TryRead: if a game patch moves it, this finds nothing instead of faulting
        const int first = KernelOffsets.ViewCommands.First, size = KernelOffsets.ViewCommands.ChunkCount + 4 - first;
        var header = stackalloc byte[size];
        if (!ModuleInfo.TryRead((nint)ctx + KernelOffsets.MainView * KernelOffsets.ViewCommands.ViewStride + first, size, header))
            return false;
        byte* head = *(byte**)header, write = *(byte**)(header + KernelOffsets.ViewCommands.Write - first);
        var chunks = *(int*)(header + KernelOffsets.ViewCommands.ChunkCount - first);
        if (head == null || write == null || chunks <= 0 || chunks > 4096)
            return false;

        // entries from the game's first upscale command to our callback, whatever their key: they shift one slot along
        var moved = MovedEntries;
        moved.Clear();
        var upscale = stackalloc long[MaxGameUpscale];
        var count = 0;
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
                    if (*cmd == RenderCommandType.Draw)   // the upscale comes after the last draw: start over
                    {
                        moved.Clear();
                        count = 0;
                        continue;
                    }
                    if (*cmd == RenderCommandType.Callback
                        && (nint)((RenderCommandCallback*)cmd)->Function == RunFunction)
                    {
                        capture = (RenderCommandCallback*)cmd;
                        moved.Add((nint)e);
                        break;
                    }
                    if (*cmd is RenderCommandType.Dispatch or RenderCommandType.DispatchIndirect or RenderCommandType.CopySubresourceRegion)
                    {
                        if (count == MaxGameUpscale)
                            count = -1;
                        if (count >= 0)
                            upscale[count++] = (long)cmd;
                    }
                }
                if (moved.Count > 0 || count != 0)
                    moved.Add((nint)e);
            }
            if (last)
                break;
            chunk = *(byte**)(chunk + KernelOffsets.ViewCommands.NextChunk);
        }
        if (capture == null)
            return false;
        if (count < 0 || count == 0 && upscaling)
        {
            capture->Type = RenderCommandType.None;
            return false;
        }

        // our entry into the first upscale command's slot, the rest one slot later: the engine sorts the list by key,
        // keeping this order within a key
        var ours = *(Int128*)moved[^1];
        for (var i = moved.Count - 1; i > 0; i--)
            *(Int128*)moved[i] = *(Int128*)moved[i - 1];
        *(Int128*)moved[0] = ours;

        var arg = (Arg*)capture->Argument;
        arg->GameUpscaleCount = count;
        for (var i = 0; i < count; i++)
            arg->GameUpscale[i] = upscale[i];
        return true;
    }

    private static bool Ready(KernelTexture* t) => t != null && t->D3D11ShaderResourceView != null;
    private static nint D3D(KernelTexture* t) => (nint)t->D3D11Texture2D;
    private static nint Srv(KernelTexture* t) => (nint)t->D3D11ShaderResourceView;

    // ---- building and releasing ----

    private void StartBuild((uint W, uint H, uint Format, uint Flags) want)
    {
        var device = Gpu.Device();
        var sdkDll = Path.Combine(Path.GetDirectoryName(host.ShaderDirectory)!, SdkDll);
        pending = want;
        state = State.Loading;
        build.Start(device, () => (nint)Create(device, want.W, want.H, want.Format, want.Flags, sdkDll), Release);
    }

    /// <summary>Worker (PipelineBuild): the D3D12 pass and the views; touches no feature state.</summary>
    private static Block* Create(nint device, uint width, uint height, uint format, uint flags, string sdkDll)
    {
        var b = (Block*)NativeMemory.AllocZeroed((nuint)sizeof(Block));
        b->OutputFormat = format;
        b->Flags = flags;
        try
        {
            // the inputs are allocated at display size: the render size may grow up to it (dynamic resolution)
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
            log.Warning($"[upscaling] FSR unavailable, the game's FSR 1 runs instead: {error}");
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

    /// <summary>Hands the pass to the shared retirement queue: freed once the render thread is done with it.</summary>
    private void Retire()
    {
        jitterOn = false;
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

    // ---- render thread ----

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
        var ctx = RenderHook.D3DContext();
        var b = a->Block;
        b->Ran = 0;
        var sh = a->Shader;
        var p = b->Pass;
        nint color = Srv(a->Color), depth = Srv(a->Depth), velocity = Srv(a->Velocity), display = D3D(a->Display);
        if (ctx == 0 || color == 0 || depth == 0 || velocity == 0 || display == 0 || p->Failed != 0)
            return;
        var d = D3D11.GetDesc(display);
        if (d.Width < p->DisplayWidth || d.Height < p->DisplayHeight || a->Pack.Width > p->RenderWidth || a->Pack.Height > p->RenderHeight)
            return;   // resized since recording
        var start = Stopwatch.GetTimestamp();

        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            D3D11.UpdateSubresource(ctx, sh->Constants, &a->Pack);
            D3D11State.SetRenderTarget(ctx, 0);
            D3D11State.CsSetConstantBuffer(ctx, sh->Constants);
            var s = stackalloc nint[D3D11State.Slots];
            var u = stackalloc nint[D3D11State.Slots];
            D3D11State.CsSetShaderResources(ctx, D3D11State.Slots, s);   // nothing bound as SRV while bound as UAV
            u[0] = b->ColorUav; u[1] = b->DepthUav; u[2] = b->MotionUav;
            D3D11State.CsSetUnorderedAccessViews(ctx, D3D11State.Slots, u);
            s[0] = color; s[1] = depth; s[2] = velocity;
            D3D11State.CsSetShaderResources(ctx, D3D11State.Slots, s);
            D3D11State.CsSetShader(ctx, sh->Shader);
            D3D11.Dispatch(ctx, (a->Pack.Width + 7) / 8, (a->Pack.Height + 7) / 8, 1);
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);   // also unbinds the UAVs before D3D12 reads the textures
        }

        if (FsrPass.Run(p, ctx, &a->Dispatch))
        {
            for (var i = 0; i < a->GameUpscaleCount; i++)   // they come right after this callback: not run yet
                *(RenderCommandType*)a->GameUpscale[i] = RenderCommandType.None;
            b->Ran = 1;
        }
        Volatile.Write(ref lastCpuTicks, Stopwatch.GetTimestamp() - start);
    }

    /// <summary>Copies FSR's output over the display image, just before the UI draws, if FSR ran this frame.</summary>
    [UnmanagedCallersOnly]
    private static void Copy(void* argument)
    {
        try
        {
            var a = (Arg*)argument;
            var p = a->Block->Pass;
            var ctx = RenderHook.D3DContext();
            var display = D3D(a->Display);
            if (ctx == 0 || display == 0 || a->Block->Ran == 0)
                return;
            a->Block->Ran = 0;
            var d = D3D11.GetDesc(display);
            if (d.Width >= p->DisplayWidth && d.Height >= p->DisplayHeight)
                D3D11.CopyTopLeft(ctx, display, p->Output11, p->DisplayWidth, p->DisplayHeight);
        }
        catch (Exception e)
        {
            NativeGuard.Fault("upscaling", nameof(Copy), e);
        }
    }

    /// <summary>The pass goes to the retirement queue, which the feature manager drains after every feature is disposed.</summary>
    public void Dispose()
    {
        build.Dispose();
        Retire();
    }
}
