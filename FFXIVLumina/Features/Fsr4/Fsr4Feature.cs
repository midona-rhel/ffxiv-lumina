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

namespace FFXIVLumina.Features.Fsr4;

/// <summary>
/// FSR 4 in place of the game's FSR 1, through the AMD driver (Native/Native.Fsr4.cs) on a D3D12 device next to the game's
/// (Native/Fsr4Pass.cs). Runs while the game's upscaler is FSR; below 100% 3D resolution it upscales, at 100% it is
/// FSR's native anti-aliasing (render size = output size; the game then ends stage D with a copy draw of RTM+0x258 to
/// RTM+0x370 and has no upscale to switch off).
/// - Jitter: the game jitters only for DLSS, never with FSR 1 (checked at every AA setting and scale). Just before
///   RenderView records the main view, the jittered projection (Camera+0x50) gets FSR's Halton offset in M31 / M32;
///   the previous projection the game keeps (+0xE0) then has last frame's. The game's velocity comes out without the
///   jitter (its jitter delta is taken from the matrices): adding the delta back made a still image 4× noisier.
/// - Input: all of stage D (bloom, tone map, colour filter, AA, FSR 1, the copy to RTM+0x370) is one sort key,
///   0xCDFFFFFF, and the game's FSR 1 writes its display-size result back over RTM+0x258 and RTM+0x68, so nothing
///   holds the render-size image by the end of it. After the main view is recorded, the game's dispatches and copies
///   at that key after its last draw (FXAA, or the colour filter with edge smoothing off: FSR 1 and the copy of its
///   result) become no-ops (<see cref="DisableGameUpscale"/>), which also saves their GPU time. Lumina's callback at
///   0xCDFFFFFF runs after them (the engine's sort is stable), with the tone mapped render-size image in RTM+0x258.
///   It packs that, the depth copy RTM+0x88 and velocity RTM+0x650 into the shared textures (fsr4pack.hlsl) and runs
///   FSR 4.
/// - Output: FSR 4 writes a texture of RTM+0x370's format; at E/0 + 1, before the UI, it is copied over RTM+0x370.
/// Edge smoothing off is the better game setting: with FXAA, FSR 4 gets an image FXAA has already softened.
/// </summary>
internal sealed unsafe class Fsr4Feature : Feature
{
    private const string ShaderFile = "Fsr4/fsr4pack.hlsl";
    private const uint CaptureKey = 0xCDFFFFFF, Key = 0xCE000001;

    // RenderTargetManager: the tone mapped image (after FXAA if on), the display image the UI draws on, depth
    // copy, velocity, render size; Kernel::Texture: ID3D11Texture2D, SRV; Render::Camera: jittered projection
    private const int RtmImage = 0x258, RtmDisplay = 0x370, RtmDepthCopy = 0x88, RtmVelocity = 0x650;
    private const int RtmRenderSize = 0x428;
    private const int TextureD3D = 0x68, TextureSrv = 0x70;
    private const int CamProj = 0x50;
    private const byte UpscalerFsr = 1;

    private const int RetireFrames = 4;
    private const long RetireMilliseconds = 500;

    /// <summary>cbuffer Fsr4Pack.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct PackConstants
    {
        public uint Width, Height, Pad0, Pad1;
    }

    /// <summary>The D3D12 pass and the D3D11 objects that fill its inputs.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Block
    {
        public nint Shader, Constants, ColorUav, DepthUav, MotionUav;
        public Fsr4Pass.Pass* Pass;
        public uint OutputFormat, Flags;
    }

    private const int BlockObjects = 5;

    [StructLayout(LayoutKind.Sequential)]
    private struct Arg
    {
        public Block* Block;
        public KernelTexture* Color, Depth, Velocity, Display;   // D3D views read in the callback (resizes re-create them)
        public uint FfxOutputFormat;
        public PackConstants Pack;
        public Native.Fsr4.DispatchUpscale Dispatch;
    }

    private static long lastCpuTicks;   // render thread → main

    private readonly FeatureManager manager;
    private readonly IPluginLog log;
    private readonly PipelineBuild build = new();
    private readonly List<(nint Block, long Frame, long Tick)> retired = new();
    private Block* block;
    private (uint W, uint H, uint Format, uint Flags)? pending, failed;
    private string state = "off";
    private double cpuMicroseconds;
    private long frame, lastRecordTick, jitterIndex, lastRecordTimestamp;
    private bool jitterOn, reset = true;
    private (uint W, uint H) render;
    private (float X, float Y) jitter;
    private object? formats;

    public Fsr4Feature(FeatureManager manager, IPluginLog log)
    {
        this.manager = manager;
        this.log = log;
        manager.Profiler.Add("fsr4", "D+E post chain and Lumina FSR 4", CaptureKey - 1, Key + 1);
    }

    public override string Id => "fsr4";
    public override string Title => "FSR 4";
    public override string Summary =>
        "AMD FSR 4 from the graphics driver in place of the game's FSR 1. Needs a Radeon RX 9000 or later, the game's " +
        "upscaler set to FSR. At 100% 3D resolution it is anti-aliasing only; below 100% it upscales.";
    public override string Status => Enabled ? $"{state}; render thread {cpuMicroseconds:0} µs" : "off";

    public override object DebugState => new
    {
        state,
        provider = Native.Fsr4.Version,
        render = $"{render.W}x{render.H}",
        display = block == null ? null : $"{block->Pass->DisplayWidth}x{block->Pass->DisplayHeight}",
        flags = block == null ? null : $"0x{block->Flags:X}",
        jitter = $"{jitter.X:0.###}, {jitter.Y:0.###}",
        appliedM31M32 = AppliedJitter(),
        fenceValue = block == null ? 0 : block->Pass->Value,
        d3d12GpuMs = block == null ? 0 : Math.Round(block->Pass->GpuMilliseconds, 3),
        outputResourceFlags = block == null ? null : $"0x{block->Pass->ResourceFlags:X}",
        failed = block == null || block->Pass->Failed == 0 ? null : $"0x{block->Pass->Failed:X8}",
        formats,
        cpuMicroseconds,
    };

    // ---- lifecycle ----

    protected override string? OnEnable()
    {
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            return "device not ready";
        state = "waiting for the first frame";
        reset = true;
        RenderHook.BeforeMainView += Jitter;
        return null;
    }

    protected override void OnDisable()
    {
        RenderHook.BeforeMainView -= Jitter;
        jitterOn = false;
        build.Cancel();
        pending = failed = null;
        Retire();
        state = "off";
    }

    public override void ShadersChanged()
    {
        build.Cancel();
        pending = failed = null;
        Retire();
    }

    public override void Update()
    {
        frame++;
        TakeBuild();
        var ticks = Volatile.Read(ref lastCpuTicks);
        if (ticks > 0)
            cpuMicroseconds += (ticks * 1e6 / Stopwatch.Frequency - cpuMicroseconds) * 0.05;
        var now = Environment.TickCount64;
        for (var i = retired.Count - 1; i >= 0; i--)
        {
            var r = retired[i];
            if (frame - r.Frame < RetireFrames || now - r.Tick < RetireMilliseconds)
                continue;
            Release((Block*)r.Block);
            retired.RemoveAt(i);
        }
    }

    // ---- main thread: jitter, then recording ----

    /// <summary>RenderHook.BeforeMainView: this frame's Halton offset into the jittered projection, while FSR 4 ran
    /// last frame (the game has no jitter of its own with FSR 1, so M31 / M32 are 0 before this).</summary>
    private void Jitter()
    {
        if (!jitterOn || render.W == 0 || block == null)
            return;
        var camera = MainCamera();
        if (camera == null)
            return;
        jitter = Native.Fsr4.Jitter(jitterIndex++, render.W, block->Pass->DisplayWidth);
        var proj = (float*)((byte*)camera + CamProj);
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
        var p = (float*)((byte*)camera + CamProj);
        return p[11] == 0 ? null : $"{p[8] / p[11]:0.#####}, {p[9] / p[11]:0.#####}";
    }

    public override void Record(nint context)
    {
        var wasOn = jitterOn;
        jitterOn = false;
        var rtm = (byte*)RenderTargetManager.Instance();
        var gc = GraphicsConfig.Instance();
        var device = Device.Instance();
        var camera = MainCamera();
        if (rtm == null || gc == null || device == null || camera == null)
        {
            state = "waiting for the renderer";
            return;
        }
        if (gc->GraphicsRezoUpscaleType != UpscalerFsr)
        {
            state = "set the game's upscaler to AMD FSR (Graphics Settings)";
            return;
        }
        uint displayW = device->Width, displayH = device->Height;
        uint renderW = *(uint*)(rtm + RtmRenderSize), renderH = *(uint*)(rtm + RtmRenderSize + 4);
        if (renderW == 0 || renderH == 0 || renderW > displayW || renderH > displayH)
        {
            state = $"render size {renderW}x{renderH} does not fit the display";
            return;
        }

        var color = *(KernelTexture**)(rtm + RtmImage);
        var depth = *(KernelTexture**)(rtm + RtmDepthCopy);
        var velocity = *(KernelTexture**)(rtm + RtmVelocity);
        var display = *(KernelTexture**)(rtm + RtmDisplay);
        if (!Ready(color) || !Ready(depth) || !Ready(velocity) || display == null || D3D(display) == 0)
        {
            state = "waiting for the render targets";
            return;
        }
        var (outputFormat, outputW, outputH) = Describe(D3D(display));
        formats = new
        {
            inputDxgi = Describe(D3D(color)).Format, displayDxgi = outputFormat, displaySize = $"{outputW}x{outputH}",
        };
        var ffxOutput = outputFormat switch
        {
            Fsr4Pass.FormatColor => Native.Fsr4.FormatRgba16F,
            28 => Native.Fsr4.FormatRgba8Unorm,
            24 => Native.Fsr4.FormatRgb10A2Unorm,
            87 => Native.Fsr4.FormatBgra8Unorm,
            _ => 0u,
        };
        if (ffxOutput == 0)
        {
            state = $"the display image is DXGI format {outputFormat}, which FSR 4 cannot write here";
            return;
        }
        if (outputW < displayW || outputH < displayH)
        {
            state = $"the display image is {outputW}x{outputH}, smaller than the display";
            return;
        }

        var proj = (float*)((byte*)camera + CamProj);
        var flags = Native.Fsr4.CreateDepthInverted | Native.Fsr4.CreateDynamicResolution | (proj[10] == 0 ? Native.Fsr4.CreateDepthInfinite : 0);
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
            state = $"stopped: 0x{block->Pass->Failed:X8}" + ((block->Pass->Failed & 0x7F000000) == 0x7F000000
                ? $" (FSR 4 dispatch: {Native.Fsr4.ReturnCode(block->Pass->Failed & 0xFFFF)})" : "");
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
            state = "starting";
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
            Block = block, Color = color, Depth = depth, Velocity = velocity, Display = display, FfxOutputFormat = ffxOutput,
            Pack = new PackConstants { Width = renderW, Height = renderH },
            Dispatch = new Native.Fsr4.DispatchUpscale
            {
                JitterX = jitter.X, JitterY = jitter.Y, MotionVectorScaleX = renderW, MotionVectorScaleY = renderH,
                RenderWidth = renderW, RenderHeight = renderH, UpscaleWidth = displayW, UpscaleHeight = displayH,
                FrameTimeDelta = Math.Clamp(dt, 1, 200), PreExposure = 1, Reset = (byte)(reset ? 1 : 0),
                CameraNear = near, CameraFar = far, CameraFovAngleVertical = 2 * MathF.Atan(1 / proj[5]),
                ViewSpaceToMetersFactor = 1,
            },
        };
        if (DisableGameUpscale((Context*)context) == 0 && (renderW < displayW || renderH < displayH))
        {
            state = "the game's upscale pass was not found in this frame";
            return;
        }
        if (!RenderHook.PushCallback(context, CaptureKey, &Run, arg) || !RenderHook.PushCallback(context, Key, &Copy, arg))
        {
            state = "could not record (command memory)";
            return;
        }
        jitterOn = true;
        reset = false;
        lastRecordTick = Environment.TickCount64;
        state = $"on: {renderW}x{renderH} → {displayW}x{displayH}";
    }

    /// <summary>
    /// Turns the game's dispatches and copies at <see cref="CaptureKey"/> that come after its last draw there into
    /// no-ops (type 10: ExecuteCommands 0x140234B10 jumps from it straight to the next command, table 0x1402355F8), in
    /// the main view's recorded entries; how many. The entries (Context::PushBackCommand
    /// 0x140240CD0, GatherCommands 0x14023BEB0): per view at Ctx + view × 24 + 0x18 the first chunk, + 0x20 the
    /// write position, + 0x2C the chunk count; a chunk is 0x4000 bytes of 16-byte {u32 key, cmd*} entries, 0x3FF of
    /// them, and at + 0x3FF0 the next chunk.
    /// </summary>
    private static int DisableGameUpscale(Context* ctx)
    {
        var v = (byte*)ctx + KernelOffsets.MainView * 24 + 0x18;
        byte* head = *(byte**)v, write = *(byte**)(v + 8);
        var chunks = *(int*)(v + 0x14);
        if (head == null || write == null || chunks <= 0 || chunks > 4096)
            return 0;
        var commands = new List<nint>();
        var lastDraw = -1;
        var chunk = head;
        for (var c = 0; c < chunks && chunk != null; c++)
        {
            var last = write >= chunk && write < chunk + 0x4000;
            var end = last ? (int)((write - chunk) / 16) : 0x3FF;
            for (var i = 0; i < end; i++)
            {
                var e = chunk + i * 16;
                var cmd = *(int**)(e + 8);
                if (*(uint*)e != CaptureKey || cmd == null)
                    continue;
                if (*cmd == 5)   // Draw
                    lastDraw = commands.Count;
                commands.Add((nint)cmd);
            }
            if (last)
                break;
            chunk = *(byte**)(chunk + 0x3FF0);
        }
        var disabled = 0;
        for (var i = lastDraw + 1; lastDraw >= 0 && i < commands.Count; i++)
        {
            var type = (int*)commands[i];
            if (*type is 8 or 9 or 11)   // Dispatch, DispatchIndirect, CopySubresourceRegion
            {
                *type = 10;
                disabled++;
            }
        }
        return disabled;
    }

    private static bool Ready(KernelTexture* t) => t != null && *(nint*)((byte*)t + TextureSrv) != 0;
    private static nint D3D(KernelTexture* t) => *(nint*)((byte*)t + TextureD3D);
    private static nint Srv(KernelTexture* t) => *(nint*)((byte*)t + TextureSrv);

    /// <summary>ID3D11Texture2D::GetDesc (10): DXGI format and size.</summary>
    private static (uint Format, uint Width, uint Height) Describe(nint texture)
    {
        var d = stackalloc uint[11];
        ((delegate* unmanaged<nint, uint*, void>)(*(void***)texture)[10])(texture, d);
        return (d[4], d[0], d[1]);
    }

    // ---- building and releasing ----

    private void StartBuild((uint W, uint H, uint Format, uint Flags) want)
    {
        var device = (nint)Device.Instance()->D3D11Forwarder;
        var path = manager.ShaderPath(ShaderFile);
        pending = want;
        state = "loading FSR 4 and creating the D3D12 side";
        build.Start(device, () => (nint)Create(device, path, want.W, want.H, want.Format, want.Flags), b => Release((Block*)b));
    }

    /// <summary>Worker (PipelineBuild): the pack shader, the D3D12 pass and the views; touches no feature state.</summary>
    private static Block* Create(nint device, string path, uint width, uint height, uint format, uint flags)
    {
        var b = (Block*)NativeMemory.AllocZeroed((nuint)sizeof(Block));
        b->OutputFormat = format;
        b->Flags = flags;
        try
        {
            var source = File.ReadAllText(path);
            var code = D3DCompiler.Compile(source, path, "main", "cs_5_0", [], out var messages)
                       ?? throw new InvalidOperationException($"fsr4pack.hlsl: {messages}");
            b->Shader = Check(D3D11.CreateShader(device, D3D11.CreateComputeShaderIndex, code, out var hr), hr, "CreateComputeShader");
            b->Constants = Check(D3D11.CreateConstantBuffer(device, (uint)sizeof(PackConstants), out hr), hr, "CreateBuffer");
            // the inputs are allocated at display size: the render size may grow up to it (dynamic resolution)
            b->Pass = Fsr4Pass.Create(device, width, height, width, height, format, flags);
            b->ColorUav = Check(D3D11.CreateUnorderedAccessView(device, b->Pass->Color11, out hr), hr, "UAV (colour)");
            b->DepthUav = Check(D3D11.CreateUnorderedAccessView(device, b->Pass->Depth11, out hr), hr, "UAV (depth)");
            b->MotionUav = Check(D3D11.CreateUnorderedAccessView(device, b->Pass->Motion11, out hr), hr, "UAV (motion)");
            return b;
        }
        catch
        {
            Release(b);
            throw;
        }
    }

    private static nint Check(nint created, int hr, string what) =>
        created != 0 ? created : throw new InvalidOperationException($"{what}: hr 0x{hr:X8}");

    private void TakeBuild()
    {
        if (!build.TryTake(out var built, out var error))
            return;
        var want = pending;
        pending = null;
        if (error != null)
        {
            failed = want;
            state = error;
            log.Error($"fsr4: {error}");
            return;
        }
        if (!Enabled)
        {
            Release((Block*)built);
            return;
        }
        block = (Block*)built;
        reset = true;
        log.Info($"fsr4: {Native.Fsr4.Version} from the driver, {block->Pass->DisplayWidth}x{block->Pass->DisplayHeight}, flags 0x{block->Flags:X}");
    }

    private void Retire()
    {
        jitterOn = false;
        if (block != null)
            retired.Add(((nint)block, frame, Environment.TickCount64));
        block = null;
    }

    private static void Release(Block* b)
    {
        if (b == null)
            return;
        Fsr4Pass.Release(b->Pass);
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
            NativeGuard.Fault("fsr4", nameof(Run), e);
        }
    }

    private static void RunBody(Arg* a)
    {
        var ctx = RenderHook.D3DContext();
        var b = a->Block;
        var p = b->Pass;
        nint color = Srv(a->Color), depth = Srv(a->Depth), velocity = Srv(a->Velocity), display = D3D(a->Display);
        if (ctx == 0 || color == 0 || depth == 0 || velocity == 0 || display == 0 || p->Failed != 0)
            return;
        var (_, w, h) = Describe(display);
        if (w < p->DisplayWidth || h < p->DisplayHeight || a->Pack.Width > p->RenderWidth || a->Pack.Height > p->RenderHeight)
            return;   // resized since recording
        var start = Stopwatch.GetTimestamp();

        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            D3D11.UpdateSubresource(ctx, b->Constants, &a->Pack);
            D3D11State.SetRenderTarget(ctx, 0);
            D3D11State.CsSetConstantBuffer(ctx, b->Constants);
            var s = stackalloc nint[D3D11State.Slots];
            var u = stackalloc nint[D3D11State.Slots];
            D3D11State.CsSetShaderResources(ctx, D3D11State.Slots, s);   // nothing bound as SRV while bound as UAV
            u[0] = b->ColorUav; u[1] = b->DepthUav; u[2] = b->MotionUav;
            D3D11State.CsSetUnorderedAccessViews(ctx, D3D11State.Slots, u);
            s[0] = color; s[1] = depth; s[2] = velocity;
            D3D11State.CsSetShaderResources(ctx, D3D11State.Slots, s);
            D3D11State.CsSetShader(ctx, b->Shader);
            D3D11.Dispatch(ctx, (a->Pack.Width + 7) / 8, (a->Pack.Height + 7) / 8, 1);
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);   // also unbinds the UAVs before D3D12 reads the textures
        }

        Fsr4Pass.Run(p, ctx, &a->Dispatch, a->FfxOutputFormat);
        Volatile.Write(ref lastCpuTicks, Stopwatch.GetTimestamp() - start);
    }

    /// <summary>At E/0 + 1: the output over the display image, after the game's (moved) copy to it.</summary>
    [UnmanagedCallersOnly]
    private static void Copy(void* argument)
    {
        try
        {
            var a = (Arg*)argument;
            var p = a->Block->Pass;
            var ctx = RenderHook.D3DContext();
            var display = D3D(a->Display);
            if (ctx == 0 || display == 0 || p->Failed != 0 || p->Frames == 0)
                return;
            var (_, w, h) = Describe(display);
            if (w >= p->DisplayWidth && h >= p->DisplayHeight)
                D3D11.CopyTopLeft(ctx, display, p->Output11, p->DisplayWidth, p->DisplayHeight);
        }
        catch (Exception e)
        {
            NativeGuard.Fault("fsr4", nameof(Copy), e);
        }
    }

    public override void Dispose()
    {
        RenderHook.BeforeMainView -= Jitter;
        build.Dispose();
        Retire();
        var since = Environment.TickCount64 - lastRecordTick;
        if (lastRecordTick != 0 && since < RetireMilliseconds)
            Thread.Sleep((int)(RetireMilliseconds - since));
        foreach (var r in retired)
            Release((Block*)r.Block);
        retired.Clear();
        Native.Fsr4.Unload();   // the driver dll's patched import points into this assembly
    }
}
