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
/// Replaces the game's FSR 1 with FSR 4 from the AMD driver, while the game's upscaler is set to FSR.
/// Below 100% 3D resolution it upscales; at 100% it is anti-aliasing only.
/// - Jitter: the game doesn't jitter with FSR 1, so FSR's offset goes into the projection before the main view is
///   recorded. The game's velocity already has the jitter removed.
/// - Input: FSR 1 overwrites the render-size image, so its dispatches are turned into no-ops
///   (<see cref="DisableGameUpscale"/>). Our callback runs after them, packs colour/depth/velocity and runs FSR 4.
/// - Output: copied over the display image just before the UI draws.
/// Turn edge smoothing off: with FXAA, FSR 4 gets an already blurred image.
/// </summary>
internal sealed unsafe class Fsr4Feature : Feature
{
    private const string ShaderFile = "Fsr4/fsr4pack.hlsl";
    private const uint CaptureKey = 0xCDFFFFFF, Key = 0xCE000001;

    private const int RtmImage = 0x258;                       // tone mapped image, render size (after FXAA if on)
    private const int RtmDisplay = 0x370;                     // display image the UI draws on
    private const int RtmDepthCopy = 0x88;
    private const int RtmVelocity = 0x650;
    private const int RtmRenderSize = 0x428;
    private const int TextureD3D = 0x68, TextureSrv = 0x70;   // Kernel::Texture
    private const int CamProj = 0x50;                         // Render::Camera, jittered projection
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
        public PackConstants Pack;
        public Native.Fsr4.DispatchUpscale Dispatch;
    }

    private static long lastCpuTicks;   // render thread → main
    private static readonly List<nint> UpscaleCommands = new();   // DisableGameUpscale, main thread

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
        failed = block == null || block->Pass->Failed == 0 ? null : $"0x{block->Pass->Failed:X8}",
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
        return null;
    }

    protected override void OnDisable()
    {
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

    /// <summary>This frame's Halton offset into the jittered projection, while FSR 4 ran last frame (the game has no
    /// jitter of its own with FSR 1, so M31 / M32 are 0 before this).</summary>
    public override void BeforeMainView()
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
        var displayDesc = D3D11.GetDesc(D3D(display));
        uint outputFormat = displayDesc.Format, outputW = displayDesc.Width, outputH = displayDesc.Height;
        if (Fsr4Pass.FfxFormat(outputFormat) == 0)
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
            Block = block, Color = color, Depth = depth, Velocity = velocity, Display = display,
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
    /// Turns the game's dispatches and copies at <see cref="CaptureKey"/> after its last draw there into no-ops
    /// (command type 10, which the executor skips). Returns how many it changed.
    /// Per view at ctx + view × 24: +0x18 first chunk, +0x20 write position, +0x2C chunk count. A chunk holds 0x3FF
    /// 16-byte {u32 key, cmd*} entries, with the next chunk at +0x3FF0.
    /// </summary>
    private static int DisableGameUpscale(Context* ctx)
    {
        var v = (byte*)ctx + KernelOffsets.MainView * 24 + 0x18;
        byte* head = *(byte**)v, write = *(byte**)(v + 8);
        var chunks = *(int*)(v + 0x14);
        if (head == null || write == null || chunks <= 0 || chunks > 4096)
            return 0;
        var commands = UpscaleCommands;   // dispatches and copies since the last draw at the key
        commands.Clear();
        var drawn = false;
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
                {
                    commands.Clear();
                    drawn = true;
                }
                else if (*cmd is 8 or 9 or 11)   // Dispatch, DispatchIndirect, CopySubresourceRegion
                    commands.Add((nint)cmd);
            }
            if (last)
                break;
            chunk = *(byte**)(chunk + 0x3FF0);
        }
        if (!drawn)
            return 0;
        foreach (var cmd in commands)
            *(int*)cmd = 10;
        return commands.Count;
    }

    private static bool Ready(KernelTexture* t) => t != null && Srv(t) != 0;
    private static nint D3D(KernelTexture* t) => *(nint*)((byte*)t + TextureD3D);
    private static nint Srv(KernelTexture* t) => *(nint*)((byte*)t + TextureSrv);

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
        var d = D3D11.GetDesc(display);
        if (d.Width < p->DisplayWidth || d.Height < p->DisplayHeight || a->Pack.Width > p->RenderWidth || a->Pack.Height > p->RenderHeight)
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

        Fsr4Pass.Run(p, ctx, &a->Dispatch);
        Volatile.Write(ref lastCpuTicks, Stopwatch.GetTimestamp() - start);
    }

    /// <summary>Copies FSR 4's output over the display image, just before the UI draws.</summary>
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
            var d = D3D11.GetDesc(display);
            if (d.Width >= p->DisplayWidth && d.Height >= p->DisplayHeight)
                D3D11.CopyTopLeft(ctx, display, p->Output11, p->DisplayWidth, p->DisplayHeight);
        }
        catch (Exception e)
        {
            NativeGuard.Fault("fsr4", nameof(Copy), e);
        }
    }

    public override void Dispose()
    {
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
