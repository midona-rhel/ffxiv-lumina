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

namespace FFXIVLumina.Features.D3D12Interop;

/// <summary>
/// Test of running D3D12 work inside the game's D3D11 frame (Native/D3D12.cs), the groundwork for FSR 4 and ray
/// tracing: one callback at C/C/0x200 (the image at stage C, RTM+0x4D0, after Lumina's motion blur and rain, before
/// bloom, tone map, AA and the upscaler) hands the GPU to a D3D12 device and back through a shared fence: by default
/// the handover alone, the least any D3D12 work in the frame costs. The "parts" debug setting adds the rest of a full
/// round trip (copying the image into a shared texture and back, an empty dispatch over it there: D3D12Interop/
/// invert.hlsl with INTEROP_NOOP, the image is left as it was). Its GPU range ("C/C Lumina D3D12 round trip") is the
/// cost; the render thread's CPU time for it is in the status.
/// </summary>
internal sealed unsafe class D3D12InteropFeature : Feature
{
    private const string ShaderFile = "D3D12Interop/invert.hlsl";
    private const uint Key = 0xCC000200;

    // RenderTargetManager: scene colour, the stage-C image; Kernel::Texture: engine format, ID3D11Texture2D
    private const int RtmSceneColor = 0x68, RtmStageC = 0x4D0;
    private const int TextureFormat = 0x58, TextureD3D = 0x68;
    private const uint FormatRgba16F = 0x2460;
    private const uint DxgiR16G16B16A16Float = 10;

    private const int RetireFrames = 4;
    private const long RetireMilliseconds = 500;

    [StructLayout(LayoutKind.Sequential)]
    private struct Arg
    {
        public D3D12.Sidecar* Sidecar;
        public KernelTexture* Image;
        public D3D12.Parts Parts;   // its D3D texture is read in the callback (a resize re-creates it in place)
    }

    private static long lastCpuTicks;   // render thread → main: Stopwatch ticks of the last round trip

    private readonly FeatureManager manager;
    private readonly IPluginLog log;
    private readonly PipelineBuild build = new();
    private readonly List<(nint Sidecar, long Frame, long Tick)> retired = new();
    private D3D12.Sidecar* sidecar;
    private (uint W, uint H)? pending, failed;   // size being built; size whose build failed (not retried until reload)
    private string state = "off";
    private double cpuMicroseconds;
    private long frame, lastRecordTick;

    public D3D12InteropFeature(FeatureManager manager, IPluginLog log)
    {
        this.manager = manager;
        this.log = log;
        manager.Profiler.Add("d3d12interop", "C/C Lumina D3D12 round trip", Key - 1, Key + 1);
    }

    public override string Id => "d3d12interop";
    public override string Title => "D3D12 interop test";
    public override string Summary => "Test only: sends the image through a D3D12 device and back, unchanged, to measure the cost of sharing frames with D3D12.";
    public override string Status => Enabled ? $"{state}; render thread {cpuMicroseconds:0} µs" : "off";

    /// <summary>Debug: which parts of the round trip run (D3D12.Parts). The default is the handover alone: what any
    /// D3D12 work in the frame costs at the least.</summary>
    private D3D12.Parts parts = D3D12.Parts.D3D12 | D3D12.Parts.WaitBack;

    public override IReadOnlyDictionary<string, string>? Settings => new Dictionary<string, string>
    {
        ["parts"] = parts.ToString().Replace(" ", ""),
    };

    public override bool IsDebugSetting(string name) => true;

    public override string? SetSetting(string name, string value)
    {
        if (name != "parts")
            return $"{Id} has no setting {name}";
        if (!Enum.TryParse<D3D12.Parts>(value, true, out var p))
            return "parts: comma list of Copies, D3D12, WaitBack, Work (or All, None)";
        parts = p;
        return null;
    }

    public override object DebugState => new
    {
        state,
        size = sidecar == null ? null : $"{sidecar->Width}x{sidecar->Height}",
        fenceValue = sidecar == null ? 0 : sidecar->Value,
        failedHr = sidecar == null || sidecar->Failed == 0 ? null : $"0x{sidecar->Failed:X8}",
        cpuMicroseconds,
    };

    protected override string? OnEnable()
    {
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            return "device not ready";
        state = "waiting for the image";
        return null;
    }

    protected override void OnDisable()
    {
        build.Cancel();
        pending = failed = null;
        Retire();
        state = "off";
    }

    public override void ShadersChanged()
    {
        // "Reload shader files": rebuild with the new source on the next Record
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
            D3D12.Release((D3D12.Sidecar*)r.Sidecar);
            retired.RemoveAt(i);
        }
    }

    public override void Record(nint context)
    {
        var rtm = (byte*)RenderTargetManager.Instance();
        if (rtm == null)
            return;
        var image = *(KernelTexture**)(rtm + RtmStageC);
        if (image == null)
            image = *(KernelTexture**)(rtm + RtmSceneColor);
        if (image == null || *(nint*)((byte*)image + TextureD3D) == 0)
        {
            state = "waiting for the image";
            return;
        }
        var format = *(uint*)((byte*)image + TextureFormat);
        if (format != FormatRgba16F)
        {
            state = $"image format 0x{format:X}, expected 0x{FormatRgba16F:X}: not running";
            return;
        }
        var size = (W: image->AllocatedWidth, H: image->AllocatedHeight);
        if (size.W == 0 || size.H == 0)
            return;

        if (sidecar != null && (sidecar->Width, sidecar->Height) != size)
            Retire();   // resized: a new shared texture (and command list) of the new size
        if (sidecar == null)
        {
            if (pending != size && failed != size)
                StartBuild(size.W, size.H);
            return;
        }
        if (sidecar->Failed != 0)
        {
            state = $"stopped: a fence or queue call failed (hr 0x{sidecar->Failed:X8})";
            return;
        }
        if (!RenderHook.PushCallback(context, Key, &Run, new Arg { Sidecar = sidecar, Image = image, Parts = parts }))
        {
            state = "could not record (command memory)";
            return;
        }
        lastRecordTick = Environment.TickCount64;
        state = $"on: {size.W}x{size.H} through D3D12";
    }

    private void StartBuild(uint width, uint height)
    {
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            return;
        var d3d = (nint)device->D3D11Forwarder;
        var path = manager.ShaderPath(ShaderFile);
        pending = (width, height);
        state = "creating the D3D12 device and shared texture";
        build.Start(d3d, () => Create(d3d, path, width, height), block => D3D12.Release((D3D12.Sidecar*)block));
    }

    /// <summary>Worker (PipelineBuild): reads and compiles the shader, creates the D3D12 side; touches no feature state.</summary>
    private static nint Create(nint device, string path, uint width, uint height)
    {
        var source = File.ReadAllText(path);
        var code = D3DCompiler.Compile(source, path, "main", "cs_5_1", [("INTEROP_NOOP", "1")], out var messages)
                   ?? throw new InvalidOperationException($"invert.hlsl failed: {messages}");
        return (nint)D3D12.Create(device, code, width, height, DxgiR16G16B16A16Float);
    }

    private void TakeBuild()
    {
        if (!build.TryTake(out var block, out var error))
            return;
        var size = pending;
        pending = null;
        if (error != null)
        {
            failed = size;
            state = error;
            log.Error($"d3d12interop: {error}");
            return;
        }
        sidecar = (D3D12.Sidecar*)block;
    }

    private void Retire()
    {
        if (sidecar != null)
            retired.Add(((nint)sidecar, frame, Environment.TickCount64));
        sidecar = null;
    }

    [UnmanagedCallersOnly]
    private static void Run(void* argument)
    {
        try
        {
            RunBody(argument);
        }
        catch (Exception e)
        {
            NativeGuard.Fault("d3d12interop", nameof(Run), e);
        }
    }

    private static void RunBody(void* argument)
    {
        var a = (Arg*)argument;
        var ctx = RenderHook.D3DContext();
        var image = *(nint*)((byte*)a->Image + TextureD3D);
        var s = a->Sidecar;
        // a resize between recording and now re-creates the texture in place: never copy with the old size
        if (ctx == 0 || image == 0 || a->Image->AllocatedWidth != s->Width || a->Image->AllocatedHeight != s->Height)
            return;
        var start = Stopwatch.GetTimestamp();
        if (D3D12.RoundTrip(s, ctx, image, a->Parts))
            Volatile.Write(ref lastCpuTicks, Stopwatch.GetTimestamp() - start);
    }

    public override void Dispose()
    {
        build.Dispose();
        Retire();
        var since = Environment.TickCount64 - lastRecordTick;
        if (lastRecordTick != 0 && since < RetireMilliseconds)
            Thread.Sleep((int)(RetireMilliseconds - since));
        foreach (var r in retired)
            D3D12.Release((D3D12.Sidecar*)r.Sidecar);
        retired.Clear();
    }
}
