using System;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVLumina.Core;
using FFXIVLumina.Native;

namespace FFXIVLumina.Diagnostics;

/// <summary>
/// Pushes observer-only type-0xE callbacks into the main view while armed. Each callback runs on whatever thread
/// executes the command list and records that thread, the D3D context and the render targets bound at that point.
/// Flags = 0: the engine does not reset state around it. The callback only reads; it does no D3D work and changes no
/// pipeline bindings.
/// </summary>
internal sealed unsafe partial class CallbackProbe
{
    /// <summary>Probe points in view 0x1E, subview C, chosen from the stage map; the dump reports what is bound there.</summary>
    public static readonly (uint Key, string Name)[] Points =
    {
        (0xC30005D0, "C/3 after local lights (a free key)"),
        (0xC8FFFFFF, "C/8 end, before stage 9"),
        (0xC90403E9, "C/9 after water reflection blur, before water surface (0x4070F)"),
        (0xC90403EC, "C/9 also before water surface (surface is 0x4070F..0x40712)"),
        (0xCCFFFFFF, "C/C after ToneMapLut (LUT bound), before bloom and ToneMapping"),
    };

    public struct Hit
    {
        public int Point;
        public uint Frame;
        public uint ThreadId;
        public long Timestamp;
        public nint D3DContext;
        public fixed long RenderTargets[5];
        public nint Depth;
    }

    private struct Arg
    {
        public int Point;
        public uint Frame;
    }

    private static readonly Hit[] Hits = new Hit[4096];
    private static int hitCount;

    private int armedFrames;
    private uint frame;

    public uint RecordThreadId { get; private set; }
    public int Pushed { get; private set; }
    public int Skipped { get; private set; }
    public static nint CallbackAddress => (nint)(delegate* unmanaged<void*, void>)&OnCommand;

    public void Arm(int frames)
    {
        Interlocked.Exchange(ref hitCount, 0);
        Pushed = 0;
        Skipped = 0;
        armedFrames = frames;
    }

    public void Disarm() => armedFrames = 0;

    public Hit[] TakeHits()
    {
        var n = Math.Min(Volatile.Read(ref hitCount), Hits.Length);
        return Hits[..n];
    }

    /// <summary>RenderHook.MainViewRecorders: pushes one callback per probe point while armed.</summary>
    public void Record(nint context)
    {
        if (armedFrames <= 0)
            return;
        armedFrames--;
        frame++;
        RecordThreadId = GetCurrentThreadId();
        for (var i = 0; i < Points.Length; i++)
        {
            if (RenderHook.PushCallback(context, Points[i].Key, &OnCommand, new Arg { Point = i, Frame = frame }))
                Pushed++;
            else
                Skipped++;
        }
    }

    [UnmanagedCallersOnly]
    private static void OnCommand(void* argument)
    {
        try
        {
            OnCommandBody(argument);
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("probe", nameof(OnCommand), e);
        }
    }

    private static void OnCommandBody(void* argument)
    {
        var index = Interlocked.Increment(ref hitCount) - 1;
        if (index >= Hits.Length)
            return;
        var arg = (Arg*)argument;
        ref var hit = ref Hits[index];
        hit.Point = arg->Point;
        hit.Frame = arg->Frame;
        hit.ThreadId = GetCurrentThreadId();
        hit.Timestamp = Stopwatch.GetTimestamp();
        var device = Device.Instance();
        var ic = device == null ? null : (byte*)device->ImmediateContext;
        if (ic == null)
            return;
        hit.D3DContext = *(nint*)(ic + KernelOffsets.IcD3DContext);
        for (var i = 0; i < 5; i++)
            hit.RenderTargets[i] = *(long*)(ic + KernelOffsets.IcRenderTargets + i * 8);
        hit.Depth = *(nint*)(ic + KernelOffsets.IcDepthStencil);
    }

    [LibraryImport("kernel32.dll")]
    [SuppressGCTransition]
    private static partial uint GetCurrentThreadId();
}
