using System;
using System.Runtime.InteropServices;
using System.Threading;

namespace FFXIVLumina.Native;

/// <summary>
/// Runs FSR (<see cref="FidelityFx"/>) for a D3D11 game. A D3D12 device on the same adapter shares four textures with
/// the game's device: colour, depth and motion in (render size), output out (display size). <see cref="Run"/> syncs the
/// two queues with a shared fence around the upscale. The command list is re-recorded every frame over six allocators, since the CPU can
/// be several frames ahead of the GPU. Each slot also keeps a timestamp pair for the GPU time, read back when the slot
/// comes round again.
/// </summary>
internal static unsafe class FsrPass
{
    public const uint FormatColor = D3D11.FormatR16G16B16A16Float, FormatDepth = D3D11.FormatR32Float, FormatMotion = D3D11.FormatR16G16Float;
    private const int Allocators = 6;
    private const uint StateCopyDest = 0x400;
    private const uint QueryTimestamp = 2, QueryHeapTimestamp = 1, HeapReadback = 3;
    private static readonly Guid IidQueryHeap = new("0d9658ae-ed45-469e-a61d-970ec583cab4");

    [StructLayout(LayoutKind.Sequential)]
    public struct Pass
    {
        public nint Device, Queue, Allocator0, Allocator1, Allocator2, Allocator3, Allocator4, Allocator5, List, Fence, Fence11, Context11;
        public nint Color, Depth, Motion, Output;          // ID3D12Resource
        public nint Color11, Depth11, Motion11, Output11;  // ID3D11Texture2D of the same textures
        public nint QueryHeap, Readback;                   // timestamps: 2 per allocator slot, resolved into Readback
        public nint Context;                               // the FFX context (not COM)
        public ulong* Timestamps;                          // Readback, mapped
        public ulong TimestampFrequency;
        public double GpuMilliseconds;                     // render thread: the D3D12 list's GPU time, smoothed
        public uint FfxOutputFormat;                       // the output's FfxApiSurfaceFormat
        public uint RenderWidth, RenderHeight, DisplayWidth, DisplayHeight;
        public ulong Value;                                // render thread: last fence value signalled
        public fixed ulong AllocatorDone[Allocators];      // fence value that ends each allocator's last list
        public long Frames;
        public int Failed;                                 // HRESULT or 0x7F000000 | ffxReturnCode that stopped it
        public int FromDriver;                             // the context is the driver's FSR 4, not the dll's
    }

    private const int Objects = 22;   // COM pointers at the start of Pass

    /// <summary>The FfxApiSurfaceFormat FSR writes for a DXGI output format; 0 if it cannot write that one.</summary>
    public static uint FfxFormat(uint dxgiFormat) => dxgiFormat switch
    {
        FormatColor => FidelityFx.FormatRgba16F,
        D3D11.FormatR8G8B8A8Unorm => FidelityFx.FormatRgba8Unorm,
        D3D11.FormatR10G10B10A2Unorm => FidelityFx.FormatRgb10A2Unorm,
        D3D11.FormatB8G8R8A8Unorm => FidelityFx.FormatBgra8Unorm,
        _ => 0,
    };

    /// <summary>Worker or main thread: everything for upscaling <paramref name="renderWidth"/> × <paramref name="renderHeight"/>
    /// (the most a frame renders) to the display size, the output in <paramref name="outputFormat"/> (DXGI, one
    /// <see cref="FfxFormat"/> knows). <paramref name="flags"/>: FidelityFx.Create*. Throws with what failed; nothing is left
    /// behind then.</summary>
    public static Pass* Create(nint device11, uint renderWidth, uint renderHeight, uint displayWidth, uint displayHeight,
        uint outputFormat, uint flags, string sdkDll)
    {
        var p = (Pass*)NativeMemory.AllocZeroed((nuint)sizeof(Pass));
        p->FfxOutputFormat = FfxFormat(outputFormat);
        (p->RenderWidth, p->RenderHeight, p->DisplayWidth, p->DisplayHeight) = (renderWidth, renderHeight, displayWidth, displayHeight);
        try
        {
            var d = p->Device = D3D12.CreateDevice(device11);
            if (FidelityFx.Load(sdkDll) is { } error)
                throw new InvalidOperationException(error);
            var dv = D3D12.Vtbl(d);
            var queueDesc = stackalloc uint[4] { D3D12.ListDirect, 0, 0, 0 };   // a compute queue measured no faster
            var iid = D3D12.IidQueue;
            D3D12.Check(((delegate* unmanaged<nint, uint*, Guid*, nint*, int>)dv[8])(d, queueDesc, &iid, &p->Queue), "CreateCommandQueue");
            iid = D3D12.IidAllocator;
            for (var i = 0; i < Allocators; i++)
                D3D12.Check(((delegate* unmanaged<nint, uint, Guid*, nint*, int>)dv[9])(d, D3D12.ListDirect, &iid, &p->Allocator0 + i),
                    "CreateCommandAllocator");
            iid = D3D12.IidList;
            D3D12.Check(((delegate* unmanaged<nint, uint, uint, nint, nint, Guid*, nint*, int>)dv[12])(
                d, 0, D3D12.ListDirect, p->Allocator0, 0, &iid, &p->List), "CreateCommandList");
            D3D12.Check(((delegate* unmanaged<nint, int>)D3D12.Vtbl(p->List)[9])(p->List), "Close (command list)");
            iid = D3D12.IidFence;
            D3D12.Check(((delegate* unmanaged<nint, ulong, uint, Guid*, nint*, int>)dv[36])(d, 0, D3D12.FenceFlagShared, &iid, &p->Fence),
                "CreateFence");
            p->Fence11 = D3D12.ShareFence(device11, d, p->Fence, out p->Context11);

            p->Color = D3D12.ShareTexture(device11, d, renderWidth, renderHeight, FormatColor, out p->Color11);
            p->Depth = D3D12.ShareTexture(device11, d, renderWidth, renderHeight, FormatDepth, out p->Depth11);
            p->Motion = D3D12.ShareTexture(device11, d, renderWidth, renderHeight, FormatMotion, out p->Motion11);
            p->Output = D3D12.ShareTexture(device11, d, displayWidth, displayHeight, outputFormat, out p->Output11);

            var heapDesc = stackalloc uint[3] { QueryHeapTimestamp, Allocators * 2, 0 };
            iid = IidQueryHeap;
            D3D12.Check(((delegate* unmanaged<nint, uint*, Guid*, nint*, int>)dv[39])(d, heapDesc, &iid, &p->QueryHeap), "CreateQueryHeap");
            var heapProps = stackalloc uint[5] { HeapReadback, 0, 0, 0, 0 };
            var bufferDesc = stackalloc ulong[7];   // D3D12_RESOURCE_DESC (56 bytes): a BUFFER of Allocators × 16 bytes
            var b = (byte*)bufferDesc;
            *(uint*)b = 1;                                  // Dimension BUFFER
            *(ulong*)(b + 16) = Allocators * 16;            // Width
            *(uint*)(b + 24) = 1;                           // Height
            *(ushort*)(b + 28) = 1;                         // DepthOrArraySize
            *(ushort*)(b + 30) = 1;                         // MipLevels
            *(uint*)(b + 36) = 1;                           // SampleDesc.Count
            *(uint*)(b + 44) = 1;                           // Layout ROW_MAJOR
            iid = D3D12.IidResource;
            D3D12.Check(((delegate* unmanaged<nint, uint*, uint, void*, uint, void*, Guid*, nint*, int>)dv[27])(
                d, heapProps, 0, bufferDesc, StateCopyDest, null, &iid, &p->Readback), "CreateCommittedResource (readback)");
            void* mapped = null;
            D3D12.Check(((delegate* unmanaged<nint, uint, void*, void**, int>)D3D12.Vtbl(p->Readback)[8])(p->Readback, 0, null, &mapped), "Map");
            p->Timestamps = (ulong*)mapped;
            ulong frequency = 0;
            ((delegate* unmanaged<nint, ulong*, int>)D3D12.Vtbl(p->Queue)[16])(p->Queue, &frequency);   // GetTimestampFrequency
            p->TimestampFrequency = frequency;

            p->Context = FidelityFx.CreateContext(d, flags, renderWidth, renderHeight, displayWidth, displayHeight,
                out var code, out var fromDriver);
            p->FromDriver = fromDriver ? 1 : 0;
            if (p->Context == 0)
                throw new InvalidOperationException($"FSR context: {FidelityFx.ReturnCode(code)}");
            return p;
        }
        catch
        {
            Release(p);
            throw;
        }
    }

    /// <summary>
    /// Render thread, inside a callback, after the D3D11 side wrote the inputs (top-left renderWidth × renderHeight of
    /// <paramref name="desc"/>): records FSR into the command list and queues D3D11 signal → D3D12 wait, upscale,
    /// signal → D3D11 wait, so later D3D11 commands see the output. Fills in the command list and the resources of
    /// <paramref name="desc"/>; the caller sets the rest. Changes no D3D11 bindings. False after a failure
    /// (<see cref="Pass.Failed"/>); nothing is submitted then.
    /// </summary>
    public static bool Run(Pass* p, nint context11, FidelityFx.DispatchUpscale* desc)
    {
        if (p->Failed != 0)
            return false;
        var slot = (int)(p->Frames % Allocators);
        var allocator = (&p->Allocator0)[slot];
        // that allocator's list ran five frames ago and D3D11 has waited for it since; only a GPU far behind still has it
        var completed = (delegate* unmanaged<nint, ulong>)D3D12.Vtbl(p->Fence)[8];   // GetCompletedValue
        var until = Environment.TickCount64 + 100;
        while (completed(p->Fence) < p->AllocatorDone[slot])
        {
            if (Environment.TickCount64 > until)
                return Fail(p, unchecked((int)0x887A0005));   // DXGI_ERROR_DEVICE_REMOVED-like: the GPU stopped
            Thread.Yield();
        }

        if (p->AllocatorDone[slot] != 0 && p->TimestampFrequency != 0)
        {
            ulong t0 = p->Timestamps[slot * 2], t1 = p->Timestamps[slot * 2 + 1];
            if (t1 > t0)
            {
                var ms = (t1 - t0) * 1000.0 / p->TimestampFrequency;
                p->GpuMilliseconds = p->GpuMilliseconds == 0 ? ms : p->GpuMilliseconds + (ms - p->GpuMilliseconds) * 0.05;
            }
        }

        var hr = ((delegate* unmanaged<nint, int>)D3D12.Vtbl(allocator)[8])(allocator);   // allocator Reset
        if (hr < 0)
            return Fail(p, hr);
        var l = p->List;
        var lv = D3D12.Vtbl(l);
        hr = ((delegate* unmanaged<nint, nint, nint, int>)lv[10])(l, allocator, 0);   // list Reset
        if (hr < 0)
            return Fail(p, hr);

        var endQuery = (delegate* unmanaged<nint, nint, uint, uint, void>)lv[53];
        endQuery(l, p->QueryHeap, QueryTimestamp, (uint)slot * 2);

        // No barriers: textures shared from D3D11 open with ALLOW_SIMULTANEOUS_ACCESS (flags 0x24), so COMMON is promoted
        // to whatever FSR reads or writes and decays back to COMMON when the list ends (the four COMMON ↔ read / UAV
        // transitions each way measured ~0.01 ms of GPU time).
        desc->CommandList = l;
        desc->Color = FidelityFx.Resource.Texture(p->Color, FidelityFx.FormatRgba16F, p->RenderWidth, p->RenderHeight, false);
        desc->Depth = FidelityFx.Resource.Texture(p->Depth, FidelityFx.FormatR32F, p->RenderWidth, p->RenderHeight, false);
        desc->MotionVectors = FidelityFx.Resource.Texture(p->Motion, FidelityFx.FormatRg16F, p->RenderWidth, p->RenderHeight, false);
        desc->Output = FidelityFx.Resource.Texture(p->Output, p->FfxOutputFormat, p->DisplayWidth, p->DisplayHeight, true);
        var code = FidelityFx.Dispatch(p->Context, p->FromDriver != 0, desc);

        endQuery(l, p->QueryHeap, QueryTimestamp, (uint)slot * 2 + 1);
        ((delegate* unmanaged<nint, nint, uint, uint, uint, nint, ulong, void>)lv[54])(   // ResolveQueryData
            l, p->QueryHeap, QueryTimestamp, (uint)slot * 2, 2, p->Readback, (ulong)slot * 16);
        hr = ((delegate* unmanaged<nint, int>)lv[9])(l);   // Close
        if (code != 0)
            return Fail(p, 0x7F000000 | code);
        if (hr < 0)
            return Fail(p, hr);

        var c4 = D3D12.Vtbl(p->Context11);   // ID3D11DeviceContext4: 147 Signal, 148 Wait
        var qv = D3D12.Vtbl(p->Queue);       // ID3D12CommandQueue: 10 ExecuteCommandLists, 14 Signal, 15 Wait
        ulong toD3D12 = p->Value + 1, toD3D11 = p->Value + 2;
        hr = ((delegate* unmanaged<nint, nint, ulong, int>)c4[147])(p->Context11, p->Fence11, toD3D12);
        if (hr < 0)
            return Fail(p, hr);
        // no Flush: the wait below is queued after the signal in the same context, so D3D11 submits them in order
        p->Value = toD3D12;
        hr = ((delegate* unmanaged<nint, nint, ulong, int>)qv[15])(p->Queue, p->Fence, toD3D12);
        if (hr < 0)
            return Fail(p, hr);
        ((delegate* unmanaged<nint, uint, nint*, void>)qv[10])(p->Queue, 1, &l);
        hr = ((delegate* unmanaged<nint, nint, ulong, int>)qv[14])(p->Queue, p->Fence, toD3D11);
        if (hr < 0)
            return Fail(p, hr);
        p->Value = toD3D11;
        p->AllocatorDone[slot] = toD3D11;
        p->Frames++;
        hr = ((delegate* unmanaged<nint, nint, ulong, int>)c4[148])(p->Context11, p->Fence11, toD3D11);
        return hr >= 0 || Fail(p, hr);
    }

    private static bool Fail(Pass* p, int hr)
    {
        p->Failed = hr;
        return false;
    }

    /// <summary>
    /// Once nothing records it any more: waits for the GPU to finish with it, then destroys the FSR context and releases
    /// everything. If the GPU still isn't done after 3 s it is left allocated, since freeing what the GPU still uses can
    /// crash the driver. 3 s is longer than Windows takes to reset a hung GPU, after which the fence reads as done.
    /// </summary>
    public static void Release(Pass* p)
    {
        if (p == null)
            return;
        if (p->Fence != 0)
        {
            var completed = (delegate* unmanaged<nint, ulong>)D3D12.Vtbl(p->Fence)[8];
            var until = Environment.TickCount64 + 3000;
            while (completed(p->Fence) < p->Value)
            {
                if (Environment.TickCount64 > until)
                    return;
                Thread.Sleep(1);
            }
        }
        FidelityFx.DestroyContext(p->Context, p->FromDriver != 0);
        var objects = (nint*)p;
        for (var i = Objects - 1; i >= 0; i--)
            D3DCompiler.Release(objects[i]);
        NativeMemory.Free(p);
    }
}
