using System;
using System.Runtime.InteropServices;
using System.Threading;

namespace FFXIVLumina.Native;

/// <summary>
/// Runs FidelityFX FSR (<see cref="FidelityFx"/>) on a sibling D3D12 device for a D3D11 game.
/// Shares color, depth, motion, and output textures plus a cross-API fence between D3D11 and D3D12,
/// rotating across six command allocators with a GPU timestamp pair per slot.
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
        public nint Color11, Depth11, Motion11, Output11;  // shared ID3D11Texture2D
        public nint QueryHeap, Readback;                   // timestamp query heap + mapped readback buffer
        public nint Context;                               // FidelityFX upscale context
        public ulong* Timestamps;
        public ulong TimestampFrequency;
        public double GpuMilliseconds;                     // smoothed D3D12 dispatch time
        public uint FfxOutputFormat;
        public uint RenderWidth, RenderHeight, DisplayWidth, DisplayHeight;
        public ulong Value;                                // latest fence value signalled
        public fixed ulong AllocatorDone[Allocators];      // fence value when each allocator becomes reusable
        public long Frames;
        public int Failed;                                 // HRESULT or 0x7F000000 | ffxReturnCode
        public int FromDriver;                             // 1 when using the AMD driver's FSR 4 provider
    }

    private const int Objects = 22; // leading COM pointers released in Release()

    /// <summary>Maps a DXGI output format to its FfxApiSurfaceFormat, or 0 if unsupported.</summary>
    public static uint FfxFormat(uint dxgiFormat) => dxgiFormat switch
    {
        FormatColor => FidelityFx.FormatRgba16F,
        D3D11.FormatR8G8B8A8Unorm => FidelityFx.FormatRgba8Unorm,
        D3D11.FormatR10G10B10A2Unorm => FidelityFx.FormatRgb10A2Unorm,
        D3D11.FormatB8G8R8A8Unorm => FidelityFx.FormatBgra8Unorm,
        _ => 0,
    };

    /// <summary>Creates the D3D12 device, shared textures/fence, timestamp readback, and FSR context.</summary>
    public static Pass* Create(nint device11, uint renderWidth, uint renderHeight, uint displayWidth, uint displayHeight,
        uint outputFormat, uint flags, string sdkDll)
    {
        var p = (Pass*)NativeMemory.AllocZeroed((nuint)sizeof(Pass));
        p->FfxOutputFormat = FfxFormat(outputFormat);
        (p->RenderWidth, p->RenderHeight, p->DisplayWidth, p->DisplayHeight) = (renderWidth, renderHeight, displayWidth, displayHeight);
        try
        {
            // Create D3D12 device, direct queue, command allocators, closed command list, and shared fence
            var d = p->Device = D3D12.CreateDevice(device11);
            if (FidelityFx.Load(sdkDll) is { } error)
                throw new InvalidOperationException(error);
            var dv = D3D12.Vtbl(d);
            var queueDesc = stackalloc uint[4] { D3D12.ListDirect, 0, 0, 0 };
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

            // Share input and output textures between the game's D3D11 device and D3D12
            p->Color = D3D12.ShareTexture(device11, d, renderWidth, renderHeight, FormatColor, out p->Color11);
            p->Depth = D3D12.ShareTexture(device11, d, renderWidth, renderHeight, FormatDepth, out p->Depth11);
            p->Motion = D3D12.ShareTexture(device11, d, renderWidth, renderHeight, FormatMotion, out p->Motion11);
            p->Output = D3D12.ShareTexture(device11, d, displayWidth, displayHeight, outputFormat, out p->Output11);

            // Set up D3D12 GPU timestamp query heap and mapped readback buffer
            var heapDesc = stackalloc uint[3] { QueryHeapTimestamp, Allocators * 2, 0 };
            iid = IidQueryHeap;
            D3D12.Check(((delegate* unmanaged<nint, uint*, Guid*, nint*, int>)dv[39])(d, heapDesc, &iid, &p->QueryHeap), "CreateQueryHeap");
            var heapProps = stackalloc uint[5] { HeapReadback, 0, 0, 0, 0 };
            var bufferDesc = stackalloc ulong[7]; // D3D12_RESOURCE_DESC (BUFFER of Allocators * 16 bytes)
            var b = (byte*)bufferDesc;
            *(uint*)b = 1;                        // Dimension = BUFFER
            *(ulong*)(b + 16) = Allocators * 16;  // Width
            *(uint*)(b + 24) = 1;                 // Height
            *(ushort*)(b + 28) = 1;               // DepthOrArraySize
            *(ushort*)(b + 30) = 1;               // MipLevels
            *(uint*)(b + 36) = 1;                 // SampleDesc.Count
            *(uint*)(b + 44) = 1;                 // Layout = ROW_MAJOR
            iid = D3D12.IidResource;
            D3D12.Check(((delegate* unmanaged<nint, uint*, uint, void*, uint, void*, Guid*, nint*, int>)dv[27])(
                d, heapProps, 0, bufferDesc, StateCopyDest, null, &iid, &p->Readback), "CreateCommittedResource (readback)");
            void* mapped = null;
            D3D12.Check(((delegate* unmanaged<nint, uint, void*, void**, int>)D3D12.Vtbl(p->Readback)[8])(p->Readback, 0, null, &mapped), "Map");
            p->Timestamps = (ulong*)mapped;
            ulong frequency = 0;
            ((delegate* unmanaged<nint, ulong*, int>)D3D12.Vtbl(p->Queue)[16])(p->Queue, &frequency);
            p->TimestampFrequency = frequency;

            // Create the FidelityFX upscaling context (driver FSR 4 if available, otherwise bundled FSR 3.1)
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
    /// Records the FSR upscale and timestamps into the next D3D12 command list without touching D3D11.
    /// Returns the allocator slot to pass to <see cref="Submit"/>, or -1 on failure.
    /// </summary>
    public static int Record(Pass* p, FidelityFx.DispatchUpscale* desc)
    {
        if (p->Failed != 0)
            return -1;
        var slot = (int)(p->Frames % Allocators);
        var allocator = (&p->Allocator0)[slot];

        // Wait for this allocator slot to finish from 6 frames ago
        var completed = (delegate* unmanaged<nint, ulong>)D3D12.Vtbl(p->Fence)[8];
        var until = Environment.TickCount64 + 100;
        while (completed(p->Fence) < p->AllocatorDone[slot])
        {
            if (Environment.TickCount64 > until)
            {
                Fail(p, unchecked((int)0x887A0005));
                return -1;
            }
            Thread.Yield();
        }

        // Read back the previous GPU timestamp pair for this slot
        if (p->AllocatorDone[slot] != 0 && p->TimestampFrequency != 0)
        {
            ulong t0 = p->Timestamps[slot * 2], t1 = p->Timestamps[slot * 2 + 1];
            if (t1 > t0)
            {
                var ms = (t1 - t0) * 1000.0 / p->TimestampFrequency;
                p->GpuMilliseconds = p->GpuMilliseconds == 0 ? ms : p->GpuMilliseconds + (ms - p->GpuMilliseconds) * 0.05;
            }
        }

        // Reset allocator and command list, then record FSR dispatch bracketed by timestamps
        var hr = ((delegate* unmanaged<nint, int>)D3D12.Vtbl(allocator)[8])(allocator);
        if (hr < 0)
        {
            Fail(p, hr);
            return -1;
        }
        var l = p->List;
        var lv = D3D12.Vtbl(l);
        hr = ((delegate* unmanaged<nint, nint, nint, int>)lv[10])(l, allocator, 0);
        if (hr < 0)
        {
            Fail(p, hr);
            return -1;
        }

        var endQuery = (delegate* unmanaged<nint, nint, uint, uint, void>)lv[53];
        endQuery(l, p->QueryHeap, QueryTimestamp, (uint)slot * 2);

        // Shared D3D11 textures open with ALLOW_SIMULTANEOUS_ACCESS, so COMMON promotes/decays without explicit barriers
        desc->CommandList = l;
        desc->Color = FidelityFx.Resource.Texture(p->Color, FidelityFx.FormatRgba16F, p->RenderWidth, p->RenderHeight, false);
        desc->Depth = FidelityFx.Resource.Texture(p->Depth, FidelityFx.FormatR32F, p->RenderWidth, p->RenderHeight, false);
        desc->MotionVectors = FidelityFx.Resource.Texture(p->Motion, FidelityFx.FormatRg16F, p->RenderWidth, p->RenderHeight, false);
        desc->Output = FidelityFx.Resource.Texture(p->Output, p->FfxOutputFormat, p->DisplayWidth, p->DisplayHeight, true);
        var code = FidelityFx.Dispatch(p->Context, p->FromDriver != 0, desc);

        endQuery(l, p->QueryHeap, QueryTimestamp, (uint)slot * 2 + 1);
        ((delegate* unmanaged<nint, nint, uint, uint, uint, nint, ulong, void>)lv[54])(
            l, p->QueryHeap, QueryTimestamp, (uint)slot * 2, 2, p->Readback, (ulong)slot * 16);
        hr = ((delegate* unmanaged<nint, int>)lv[9])(l);
        if (code != 0)
        {
            Fail(p, 0x7F000000 | code);
            return -1;
        }
        if (hr < 0)
        {
            Fail(p, hr);
            return -1;
        }
        return slot;
    }

    /// <summary>
    /// Synchronizes the queues around the recorded D3D12 upscale:
    /// D3D11 Signal + Flush -> D3D12 Wait -> ExecuteCommandLists -> D3D12 Signal -> D3D11 Wait.
    /// </summary>
    public static bool Submit(Pass* p, int slot)
    {
        if (p->Failed != 0 || slot < 0)
            return false;
        var l = p->List;
        var c4 = D3D12.Vtbl(p->Context11); // ID3D11DeviceContext4: 111 Flush, 147 Signal, 148 Wait
        var qv = D3D12.Vtbl(p->Queue);     // ID3D12CommandQueue: 10 ExecuteCommandLists, 14 Signal, 15 Wait
        ulong toD3D12 = p->Value + 1, toD3D11 = p->Value + 2;

        // Hand off packed D3D11 inputs to D3D12 and flush so the Signal reaches the GPU immediately
        var hr = ((delegate* unmanaged<nint, nint, ulong, int>)c4[147])(p->Context11, p->Fence11, toD3D12);
        if (hr < 0)
            return Fail(p, hr);
        ((delegate* unmanaged<nint, void>)c4[111])(p->Context11);
        p->Value = toD3D12;

        // Wait on D3D12, execute FSR, and signal back to D3D11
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

    public static bool Run(Pass* p, nint context11, FidelityFx.DispatchUpscale* desc) =>
        Record(p, desc) is var slot && slot >= 0 && Submit(p, slot);

    private static bool Fail(Pass* p, int hr)
    {
        p->Failed = hr;
        return false;
    }

    /// <summary>Waits for the GPU to finish all queued D3D12 work, then destroys the FSR context and COM objects.</summary>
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
                    return; // leave allocated if the GPU hung to avoid crashing the driver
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
