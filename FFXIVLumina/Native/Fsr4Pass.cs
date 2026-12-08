using System;
using System.Runtime.InteropServices;
using System.Threading;

namespace FFXIVLumina.Native;

/// <summary>
/// FSR 4 for a D3D11 device: a D3D12 device on the same adapter (<see cref="D3D12"/>) with four textures shared with the
/// game's device: colour (RGBA16F), depth (R32F), motion vectors (RG16F) at render size in, the output at display size
/// out. The D3D11 side writes the inputs, <see cref="Run"/> has the D3D12 queue wait for that, upscale with the driver's
/// FSR 4 (<see cref="Fsr4"/>), and the D3D11 queue wait for the result. The command list is recorded every frame (FSR
/// writes its constants per dispatch), round three allocators. ID3D12GraphicsCommandList 10 Reset; ID3D12CommandAllocator
/// 8 Reset; ID3D12Fence 8 GetCompletedValue.
/// </summary>
internal static unsafe class Fsr4Pass
{
    public const uint FormatColor = 10, FormatDepth = 41, FormatMotion = 34;   // DXGI: RGBA16F, R32F, RG16F
    private const int Allocators = 3;
    private const uint StateNonPixelShaderResource = 0x40, StateUnorderedAccess = 0x8;

    [StructLayout(LayoutKind.Sequential)]
    public struct Pass
    {
        public nint Device, Queue, Allocator0, Allocator1, Allocator2, List, Fence, Fence11, Context11;
        public nint Color, Depth, Motion, Output;          // ID3D12Resource
        public nint Color11, Depth11, Motion11, Output11;  // ID3D11Texture2D of the same textures
        public nint Context;                               // the FFX context (not COM)
        public uint RenderWidth, RenderHeight, DisplayWidth, DisplayHeight;
        public ulong Value;                                // render thread: last fence value signalled
        public fixed ulong AllocatorDone[Allocators];      // fence value that ends each allocator's last list
        public long Frames;
        public int Failed;                                 // HRESULT or 0x7F000000 | ffxReturnCode that stopped it
    }

    private const int Objects = 17;   // COM pointers at the start of Pass

    /// <summary>Worker or main thread: everything for upscaling <paramref name="renderWidth"/> × <paramref name="renderHeight"/>
    /// (the most a frame renders) to the display size, the output in <paramref name="outputFormat"/> (DXGI, with
    /// <paramref name="ffxOutputFormat"/> its FFX surface format). <paramref name="flags"/>: Fsr4.Create*. Throws with
    /// what failed; nothing is left behind then.</summary>
    public static Pass* Create(nint device11, uint renderWidth, uint renderHeight, uint displayWidth, uint displayHeight,
        uint outputFormat, uint flags)
    {
        if (Fsr4.Load() is { } error)
            throw new InvalidOperationException(error);
        var p = (Pass*)NativeMemory.AllocZeroed((nuint)sizeof(Pass));
        (p->RenderWidth, p->RenderHeight, p->DisplayWidth, p->DisplayHeight) = (renderWidth, renderHeight, displayWidth, displayHeight);
        try
        {
            var d = p->Device = D3D12.CreateDevice(device11);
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

            p->Color = D3D12.ShareTexture(device11, d, renderWidth, renderHeight, FormatColor, out p->Color11);
            p->Depth = D3D12.ShareTexture(device11, d, renderWidth, renderHeight, FormatDepth, out p->Depth11);
            p->Motion = D3D12.ShareTexture(device11, d, renderWidth, renderHeight, FormatMotion, out p->Motion11);
            p->Output = D3D12.ShareTexture(device11, d, displayWidth, displayHeight, outputFormat, out p->Output11);

            p->Context = Fsr4.CreateContext(d, flags, renderWidth, renderHeight, displayWidth, displayHeight, out var code);
            if (p->Context == 0)
                throw new InvalidOperationException($"FSR 4 context: {Fsr4.ReturnCode(code)}");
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
    /// <paramref name="desc"/>): records FSR 4 into the command list and queues D3D11 signal → D3D12 wait, upscale,
    /// signal → D3D11 wait, so later D3D11 commands see the output. Fills in the command list and the resources of
    /// <paramref name="desc"/> (output in <paramref name="ffxOutputFormat"/>); the caller sets the rest. Changes no
    /// D3D11 bindings. False after a failure (<see cref="Pass.Failed"/>); nothing is submitted then.
    /// </summary>
    public static bool Run(Pass* p, nint context11, Fsr4.DispatchUpscale* desc, uint ffxOutputFormat)
    {
        if (p->Failed != 0)
            return false;
        var slot = (int)(p->Frames % Allocators);
        var allocator = (&p->Allocator0)[slot];
        // that allocator's list ran two frames ago and D3D11 has waited for it since; only a GPU far behind still has it
        var completed = (delegate* unmanaged<nint, ulong>)D3D12.Vtbl(p->Fence)[8];
        var until = Environment.TickCount64 + 100;
        while (completed(p->Fence) < p->AllocatorDone[slot])
        {
            if (Environment.TickCount64 > until)
                return Fail(p, unchecked((int)0x887A0005));   // DXGI_ERROR_DEVICE_REMOVED-like: the GPU stopped
            Thread.Yield();
        }

        var hr = ((delegate* unmanaged<nint, int>)D3D12.Vtbl(allocator)[8])(allocator);
        if (hr < 0)
            return Fail(p, hr);
        var l = p->List;
        var lv = D3D12.Vtbl(l);
        hr = ((delegate* unmanaged<nint, nint, nint, int>)lv[10])(l, allocator, 0);
        if (hr < 0)
            return Fail(p, hr);

        var barriers = stackalloc D3D12.TransitionBarrier[4];
        nint* resources = &p->Color;
        for (var i = 0; i < 4; i++)
            barriers[i] = new D3D12.TransitionBarrier
            {
                Resource = resources[i], Subresource = 0xFFFFFFFF, StateBefore = D3D12.StateCommon,
                StateAfter = i == 3 ? StateUnorderedAccess : StateNonPixelShaderResource,
            };
        ((delegate* unmanaged<nint, uint, D3D12.TransitionBarrier*, void>)lv[26])(l, 4, barriers);

        desc->CommandList = l;
        desc->Color = Fsr4.Resource.Texture(p->Color, Fsr4.FormatRgba16F, p->RenderWidth, p->RenderHeight, false);
        desc->Depth = Fsr4.Resource.Texture(p->Depth, Fsr4.FormatR32F, p->RenderWidth, p->RenderHeight, false);
        desc->MotionVectors = Fsr4.Resource.Texture(p->Motion, Fsr4.FormatRg16F, p->RenderWidth, p->RenderHeight, false);
        desc->Output = Fsr4.Resource.Texture(p->Output, ffxOutputFormat, p->DisplayWidth, p->DisplayHeight, true);
        var code = Fsr4.Dispatch(p->Context, desc);

        for (var i = 0; i < 4; i++)
            (barriers[i].StateBefore, barriers[i].StateAfter) = (barriers[i].StateAfter, D3D12.StateCommon);
        ((delegate* unmanaged<nint, uint, D3D12.TransitionBarrier*, void>)lv[26])(l, 4, barriers);
        hr = ((delegate* unmanaged<nint, int>)lv[9])(l);
        if (code != 0)
            return Fail(p, 0x7F000000 | code);
        if (hr < 0)
            return Fail(p, hr);

        var c4 = D3D12.Vtbl(p->Context11);
        var qv = D3D12.Vtbl(p->Queue);
        ulong toD3D12 = p->Value + 1, toD3D11 = p->Value + 2;
        hr = ((delegate* unmanaged<nint, nint, ulong, int>)c4[147])(p->Context11, p->Fence11, toD3D12);
        if (hr < 0)
            return Fail(p, hr);
        ((delegate* unmanaged<nint, void>)D3D12.Vtbl(context11)[111])(context11);   // submit the inputs and the signal now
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

    /// <summary>Once nothing records it any more: waits (up to 1 s) for the GPU to reach the last value signalled,
    /// destroys the FSR context and releases everything.</summary>
    public static void Release(Pass* p)
    {
        if (p == null)
            return;
        if (p->Fence != 0)
        {
            var completed = (delegate* unmanaged<nint, ulong>)D3D12.Vtbl(p->Fence)[8];
            var until = Environment.TickCount64 + 1000;
            while (completed(p->Fence) < p->Value && Environment.TickCount64 < until)
                Thread.Sleep(1);
        }
        Fsr4.DestroyContext(p->Context);
        var objects = (nint*)p;
        for (var i = Objects - 1; i >= 0; i--)
            D3DCompiler.Release(objects[i]);
        NativeMemory.Free(p);
    }
}
