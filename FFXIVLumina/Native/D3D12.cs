using System;
using System.Runtime.InteropServices;
using System.Threading;

namespace FFXIVLumina.Native;

/// <summary>
/// A D3D12 device next to the game's D3D11 one, on the same adapter, sharing one texture and one fence with it: the way
/// to run D3D12-only work (FSR 4, DXR) in a D3D11 game. The texture is created on the game's device and opened in D3D12
/// (D3D11 refuses D3D12-created textures from OpenSharedResource1 with E_INVALIDARG); the fence is created in D3D12 and
/// opened on the game's device. Raw vtables; indices from the Windows SDK 10.0.19041 headers:
/// ID3D12Device 8 CreateCommandQueue, 9 CreateCommandAllocator, 11 CreateComputePipelineState, 12 CreateCommandList,
/// 13 CheckFeatureSupport, 14 CreateDescriptorHeap, 16 CreateRootSignature, 19 CreateUnorderedAccessView,
/// 31 CreateSharedHandle, 32 OpenSharedHandle, 36 CreateFence; ID3D12GraphicsCommandList 9 Close, 14 Dispatch,
/// 26 ResourceBarrier, 28 SetDescriptorHeaps, 29 SetComputeRootSignature, 31 SetComputeRootDescriptorTable; ID3D12CommandQueue
/// 10 ExecuteCommandLists, 14 Signal, 15 Wait; ID3D12Fence 8 GetCompletedValue; ID3D12DescriptorHeap 9 / 10
/// Get{CPU,GPU}DescriptorHandleForHeapStart (the struct is returned through a hidden pointer, as from every C++ method);
/// ID3D11Device 5 CreateTexture2D, 40 GetImmediateContext; ID3D11Device5 67 OpenSharedFence; ID3D11DeviceContext
/// 111 Flush; ID3D11DeviceContext4 147 Signal, 148 Wait; IDXGIDevice 7 GetAdapter; IDXGIResource1 13 CreateSharedHandle.
/// </summary>
internal static unsafe partial class D3D12
{
    /// <summary>One D3D12 compute pass over a texture shared with the game's device. The command list is recorded once
    /// (same texture, same dispatch every frame) and executed again each frame.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct Sidecar
    {
        public nint Device, Queue, Allocator, List, Fence, RootSignature, Pipeline, Heap, Texture;
        public nint Texture11, Fence11, Context11;   // on the game's device; its immediate context as ID3D11DeviceContext4
        public uint Width, Height;
        public ulong Value;   // render thread: the last fence value signalled
        public int Failed;    // render thread: the HRESULT that stopped it (nothing is submitted after a failure)
    }

    private const int Objects = 12;   // the COM pointers at the start of Sidecar

    internal static readonly Guid IidDxgiDevice = new("54ec77fa-1377-44e6-8c32-88fd5f44c84c");
    internal static readonly Guid IidDevice = new("189819f1-1db6-4b57-be54-1821339b85f7");
    internal static readonly Guid IidQueue = new("0ec870a6-5d7e-4c22-8cfc-5baae07616ed");
    internal static readonly Guid IidAllocator = new("6102dee4-af59-4b09-b999-b44d73f09b24");
    internal static readonly Guid IidList = new("5b160d0f-ac1b-4185-8ba8-b3ae42a5a455");
    internal static readonly Guid IidFence = new("0a753dcf-c4d8-4b91-adf6-be5a60d95a76");
    internal static readonly Guid IidRootSignature = new("c54a6b66-72df-4ee8-8be5-a946a1429214");
    internal static readonly Guid IidPipeline = new("765a30f3-f624-4c6f-a828-ace948622445");
    internal static readonly Guid IidHeap = new("8efb471d-616c-4f49-90f7-127bb763fa51");
    internal static readonly Guid IidResource = new("696442be-a72e-4059-bc79-5b5c98040fad");
    internal static readonly Guid IidDxgiResource1 = new("30961379-4609-4a41-998e-54fe567ee0c1");
    internal static readonly Guid IidDevice5 = new("8ffde202-a0e7-45df-9e01-e837801b5ea0");
    internal static readonly Guid IidContext4 = new("917600da-f58c-4c33-98d8-3e15b390fa24");
    internal static readonly Guid IidFence11 = new("affde9d1-1df7-4bb7-8a34-0f46251dab80");

    private const int FeatureLevel11 = 0xB000;
    private const uint GenericAll = 0x10000000;
    internal const uint ListDirect = 0;              // D3D12_COMMAND_LIST_TYPE_DIRECT
    internal const uint FenceFlagShared = 0x1;
    private const uint BindShaderResource = 0x8, BindUnorderedAccess = 0x80;     // D3D11_BIND_FLAG
    private const uint MiscShared = 0x2, MiscSharedNtHandle = 0x800;             // D3D11_RESOURCE_MISC_FLAG
    private const uint DxgiSharedReadWrite = 0x80000001;
    internal const uint StateCommon = 0, StateUnorderedAccess = 0x8, AllSubresources = 0xFFFFFFFF;

    /// <summary>D3D12_RESOURCE_BARRIER of type TRANSITION (32 bytes).</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct TransitionBarrier
    {
        public uint Type, Flags;
        public nint Resource;
        public uint Subresource, StateBefore, StateAfter;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ComputePipelineDesc
    {
        public nint RootSignature;
        public void* Code;
        public nuint CodeSize;
        public uint NodeMask;
        public void* CachedBlob;
        public nuint CachedBlobSize;
        public uint Flags;
    }

    [LibraryImport("d3d12.dll", EntryPoint = "D3D12CreateDevice")]
    private static partial int D3D12CreateDevice(nint adapter, int minimumFeatureLevel, Guid* riid, nint* device);

    [LibraryImport("kernel32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    internal static partial bool CloseHandle(nint handle);

    internal static void** Vtbl(nint com) => *(void***)com;

    internal static void Check(int hr, string what)
    {
        if (hr < 0)
            throw new InvalidOperationException($"{what} failed: hr 0x{hr:X8}");
    }

    internal static nint Query(nint com, Guid iid, string what)
    {
        nint result = 0;
        Check(((delegate* unmanaged<nint, Guid*, nint*, int>)Vtbl(com)[0])(com, &iid, &result), $"QueryInterface({what})");
        return result;
    }

    /// <summary>Worker: everything for one pass over a <paramref name="width"/> × <paramref name="height"/> texture of
    /// <paramref name="format"/>, with <paramref name="computeShader"/> (cs_5_1 DXBC with an embedded root signature of
    /// one UAV table). Throws with the call that failed; nothing is left behind then.</summary>
    public static Sidecar* Create(nint device11, byte[] computeShader, uint width, uint height, uint format)
    {
        var type = ListDirect;   // an async compute queue measured the same (2026-12-08)
        var s = (Sidecar*)NativeMemory.AllocZeroed((nuint)sizeof(Sidecar));
        s->Width = width;
        s->Height = height;
        try
        {
            CreateDevice(s, device11);
            var d = s->Device;
            var dv = Vtbl(d);

            // FSR and similar passes read and write their images as typed UAVs; RGBA16F loads need this cap
            var options = stackalloc uint[15];
            Check(((delegate* unmanaged<nint, uint, void*, uint, int>)dv[13])(d, 0, options, 60), "CheckFeatureSupport");
            if (options[6] == 0)
                throw new InvalidOperationException("this GPU cannot load RGBA16F through typed UAVs (TypedUAVLoadAdditionalFormats)");

            var queueDesc = stackalloc uint[4] { type, 0, 0, 0 };
            var iid = IidQueue;
            Check(((delegate* unmanaged<nint, uint*, Guid*, nint*, int>)dv[8])(d, queueDesc, &iid, &s->Queue), "CreateCommandQueue");
            iid = IidAllocator;
            Check(((delegate* unmanaged<nint, uint, Guid*, nint*, int>)dv[9])(d, type, &iid, &s->Allocator), "CreateCommandAllocator");
            iid = IidFence;
            Check(((delegate* unmanaged<nint, ulong, uint, Guid*, nint*, int>)dv[36])(d, 0, FenceFlagShared, &iid, &s->Fence), "CreateFence");

            Share(s, device11, width, height, format);

            fixed (byte* code = computeShader)
            {
                iid = IidRootSignature;
                Check(((delegate* unmanaged<nint, uint, void*, nuint, Guid*, nint*, int>)dv[16])(
                    d, 0, code, (nuint)computeShader.Length, &iid, &s->RootSignature), "CreateRootSignature (from the shader)");
                var pso = new ComputePipelineDesc { RootSignature = s->RootSignature, Code = code, CodeSize = (nuint)computeShader.Length };
                iid = IidPipeline;
                Check(((delegate* unmanaged<nint, ComputePipelineDesc*, Guid*, nint*, int>)dv[11])(d, &pso, &iid, &s->Pipeline),
                    "CreateComputePipelineState");
            }

            var heapDesc = stackalloc uint[4] { 0, 1, 1, 0 };   // CBV_SRV_UAV, 1 descriptor, shader visible
            iid = IidHeap;
            Check(((delegate* unmanaged<nint, uint*, Guid*, nint*, int>)dv[14])(d, heapDesc, &iid, &s->Heap), "CreateDescriptorHeap");
            nuint cpu = 0;
            ulong gpu = 0;
            ((delegate* unmanaged<nint, nuint*, nuint*>)Vtbl(s->Heap)[9])(s->Heap, &cpu);
            ((delegate* unmanaged<nint, ulong*, ulong*>)Vtbl(s->Heap)[10])(s->Heap, &gpu);
            ((delegate* unmanaged<nint, nint, nint, void*, nuint, void>)dv[19])(d, s->Texture, 0, null, cpu);

            iid = IidList;
            Check(((delegate* unmanaged<nint, uint, uint, nint, nint, Guid*, nint*, int>)dv[12])(
                d, 0, type, s->Allocator, s->Pipeline, &iid, &s->List), "CreateCommandList");
            var l = s->List;
            var lv = Vtbl(l);
            var heap = s->Heap;
            // the texture is in COMMON whenever D3D11 has it; a texture cannot be promoted from COMMON to UAV implicitly
            var barrier = new TransitionBarrier
            {
                Resource = s->Texture, Subresource = AllSubresources, StateBefore = StateCommon, StateAfter = StateUnorderedAccess,
            };
            ((delegate* unmanaged<nint, uint, TransitionBarrier*, void>)lv[26])(l, 1, &barrier);
            ((delegate* unmanaged<nint, uint, nint*, void>)lv[28])(l, 1, &heap);
            ((delegate* unmanaged<nint, nint, void>)lv[29])(l, s->RootSignature);
            ((delegate* unmanaged<nint, uint, ulong, void>)lv[31])(l, 0, gpu);
            ((delegate* unmanaged<nint, uint, uint, uint, void>)lv[14])(l, (width + 7) / 8, (height + 7) / 8, 1);
            (barrier.StateBefore, barrier.StateAfter) = (StateUnorderedAccess, StateCommon);
            ((delegate* unmanaged<nint, uint, TransitionBarrier*, void>)lv[26])(l, 1, &barrier);
            Check(((delegate* unmanaged<nint, int>)lv[9])(l), "Close (command list)");
            return s;
        }
        catch
        {
            Release(s);
            throw;
        }
    }

    private static void CreateDevice(Sidecar* s, nint device11) => s->Device = CreateDevice(device11);

    /// <summary>A D3D12 device on the adapter of the game's device (D3D12 keeps one device per adapter).</summary>
    internal static nint CreateDevice(nint device11)
    {
        nint device = 0;
        var dxgi = Query(device11, IidDxgiDevice, "IDXGIDevice");
        nint adapter = 0;
        try
        {
            Check(((delegate* unmanaged<nint, nint*, int>)Vtbl(dxgi)[7])(dxgi, &adapter), "IDXGIDevice::GetAdapter");
            var iid = IidDevice;
            Check(D3D12CreateDevice(adapter, FeatureLevel11, &iid, &device), "D3D12CreateDevice");
            return device;
        }
        finally
        {
            D3DCompiler.Release(adapter);
            D3DCompiler.Release(dxgi);
        }
    }

    private static void Share(Sidecar* s, nint device11, uint width, uint height, uint format)
    {
        s->Texture = ShareTexture(device11, s->Device, width, height, format, out s->Texture11);
        s->Fence11 = ShareFence(device11, s->Device, s->Fence, out s->Context11);
    }

    /// <summary>Opens the shared D3D12 <paramref name="fence12"/> on the game's device and takes its immediate context as
    /// ID3D11DeviceContext4 (Signal / Wait on the fence); returns the ID3D11Fence. Throws; leaks nothing then.</summary>
    internal static nint ShareFence(nint device11, nint device12, nint fence12, out nint context4)
    {
        context4 = 0;
        nint device5 = 0, context = 0, fence11 = 0;
        try
        {
            device5 = Query(device11, IidDevice5, "ID3D11Device5 (Windows 10 1703 or later)");
            var handle = SharedHandle(device12, fence12, "fence");
            try
            {
                var iid = IidFence11;
                Check(((delegate* unmanaged<nint, nint, Guid*, nint*, int>)Vtbl(device5)[67])(device5, handle, &iid, &fence11),
                    "OpenSharedFence");
            }
            finally
            {
                CloseHandle(handle);
            }
            ((delegate* unmanaged<nint, nint*, void>)Vtbl(device11)[40])(device11, &context);
            if (context == 0)
                throw new InvalidOperationException("GetImmediateContext returned nothing");
            context4 = Query(context, IidContext4, "ID3D11DeviceContext4");
            return fence11;
        }
        catch
        {
            D3DCompiler.Release(fence11);
            throw;
        }
        finally
        {
            D3DCompiler.Release(context);
            D3DCompiler.Release(device5);
        }
    }

    /// <summary>A texture created on the game's device (SRV + UAV, shared through an NT handle) and opened in D3D12;
    /// returns the ID3D12Resource, <paramref name="texture11"/> the ID3D11Texture2D. Throws; leaks nothing then.</summary>
    internal static nint ShareTexture(nint device11, nint device12, uint width, uint height, uint format, out nint texture11)
    {
        texture11 = 0;
        nint resource1 = 0, texture12 = 0;
        try
        {
            // D3D11_TEXTURE2D_DESC: DEFAULT usage, one mip, SRV + UAV, shared through an NT handle
            var desc = stackalloc uint[11]
            {
                width, height, 1, 1, format, 1, 0, 0, BindShaderResource | BindUnorderedAccess, 0, MiscShared | MiscSharedNtHandle,
            };
            nint t11 = 0;
            Check(((delegate* unmanaged<nint, uint*, void*, nint*, int>)Vtbl(device11)[5])(device11, desc, null, &t11),
                "CreateTexture2D (shared)");
            texture11 = t11;
            resource1 = Query(t11, IidDxgiResource1, "IDXGIResource1");
            nint handle = 0;
            Check(((delegate* unmanaged<nint, void*, uint, char*, nint*, int>)Vtbl(resource1)[13])(
                resource1, null, DxgiSharedReadWrite, null, &handle), "IDXGIResource1::CreateSharedHandle");
            try
            {
                var iid = IidResource;
                Check(((delegate* unmanaged<nint, nint, Guid*, nint*, int>)Vtbl(device12)[32])(device12, handle, &iid, &texture12),
                    "OpenSharedHandle (texture)");
            }
            finally
            {
                CloseHandle(handle);
            }
            return texture12;
        }
        catch
        {
            D3DCompiler.Release(texture11);
            texture11 = 0;
            throw;
        }
        finally
        {
            D3DCompiler.Release(resource1);
        }
    }

    internal static nint SharedHandle(nint device, nint obj, string what)
    {
        nint handle = 0;
        Check(((delegate* unmanaged<nint, nint, void*, uint, char*, nint*, int>)Vtbl(device)[31])(device, obj, null, GenericAll, null, &handle),
            $"CreateSharedHandle ({what})");
        return handle;
    }

    /// <summary>
    /// The parts of a round trip to run, so the GPU cost of each can be measured on its own. D3D12 + WaitBack is the
    /// handover alone (D3D11 signals, the D3D12 queue waits and signals, D3D11 waits); Work adds the pass with its two
    /// state changes of the shared texture; Copies adds the image in and out. Measured, the handover and the pass cost
    /// about the same, and the copies a little more than either. Work and WaitBack need D3D12; without WaitBack only the
    /// copy in is made. Flushing the D3D11 context after its signal made no difference and is not done: D3D11 submits
    /// the signal before the wait queued after it.
    /// </summary>
    [Flags]
    public enum Parts { None = 0, Copies = 1, D3D12 = 2, WaitBack = 4, Work = 16, All = Copies | D3D12 | WaitBack | Work }

    /// <summary>
    /// Render thread, inside a callback: <paramref name="image"/> (top-left Width × Height) through the D3D12 pass and
    /// back. D3D11 copies into the shared texture and signals; the D3D12 queue waits for that, runs the pass and signals;
    /// D3D11 waits for that before copying back. Everything is queued on the CPU here, D3D12's part before D3D11's wait,
    /// so neither GPU queue can wait on work that is never submitted; a failed call stops before D3D11 would wait.
    /// Changes no D3D11 pipeline bindings. False after a failure (<see cref="Sidecar.Failed"/>).
    /// </summary>
    public static bool RoundTrip(Sidecar* s, nint context, nint image, Parts parts = Parts.All)
    {
        if (s->Failed != 0)
            return false;
        var c4 = Vtbl(s->Context11);
        var qv = Vtbl(s->Queue);
        ulong toD3D12 = s->Value + 1, toD3D11 = s->Value + 2;

        if ((parts & Parts.Copies) != 0)
            D3D11.CopyTopLeft(context, s->Texture11, image, s->Width, s->Height);
        var hr = ((delegate* unmanaged<nint, nint, ulong, int>)c4[147])(s->Context11, s->Fence11, toD3D12);
        if (hr < 0)
            return Fail(s, hr);
        s->Value = toD3D12;
        if ((parts & Parts.D3D12) == 0)
            return true;

        hr = ((delegate* unmanaged<nint, nint, ulong, int>)qv[15])(s->Queue, s->Fence, toD3D12);
        if (hr < 0)
            return Fail(s, hr);
        var list = s->List;
        if ((parts & Parts.Work) != 0)
            ((delegate* unmanaged<nint, uint, nint*, void>)qv[10])(s->Queue, 1, &list);
        hr = ((delegate* unmanaged<nint, nint, ulong, int>)qv[14])(s->Queue, s->Fence, toD3D11);
        if (hr < 0)
            return Fail(s, hr);
        s->Value = toD3D11;
        if ((parts & Parts.WaitBack) == 0)
            return true;

        hr = ((delegate* unmanaged<nint, nint, ulong, int>)c4[148])(s->Context11, s->Fence11, toD3D11);
        if (hr < 0)
            return Fail(s, hr);
        if ((parts & Parts.Copies) != 0)
            D3D11.CopyTopLeft(context, image, s->Texture11, s->Width, s->Height);
        return true;
    }

    private static bool Fail(Sidecar* s, int hr)
    {
        s->Failed = hr;
        return false;
    }

    /// <summary>Main thread or worker, once nothing records it any more: waits (up to 1 s) for the GPU to reach the last
    /// value signalled, then releases everything. A removed device completes every fence, so this cannot hang.</summary>
    public static void Release(Sidecar* s)
    {
        if (s == null)
            return;
        if (s->Fence != 0)
        {
            var getCompleted = (delegate* unmanaged<nint, ulong>)Vtbl(s->Fence)[8];
            var until = Environment.TickCount64 + 1000;
            while (getCompleted(s->Fence) < s->Value && Environment.TickCount64 < until)
                Thread.Sleep(1);
        }
        var objects = (nint*)s;
        for (var i = Objects - 1; i >= 0; i--)
            D3DCompiler.Release(objects[i]);
        NativeMemory.Free(s);
    }
}
