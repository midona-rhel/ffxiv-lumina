using System;
using System.Runtime.InteropServices;

namespace FFXIVLumina.Native;

/// <summary>
/// A D3D12 device next to the game's D3D11 one, on the same adapter, and textures and fences shared between them: the
/// way to run D3D12-only work (FSR 4) in a D3D11 game. Textures are created on the game's device and opened in D3D12
/// (D3D11 refuses D3D12-created textures with E_INVALIDARG); fences are created in D3D12 and opened on the game's device.
/// </summary>
internal static unsafe partial class D3D12
{
    internal static readonly Guid IidDxgiDevice = new("54ec77fa-1377-44e6-8c32-88fd5f44c84c");
    internal static readonly Guid IidDevice = new("189819f1-1db6-4b57-be54-1821339b85f7");
    internal static readonly Guid IidQueue = new("0ec870a6-5d7e-4c22-8cfc-5baae07616ed");
    internal static readonly Guid IidAllocator = new("6102dee4-af59-4b09-b999-b44d73f09b24");
    internal static readonly Guid IidList = new("5b160d0f-ac1b-4185-8ba8-b3ae42a5a455");
    internal static readonly Guid IidFence = new("0a753dcf-c4d8-4b91-adf6-be5a60d95a76");
    internal static readonly Guid IidResource = new("696442be-a72e-4059-bc79-5b5c98040fad");
    internal static readonly Guid IidDxgiResource1 = new("30961379-4609-4a41-998e-54fe567ee0c1");
    internal static readonly Guid IidDevice5 = new("8ffde202-a0e7-45df-9e01-e837801b5ea0");
    internal static readonly Guid IidContext4 = new("917600da-f58c-4c33-98d8-3e15b390fa24");
    internal static readonly Guid IidFence11 = new("affde9d1-1df7-4bb7-8a34-0f46251dab80");

    private const int FeatureLevel11 = 0xB000;
    private const uint GenericAll = 0x10000000;
    internal const uint ListDirect = 0;              // D3D12_COMMAND_LIST_TYPE_DIRECT
    internal const uint FenceFlagShared = 0x1;
    private const uint MiscShared = 0x2, MiscSharedNtHandle = 0x800;             // D3D11_RESOURCE_MISC_FLAG
    private const uint DxgiSharedReadWrite = 0x80000001;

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

    /// <summary>Opens the shared D3D12 <paramref name="fence12"/> on the game's device and takes its immediate context as
    /// ID3D11DeviceContext4 (Signal / Wait on the fence); returns the ID3D11Fence. Cleans up after itself if it throws.</summary>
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
            ((delegate* unmanaged<nint, nint*, void>)Vtbl(device11)[40])(device11, &context);   // GetImmediateContext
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
    /// returns the ID3D12Resource, <paramref name="texture11"/> the ID3D11Texture2D. Cleans up after itself if it throws.</summary>
    internal static nint ShareTexture(nint device11, nint device12, uint width, uint height, uint format, out nint texture11)
    {
        texture11 = 0;
        nint resource1 = 0, texture12 = 0;
        try
        {
            var t11 = D3D11Views.CreateTexture(device11, width, height, 1, 1, format,
                D3D11.BindShaderResource | D3D11.BindUnorderedAccess, MiscShared | MiscSharedNtHandle, out var hr);
            Check(hr, "CreateTexture2D (shared)");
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
}
