using System;
using System.Runtime.InteropServices;

namespace FFXIVLumina.Native;

/// <summary>
/// ID3D11Device object creation and the few ID3D11DeviceContext calls Lumina's own passes make, through raw vtables.
/// Indices are the method order of ID3D11DeviceVtbl / ID3D11DeviceContextVtbl in the Windows SDK's d3d11.h
/// (10.0.26100.0, checked by extracting both vtables from the header):
/// device 3 CreateBuffer, 5 CreateTexture2D, 7 CreateShaderResourceView, 8 CreateUnorderedAccessView,
/// 12 CreateVertexShader, 15 CreatePixelShader, 18 CreateComputeShader, 20 CreateBlendState,
/// 21 CreateDepthStencilState, 22 CreateRasterizerState;
/// context 13 Draw, 41 Dispatch, 46 CopySubresourceRegion, 48 UpdateSubresource (the binding calls are in <see cref="D3D11State"/>).
/// The device is free-threaded (created without D3D11_CREATE_DEVICE_SINGLETHREADED), so creation may run on the main
/// thread; the immediate context belongs to the render thread while a frame executes.
/// </summary>
internal static unsafe class D3D11
{
    // DXGI_FORMAT
    public const uint FormatR16G16B16A16Float = 10;
    public const uint FormatR11G11B10Float = 26;
    public const uint FormatR10G10B10A2Unorm = 24;
    public const uint FormatR8G8B8A8Unorm = 28;
    public const uint FormatR16G16Float = 34;
    public const uint FormatR32Typeless = 39;
    public const uint FormatR32Float = 41;
    public const uint FormatB8G8R8A8Unorm = 87;

    // D3D11_BIND_FLAG
    public const uint BindConstantBuffer = 0x4;
    public const uint BindShaderResource = 0x8;
    public const uint BindUnorderedAccess = 0x80;

    // D3D11_RESOURCE_MISC_FLAG
    public const uint MiscDrawIndirectArgs = 0x10;
    public const uint MiscBufferAllowRawViews = 0x20;

    [StructLayout(LayoutKind.Sequential)]
    public struct Texture2DDesc
    {
        public uint Width, Height, MipLevels, ArraySize, Format, SampleCount, SampleQuality, Usage, BindFlags,
                    CpuAccessFlags, MiscFlags;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct BufferDesc
    {
        public uint ByteWidth, Usage, BindFlags, CpuAccessFlags, MiscFlags, StructureByteStride;
    }

    /// <summary>D3D11_RENDER_TARGET_BLEND_DESC (7 × 4 bytes, then the UINT8 write mask, padded to 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct RenderTargetBlendDesc
    {
        public int BlendEnable;
        public int SrcBlend, DestBlend, BlendOp, SrcBlendAlpha, DestBlendAlpha, BlendOpAlpha;
        public byte WriteMask;
        private byte pad0, pad1, pad2;
    }

    /// <summary>D3D11_BLEND_DESC with the 8 render targets (264 bytes).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct BlendDesc
    {
        public int AlphaToCoverageEnable, IndependentBlendEnable;
        public RenderTargetBlendDesc Rt0, Rt1, Rt2, Rt3, Rt4, Rt5, Rt6, Rt7;
    }

    // D3D11_BLEND / D3D11_BLEND_OP
    public const int BlendZero = 1, BlendOne = 2, BlendSrcColor = 3, BlendSrcAlpha = 5, BlendInvSrcAlpha = 6, BlendOpAdd = 1;

    /// <summary>D3D11_DEPTH_STENCIL_DESC (52 bytes).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct DepthStencilDesc
    {
        public int DepthEnable, DepthWriteMask, DepthFunc, StencilEnable;
        public byte StencilReadMask, StencilWriteMask;
        private short pad;
        public int FrontFail, FrontDepthFail, FrontPass, FrontFunc;
        public int BackFail, BackDepthFail, BackPass, BackFunc;
    }

    /// <summary>D3D11_RASTERIZER_DESC (40 bytes).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct RasterizerDesc
    {
        public int FillMode, CullMode, FrontCounterClockwise, DepthBias;
        public float DepthBiasClamp, SlopeScaledDepthBias;
        public int DepthClipEnable, ScissorEnable, MultisampleEnable, AntialiasedLineEnable;
    }

    /// <summary>D3D11_VIEWPORT.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct Viewport
    {
        public float TopLeftX, TopLeftY, Width, Height, MinDepth, MaxDepth;
    }

    private static void** Vtbl(nint com) => *(void***)com;

    /// <summary>ID3D11Texture2D::GetDesc (10).</summary>
    public static Texture2DDesc GetDesc(nint texture)
    {
        Texture2DDesc d;
        ((delegate* unmanaged<nint, Texture2DDesc*, void>)Vtbl(texture)[10])(texture, &d);
        return d;
    }

    /// <summary>A DEFAULT-usage 2D texture, one mip, no initial data (CreateTexture2D, 5); 0 on failure.</summary>
    public static nint CreateTexture2D(nint device, uint width, uint height, uint format, uint bindFlags, out int hr)
    {
        var desc = new Texture2DDesc
        {
            Width = width, Height = height, MipLevels = 1, ArraySize = 1, Format = format, SampleCount = 1,
            BindFlags = bindFlags,
        };
        nint texture = 0;
        hr = ((delegate* unmanaged<nint, Texture2DDesc*, void*, nint*, int>)Vtbl(device)[5])(device, &desc, null, &texture);
        return hr < 0 ? 0 : texture;
    }

    /// <summary>A view of the whole resource in its own format (null desc; CreateShaderResourceView, 7).</summary>
    public static nint CreateShaderResourceView(nint device, nint resource, out int hr, uint format = 0)
    {
        // A typed view of mip 0 of a typeless 2D texture.
        uint* desc = stackalloc uint[6] { format, 4, 0, 1, 0, 0 };
        nint view = 0;
        hr = ((delegate* unmanaged<nint, nint, void*, nint*, int>)Vtbl(device)[7])(device, resource, format == 0 ? null : desc, &view);
        return hr < 0 ? 0 : view;
    }

    /// <summary>ID3D11DeviceContext::CopyResource (47) between two 2D textures, checked when it runs: nothing is copied
    /// unless both have the same size, sample count and format family. False when nothing was copied.</summary>
    public static bool CopyResource(nint context, nint destination, nint source)
    {
        if (context == 0 || destination == 0 || source == 0)
            return false;
        var d = GetDesc(destination);
        var s = GetDesc(source);
        if (d.Width != s.Width || d.Height != s.Height || !CanCopy(d, s))
            return false;
        ((delegate* unmanaged<nint, nint, nint, void>)Vtbl(context)[47])(context, destination, source);
        return true;
    }


    /// <summary>A UAV of mip 0 in the resource's format (null desc; CreateUnorderedAccessView, 8).</summary>
    public static nint CreateUnorderedAccessView(nint device, nint resource, out int hr)
    {
        nint view = 0;
        hr = ((delegate* unmanaged<nint, nint, void*, nint*, int>)Vtbl(device)[8])(device, resource, null, &view);
        return hr < 0 ? 0 : view;
    }

    /// <summary>A 2D render-target view of mip 0 in <paramref name="format"/> (CreateRenderTargetView, 9).</summary>
    public static nint CreateRenderTargetView(nint device, nint resource, uint format, out int hr)
    {
        var desc = stackalloc uint[5] { format, 4, 0, 0, 0 }; // D3D11_RTV_DIMENSION_TEXTURE2D, mip 0
        nint view = 0;
        hr = ((delegate* unmanaged<nint, nint, uint*, nint*, int>)Vtbl(device)[9])(device, resource, desc, &view);
        return hr < 0 ? 0 : view;
    }

    /// <summary>A DEFAULT-usage raw buffer (CreateBuffer, 3).</summary>
    public static nint CreateRawBuffer(nint device, uint byteWidth, uint bindFlags, uint miscFlags, out int hr)
    {
        var desc = new BufferDesc { ByteWidth = byteWidth, BindFlags = bindFlags, MiscFlags = miscFlags };
        nint buffer = 0;
        hr = ((delegate* unmanaged<nint, BufferDesc*, void*, nint*, int>)Vtbl(device)[3])(device, &desc, null, &buffer);
        return hr < 0 ? 0 : buffer;
    }

    /// <summary>A DEFAULT-usage constant buffer, filled with UpdateSubresource (CreateBuffer, 3).</summary>
    public static nint CreateConstantBuffer(nint device, uint byteWidth, out int hr)
    {
        var desc = new BufferDesc { ByteWidth = (byteWidth + 15) & ~15u, BindFlags = BindConstantBuffer };
        nint buffer = 0;
        hr = ((delegate* unmanaged<nint, BufferDesc*, void*, nint*, int>)Vtbl(device)[3])(device, &desc, null, &buffer);
        return hr < 0 ? 0 : buffer;
    }

    public static nint CreateStructuredBuffer(nint device, uint count, uint stride, uint bindFlags, out int hr)
    {
        var desc = new BufferDesc
        {
            ByteWidth = checked(count * stride), StructureByteStride = stride,
            BindFlags = bindFlags, MiscFlags = 0x40, // BUFFER_STRUCTURED
        };
        nint buffer = 0;
        hr = ((delegate* unmanaged<nint, BufferDesc*, void*, nint*, int>)Vtbl(device)[3])(device, &desc, null, &buffer);
        return hr < 0 ? 0 : buffer;
    }

    /// <summary>CreateComputeShader (18), CreateVertexShader (12), CreatePixelShader (15): same signature
    /// (bytecode, length, class linkage, out shader).</summary>
    public static nint CreateShader(nint device, int vtableIndex, byte[] bytecode, out int hr)
    {
        nint shader = 0;
        fixed (byte* b = bytecode)
            hr = ((delegate* unmanaged<nint, void*, nuint, nint, nint*, int>)Vtbl(device)[vtableIndex])(
                device, b, (nuint)bytecode.Length, 0, &shader);
        return hr < 0 ? 0 : shader;
    }

    public const int CreateVertexShaderIndex = 12;
    public const int CreatePixelShaderIndex = 15;
    public const int CreateComputeShaderIndex = 18;

    public static nint CreateBlendState(nint device, in BlendDesc desc, out int hr)
    {
        nint state = 0;
        fixed (BlendDesc* d = &desc)
            hr = ((delegate* unmanaged<nint, BlendDesc*, nint*, int>)Vtbl(device)[20])(device, d, &state);
        return hr < 0 ? 0 : state;
    }

    public static nint CreateDepthStencilState(nint device, in DepthStencilDesc desc, out int hr)
    {
        nint state = 0;
        fixed (DepthStencilDesc* d = &desc)
            hr = ((delegate* unmanaged<nint, DepthStencilDesc*, nint*, int>)Vtbl(device)[21])(device, d, &state);
        return hr < 0 ? 0 : state;
    }

    public static nint CreateRasterizerState(nint device, in RasterizerDesc desc, out int hr)
    {
        nint state = 0;
        fixed (RasterizerDesc* d = &desc)
            hr = ((delegate* unmanaged<nint, RasterizerDesc*, nint*, int>)Vtbl(device)[22])(device, d, &state);
        return hr < 0 ? 0 : state;
    }

    // ---- context ----

    /// <summary>ID3D11DeviceContext::Draw (13).</summary>
    public static void Draw(nint ctx, uint vertexCount, uint startVertex) =>
        ((delegate* unmanaged<nint, uint, uint, void>)Vtbl(ctx)[13])(ctx, vertexCount, startVertex);

    /// <summary>ID3D11DeviceContext::DrawInstancedIndirect (40).</summary>
    public static void DrawInstancedIndirect(nint ctx, nint args, uint offset) =>
        ((delegate* unmanaged<nint, nint, uint, void>)Vtbl(ctx)[40])(ctx, args, offset);

    /// <summary>ID3D11DeviceContext::Dispatch (41).</summary>
    public static void Dispatch(nint ctx, uint x, uint y, uint z) =>
        ((delegate* unmanaged<nint, uint, uint, uint, void>)Vtbl(ctx)[41])(ctx, x, y, z);

    /// <summary>ID3D11DeviceContext::DispatchIndirect (42).</summary>
    public static void DispatchIndirect(nint ctx, nint args, uint offset) =>
        ((delegate* unmanaged<nint, nint, uint, void>)Vtbl(ctx)[42])(ctx, args, offset);

    /// <summary>ID3D11DeviceContext::CopySubresourceRegion (46): the top-left width × height of subresource 0 of
    /// <paramref name="source"/> to (0, 0) of subresource 0 of <paramref name="destination"/> (2D textures).
    /// A copy changes no pipeline bindings.</summary>
    /// <remarks>Checked when it runs, because either texture may have been made for another render size than the one
    /// recorded: the box is cut to both textures, and nothing is copied between different sample counts or format
    /// families, or from part of a depth-stencil texture. False when nothing was copied.</remarks>
    public static bool CopyTopLeft(nint ctx, nint destination, nint source, uint width, uint height)
    {
        if (ctx == 0 || destination == 0 || source == 0)
            return false;
        var d = GetDesc(destination);
        var s = GetDesc(source);
        width = System.Math.Min(width, System.Math.Min(d.Width, s.Width));
        height = System.Math.Min(height, System.Math.Min(d.Height, s.Height));
        if (width == 0 || height == 0 || !CanCopy(d, s))
            return false;
        var depth = ((d.BindFlags | s.BindFlags) & BindDepthStencil) != 0;
        if (depth && (d.Width != s.Width || d.Height != s.Height || width != s.Width || height != s.Height))
            return false;   // a depth-stencil texture is copied whole
        var box = stackalloc uint[6] { 0, 0, 0, width, height, 1 }; // D3D11_BOX left, top, front, right, bottom, back
        ((delegate* unmanaged<nint, nint, uint, uint, uint, uint, nint, uint, uint*, void>)Vtbl(ctx)[46])(
            ctx, destination, 0, 0, 0, 0, source, 0, depth ? null : box);
        return true;
    }

    private const uint BindDepthStencil = 0x40;

    private static bool CanCopy(in Texture2DDesc d, in Texture2DDesc s) =>
        d.SampleCount == s.SampleCount && CopyFamily(d.Format) == CopyFamily(s.Format);

    // The first DXGI_FORMAT of each family CopySubresourceRegion copies within (a TYPELESS format and its typed
    // ones), R32G32B32A32 to A8. Later formats must match exactly, except within B8G8R8A8 and within B8G8R8X8.
    private static ReadOnlySpan<byte> FamilyStarts => [1, 5, 9, 15, 19, 23, 26, 27, 33, 39, 44, 48, 53, 60, 65];

    private static uint CopyFamily(uint format)
    {
        switch (format)
        {
            case 87 or 90 or 91: return 87;   // B8G8R8A8 UNORM, TYPELESS, UNORM_SRGB
            case 88 or 92 or 93: return 88;   // B8G8R8X8
        }
        if (format == 0 || format > 65)
            return format;
        var family = 0u;
        foreach (var start in FamilyStarts)
            if (start <= format)
                family = start;
        return family;
    }

    /// <summary>ID3D11DeviceContext::UpdateSubresource (48), whole subresource 0.</summary>
    public static void UpdateSubresource(nint ctx, nint resource, void* data) =>
        ((delegate* unmanaged<nint, nint, uint, void*, void*, uint, uint, void>)Vtbl(ctx)[48])(
            ctx, resource, 0, null, data, 0, 0);

    public static void UpdateBufferPrefix(nint ctx, nint resource, void* data, uint bytes)
    {
        var box = stackalloc uint[6] { 0, 0, 0, bytes, 1, 1 };
        ((delegate* unmanaged<nint, nint, uint, uint*, void*, uint, uint, void>)Vtbl(ctx)[48])(
            ctx, resource, 0, box, data, 0, 0);
    }
}
