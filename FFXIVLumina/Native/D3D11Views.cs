using System.Runtime.InteropServices;

namespace FFXIVLumina.Native;

/// <summary>
/// What <see cref="D3D11"/> does not cover and the reflection passes need: textures with mips and array slices (cube
/// maps), views of one mip or slice range, sampler states, and context binds at a given slot (D3D11State's setters
/// start at slot 0). Raw vtables, indices in d3d11.h method order:
/// device 5 CreateTexture2D, 7 CreateShaderResourceView, 8 CreateUnorderedAccessView, 23 CreateSamplerState;
/// context 8 PSSetShaderResources, 10 PSSetSamplers, 16 PSSetConstantBuffers, 52 ClearUnorderedAccessViewFloat,
/// 67 CSSetShaderResources, 68 CSSetUnorderedAccessViews, 70 CSSetSamplers.
/// </summary>
internal static unsafe class D3D11Views
{
    // DXGI_FORMAT
    public const uint FormatR32Float = 41;
    public const uint FormatR16Float = 54;
    public const uint FormatR16G16B16A16Float = 10;

    // D3D11_SRV_DIMENSION / D3D11_UAV_DIMENSION
    public const uint SrvTexture2D = 4, SrvTextureCubeArray = 10, SrvTexture2DArray = 5;
    public const uint UavTexture2D = 4, UavTexture2DArray = 5;

    public const uint MiscTextureCube = 0x4;

    [StructLayout(LayoutKind.Sequential)]
    private struct Texture2DDesc
    {
        public uint Width, Height, MipLevels, ArraySize, Format, SampleCount, SampleQuality, Usage, BindFlags,
                    CpuAccessFlags, MiscFlags;
    }

    /// <summary>D3D11_SHADER_RESOURCE_VIEW_DESC: format, dimension, then the largest union member (4 UINTs).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct SrvDesc
    {
        public uint Format, Dimension, A, B, C, D;
    }

    /// <summary>D3D11_UNORDERED_ACCESS_VIEW_DESC: format, dimension, union (3 UINTs).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct UavDesc
    {
        public uint Format, Dimension, A, B, C;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct SamplerDesc
    {
        public uint Filter, AddressU, AddressV, AddressW;
        public float MipLodBias;
        public uint MaxAnisotropy, ComparisonFunc;
        public float B0, B1, B2, B3, MinLod, MaxLod;
    }

    private static void** Vtbl(nint com) => *(void***)com;

    /// <summary>DEFAULT-usage 2D texture (array) with mips; 0 on failure.</summary>
    public static nint CreateTexture(nint device, uint width, uint height, uint mips, uint arraySize, uint format,
                                     uint bindFlags, uint miscFlags, out int hr)
    {
        var desc = new Texture2DDesc
        {
            Width = width, Height = height, MipLevels = mips, ArraySize = arraySize, Format = format, SampleCount = 1,
            BindFlags = bindFlags, MiscFlags = miscFlags,
        };
        nint texture = 0;
        hr = ((delegate* unmanaged<nint, Texture2DDesc*, void*, nint*, int>)Vtbl(device)[5])(device, &desc, null, &texture);
        return hr < 0 ? 0 : texture;
    }

    /// <summary>SRV: Texture2D (a = first mip, b = mip count), Texture2DArray (a, b, c = first slice, d = slices),
    /// TextureCubeArray (a, b, c = first face, d = cubes).</summary>
    public static nint CreateSrv(nint device, nint resource, uint format, uint dimension, uint a, uint b, uint c = 0,
                                 uint d = 0)
    {
        var desc = new SrvDesc { Format = format, Dimension = dimension, A = a, B = b, C = c, D = d };
        nint view = 0;
        var hr = ((delegate* unmanaged<nint, nint, SrvDesc*, nint*, int>)Vtbl(device)[7])(device, resource, &desc, &view);
        return hr < 0 ? 0 : view;
    }

    /// <summary>UAV: Texture2D (a = mip), Texture2DArray (a = mip, b = first slice, c = slices).</summary>
    public static nint CreateUav(nint device, nint resource, uint format, uint dimension, uint a, uint b = 0, uint c = 0)
    {
        var desc = new UavDesc { Format = format, Dimension = dimension, A = a, B = b, C = c };
        nint view = 0;
        var hr = ((delegate* unmanaged<nint, nint, UavDesc*, nint*, int>)Vtbl(device)[8])(device, resource, &desc, &view);
        return hr < 0 ? 0 : view;
    }

    /// <summary>Linear filtering, clamped on every axis. Supply a comparison function for depth filtering.</summary>
    public static nint CreateLinearClampSampler(nint device, uint comparison = 0)
    {
        var desc = new SamplerDesc
        {
            Filter = comparison == 0 ? 0x15u : 0x95u, AddressU = 3, AddressV = 3, AddressW = 3,
            MaxAnisotropy = 1, ComparisonFunc = comparison == 0 ? 1u : comparison,
            MinLod = 0, MaxLod = float.MaxValue,
        };
        nint sampler = 0;
        var hr = ((delegate* unmanaged<nint, SamplerDesc*, nint*, int>)Vtbl(device)[23])(device, &desc, &sampler);
        return hr < 0 ? 0 : sampler;
    }

    // ---- context ----

    public static void PsSetShaderResource(nint ctx, uint slot, nint view) =>
        ((delegate* unmanaged<nint, uint, uint, nint*, void>)Vtbl(ctx)[8])(ctx, slot, 1, &view);

    public static void PsSetSampler(nint ctx, uint slot, nint sampler) =>
        ((delegate* unmanaged<nint, uint, uint, nint*, void>)Vtbl(ctx)[10])(ctx, slot, 1, &sampler);

    public static void PsSetConstantBuffer(nint ctx, uint slot, nint buffer) =>
        ((delegate* unmanaged<nint, uint, uint, nint*, void>)Vtbl(ctx)[16])(ctx, slot, 1, &buffer);

    public static void CsSetShaderResource(nint ctx, uint slot, nint view) =>
        ((delegate* unmanaged<nint, uint, uint, nint*, void>)Vtbl(ctx)[67])(ctx, slot, 1, &view);

    public static void CsSetUnorderedAccessView(nint ctx, uint slot, nint view)
    {
        var keep = uint.MaxValue;
        ((delegate* unmanaged<nint, uint, uint, nint*, uint*, void>)Vtbl(ctx)[68])(ctx, slot, 1, &view, &keep);
    }

    public static void CsSetSampler(nint ctx, uint slot, nint sampler) =>
        ((delegate* unmanaged<nint, uint, uint, nint*, void>)Vtbl(ctx)[70])(ctx, slot, 1, &sampler);

    public static void ClearUnorderedAccessViewFloat(nint ctx, nint uav, float value)
    {
        var v = stackalloc float[4] { value, value, value, value };
        ((delegate* unmanaged<nint, nint, float*, void>)Vtbl(ctx)[52])(ctx, uav, v);
    }
}
