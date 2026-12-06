using System;
using System.Runtime.InteropServices;
using FFXIVLumina.Native;

namespace FFXIVLumina.Features.Water;

/// <summary>
/// The D3D11 objects the FFT ocean needs that <see cref="D3D11"/> does not create: texture arrays with a mip chain, a
/// sampler, hull/domain shaders. Raw vtables, method order of d3d11.h: ID3D11Device 5 CreateTexture2D,
/// 7 CreateShaderResourceView, 8 CreateUnorderedAccessView, 16 CreateHullShader, 17 CreateDomainShader,
/// 23 CreateSamplerState; ID3D11DeviceContext 8 PSSetShaderResources, 10 PSSetSamplers, 16 PSSetConstantBuffers,
/// 52 ClearUnorderedAccessViewFloat, 59-66 HS/DS Set*, 67-71 CS Set*. Main thread creates (the device is
/// free-threaded); the render thread binds.
/// </summary>
internal static unsafe class OceanResources
{
    public const uint FormatRgba32F = 2, FormatRgba16F = 10, FormatR32F = 41;
    private const uint BindShaderResource = 0x8, BindRenderTarget = 0x20, BindUnorderedAccess = 0x80;
    private const uint MiscGenerateMips = 0x1;

    public const int CreateHullShaderIndex = 16, CreateDomainShaderIndex = 17;

    [StructLayout(LayoutKind.Sequential)]
    private struct Texture2DDesc
    {
        public uint Width, Height, MipLevels, ArraySize, Format, SampleCount, SampleQuality, Usage, BindFlags,
                    CpuAccessFlags, MiscFlags;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct SamplerDesc
    {
        public uint Filter, AddressU, AddressV, AddressW;
        public float MipLodBias;
        public uint MaxAnisotropy, ComparisonFunc;
        public float Border0, Border1, Border2, Border3, MinLod, MaxLod;
    }

    private static void** Vtbl(nint com) => *(void***)com;

    /// <summary>
    /// A square Texture2DArray (DEFAULT usage, no initial data) with its SRV (all mips and slices) and UAV (mip 0, all
    /// slices). <paramref name="mips"/> &gt; 1 adds render-target binding and GENERATE_MIPS.
    /// Returns (texture, srv, uav); srv is 0 when <paramref name="srv"/> is false. Throws on failure, nothing leaked.
    /// </summary>
    public static (nint Texture, nint Srv, nint Uav) CreateArray(nint device, uint size, uint slices, uint format,
                                                                 uint mips, bool srv) =>
        CreateArray(device, size, size, slices, format, mips, srv);

    /// <summary>As above, <paramref name="width"/> × <paramref name="height"/>.</summary>
    public static (nint Texture, nint Srv, nint Uav) CreateArray(nint device, uint width, uint height, uint slices,
                                                                 uint format, uint mips, bool srv)
    {
        var size = $"{width}×{height}";
        var desc = new Texture2DDesc
        {
            Width = width, Height = height, MipLevels = mips, ArraySize = slices, Format = format, SampleCount = 1,
            BindFlags = BindUnorderedAccess | (srv ? BindShaderResource : 0) | (mips > 1 ? BindRenderTarget : 0),
            MiscFlags = mips > 1 ? MiscGenerateMips : 0,
        };
        nint texture = 0, view = 0, uav = 0;
        var hr = ((delegate* unmanaged<nint, Texture2DDesc*, void*, nint*, int>)Vtbl(device)[5])(device, &desc, null, &texture);
        if (hr < 0 || texture == 0)
            throw new InvalidOperationException($"CreateTexture2D {size} ×{slices} format {format} mips {mips}: hr 0x{hr:X8}");
        if (srv)
            hr = ((delegate* unmanaged<nint, nint, void*, nint*, int>)Vtbl(device)[7])(device, texture, null, &view);
        if (hr >= 0)
            hr = ((delegate* unmanaged<nint, nint, void*, nint*, int>)Vtbl(device)[8])(device, texture, null, &uav);
        if (hr < 0 || (srv && view == 0) || uav == 0)
        {
            D3DCompiler.Release(view);
            D3DCompiler.Release(uav);
            D3DCompiler.Release(texture);
            throw new InvalidOperationException($"views of a {size} ×{slices} format {format} array: hr 0x{hr:X8}");
        }
        return (texture, view, uav);
    }

    // D3D11_SHADER_RESOURCE_VIEW_DESC / D3D11_UNORDERED_ACCESS_VIEW_DESC with their TEXTURE2DARRAY member (dimension 5
    // in both enums); the unions are 16 and 12 bytes
    [StructLayout(LayoutKind.Sequential)]
    private struct SrvArrayDesc
    {
        public uint Format, Dimension, MostDetailedMip, MipLevels, FirstArraySlice, ArraySize;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct UavArrayDesc
    {
        public uint Format, Dimension, MipSlice, FirstArraySlice, ArraySize;
    }

    /// <summary>
    /// Views of one mip of a texture array (all <paramref name="slices"/>): an SRV of mip <paramref name="mip"/> alone and
    /// a UAV of it, for a compute pass that reads one mip and writes the next. Throws on failure, nothing leaked.
    /// </summary>
    public static (nint Srv, nint Uav) CreateMipViews(nint device, nint texture, uint format, uint slices, uint mip)
    {
        var s = new SrvArrayDesc { Format = format, Dimension = 5, MostDetailedMip = mip, MipLevels = 1, ArraySize = slices };
        var u = new UavArrayDesc { Format = format, Dimension = 5, MipSlice = mip, ArraySize = slices };
        nint srv = 0, uav = 0;
        var hr = ((delegate* unmanaged<nint, nint, SrvArrayDesc*, nint*, int>)Vtbl(device)[7])(device, texture, &s, &srv);
        if (hr >= 0)
            hr = ((delegate* unmanaged<nint, nint, UavArrayDesc*, nint*, int>)Vtbl(device)[8])(device, texture, &u, &uav);
        if (hr < 0 || srv == 0 || uav == 0)
        {
            D3DCompiler.Release(srv);
            D3DCompiler.Release(uav);
            throw new InvalidOperationException($"views of mip {mip}: hr 0x{hr:X8}");
        }
        return (srv, uav);
    }

    /// <summary>Anisotropic ×8, wrap, all mips (the ocean tiles repeat; far water needs the anisotropy).</summary>
    public static nint CreateWrapSampler(nint device)
    {
        var desc = new SamplerDesc
        {
            Filter = 0x55 /* ANISOTROPIC */, AddressU = 1, AddressV = 1, AddressW = 1 /* WRAP */,
            MaxAnisotropy = 8, ComparisonFunc = 1 /* NEVER */, MaxLod = float.MaxValue,
        };
        nint sampler = 0;
        var hr = ((delegate* unmanaged<nint, SamplerDesc*, nint*, int>)Vtbl(device)[23])(device, &desc, &sampler);
        return hr < 0 || sampler == 0 ? throw new InvalidOperationException($"CreateSamplerState: hr 0x{hr:X8}") : sampler;
    }

    // ---- context (render thread) ----

    public static void ClearUav(nint ctx, nint uav)
    {
        var zero = stackalloc float[4];
        ((delegate* unmanaged<nint, nint, float*, void>)Vtbl(ctx)[52])(ctx, uav, zero);
    }

    public static void CsSetConstantBuffer(nint ctx, uint slot, nint buffer) =>
        ((delegate* unmanaged<nint, uint, uint, nint*, void>)Vtbl(ctx)[71])(ctx, slot, 1, &buffer);

    /// <summary>The wave field's inputs for the water draws: HS/DS/PS b<paramref name="cbSlot"/>; DS and PS the field
    /// at t<paramref name="firstSrv"/> and their own second texture at the next slot (0 in every current call: that slot
    /// is cleared), and the sampler. Zeros unbind.</summary>
    public static void BindDraw(nint ctx, uint cbSlot, uint firstSrv, uint samplerSlot, nint cb, nint field,
                                nint dsSecond, nint psSecond, nint sampler, bool pixel, bool domain)
    {
        var v = Vtbl(ctx);
        var srv = stackalloc nint[2];
        srv[0] = field;
        if (domain)
        {
            srv[1] = dsSecond;
            ((delegate* unmanaged<nint, uint, uint, nint*, void>)v[62])(ctx, cbSlot, 1, &cb);             // HSSetConstantBuffers
            ((delegate* unmanaged<nint, uint, uint, nint*, void>)v[66])(ctx, cbSlot, 1, &cb);             // DSSetConstantBuffers
            ((delegate* unmanaged<nint, uint, uint, nint*, void>)v[63])(ctx, firstSrv, 2, srv);           // DSSetShaderResources
            ((delegate* unmanaged<nint, uint, uint, nint*, void>)v[65])(ctx, samplerSlot, 1, &sampler);   // DSSetSamplers
        }
        if (pixel)
        {
            srv[1] = psSecond;
            ((delegate* unmanaged<nint, uint, uint, nint*, void>)v[16])(ctx, cbSlot, 1, &cb);             // PSSetConstantBuffers
            ((delegate* unmanaged<nint, uint, uint, nint*, void>)v[8])(ctx, firstSrv, 2, srv);            // PSSetShaderResources
            ((delegate* unmanaged<nint, uint, uint, nint*, void>)v[10])(ctx, samplerSlot, 1, &sampler);   // PSSetSamplers
        }
    }

    /// <summary>One more SRV at slot for the domain and/or pixel shader (the waves' bed map; 0 unbinds).</summary>
    public static void BindExtra(nint ctx, uint slot, nint view, bool pixel, bool domain)
    {
        var v = Vtbl(ctx);
        if (domain)
            ((delegate* unmanaged<nint, uint, uint, nint*, void>)v[63])(ctx, slot, 1, &view);   // DSSetShaderResources
        if (pixel)
            ((delegate* unmanaged<nint, uint, uint, nint*, void>)v[8])(ctx, slot, 1, &view);    // PSSetShaderResources
    }
}
