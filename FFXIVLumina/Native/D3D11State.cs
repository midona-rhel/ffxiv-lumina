namespace FFXIVLumina.Native;

/// <summary>
/// The pipeline state a callback with Flags 0 changes when it runs its own compute dispatches and full-screen draws,
/// saved before and put back after (the engine neither saves nor resets around such a callback, so whatever the next
/// game command does not re-set itself must be exactly as it was). Saved: CS shader,
/// SRVs/UAVs/CBs/samplers 0..7; VS/GS/HS/DS/PS shaders; PS SRVs/CBs/samplers 0..7; IA input layout and topology; RS state
/// and viewports; OM render targets, depth-stencil view, blend state (+ factor, mask), depth-stencil state (+ ref);
/// predication. Not saved: vertex/index buffers, VS/GS/HS/DS resources, scissor rects, stream-out targets and OM UAVs —
/// a pass using this must not touch them (with no input layout and scissor off they are not read). Shaders are saved
/// without class instances: the engine binds plain shaders (its immediate context caches one pointer per stage).
/// Get* calls AddRef what they return; <see cref="Restore"/> re-binds and releases it.
/// Context vtable indices (ID3D11DeviceContextVtbl in d3d11.h): PSSetShaderResources 8, PSSetShader 9, PSSetSamplers 10,
/// VSSetShader 11, PSSetConstantBuffers 16, IASetInputLayout 17, GSSetShader 23, IASetPrimitiveTopology 24,
/// SetPredication 30, OMSetRenderTargets 33, OMSetBlendState 35, OMSetDepthStencilState 36, RSSetState 43,
/// RSSetViewports 44, HSSetShader 60, DSSetShader 64, CSSetShaderResources 67, CSSetUnorderedAccessViews 68,
/// CSSetShader 69, CSSetSamplers 70, CSSetConstantBuffers 71, PSGetShaderResources 73, PSGetShader 74, PSGetSamplers 75,
/// VSGetShader 76, PSGetConstantBuffers 77, IAGetInputLayout 78, GSGetShader 82, IAGetPrimitiveTopology 83,
/// GetPredication 86, OMGetRenderTargets 89, OMGetBlendState 91, OMGetDepthStencilState 92, RSGetState 94,
/// RSGetViewports 95, HSGetShader 98, DSGetShader 102, CSGetShaderResources 105, CSGetUnorderedAccessViews 106,
/// CSGetShader 107, CSGetSamplers 108, CSGetConstantBuffers 109.
/// </summary>
internal unsafe struct D3D11State
{
    public const int Slots = 8;
    private const int MaxViewports = 16; // D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE

    private nint csShader, vsShader, gsShader, hsShader, dsShader, psShader;
    private nint inputLayout, rasterizer, blend, depthStencil, depthStencilView, predicate;
    private uint topology, sampleMask, stencilRef, viewportCount;
    private int predicateValue;
    private fixed long csSrv[Slots], csUav[Slots], csCb[Slots], csSampler[Slots];
    private fixed long psSrv[Slots], psCb[Slots], psSampler[Slots], rtv[Slots];
    private fixed float blendFactor[4];
    private fixed float viewports[MaxViewports * 6];

    private static void** Vtbl(nint ctx) => *(void***)ctx;

    public static void Capture(D3D11State* s, nint ctx)
    {
        var v = Vtbl(ctx);
        ((delegate* unmanaged<nint, nint*, nint*, uint*, void>)v[107])(ctx, &s->csShader, null, null);
        ((delegate* unmanaged<nint, uint, uint, long*, void>)v[105])(ctx, 0, Slots, s->csSrv);
        ((delegate* unmanaged<nint, uint, uint, long*, void>)v[106])(ctx, 0, Slots, s->csUav);
        ((delegate* unmanaged<nint, uint, uint, long*, void>)v[109])(ctx, 0, Slots, s->csCb);
        ((delegate* unmanaged<nint, uint, uint, long*, void>)v[108])(ctx, 0, Slots, s->csSampler);
        ((delegate* unmanaged<nint, nint*, nint*, uint*, void>)v[76])(ctx, &s->vsShader, null, null);
        ((delegate* unmanaged<nint, nint*, nint*, uint*, void>)v[82])(ctx, &s->gsShader, null, null);
        ((delegate* unmanaged<nint, nint*, nint*, uint*, void>)v[98])(ctx, &s->hsShader, null, null);
        ((delegate* unmanaged<nint, nint*, nint*, uint*, void>)v[102])(ctx, &s->dsShader, null, null);
        ((delegate* unmanaged<nint, nint*, nint*, uint*, void>)v[74])(ctx, &s->psShader, null, null);
        ((delegate* unmanaged<nint, uint, uint, long*, void>)v[73])(ctx, 0, Slots, s->psSrv);
        ((delegate* unmanaged<nint, uint, uint, long*, void>)v[77])(ctx, 0, Slots, s->psCb);
        ((delegate* unmanaged<nint, uint, uint, long*, void>)v[75])(ctx, 0, Slots, s->psSampler);
        ((delegate* unmanaged<nint, nint*, void>)v[78])(ctx, &s->inputLayout);
        ((delegate* unmanaged<nint, uint*, void>)v[83])(ctx, &s->topology);
        ((delegate* unmanaged<nint, nint*, void>)v[94])(ctx, &s->rasterizer);
        s->viewportCount = MaxViewports;
        ((delegate* unmanaged<nint, uint*, float*, void>)v[95])(ctx, &s->viewportCount, s->viewports);
        ((delegate* unmanaged<nint, uint, long*, nint*, void>)v[89])(ctx, Slots, s->rtv, &s->depthStencilView);
        ((delegate* unmanaged<nint, nint*, float*, uint*, void>)v[91])(ctx, &s->blend, s->blendFactor, &s->sampleMask);
        ((delegate* unmanaged<nint, nint*, uint*, void>)v[92])(ctx, &s->depthStencil, &s->stencilRef);
        ((delegate* unmanaged<nint, nint*, int*, void>)v[86])(ctx, &s->predicate, &s->predicateValue);
    }

    /// <summary>Puts everything back (render targets first, so no restored SRV meets one of our targets) and releases
    /// the references Capture took.</summary>
    public static void Restore(D3D11State* s, nint ctx)
    {
        var v = Vtbl(ctx);
        ((delegate* unmanaged<nint, uint, long*, nint, void>)v[33])(ctx, Slots, s->rtv, s->depthStencilView);
        var keep = stackalloc uint[Slots];
        for (var i = 0; i < Slots; i++)
            keep[i] = uint.MaxValue; // -1: keep the append/consume counters
        ((delegate* unmanaged<nint, uint, uint, long*, uint*, void>)v[68])(ctx, 0, Slots, s->csUav, keep);
        ((delegate* unmanaged<nint, uint, uint, long*, void>)v[67])(ctx, 0, Slots, s->csSrv);
        ((delegate* unmanaged<nint, uint, uint, long*, void>)v[71])(ctx, 0, Slots, s->csCb);
        ((delegate* unmanaged<nint, uint, uint, long*, void>)v[70])(ctx, 0, Slots, s->csSampler);
        ((delegate* unmanaged<nint, nint, nint*, uint, void>)v[69])(ctx, s->csShader, null, 0);
        ((delegate* unmanaged<nint, nint, nint*, uint, void>)v[11])(ctx, s->vsShader, null, 0);
        ((delegate* unmanaged<nint, nint, nint*, uint, void>)v[23])(ctx, s->gsShader, null, 0);
        ((delegate* unmanaged<nint, nint, nint*, uint, void>)v[60])(ctx, s->hsShader, null, 0);
        ((delegate* unmanaged<nint, nint, nint*, uint, void>)v[64])(ctx, s->dsShader, null, 0);
        ((delegate* unmanaged<nint, nint, nint*, uint, void>)v[9])(ctx, s->psShader, null, 0);
        ((delegate* unmanaged<nint, uint, uint, long*, void>)v[8])(ctx, 0, Slots, s->psSrv);
        ((delegate* unmanaged<nint, uint, uint, long*, void>)v[16])(ctx, 0, Slots, s->psCb);
        ((delegate* unmanaged<nint, uint, uint, long*, void>)v[10])(ctx, 0, Slots, s->psSampler);
        ((delegate* unmanaged<nint, nint, void>)v[17])(ctx, s->inputLayout);
        ((delegate* unmanaged<nint, uint, void>)v[24])(ctx, s->topology);
        ((delegate* unmanaged<nint, nint, void>)v[43])(ctx, s->rasterizer);
        ((delegate* unmanaged<nint, uint, float*, void>)v[44])(ctx, s->viewportCount, s->viewports);
        ((delegate* unmanaged<nint, nint, float*, uint, void>)v[35])(ctx, s->blend, s->blendFactor, s->sampleMask);
        ((delegate* unmanaged<nint, nint, uint, void>)v[36])(ctx, s->depthStencil, s->stencilRef);
        ((delegate* unmanaged<nint, nint, int, void>)v[30])(ctx, s->predicate, s->predicateValue);

        System.Span<nint> single = stackalloc nint[]
        {
            s->csShader, s->vsShader, s->gsShader, s->hsShader, s->dsShader, s->psShader, s->inputLayout,
            s->rasterizer, s->blend, s->depthStencil, s->depthStencilView, s->predicate,
        };
        foreach (var com in single)
            D3DCompiler.Release(com);
        for (var i = 0; i < Slots; i++)
        {
            D3DCompiler.Release((nint)s->csSrv[i]);
            D3DCompiler.Release((nint)s->csUav[i]);
            D3DCompiler.Release((nint)s->csCb[i]);
            D3DCompiler.Release((nint)s->csSampler[i]);
            D3DCompiler.Release((nint)s->psSrv[i]);
            D3DCompiler.Release((nint)s->psCb[i]);
            D3DCompiler.Release((nint)s->psSampler[i]);
            D3DCompiler.Release((nint)s->rtv[i]);
        }
    }

    /// <summary>Lightweight capture for compute-only passes: saves only CS state and OM render targets (~70% fewer COM calls).</summary>
    public static void CaptureCompute(D3D11State* s, nint ctx)
    {
        var v = Vtbl(ctx);
        ((delegate* unmanaged<nint, nint*, nint*, uint*, void>)v[107])(ctx, &s->csShader, null, null);
        ((delegate* unmanaged<nint, uint, uint, long*, void>)v[105])(ctx, 0, Slots, s->csSrv);
        ((delegate* unmanaged<nint, uint, uint, long*, void>)v[106])(ctx, 0, Slots, s->csUav);
        ((delegate* unmanaged<nint, uint, uint, long*, void>)v[109])(ctx, 0, Slots, s->csCb);
        ((delegate* unmanaged<nint, uint, uint, long*, void>)v[108])(ctx, 0, Slots, s->csSampler);
        ((delegate* unmanaged<nint, uint, long*, nint*, void>)v[89])(ctx, Slots, s->rtv, &s->depthStencilView);
    }

    /// <summary>Restores what <see cref="CaptureCompute"/> saved and releases its COM references.</summary>
    public static void RestoreCompute(D3D11State* s, nint ctx)
    {
        var v = Vtbl(ctx);
        ((delegate* unmanaged<nint, uint, long*, nint, void>)v[33])(ctx, Slots, s->rtv, s->depthStencilView);
        var keep = stackalloc uint[Slots];
        for (var i = 0; i < Slots; i++)
            keep[i] = uint.MaxValue;
        ((delegate* unmanaged<nint, uint, uint, long*, uint*, void>)v[68])(ctx, 0, Slots, s->csUav, keep);
        ((delegate* unmanaged<nint, uint, uint, long*, void>)v[67])(ctx, 0, Slots, s->csSrv);
        ((delegate* unmanaged<nint, uint, uint, long*, void>)v[71])(ctx, 0, Slots, s->csCb);
        ((delegate* unmanaged<nint, uint, uint, long*, void>)v[70])(ctx, 0, Slots, s->csSampler);
        ((delegate* unmanaged<nint, nint, nint*, uint, void>)v[69])(ctx, s->csShader, null, 0);
        D3DCompiler.Release(s->csShader);
        D3DCompiler.Release(s->depthStencilView);
        for (var i = 0; i < Slots; i++)
        {
            D3DCompiler.Release((nint)s->csSrv[i]);
            D3DCompiler.Release((nint)s->csUav[i]);
            D3DCompiler.Release((nint)s->csCb[i]);
            D3DCompiler.Release((nint)s->csSampler[i]);
            D3DCompiler.Release((nint)s->rtv[i]);
        }
    }

    // ---- setters for a pass's own bindings ----

    public static void CsSetShader(nint ctx, nint shader) =>
        ((delegate* unmanaged<nint, nint, nint*, uint, void>)Vtbl(ctx)[69])(ctx, shader, null, 0);

    public static void CsSetShaderResources(nint ctx, uint count, nint* views) =>
        ((delegate* unmanaged<nint, uint, uint, nint*, void>)Vtbl(ctx)[67])(ctx, 0, count, views);

    /// <summary>UAVs from slot 0; counters kept (-1).</summary>
    public static void CsSetUnorderedAccessViews(nint ctx, uint count, nint* views)
    {
        var keep = stackalloc uint[Slots];
        for (var i = 0; i < Slots; i++)
            keep[i] = uint.MaxValue;
        ((delegate* unmanaged<nint, uint, uint, nint*, uint*, void>)Vtbl(ctx)[68])(ctx, 0, count, views, keep);
    }

    /// <summary>Clears CS SRVs first (avoiding SRV/UAV hazards), then binds UAVs, SRVs, and the compute shader.</summary>
    public static void BindCompute(nint ctx, nint shader, nint* srv, int srvCount, nint* uav, int uavCount)
    {
        if ((uint)srvCount > Slots)
            throw new System.ArgumentOutOfRangeException(nameof(srvCount));
        if ((uint)uavCount > Slots)
            throw new System.ArgumentOutOfRangeException(nameof(uavCount));
        var s = stackalloc nint[Slots];
        var u = stackalloc nint[Slots];
        CsSetShaderResources(ctx, Slots, s);
        for (var i = 0; i < uavCount; i++)
            u[i] = uav[i];
        CsSetUnorderedAccessViews(ctx, Slots, u);
        for (var i = 0; i < srvCount; i++)
            s[i] = srv[i];
        CsSetShaderResources(ctx, Slots, s);
        CsSetShader(ctx, shader);
    }

    public static void DispatchCompute(nint ctx, nint shader, nint* srv, int srvCount, nint* uav, int uavCount,
        uint gx, uint gy, uint gz = 1)
    {
        BindCompute(ctx, shader, srv, srvCount, uav, uavCount);
        D3D11.Dispatch(ctx, gx, gy, gz);
    }

    public static void CsSetConstantBuffer(nint ctx, nint buffer) =>
        ((delegate* unmanaged<nint, uint, uint, nint*, void>)Vtbl(ctx)[71])(ctx, 0, 1, &buffer);

    public static void PsSetConstantBuffer(nint ctx, nint buffer) =>
        ((delegate* unmanaged<nint, uint, uint, nint*, void>)Vtbl(ctx)[16])(ctx, 0, 1, &buffer);

    public static void PsSetShaderResources(nint ctx, uint count, nint* views) =>
        ((delegate* unmanaged<nint, uint, uint, nint*, void>)Vtbl(ctx)[8])(ctx, 0, count, views);

    /// <summary>VS + PS for a draw, GS/HS/DS off.</summary>
    public static void SetGraphicsShaders(nint ctx, nint vs, nint ps)
    {
        var v = Vtbl(ctx);
        ((delegate* unmanaged<nint, nint, nint*, uint, void>)v[11])(ctx, vs, null, 0);
        ((delegate* unmanaged<nint, nint, nint*, uint, void>)v[23])(ctx, 0, null, 0);
        ((delegate* unmanaged<nint, nint, nint*, uint, void>)v[60])(ctx, 0, null, 0);
        ((delegate* unmanaged<nint, nint, nint*, uint, void>)v[64])(ctx, 0, null, 0);
        ((delegate* unmanaged<nint, nint, nint*, uint, void>)v[9])(ctx, ps, null, 0);
    }

    /// <summary>A full-screen triangle's fixed state: no input layout, triangle list (4), the given rasterizer,
    /// blend (factor 0, mask all), depth-stencil state, one viewport, no predicate.</summary>
    public static void SetDrawState(nint ctx, nint rasterizer, nint blend, nint depthStencil, in D3D11.Viewport viewport)
    {
        var v = Vtbl(ctx);
        ((delegate* unmanaged<nint, nint, void>)v[17])(ctx, 0);
        ((delegate* unmanaged<nint, uint, void>)v[24])(ctx, 4); // D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST
        ((delegate* unmanaged<nint, nint, void>)v[43])(ctx, rasterizer);
        fixed (D3D11.Viewport* vp = &viewport)
            ((delegate* unmanaged<nint, uint, D3D11.Viewport*, void>)v[44])(ctx, 1, vp);
        var factor = stackalloc float[4];
        ((delegate* unmanaged<nint, nint, float*, uint, void>)v[35])(ctx, blend, factor, uint.MaxValue);
        ((delegate* unmanaged<nint, nint, uint, void>)v[36])(ctx, depthStencil, 0);
        ((delegate* unmanaged<nint, nint, int, void>)v[30])(ctx, 0, 0);
    }

    /// <summary>One render target, no depth (OMSetRenderTargets, 33); 0 unbinds all.</summary>
    public static void SetRenderTarget(nint ctx, nint rtv) =>
        ((delegate* unmanaged<nint, uint, nint*, nint, void>)Vtbl(ctx)[33])(ctx, rtv == 0 ? 0u : 1u, rtv == 0 ? null : &rtv, 0);
}
