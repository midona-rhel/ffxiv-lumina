// Lumina Core display-resolution linear HDR post-processing:
//   - CSDecode: decodes FFXIV's sqrt(linear) * k scene color (RTM+0x68) into linear HDR (R16G16B16A16_FLOAT),
//     1:1 for DLSS/native or bilinear-upscaled when game FSR 1 runs below 100%.
//   - VSCopy / PSFinal: final display pass from display-res linear HDR (post-upscale, post-MotionBlur, post-Bloom)
//     to UiComposite (RTM+0x4E0): ToneMapping (Lumina PBR Neutral or game LUT curve) -> Saturate -> ColorFilter_DarkBlend.

#if HDR_PASS == 1

Texture2D<float4> tScene : register(t0);
RWTexture2D<float4> uLinear : register(u0);
SamplerState sLinear : register(s0);

cbuffer DecodeParams : register(b0)
{
    uint2 DstSize;
    uint2 SrcSize;
    float2 SrcRegion;   // SrcSize / AllocatedSize of tScene
    float InvScale;     // 1 / k (cCommonTexParam.y)
    uint ExactLoad;     // 1 when DstSize == SrcSize
};

[numthreads(8, 8, 1)]
void CSDecode(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= DstSize))
        return;
    float3 s;
    if (ExactLoad != 0)
        s = tScene.Load(int3(id, 0)).rgb;
    else
    {
        float2 uv = (clamp((float2(id) + 0.5) / float2(DstSize) * float2(SrcSize), 0.5, float2(SrcSize) - 0.5) / float2(SrcSize)) * SrcRegion;
        s = tScene.SampleLevel(sLinear, uv, 0).rgb;
    }
    float3 x = max(s, 0.0) * InvScale;
    x *= x;
    x = isfinite(x) ? min(x, 65504.0) : 0.0;
    uLinear[id] = float4(x, 1.0);
}

#elif HDR_PASS == 2

Texture2D<float4> tHdr : register(t0);            // display-res linear HDR (post-MB)
Texture2D<float4> tToneMapLut : register(t1);     // ToneMapLut.shcd 1024x1 gain LUT
Texture2D<float4> tColorFilterLut : register(t2); // ColorFilter_DarkBlend.shcd 1D curve LUT
Texture2D<float4> tBloom : register(t3);          // Lumina display-res linear HDR bloom pyramid top (half size)
Texture2D<float4> tGlare : register(t4);          // Lumina material glare pyramid top (sqrt(linear) * k, half size)
SamplerState sLinear : register(s0);

cbuffer FinalParams : register(b0)
{
    float4 cToneMapParam[2];
    float4 cFilter[3];
    float4 cFilterForDark[3];
    float4 cLutParam;
    float4 cDarkFilterParam;
    float ExposureEv;
    uint TonemapOn;
    uint TonemapDebug;
    uint HasColorFilter;
    float BloomStrength;
    float GlareStrength;
    float InvScale;
    uint BloomFlags; // bit 0: bloom active; bit 1: isolate; bits 2..3: BLOOM_DEBUG (0..2)
};

float3 Shoulder(float3 x)
{
    const float start = 0.76;
    const float d = 1.0 - start;
    float3 high = 1.0 - d * d / (max(x, start) + d - start);
    return x < start ? x : high;
}

void VSCopy(uint vertex : SV_VertexID, out float4 position : SV_Position)
{
    float2 uv = float2((vertex << 1) & 2, vertex & 2);
    position = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}

float4 PSFinal(float4 position : SV_Position) : SV_Target
{
    int2 px = int2(position.xy);
    float3 x = (BloomFlags & 2u) != 0 ? 0.0 : max(tHdr.Load(int3(px, 0)).rgb, 0.0);

    // 0. Display-resolution linear HDR Bloom & Glare composite (after Upscaling and Motion Blur, #70)
    if ((BloomFlags & 1u) != 0)
    {
        float bw, bh;
        tBloom.GetDimensions(bw, bh);
        float2 buv = position.xy * 0.5 / max(float2(bw, bh), 1.0);
        float4 bs = tBloom.SampleLevel(sLinear, buv, 0);
        float coverage = saturate(bs.a);
        float3 bloom = max(bs.rgb, 0.0);
        float3 glare = max(tGlare.SampleLevel(sLinear, buv, 0).rgb, 0.0) * (InvScale * GlareStrength * coverage);
        uint bloomDebug = (BloomFlags >> 2) & 3u;
        if (bloomDebug == 2)
        {
            x = bloom + glare * glare;
        }
        else
        {
            float3 lens = x * (1.0 - BloomStrength * coverage) + bloom * (BloomStrength * coverage);
            float3 lit = sqrt(max(lens, 0.0)) + glare;
            lit *= lit;
            x = bloomDebug == 1 ? bloom * (BloomStrength * coverage) + (lit - lens) : lit;
        }
    }

    // 1. Tone Mapping (to FFXIV's sqrt encoding)
    float3 tm;
    if (TonemapOn != 0)
    {
        float exposure = tToneMapLut.SampleLevel(sLinear, float2(cToneMapParam[1].x, 0.5), 0).r;
        x *= exposure * exp2(ExposureEv);
        if (TonemapDebug == 1)
            return float4(saturate(sqrt(x)), 1.0);
        if (TonemapDebug == 2 && max(x.r, max(x.g, x.b)) > 1.0)
            return float4(1.0, 0.0, 0.0, 1.0);
        tm = sqrt(Shoulder(x));
    }
    else
    {
        float Y = saturate(dot(x, float3(0.298910, 0.586610, 0.114480)) * cToneMapParam[0].z);
        float3 gain = tToneMapLut.SampleLevel(sLinear, float2(lerp(cToneMapParam[1].x, cToneMapParam[1].y, Y), 0.5), 0).rgb;
        tm = sqrt(x * gain);
    }

    // 2. Saturate (exact match to Saturate.shcd)
    float3 c = saturate(tm);

    // 3. ColorFilter_DarkBlend (exact match to ColorFilter_DarkBlend.shcd)
    if (HasColorFilter != 0)
    {
        float3 lutUv = c * cLutParam.x + cLutParam.y;
        float3 curved = float3(
            tColorFilterLut.SampleLevel(sLinear, float2(lutUv.r, 0.5), 0).a,
            tColorFilterLut.SampleLevel(sLinear, float2(lutUv.g, 0.5), 0).a,
            tColorFilterLut.SampleLevel(sLinear, float2(lutUv.b, 0.5), 0).a);
        float3 f1 = float3(
            dot(cFilter[0], float4(curved, 1.0)),
            dot(cFilter[1], float4(curved, 1.0)),
            dot(cFilter[2], float4(curved, 1.0)));

        float halfRange = max(cDarkFilterParam.y * 0.5, 0.0);
        float luma = saturate(dot(f1, float3(0.298910, 0.586610, 0.114480))) * 0.9 + 0.05;
        float lo = max(luma - halfRange, 0.05);
        float hi = min(luma + halfRange, 0.95);
        float denom = hi - lo;
        float t = denom > 1e-6 ? saturate((max(cDarkFilterParam.x, 0.0) - lo) / denom) : (max(cDarkFilterParam.x, 0.0) >= lo ? 1.0 : 0.0);
        float darkWeight = min(t * t * (3.0 - 2.0 * t), 1.0);

        float3 f1Scaled = f1 * cLutParam.x + cLutParam.y;
        float3 f2 = float3(
            dot(cFilterForDark[0], float4(f1Scaled, 1.0)),
            dot(cFilterForDark[1], float4(f1Scaled, 1.0)),
            dot(cFilterForDark[2], float4(f1Scaled, 1.0)));

        float3 filtered = lerp(f1, f2, darkWeight);
        c = lerp(c, filtered, cLutParam.z);
    }

    return float4(c, 1.0);
}

#endif
