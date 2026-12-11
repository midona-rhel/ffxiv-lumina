// Lumina Core display-resolution linear HDR post-processing:
//   - CSDecode: decodes FFXIV's sqrt(linear) * k scene color (RTM+0x68) into linear HDR (R16G16B16A16_FLOAT),
//     1:1 for DLSS/native or bilinear-upscaled when game FSR 1 runs below 100%.
//   - VSCopy / PSFinal: final display pass from display-res linear HDR (post-upscale, post-MotionBlur, post-Bloom)
//     to UiComposite (RTM+0x4E0): ToneMapping (Lumina PBR Neutral or game LUT curve) -> Saturate -> ColorFilter_DarkBlend.
//     Without an upscaler, at full render size, to ToneMapped (RTM+0x258) instead, ahead of the game's own AA and post.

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
Texture2D<float4> tSceneAlpha : register(t5);     // the game's scene colour, for its alpha (bound when SceneAlpha is set)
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
    // The game's chromatic aberration and letterbox, for when its own passes cannot run (upscaling).
    float4 cCaDistance;      // g_ChromaticAberrationParameter.m_DistanceEffect
    float4 cCaDonut[2];      // g_ChromaticAberrationParameter.m_DonutMerge
    float4 cCaTransform[6];  // g_ChromaticAberrationColors[3].m_TransformUV, rows 0 and 1 per colour
    float4 cLetterBoxViewport; // cDynamicViewportResolutionParam[0]
    float4 cLetterBox;         // cLetterBoxParam
    float2 RenderRegion;     // the game's texture coordinates at the far edge (render size / allocated size)
    uint GamePost;           // bit 0: chromatic aberration; bit 1: letterbox
    uint SceneAlpha;         // 1: output the scene's alpha, as the game's tone map passes it on to its AA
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

// The linear display image with bloom at a display position: exact at a pixel centre, else filtered.
float3 SceneLinear(float2 position, bool exact)
{
    float3 hdr;
    if (exact)
        hdr = tHdr.Load(int3(int2(position), 0)).rgb;
    else
    {
        float hw, hh;
        tHdr.GetDimensions(hw, hh);
        hdr = tHdr.SampleLevel(sLinear, position / float2(hw, hh), 0).rgb;
    }
    float3 x = (BloomFlags & 2u) != 0 ? 0.0 : max(hdr, 0.0);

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
    return x;
}

// Lumina's tone map exposure: the game's (ToneMapLut) and TM_EXPOSURE_EV.
float Exposure()
{
    return tToneMapLut.SampleLevel(sLinear, float2(cToneMapParam[1].x, 0.5), 0).r * exp2(ExposureEv);
}

// The linear image to the display image, up to the colour filter.
float3 Graded(float3 x)
{
    // 1. Tone Mapping (to FFXIV's sqrt encoding)
    float3 tm;
    if (TonemapOn != 0)
    {
        tm = sqrt(Shoulder(x * Exposure()));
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

    return c;
}

// ChromaticAberration.shcd, in the game's texture coordinates (uv), each colour taken from the graded image.
float3 ChromaticAberration(float3 c, float2 uv, float2 toDisplay)
{
    float2 centre = cCaDonut[1].xy;
    float2 d = (uv - centre) / cCaDonut[0].zw;
    d = max(d, -d);
    float distance = length(d) * cCaDistance.z;
    float falloff = min(distance * distance, 1.0);
    float amount = lerp(saturate(cCaDistance.x), 1.0, falloff);

    float3 p = float3(uv - centre, 1.0);
    float3 shifted;
    [unroll]
    for (int i = 0; i < 3; i++)
    {
        float2 target = float2(dot(cCaTransform[2 * i].xyz, p), dot(cCaTransform[2 * i + 1].xyz, p)) + centre;
        shifted[i] = Graded(SceneLinear((uv + amount * (target - uv)) * toDisplay, false))[i];
    }

    float4 r = (uv - centre).xyxy / cCaDonut[0];
    float2 donut = cCaDonut[1].z * float2(dot(r.xy, r.xy) - 1.0, 1.0 - dot(r.zw, r.zw)) + float2(1.0, 0.5);
    return lerp(c, shifted, saturate(min(donut.y, donut.x)) * cCaDonut[1].w);
}

// LetterBox.shcd: the bars outside the letterbox are scaled by cLetterBox.z.
float3 LetterBox(float3 c, float2 uv)
{
    float2 lo = cLetterBox.xy;
    float2 hi = cLetterBoxViewport.xy - cLetterBox.xy;
    float2 scale = (hi < uv || uv < lo) ? cLetterBox.z : 1.0;
    return c * scale.x * scale.y;
}

float4 PSFinal(float4 position : SV_Position) : SV_Target
{
    // The game's AA weights edges by (1 - alpha)^2: alpha 1 would turn it off.
    float alpha = SceneAlpha != 0 ? saturate(tSceneAlpha.Load(int3(int2(position.xy), 0)).a) : 1.0;
    float3 x = SceneLinear(position.xy, true);
    if (TonemapDebug != 0)
    {
        // TM_DEBUG 1: the exposed image without the shoulder; 2: red where the exposed image is above 1.
        float3 exposed = x * Exposure();
        if (TonemapDebug == 1)
            return float4(saturate(sqrt(exposed)), alpha);
        if (max(exposed.r, max(exposed.g, exposed.b)) > 1.0)
            return float4(1.0, 0.0, 0.0, alpha);
    }

    float3 c = Graded(x);
    if (GamePost == 0)
        return float4(c, alpha);

    // The game runs these at render size before upscaling; here they run on the display image, at the same place.
    float hw, hh;
    tHdr.GetDimensions(hw, hh);
    float2 display = position.xy / float2(hw, hh);
    if ((GamePost & 1u) != 0)
        c = ChromaticAberration(c, display * RenderRegion, float2(hw, hh) / RenderRegion);
    if ((GamePost & 2u) != 0)
        c = LetterBox(c, display * cLetterBoxViewport.xy);
    return float4(c, alpha);
}

#endif
