// Lumina bloom: the blurred image the tone map mixes in (composite.hlsli). Compute passes, run by
// Features/Bloom/BloomFeature.cs at 0xCDFFFFF8: after VFX layer 0, before stage D's post (the game's bloom, godrays,
// tone map). Input: the stage-D image, sqrt(linear) * k in RGBA16F at render size.
//
// Levels 1..6 (1/2 .. 1/64 of the render size):
//   BLOOM_PASS 1  scene -> D1: the 6x6-texel tent of the 13-tap down filter (Jimenez 2014, SIGGRAPH Advances in
//                 Real-Time Rendering course) on exact linear values: every 2x2 quad is gathered,
//                 squared (the sqrt encoding undone per texel, not after filtering) and averaged, then weighted by
//                 1 / (1 + luma) (Karis average) so a single very bright texel cannot flicker the glow; quads are shared
//                 through group memory.
//   BLOOM_PASS 2  D(i-1) -> D(i): the same 13-tap filter with bilinear taps.
//   BLOOM_PASS 3  Upsample both pyramids with their own radii and combine their glow at level 1.

#include "composite.hlsli"

cbuffer BloomPass : register(b0)
{
    float2 SrcTexel;    // 1 / allocated size of the texture sampled with offsets (pass 1/2: the source; 3: the lower level)
    float2 SrcRegion;   // its valid (render) region in texels
    uint2 DstSize;      // pixels to write
    uint2 HereMax;      // pass 3: last valid pixel of this level's D
    uint SplitX;        // pass 3, top level, diagnostic: pixels left of this get .a = 0 (no bloom there); 0 = off
    uint Combine;      // pass 3, top level: combine bloom and glare for the tone map
    uint2 Pad;
};

Texture2D<float4> Src : register(t0);   // pass 1: scene; 2: D(i-1); 3: D(i)
Texture2D<float4> Low : register(t1);   // pass 1: material glare; pass 3: U(i+1)
Texture2D<float4> GlareSrc : register(t2);
Texture2D<float4> GlareLow : register(t3);
RWTexture2D<float4> Dst : register(u0);
RWTexture2D<float4> GlareDst : register(u1);
SamplerState Linear : register(s0);     // linear, clamp

float Luma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

#if BLOOM_PASS == 1

groupshared float3 MaterialGlare[100];
groupshared float4 Quads[100];          // 10 x 10 quads of the tile: (Karis-weighted linear mean, weight)

[numthreads(8, 8, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uint index : SV_GroupIndex)
{
    // output pixel p covers source texels 2p, 2p+1; the tile's quads start 2 texels before its first one
    int2 first = int2(gid.xy) * 16 - 2;
    for (uint q = index; q < 100; q += 64)
    {
        int2 qi = int2(q % 10, q / 10);
        // corner between the quad's 4 texel centres; clamped to the last full quad of the render region
        float2 corner = clamp(float2(first + qi * 2 + 1), 1.0, SrcRegion - 1.0);
        float2 uv = corner * SrcTexel;
        float4 r = max(Src.GatherRed(Linear, uv), 0.0);
        float4 g = max(Src.GatherGreen(Linear, uv), 0.0);
        float4 b = max(Src.GatherBlue(Linear, uv), 0.0);
        float3 mean = float3(dot(r, r), dot(g, g), dot(b, b)) * 0.25;   // mean of the squares = linear * k²
        // The game's glare texture carries linear colour and the material's glare weight.
        float4 glare = Low.Load(int3(int2(corner * 0.5), 0));
        float3 material = min(mean, max(glare.rgb, 0.0) * saturate(glare.a));
        float3 remainder = mean - material;
        float w = 1.0 / (1.0 + Luma(remainder));
        MaterialGlare[q] = material;
        Quads[q] = float4(remainder * w, w);
    }
    GroupMemoryBarrierWithGroupSync();
    uint2 p = gid.xy * 8 + tid.xy;
    if (any(p >= DstSize))
        return;
    float4 s = 0;
    float3 material = 0;
    [unroll] for (int y = 0; y < 3; y++)
    [unroll] for (int x = 0; x < 3; x++)
    {
        float weight = (x == 1 ? 2.0 : 1.0) * (y == 1 ? 2.0 : 1.0);
        uint q = (tid.y + y) * 10 + tid.x + x;
        material += weight * MaterialGlare[q];
        s += weight * Quads[q];
    }
    Dst[p] = float4(s.rgb / s.w, 1.0);
    GlareDst[p] = float4(material / 16.0, 1.0);
}

#elif BLOOM_PASS == 2

float3 Tap(Texture2D<float4> image, float2 c, float2 o)
{
    return image.SampleLevel(Linear, clamp(c + o, 0.5, SrcRegion - 0.5) * SrcTexel, 0).rgb;
}

float3 Downsample(Texture2D<float4> image, uint2 pixel)
{
    float2 c = float2(pixel) * 2.0 + 1.0;
    float3 inner = Tap(image, c, float2(-1, -1)) + Tap(image, c, float2(1, -1))
                 + Tap(image, c, float2(-1, 1)) + Tap(image, c, float2(1, 1));
    float3 corners = Tap(image, c, float2(-2, -2)) + Tap(image, c, float2(2, -2))
                   + Tap(image, c, float2(-2, 2)) + Tap(image, c, float2(2, 2));
    float3 edges = Tap(image, c, float2(0, -2)) + Tap(image, c, float2(-2, 0))
                 + Tap(image, c, float2(2, 0)) + Tap(image, c, float2(0, 2));
    float3 centre = Tap(image, c, float2(0, 0));
    return inner * 0.125 + corners * 0.03125 + edges * 0.0625 + centre * 0.125;
}

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= DstSize))
        return;
    Dst[id.xy] = float4(Downsample(Src, id.xy), 1.0);
    GlareDst[id.xy] = float4(Downsample(GlareSrc, id.xy), 1.0);
}

#elif BLOOM_PASS == 3

float3 Upsample(Texture2D<float4> fine, Texture2D<float4> coarse, uint2 pixel, float radius,
                float2 lo, float2 hi, float2 upperWeight)
{
    float3 lowerRow = lerp(coarse.SampleLevel(Linear, lo, 0).rgb,
                           coarse.SampleLevel(Linear, float2(hi.x, lo.y), 0).rgb, upperWeight.x);
    float3 upperRow = lerp(coarse.SampleLevel(Linear, float2(lo.x, hi.y), 0).rgb,
                           coarse.SampleLevel(Linear, hi, 0).rgb, upperWeight.x);
    float3 low = lerp(lowerRow, upperRow, upperWeight.y);
    float3 here = fine.Load(int3(min(pixel, HereMax), 0)).rgb;
    return lerp(here, low, radius);
}


[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= DstSize))
        return;

    // At 2× upsampling, centres alternate between quarter and three-quarter texels.
    // Pair their tent weights so four bilinear reads reproduce the nine-tap filter.
    float2 odd = float2(id.xy & 1u);
    float2 centre = (float2(id.xy) + 0.5) * 0.5;
    float2 lo = clamp(centre - lerp(11.0 / 12.0, 11.0 / 20.0, odd), 0.5, SrcRegion - 0.5) * SrcTexel;
    float2 hi = clamp(centre + lerp(11.0 / 20.0, 11.0 / 12.0, odd), 0.5, SrcRegion - 0.5) * SrcTexel;
    float2 upperWeight = lerp(0.625, 0.375, odd);
    float3 bloom = Upsample(Src, Low, id.xy, BLOOM_RADIUS, lo, hi, upperWeight);
    float3 glare = Upsample(GlareSrc, GlareLow, id.xy, BLOOM_GLARE_RADIUS, lo, hi, upperWeight);
    if (Combine != 0)
    {
        float3 glow = BLOOM_DEBUG == 2 ? bloom + glare
            : bloom * BLOOM_STRENGTH + glare * BLOOM_GLARE_STRENGTH;
        Dst[id.xy] = float4(glow, id.x < SplitX ? 0.0 : 1.0);
    }
    else
    {
        Dst[id.xy] = float4(bloom, 1.0);
        GlareDst[id.xy] = float4(glare, 1.0);
    }
}


#endif
