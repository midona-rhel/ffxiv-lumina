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
//                 Alongside, the game's emissive material glare (GlareSource), in its sqrt encoding, gets its own pyramid.
//   BLOOM_PASS 3  U(i) = lerp(D(i), tent3x3(U(i+1)), radius) for both pyramids, from level 5 up to 1 (U6 = D6);
//                 the glare's uses levels 2..5 only, as the game's blur spans about 1/4 to 1/8 size.
// No threshold: the whole image is convolved; composite.hlsli takes BLOOM_STRENGTH of the light out of the image and
// puts it back spread, so energy is kept. The glare is added on top, in the sqrt encoding, as the game's is.

#include "composite.hlsli"

cbuffer BloomPass : register(b0)
{
    float2 SrcTexel;    // 1 / allocated size of the texture sampled with offsets (pass 1/2: the source; 3: the lower level)
    float2 SrcRegion;   // its valid (render) region in texels
    uint2 DstSize;      // pixels to write
    uint2 HereMax;      // pass 3: last valid pixel of this level's D
    uint SplitX;         // pass 3, top level, diagnostic: pixels left of this get .a = 0 (no bloom there); 0 = off
    uint Level;          // pass 3: the level written (1 = top)
    float LevelShift;    // pass 3: log2(height / 1440) so blur radii match across resolutions
    float MaxLevelFloat; // pass 3: continuous pyramid depth (6.0 at 1440p) for smooth fractional coarsest fade
    float2 GlareRegion;  // pass 1 (HDR mode): (renderW * 0.5 / glareAllocW, renderH * 0.5 / glareAllocH)
    float InvScale;      // pass 1: > 0 when Src is linear HDR (1 / k); 0 when Src is sqrt(linear) * k
    uint Pad0;
};

Texture2D<float4> Src : register(t0);   // pass 1: scene; 2: D(i-1); 3: D(i)
Texture2D<float4> Low : register(t1);   // pass 1: material glare; pass 3: U(i+1)
Texture2D<float4> GlareSrc : register(t2);  // pass 2: glare D(i-1); 3: glare D(i)
Texture2D<float4> GlareLow : register(t3);  // pass 3: glare U(i+1)
RWTexture2D<float4> Dst : register(u0);
RWTexture2D<float4> GlareDst : register(u1);   // the glare pyramid: sqrt(linear) * k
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
        float3 mean;
        float4 glare;
        float3 material;
        if (InvScale > 0.0)
        {
            // Display-res linear HDR mode (post-upscale, post-MotionBlur): Src is already linear HDR.
            mean = float3(dot(r, 1.0), dot(g, 1.0), dot(b, 1.0)) * 0.25;
            float2 glareUv = (corner / SrcRegion) * GlareRegion;
            glare = Low.SampleLevel(Linear, glareUv, 0);
            // Convert linear mean into the game's linear * k^2 scale so glare.rgb and BLOOM_GLARE_THRESHOLD match 1:1.
            float k2 = 1.0 / (InvScale * InvScale);
            material = sqrt(min(mean * k2, max(glare.rgb, 0.0))) * saturate(glare.a);
        }
        else
        {
            mean = float3(dot(r, r), dot(g, g), dot(b, b)) * 0.25;   // mean of the squares = linear * k²
            int2 glareMax = max(int2(SrcRegion * 0.5) - 1, 0);
            glare = Low.Load(int3(min(int2(corner * 0.5), glareMax), 0));
            material = sqrt(min(mean, max(glare.rgb, 0.0))) * saturate(glare.a);
        }
        float level = Luma(material);
        float w = 1.0 / (1.0 + Luma(mean));
        MaterialGlare[q] = material * (max(level - BLOOM_GLARE_THRESHOLD, 0.0) / max(level, 1e-6));
        Quads[q] = float4(mean * w, w);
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
    // Scale both the lens pyramid and the glare band by LevelShift = log2(renderHeight / 1440) so the glow covers
    // the same screen fraction at any render resolution (exact match to levels 1..6 and glare 2..5 at 1440p).
    float levelF = float(Level);
    float bloomExp = Level == 1 ? max(1.0 - LevelShift, 0.0) : saturate(levelF - LevelShift);
    float bloomRadius = (bloomExp <= 0.0 ? 1.0 : (BLOOM_RADIUS <= 0.0 ? 0.0 : pow(BLOOM_RADIUS, bloomExp)))
                      * saturate(MaxLevelFloat - levelF);
    Dst[id.xy] = float4(Upsample(Src, Low, id.xy, bloomRadius, lo, hi, upperWeight), id.x < SplitX ? 0.0 : 1.0);

    float glareStart = 2.0 + LevelShift;
    float glareEnd = 5.0 + LevelShift;
    float glareExp = Level == 1 ? max(2.0 - glareStart, 0.0) : saturate(levelF + 1.0 - glareStart);
    float glareRadius = (glareExp <= 0.0 ? 1.0 : (BLOOM_GLARE_RADIUS <= 0.0 ? 0.0 : pow(BLOOM_GLARE_RADIUS, glareExp)))
                      * saturate(glareEnd - levelF);
    GlareDst[id.xy] = float4(Upsample(GlareSrc, GlareLow, id.xy, glareRadius, lo, hi, upperWeight), 1.0);
}


#endif
