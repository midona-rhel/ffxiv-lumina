// Lumina bloom: the composite, for the pass that decodes the HDR scene colour (Lumina's tone map,
// Shaders/Tonemap/tonemap.hlsl, which includes this file). The Bloom feature (Features/Bloom/BloomFeature.cs) builds
// the blurred image (Shaders/Bloom/bloom.hlsl) right before stage D's post (0xCDFFFFF8) and binds it at SLOT_BLOOM
// until the end of stage D; null there (feature not running this frame) = no bloom.
//
// Bloom and material glare are filtered separately, then combined at their selected strengths.

// ## Bloom
// BLOOM_STRENGTH: share of the light the lens spreads into the glow (0.04 = 4 %)
#define BLOOM_STRENGTH 0.04 // [0, 0.2] Changes the brightness of ordinary bloom.
#define BLOOM_GLARE_STRENGTH 0.50 // [0, 4] Changes the brightness of emissive material glare.
#define BLOOM_GLARE_RADIUS 0.30 // [0, 0.95] Changes how far emissive material glare spreads.
// BLOOM_RADIUS: the share of each level's light handed on to the next, twice as wide one
#define BLOOM_RADIUS 0.7 // [0.3, 0.95] Changes how far ordinary bloom spreads.

// ## Debug
// BLOOM_DEBUG: drawn here, where the glow is mixed in, inside Lumina's tone map pass
#define BLOOM_DEBUG 0 // [0, 2] 0 Off; 1 Glow only: Shows only the light the glow adds.; 2 Blurred image: Shows the whole blurred image the glow is taken from.

#ifndef LUMINA_BLOOM_COMPOSITE
#define LUMINA_BLOOM_COMPOSITE

#if FEATURE_BLOOM
// Half the scene's size; .rgb = filtered bloom and glare in the scene's linear units times k² (the scene colour is stored as
// sqrt(linear) * k; bloom.hlsl squares it), .a = 1 where written; null when not running (reads 0: no change).
Texture2D<float4> LuminaBloom : register(SLOT_BLOOM);
SamplerState LuminaBloomSampler : register(SLOT_BLOOM_SAMPLER);   // linear, clamp; bound with it

// x: the linear scene colour (k divided out), pixel: SV_Position.xy of the full-size pass, invScale: 1 / k
// (ToneMapping's cCommonTexParam.y). The bloom texture is exactly half size (rounded up): one bilinear tap.
float3 BloomComposite(float3 x, float2 pixel, float invScale)
{
    float w, h;
    LuminaBloom.GetDimensions(w, h);
    float4 s = LuminaBloom.SampleLevel(LuminaBloomSampler, pixel * 0.5 / max(float2(w, h), 1.0), 0);
    float3 glow = s.rgb * (invScale * invScale);
    float coverage = saturate(s.a);
    if (BLOOM_DEBUG == 1)
        return glow * coverage;
    if (BLOOM_DEBUG == 2)
        return glow;
    return x * (1.0 - BLOOM_STRENGTH * coverage) + glow * coverage;
}
#else
float3 BloomComposite(float3 x, float2 pixel, float invScale) { return x; }
#endif

#endif
