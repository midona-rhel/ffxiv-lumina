// Lumina bloom: the composite, for the pass that decodes the HDR scene colour (Lumina's tone map,
// Shaders/Tonemap/tonemap.hlsl, which includes this file). The Bloom feature (Features/Bloom/BloomFeature.cs) builds
// the blurred image (Shaders/Bloom/bloom.hlsl) right before stage D's post (0xCDFFFFF8) and binds it at SLOT_BLOOM
// until the end of stage D; null there (feature not running this frame) = no bloom.
//
// A lens spreads a small share of all light around it (no threshold): the image becomes (1 - s) * image + s * PSF(image),
// which keeps the total energy. The emissive material glare (the game's own bloom source) is added on top, blurred and
// added in the game's sqrt encoding like the game's bloom, so it can match the game's look.

// ## Bloom
// BLOOM_STRENGTH: share of the light the lens spreads into the glow (0.06 = 6 %)
#define BLOOM_STRENGTH 0.06 // [0, 0.2] Changes the brightness of the soft glow around all bright light.
// BLOOM_RADIUS: the share of each level's light handed on to the next, twice as wide one (0.75: the widest level,
// 1/64 size, carries 0.75^5 = 24 % of the glow)
#define BLOOM_RADIUS 0.75 // [0.3, 0.95] Changes how far the glow around bright light spreads.
// BLOOM_GLARE_*: the game's own glare of glowing materials, in its sqrt encoding. Its blur, like the game's, uses
// the 1/4 to 1/32 size levels only (no sharp top level, no haze from the widest). 14, 0.85, 0.015 match the game's
// glare by A/B screenshots (ring by ring around an emissive weapon).
#define BLOOM_GLARE_STRENGTH 14.0 // [0, 32] Changes the brightness of the glare around glowing materials.
#define BLOOM_GLARE_RADIUS 0.85 // [0, 0.95] Changes how far the glare around glowing materials spreads.
// BLOOM_GLARE_THRESHOLD: subtracted from the material glare's sqrt luma; ordinary surfaces have a small glare share
// (the game cuts them with a similar tiny threshold)
#define BLOOM_GLARE_THRESHOLD 0.015 // [0, 0.1] Raises how bright a material must glow to glare; keeps ordinary surfaces out.

// ## Debug
// BLOOM_DEBUG: drawn here, where the glow is mixed in, inside Lumina's tone map pass
#define BLOOM_DEBUG 0 // [0, 2] 0 Off; 1 Glow only: Shows only the light the glow adds.; 2 Blurred image: Shows the whole blurred image the glow is taken from.

#ifndef LUMINA_BLOOM_COMPOSITE
#define LUMINA_BLOOM_COMPOSITE

#if FEATURE_BLOOM
// Half the scene's size (both); null when not running (reads 0: no change).
// LuminaBloom: .rgb = the blurred image in the scene's linear units times k² (the scene colour is stored as
// sqrt(linear) * k; bloom.hlsl squares it), .a = 1 where written.
// LuminaGlare: .rgb = the blurred emissive glare in that sqrt encoding, sqrt(linear) * k.
Texture2D<float4> LuminaBloom : register(SLOT_BLOOM);
Texture2D<float4> LuminaGlare : register(SLOT_BLOOM_GLARE);
SamplerState LuminaBloomSampler : register(SLOT_BLOOM_SAMPLER);   // linear, clamp; bound with them

// x: the linear scene colour (k divided out), pixel: SV_Position.xy of the full-size pass, invScale: 1 / k
// (ToneMapping's cCommonTexParam.y). The textures are exactly half size (rounded up): one bilinear tap each.
float3 BloomComposite(float3 x, float2 pixel, float invScale)
{
    float w, h;
    LuminaBloom.GetDimensions(w, h);
    float2 uv = pixel * 0.5 / max(float2(w, h), 1.0);
    float4 s = LuminaBloom.SampleLevel(LuminaBloomSampler, uv, 0);
    float coverage = saturate(s.a);
    float3 bloom = s.rgb * (invScale * invScale);
    float3 glare = LuminaGlare.SampleLevel(LuminaBloomSampler, uv, 0).rgb * (invScale * BLOOM_GLARE_STRENGTH * coverage);
    if (BLOOM_DEBUG == 2)
        return bloom + glare * glare;
    // the lens: BLOOM_STRENGTH of the light taken out and put back spread
    float3 lens = x * (1.0 - BLOOM_STRENGTH * coverage) + bloom * (BLOOM_STRENGTH * coverage);
    // the glare: added in the sqrt encoding, as the game's GlareComposite does, so it lifts the dark around a light
    float3 lit = sqrt(max(lens, 0.0)) + glare;
    lit *= lit;
    if (BLOOM_DEBUG == 1)
        return bloom * (BLOOM_STRENGTH * coverage) + (lit - lens);
    return lit;
}
#else
float3 BloomComposite(float3 x, float2 pixel, float invScale) { return x; }
#endif

#endif
