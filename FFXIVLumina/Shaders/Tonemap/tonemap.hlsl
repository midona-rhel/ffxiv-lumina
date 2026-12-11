// Lumina tone map: replaces the pixel shader of the game's ToneMapping.shcd (stage D, 0xCDFFFFFF, after bloom and the
// glare composite, before Saturate, the colour filter, TSCMAA/FXAA and the UI).
//
// The game's (ToneMapping.shcd + ToneMapLut.shcd, disassembly; constants from a frame dump):
//   x    = (max(sInput, 0) * cCommonTexParam.y)^2        scene colour is stored as sqrt(linear) * 0.6988
//   Y    = dot(x, (0.2989, 0.5866, 0.1145))
//   gain = LUT(lerp(p1.x, p1.y, saturate(Y * p0.z)))      1D LUT, 1024 texels, rebuilt every frame from the exposure A:
//          LUT(L) = lerp(1, lerp(A, (1 - (1 - kL)^(A/k)) / L, p0.y), p0.x),  k = p0.z = 1/1.431
//   out  = sqrt(x * gain); Saturate then clamps every channel to 1.
// One gain for all three channels, so a bright saturated colour keeps its full chroma until a channel hits 1 and is cut
// off there (hue shift); luminance above 1/k = 1.43 gets the LUT's last gain and clips.
//
// Here, in the same place in the chain (the game's own exposure LUT and the bloom-composited HDR feed it; Saturate,
// the colour filter, TSCMAA/FXAA and the UI come after): the exposure is the game's (its LUT's gain at black, which
// carries the auto exposure); every channel below 0.76 is left exactly as the game shows it, and above 0.76 each
// channel rolls off on PBR Neutral's shoulder, 1 - d^2 / (x + d - 0.76), which never reaches 1: no hard clip, no flat
// blobs. Per channel on purpose: a bright orange fire (linear about 1 : 0.22 : 0.06) then goes orange -> yellow ->
// white like the game's (and like film), only smoothly. Keeping its hue on the way to white (Neutral's lerp in linear
// RGB, a constant-hue path in Oklab, or AgX) turns it salmon / peach instead.
// The output is stored sqrt-encoded, like the game's.

// ## Tone map
// TM_EXPOSURE_EV: stops on top of the game's auto exposure
#define TM_EXPOSURE_EV 0.0 // [-2, 2] Exposure (stops) | Changes the overall brightness.

// ## Debug
// TM_DEBUG: drawn in the tone map pass on the exposed image before the curve. Works only with tone mapping on.
#define TM_DEBUG 0 // [0, 2] Debug view | 0 Off; 1 Before tone map: Shows the image with exposure but without the curve.; 2 Over white: Red where a colour channel is brighter than white before the curve.

// registers of ToneMapping.shcd's RDEF (the only variant)
Texture2D<float4> InputTexture : register(t0);     // sInput: sqrt(linear) * cCommonTexParam.x, bloom added
Texture2D<float4> ToneMapLut : register(t1);       // sToneMap: ToneMapLut's 1024x1 gain table
SamplerState InputSampler : register(s0);
SamplerState LutSampler : register(s1);
cbuffer cCommonTexParam : register(b0) { float4 cCommonTexParam; };   // y: 1 / the scene colour's scale
cbuffer cToneMapParam : register(b1) { float4 cToneMapParam[2]; };    // [1].x: LUT coordinate of luminance 0

// the Bloom feature mixes its glow in here, in linear (no-op while FEATURE_BLOOM is 0)
#include "../Bloom/composite.hlsli"

// PBR Neutral's shoulder (Khronos, 2024) applied to each channel: identity below 0.76, C1-continuous there, -> 1
float3 Shoulder(float3 x)
{
    const float start = 0.76;
    const float d = 1.0 - start;
    float3 high = 1.0 - d * d / (max(x, start) + d - start);
    return x < start ? x : high;
}

// TM_LUMINA_CURVE (set by TonemapFeature): 1 = Lumina's curve (tone map on), 0 = the game's exact curve (tone map off,
// swapped only so the Bloom feature can mix its glow in linear)
#ifndef TM_LUMINA_CURVE
#define TM_LUMINA_CURVE 1
#endif

float4 main(float4 position : SV_POSITION, float2 uv : TEXCOORD0) : SV_TARGET0
{
    float4 s = InputTexture.Sample(InputSampler, uv);
    float3 x = max(s.rgb, 0.0) * cCommonTexParam.y;
    x *= x;
    x = BloomComposite(x, position.xy, cCommonTexParam.y);
#if TM_LUMINA_CURVE
    float exposure = ToneMapLut.SampleLevel(LutSampler, float2(cToneMapParam[1].x, 0.5), 0).r;
    // LuminaParams is bound around stage D of the main view only; elsewhere it reads 0 (= 0 EV)
    x *= exposure * exp2(TM_EXPOSURE_EV);
    if (TM_DEBUG == 1)
        return float4(sqrt(x), s.a);
    if (TM_DEBUG == 2 && max(x.r, max(x.g, x.b)) > 1.0)
        return float4(1.0, 0.0, 0.0, s.a);
    return float4(sqrt(Shoulder(x)), s.a);
#else
    // the game's ToneMapping.shcd, operation for operation (disassembly)
    float Y = saturate(dot(x, float3(0.298910, 0.586610, 0.114480)) * cToneMapParam[0].z);
    float3 gain = ToneMapLut.Sample(LutSampler, float2(lerp(cToneMapParam[1].x, cToneMapParam[1].y, Y), 0.5)).rgb;
    return float4(sqrt(x * gain), s.a);
#endif
}
