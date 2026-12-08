// FFXIV Lumina, Atmosphere: replaces the pixel shader of the game's Fog_GU.shcd (stage A, 0xCA200000, after the water;
// one full-screen draw into the scene colour, alpha-blended). Features/Fog/FogFeature.cs swaps it in.
//
// The game's (disassembly of Fog_GU.shcd, ported in GameFog below):
//   distance fog: a 1D LUT by view depth gives an alpha and how much of the sky colour (sSky at the pixel) replaces the
//     constant fog colour cFogParam[0]; zero on sky pixels;
//   height fog: two exponential layers evaluated at the pixel's own height (not integrated along the ray) times the
//     distance past a start distance; in-scatter = cFogParam[0] + a Rayleigh term 3/(16pi)(1 + cos^2) over a
//     spherical-earth path + a sun lobe pow(V.L, n); sky pixels use a clamped depth, so the horizon sky gets it too;
//   light shafts: the volume-shadow 3D map darkens the fog colour when cFogParam[2].w != 1;
//   out = (colour, alpha), alpha-blended over the scene colour (sqrt-encoded, like the sky).
//
// Here: the game's weather fog is applied in front of Lumina's aerial perspective:
//   extinction with height, sigma(y) = sigma0 exp(-(y - base) / H), integrated in closed form along the view ray, so
//   distant terrain fades, more toward the horizon and in low air, less looking up; sigma0 from the visibility
//   distance (Koschmieder: 2% contrast left at that distance, sigma0 = 3.912 / V);
//   (base = the weather's lower fog layer's base height, cExpHeightFogParam[0].w);
//   in-scatter = the sky along the view ray, for ground below the horizon the sky at the horizon in the same azimuth,
//   from the Sky feature's map (Shaders/Sky/sky.hlsli, world directions: the water's ApplyAtmosphere reads the same);
//   brightened toward the sun, plus the weather's own sun lobe. Without the map (the Sky feature off or not built yet)
//   the weather fog's colour cFogParam[0]. Never read from the screen: with the horizon above a camera looking down,
//   a lookup of the screen's sky clamps to the image's top row, which holds the scene's own objects, and every pixel
//   of one azimuth reads the same texel there, so an edge in that row would become a straight line across the ground.
// Near the horizon, distant geometry and empty pixels converge to the same opaque haze and height fog at the game's
// sky depth. Higher in the sky, only the game's fog is applied. The atmosphere formulas also serve water reflections.
//
// Volumetric light (Features/Fog/FogVolume.cs, volume.hlsl): the froxel volume integrated up to this pixel's depth gives
// the sun and lamp light the air scatters toward the camera (shafts) and the mean sun visibility along the ray, which
// shadows the fog's sun lobes in place of the game's light-shaft factor; past the volume's far end the path is taken
// as lit. The in-scatter is added to what lies behind through the same straight-alpha blend (the scene colour is
// sqrt(linear) * k): sqrt(x^2 + s^2) for background x and in-scatter s, both encoded, is replaced by its chord from 0
// to an estimate of the background (the sky at this pixel, the fogged horizon sky for geometry), so it is exact over
// black and over that estimate and slightly too bright between. Without this frame's volume (VolValid): the fog alone.

// registers of Fog_GU.shcd's RDEF (the only variant)
Texture2D<float4> tDepth : register(t0);
Texture2D<float4> tSky : register(t1);
Texture2D<float4> tLut : register(t2);
Texture3D<float4> tVolume : register(t3);
SamplerState sDepth : register(s0);
SamplerState sSky : register(s1);
SamplerState sLut : register(s2);
SamplerState sVolume : register(s3);
cbuffer cDynamicViewportResolutionParam : register(b0) { float4 cDVR[2]; };   // [0].xy: uv scale
cbuffer cFogParam : register(b1) { float4 cFog[8]; };
// [0].xyz fog colour, [1] sun colour × w, [2].xyz sun direction, w light-shaft strength (1 = off),
// [3].w / [4].w LUT coordinate offset / scale, [4].xyz camera, [5] depth → view depth (x, y), shaft depth scale (z),
// sky depth (w)
cbuffer cExpHeightFogParam : register(b2) { float4 cExp[3]; };
// [0] start distance, falloff, density, base height of layer 1; [1] min transmittance, falloff, density, base of
// layer 2; [2] overall amount, sun lobe strength, sun lobe exponent, sun lobe start distance
cbuffer cC2W : register(b3) { row_major float4x4 cC2W; };

#define ATMO_FOG(i) cFog[i]
#define ATMO_EXP(i) cExp[i]
#define ATMO_FOG_PASS 1
#include "atmosphere.hlsli"
#include "volume.hlsli"

Texture3D<float4> tVol : register(SLOT_VOLUME);
SamplerState sVol : register(SLOT_VOLUME_SAMPLER);   // linear clamp (FogVolume's, else D3D11's default for an empty slot)

// The Sky feature's sky map at SLOT_SKY_MAP, bound (or emptied) by FogFeature around this draw; in the image's encoding,
// like the scene colour, so Decode is the identity. An empty slot reads alpha 0: the weather fog's colour.
float3 Decode(float3 stored) { return stored; }
float3 SkyMissing(float3 dir, float lod) { return cFog[0].xyz; }
#define SKY_SAMPLER sVol
#define SKY_FALLBACK SkyMissing
#include "../Sky/sky.hlsli"
Texture2D<float> tVolAtlas : register(SLOT_VOLUME_ATLAS);
Texture2D<float> tVolMask : register(SLOT_VOLUME_MASK);
SamplerComparisonState sVolCompare : register(SLOT_VOLUME_COMPARE);

// light shafts: the game's volume-shadow term, a factor on the fog colour
float Shafts(float2 uv, float viewDepth)
{
    if (cFog[2].w == 1.0)
        return 1.0;
    float d = max(viewDepth - 0.5, 0.0) * cFog[5].z;
    float lit = 1.0 - tVolume.SampleLevel(sVolume, float3(uv, sqrt(d)), 0).x;
    float s = lit / clamp(d, 1.0, 1.5);
    return lerp(max(cFog[2].w, 1.0), min(cFog[2].w, 1.0), s);
}

float4 main(float4 position : SV_POSITION, float2 uv : TEXCOORD0) : SV_TARGET0
{
    float2 uvs = saturate(uv) * cDVR[0].xy;
    float z = tDepth.Sample(sDepth, uvs).x;
    bool hasGeometry = z > 0.0;
    float invViewDepth = cFog[5].y * z + cFog[5].x;
    float skyInvViewDepth = cFog[5].y * cFog[5].w + cFog[5].x;
    float viewDepth = 1.0 / max(invViewDepth, 1e-8);
    float3 sky = tSky.Sample(sSky, uvs).rgb;

    float4 c = mul(cC2W, float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), max(z, cFog[5].w), 1.0));
    float3 wp = c.xyz / c.w;
    float3 ray = wp - cFog[4].xyz;
    float dist = length(ray);
    float3 dir = ray / max(dist, 1e-6);

    // Fade geometry over the last half of the sky-depth range. Use the ray's rise at sky depth for the upward
    // fade so it follows the haze's scale height and has no fixed elevation where coverage cuts out.
    float skyProximity = hasGeometry ? smoothstep(0.5, 1.0, skyInvViewDepth * viewDepth) : 1.0;
    float skyDist = dist * max(invViewDepth, skyInvViewDepth) / max(skyInvViewDepth, 1e-8);
    float invHazeHeight = 1.0 / max(FOG_HEIGHT, 1.0);
    // Keep the extension local to the horizon even when the haze scale height exceeds the sky distance.
    float rise = max(dir.y, 0.0) * max(skyDist * invHazeHeight, 6.0);
    float horizonCoverage = skyProximity * exp(-rise * rise);

    // the volumetric light at this pixel: in-scatter (linear) and the mean sun visibility along the ray
    bool vol = VolValid();
    float4 volume = float4(0.0, 0.0, 0.0, 1.0);
    if (vol)
    {
        float far = VolGrid.w;
        float vd = hasGeometry ? dot(wp - VolCamera.xyz, VolForward.xyz) : 1e9;
        // An opaque horizon pixel carries the same full volume as the sky beside it.
        float volumeDepth = lerp(vd, max(vd, far), horizonCoverage);
        volume = tVol.SampleLevel(sVol, float3(uv, VolSliceT(volumeDepth)), 0);
        if (any(!isfinite(volume)))
            volume = float4(0.0, 0.0, 0.0, 1.0);
        if (vd > far)
            volume.a = (volume.a * far + (vd - far)) / vd;
        AtmoSunVisibility = lerp(saturate(volume.a), 1.0, horizonCoverage);
    if (VOL_DEBUG == 1 || VOL_DEBUG == 3)
    {
            return float4(sqrt(max(volume.rgb, 0.0)) * VolRayU.w, 1.0);
    }
    else if (VOL_DEBUG == 2)
    {
            if (z <= 0.0)
                return float4(0.0, 0.0, 0.0, 1.0);
            float ours = VolCascadeVisibility(tVolAtlas, sVolCompare, wp - VolCamera.xyz);
            return float4(ours, tVolMask.SampleLevel(sDepth, uvs, 0), 0.0, 1.0);
    }
    }

    // the game's fog, as Fog_GU.shcd computes it (path past its start distance, density at the pixel's height)
    float2 lut = hasGeometry ? tLut.Sample(sLut, float2(cFog[4].w * viewDepth + cFog[3].w, 0.5)).xy : 0.0;
    lut *= 1.0 - horizonCoverage;
    float3 gameColour;
    float gameAlpha;
    GameHeightFog(dir, dist - max(cExp[0].x, 0.0), wp.y, lut, sky, gameColour, gameAlpha);
    float shaftDepth = 1.0 / max(lerp(invViewDepth, skyInvViewDepth, horizonCoverage), 1e-8);
    float shafts = vol ? 1.0 : Shafts(uv, shaftDepth);

    // The sky map clamps below-horizon directions to the horizon in the same azimuth.
    float atmo = 0.0;
    float3 horizonSky = sky;
    if (hasGeometry || horizonCoverage > 0.0)
        horizonSky = SkyRadiance(dir, 0.0);
    if (hasGeometry && horizonCoverage < 1.0)
        atmo = AtmosphereAlpha(cFog[4].xyz, dir, dist);
    atmo = lerp(atmo, 1.0, horizonCoverage);
    float4 fog = CombineFog(gameColour, gameAlpha, AtmosphereColour(horizonSky, dir), atmo);
    fog.rgb *= shafts;
    if (!vol)
        return fog;

    // the in-scatter over the fogged background (see the top): out = s + m (background fogged), as straight alpha
    static const float3 LUM = float3(0.2126, 0.7152, 0.0722);
    float3 s = sqrt(max(volume.rgb, 0.0)) * VolRayU.w;
    float sl = dot(s, LUM);
    float b = dot(hasGeometry ? horizonSky : sky, LUM);
    b = lerp(b, dot(fog.rgb, LUM), fog.a);
    float m = b > 1e-4 ? (sqrt(b * b + sl * sl) - sl) / b : 1.0;
    m = clamp(m, 0.7, 1.0);
    float alpha = max(1.0 - m * (1.0 - fog.a), 1e-5);
    return float4((s + m * fog.rgb * fog.a) / alpha, alpha);
}
