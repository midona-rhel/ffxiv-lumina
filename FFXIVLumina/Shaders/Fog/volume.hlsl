// FFXIV Lumina, Fog feature: volumetric light, the froxel passes (Features/Fog/FogVolume.cs, one callback at
// 0xCA1FFFF0: after the water and its Z, before the game's fog draw, where fog.hlsl composites the result).
//
// Technique (read): Wronski, "Volumetric Fog", SIGGRAPH 2014 (froxels aligned to the camera, lit per cell, then one
// march per column; jitter and reprojection); Hillaire 2015, SIGGRAPH Advances in Real-Time Rendering course
// (temporal blend of a jittered V-buffer; the energy-conserving step
// S_int = (S - S e^(-sigma_t d)) / sigma_t).
//
// CSLight (one thread per froxel): density sigma(y) = VOL_STRENGTH × (the haze of atmosphere.hlsli + the weather's
// height fog, the game's own two layers), the directional light (LUMINA_SUN: the sun by day, the moon by night) with a
// Henyey-Greenstein phase (g = VOL_ANISO) × its visibility in the game's cascade atlas, up to 8 local lights
// (Core/SceneLights.cs; unshadowed, a distance window and a peak-normalised phase, LocalLight) × VOL_LOCAL; jittered in
// depth each frame and blended 5 % new with last frame's value at the froxel's centre (reprojected). Out: rgb in-scatter
// per km, a sun visibility.
// CSIntegrate (one thread per column): front to back, rgb = light scattered toward the camera up to each slice's far
// side, a = the mean sun visibility along the ray so far (fog.hlsl shadows the fog's sun lobes with it).

#include "volume.hlsli"
#define ATMO_FOG(i) float4(0.0, 0.0, 0.0, 0.0)
#define ATMO_EXP(i) VolHeight[i]
#define ATMO_FOG_PASS 1
#include "atmosphere.hlsli"

Texture3D<float4> tHistory : register(t0);     // CSLight: last frame's light volume
Texture2D<float> tAtlas : register(t1);        // CSLight: the cascade atlas (RTM+0x128)
Texture3D<float4> tLight : register(t2);       // CSIntegrate: this frame's light volume
SamplerState sLinear : register(s0);
SamplerComparisonState sCompare : register(s1);
RWTexture3D<float4> uOut : register(u0);

static const float PI = 3.14159265;

// extinction per metre at world height y
float Density(float y)
{
    float invH = 1.0 / max(FOG_HEIGHT, 1.0);
    float haze = 3.912 / max(FOG_VISIBILITY, 1.0) * exp(-max(y - ATMO_EXP(0).w, 0.0) * invH);
    float a1 = min(-max(ATMO_EXP(0).y, 1e-4) * (y - ATMO_EXP(0).w) * 0.545968, 10.0);
    float a2 = min(-max(ATMO_EXP(1).y, 1e-4) * (y - ATMO_EXP(1).w) * 0.545968, 10.0);
    float game = exp(a1) * ATMO_EXP(0).z + exp(a2) * ATMO_EXP(1).z;
    return VOL_STRENGTH * (haze + min(max(game, 0.0), 0.02));
}

// Henyey-Greenstein, normalised over the sphere; cosTheta between the light's travel and the way to the camera
float Phase(float cosTheta, float g)
{
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4), 1.5));
}

// the local lights' phase: Henyey-Greenstein normalised to 1 at its peak, ((1 - g) / sqrt(1 + g^2 - 2 g cos))^3
float PhasePeak(float cosTheta, float g)
{
    float x = (1.0 - g) * rsqrt(max(1.0 + g * g - 2.0 * g * cosTheta, 1e-4));
    return x * x * x;
}

// one local light at rel, toward the camera: a distance window (1 - saturate(d / R))^2 with no inverse-power falloff,
// the peak-normalised phase, and the spot cone as the game's
float3 LocalLight(uint i, float3 rel, float3 toCam, float g)
{
    float3 L = VolLightPos[i].xyz - rel;
    float d = length(L);
    float R = VolLightPos[i].w;
    if (d >= R || d < 1e-4)
        return 0.0;
    float3 travel = -L / d;
    float win = 1.0 - saturate(d / R);
    float att = win * win;
    if (VolLightSpot[i].w > -1.5)
    {
        float c = dot(travel, VolLightSpot[i].xyz);
        att *= saturate((c - VolLightSpot[i].w) / max(VolLightExtra[i].y - VolLightSpot[i].w, 1e-4));
    }
    return VolLightColour[i].rgb * (att * PhasePeak(dot(travel, toCam), g));
}

// the depth offset in the slice: frac(noise(xy) + frame 0.618034), the same for every slice of a column; the noise is
// interleaved gradient noise (Jimenez 2014), the per-frame step the golden ratio, so successive frames cover the slice
// evenly.
float Jitter(uint3 id)
{
    float n = frac(52.9829189 * frac(dot(float2(id.xy) + 0.5, float2(0.06711056, 0.00583715))));
    return frac(n + VolCamera.w * 0.61803399);
}

[numthreads(8, 8, 1)]
void CSLight(uint3 id : SV_DispatchThreadID)
{
    if (any(id >= (uint3)VolGrid.xyz))
        return;
    float2 uv = (id.xy + 0.5) / VolGrid.xy;
    float t = max((id.z + Jitter(id)) / VolGrid.z, 0.25 / VolGrid.z);   // not at the camera (no direction there)
    float viewDepth = VolDepth(t);
    float3 rel = viewDepth * VolRay(uv);
    float3 toCam = -normalize(rel);
    float sigma = Density(rel.y + VolCamera.y);
    float g = clamp(VOL_ANISO, 0.0, 0.95);

    float vis = VolCascadeVisibility(tAtlas, sCompare, rel);
    float3 light = 0.0;
#if VOL_DEBUG != 3
    light += LUMINA_SUN.rgb * (vis * Phase(dot(-VolSunDir.xyz, toCam), g));
#endif
#if VOL_DEBUG != 1
    float3 local = 0.0;
    uint n = (uint)VolCounts.x;
    for (uint i = 0; i < n; i++)
        local += LocalLight(i, rel, toCam, g);
    light += local * VOL_LOCAL;
#endif
    float4 value = float4(light * sigma * 1000.0, vis);
    if (any(!isfinite(value)))
        value = float4(0.0, 0.0, 0.0, 1.0);

    // last frame's value at this froxel's centre (unjittered)
    float w = VolRayV.w;
    if (w < 1.0)
    {
        float3 centre = VolDepth((id.z + 0.5) / VolGrid.z) * VolRay(uv);
        float4 c = mul(float4(centre, 1.0), VolPrevClip);
        float depth = c.w * VolForward.w;
        float2 puv = c.xy / c.w * float2(0.5, -0.5) + 0.5;
        float pt = pow(max(depth, 0.0) / max(VolPrev.x, 1.0), 1.0 / 3.0);
        if (depth > 0.0 && all(puv >= 0.0) && all(puv <= 1.0) && pt <= 1.0)
        {
            float4 history = tHistory.SampleLevel(sLinear, float3(puv, pt), 0);
            if (all(isfinite(history)))
                value = lerp(history, value, w);
        }
    }
    uOut[id] = value;
}

[numthreads(8, 8, 1)]
void CSIntegrate(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= (uint2)VolGrid.xy))
        return;
    float2 uv = (id.xy + 0.5) / VolGrid.xy;
    float3 ray = VolRay(uv);
    float metresPerDepth = length(ray);
    uint count = (uint)VolGrid.z;
    float3 scattered = 0.0;
    float transmittance = 1.0, visLength = 0.0, length0 = 0.0;
    for (uint z = 0; z < count; z++)
    {
        float d0 = VolDepth(z / VolGrid.z), d1 = VolDepth((z + 1) / VolGrid.z);
        float4 L = tLight[uint3(id.xy, z)];
        if (any(!isfinite(L)))
            L = float4(0.0, 0.0, 0.0, 1.0);
        L = float4(min(max(L.rgb, 0.0), 6.0e4), saturate(L.a));
        float sigma = Density((0.5 * (d0 + d1)) * ray.y + VolCamera.y);
        float step = (d1 - d0) * metresPerDepth;
        float3 S = L.rgb * 0.001;   // per metre
        float e = exp(-sigma * step);
        scattered += transmittance * (sigma > 1e-9 ? (S - S * e) / sigma : S * step);
        transmittance *= e;
        visLength += L.a * step;
        length0 += step;
        uOut[uint3(id.xy, z)] = float4(scattered, visLength / max(length0, 1e-6));
    }
}
