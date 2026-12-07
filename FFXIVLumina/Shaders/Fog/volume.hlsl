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
// Henyey-Greenstein phase (g = VOL_ANISO) × its visibility in the game's cascade atlas, and local lights grouped
// by blocks and depth slices (Core/SceneLights.cs; unshadowed, with distance falloff and a peak-normalised phase) × VOL_LOCAL; jittered in
// depth and blended over time with last frame's value at the froxel's centre (reprojected). Out: rgb in-scatter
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
struct VolumeLight
{
    float4 PositionRange;
    float4 ColourExponent;
    float4 Spot;
    float4 Falloff;
};
StructuredBuffer<VolumeLight> LocalLights : register(t3);
SamplerState sLinear : register(s0);
SamplerComparisonState sCompare : register(s1);
RWTexture3D<float4> uOut : register(u0);

static const float PI = 3.14159265;
static const float MaxStoredScattering = 6.0e4;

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

// One local light at rel: the same bounded range and distance falloff used for local lights in rain and opaque
// shading, with the volume's peak-normalised phase and the game's spot cone.
float3 LocalLight(uint i, float3 rel, float3 toCam, float g)
{
    VolumeLight light = LocalLights[i];
    float3 L = light.PositionRange.xyz - rel;
    float d2 = dot(L, L);
    float R = light.PositionRange.w;
    if (d2 >= R * R || d2 < 1e-8)
        return 0.0;
    float d = sqrt(d2);
    float3 travel = -L / d;
    float win = 1.0 - d2 / (R * R);
    float att = saturate(win * win * light.Falloff.x / pow(d, light.ColourExponent.w));
    if (light.Spot.w > -1.5)
    {
        float c = dot(travel, light.Spot.xyz);
        att *= saturate((c - light.Spot.w) / max(light.Falloff.y - light.Spot.w, 1e-4));
    }
    return light.ColourExponent.rgb * (att * PhasePeak(dot(travel, toCam), g));
}

#if VOL_DEBUG != 1
#define VOL_BLOCK_DEPTH 4
static const uint MaskWords = 32;
groupshared float3 SliceLower[VOL_BLOCK_DEPTH], SliceUpper[VOL_BLOCK_DEPTH];
groupshared uint SliceMasks[VOL_BLOCK_DEPTH * MaskWords];

void SliceBounds(uint3 block, uint slice, out float3 lower, out float3 upper)
{
    float2 uv0 = (block.xy * 8) / VolGrid.xy;
    float2 uv1 = min((block.xy + 1) * 8, (uint2)VolGrid.xy) / VolGrid.xy;
    float3 ray0 = VolRay(uv0);
    float3 ray1 = VolRay(float2(uv1.x, uv0.y));
    float3 ray2 = VolRay(float2(uv0.x, uv1.y));
    float3 ray3 = VolRay(uv1);
    float3 lo = min(min(ray0, ray1), min(ray2, ray3));
    float3 hi = max(max(ray0, ray1), max(ray2, ray3));
    float d0 = VolDepth(min(block.z * VOL_BLOCK_DEPTH + slice, (uint)VolGrid.z) / VolGrid.z);
    float d1 = VolDepth(min(block.z * VOL_BLOCK_DEPTH + slice + 1, (uint)VolGrid.z) / VolGrid.z);
    float pad = (1.0 + d1) * 1e-5;
    lower = min(lo * d0, lo * d1) - pad;
    upper = max(hi * d0, hi * d1) + pad;
}

bool Intersects(float4 sphere, float3 lo, float3 hi)
{
    float3 delta = sphere.xyz - clamp(sphere.xyz, lo, hi);
    return dot(delta, delta) <= sphere.w * sphere.w;
}

void GroupLights(uint3 block, uint lane, uint lightCount)
{
    if (lane < VOL_BLOCK_DEPTH * MaskWords)
        SliceMasks[lane] = 0;
    if (lane < VOL_BLOCK_DEPTH)
        SliceBounds(block, lane, SliceLower[lane], SliceUpper[lane]);
    GroupMemoryBarrierWithGroupSync();

    // At fixed screen bounds the two end slices enclose all intermediate depths.
    float3 lo = min(SliceLower[0], SliceLower[VOL_BLOCK_DEPTH - 1]);
    float3 hi = max(SliceUpper[0], SliceUpper[VOL_BLOCK_DEPTH - 1]);
    for (uint i = lane; i < min(lightCount, MaskWords * 32); i += 8 * 8 * VOL_BLOCK_DEPTH)
    {
        float4 sphere = LocalLights[i].PositionRange;
        if (!Intersects(sphere, lo, hi))
            continue;
        [unroll]
        for (uint slice = 0; slice < VOL_BLOCK_DEPTH; slice++)
            if (Intersects(sphere, SliceLower[slice], SliceUpper[slice]))
                InterlockedOr(SliceMasks[slice * MaskWords + i / 32], 1u << (i % 32));
    }
    GroupMemoryBarrierWithGroupSync();
}
#else
#define VOL_BLOCK_DEPTH 4
#endif

// the depth offset in the slice: frac(noise(xy) + frame 0.618034), the same for every slice of a column; the noise is
// interleaved gradient noise (Jimenez 2014), the per-frame step the golden ratio, so successive frames cover the slice
// evenly.
float Jitter(uint3 id)
{
    float n = frac(52.9829189 * frac(dot(float2(id.xy) + 0.5, float2(0.06711056, 0.00583715))));
    return frac(n + VolCamera.w * 0.61803399);
}

[numthreads(8, 8, VOL_BLOCK_DEPTH)]
void CSLight(uint3 id : SV_DispatchThreadID, uint3 block : SV_GroupID, uint3 cell : SV_GroupThreadID, uint lane : SV_GroupIndex)
{
#if VOL_DEBUG != 1
    uint n = (uint)VolCounts.x;
    if (n != 0 && VOL_LOCAL > 0.0)
        GroupLights(block, lane, n);
#endif
    if (any(id >= (uint3)VolGrid.xyz))
        return;
    float2 uv = (id.xy + 0.5) / VolGrid.xy;
    float3 ray = VolRay(uv);
    float4 history = 0.0;
    float currentShare = 1.0;
    if (VolRayV.w < 1.0)
    {
        float3 centre = VolDepth((id.z + 0.5) / VolGrid.z) * ray;
        float4 clip = mul(float4(centre, 1.0), VolPrevClip);
        float depth = clip.w * VolForward.w;
        if (depth > 0.0)
        {
            float2 puv = clip.xy / clip.w * float2(0.5, -0.5) + 0.5;
            float pt = pow(depth / max(VolPrev.x, 1.0), 1.0 / 3.0);
            if (all(puv >= 0.0) && all(puv <= 1.0) && pt <= 1.0)
            {
                history = tHistory.SampleLevel(sLinear, float3(puv, pt), 0);
                if (all(isfinite(history)))
                    currentShare = VolRayV.w;
            }
        }
    }

    // Sample the centre when history is unavailable so a single frame has no jitter pattern.
    float sliceOffset = currentShare < 1.0 ? Jitter(id) : 0.5;
    float t = max(id.z + sliceOffset, 0.25) / VolGrid.z;
    float viewDepth = VolDepth(t);
    float3 rel = viewDepth * ray;
    float3 toCam = -normalize(rel);
    float sigma = Density(rel.y + VolCamera.y);
    float g = clamp(VOL_ANISO, 0.0, 0.95);

    float vis = VolCascadeVisibility(tAtlas, sCompare, rel);
    float3 light = 0.0;
#if VOL_DEBUG != 3
    light += LUMINA_SUN.rgb * (vis * Phase(dot(-VolSunDir.xyz, toCam), g));
#endif
#if VOL_DEBUG != 1
    if (n != 0 && VOL_LOCAL > 0.0)
    {
        float3 local = 0.0;
        uint wordCount = min((n + 31) / 32, MaskWords);
        for (uint word = 0; word < wordCount; word++)
        {
            uint mask = SliceMasks[cell.z * MaskWords + word];
            while (mask != 0)
            {
                uint bit = firstbitlow(mask);
                local += LocalLight(word * 32 + bit, rel, toCam, g);
                mask &= mask - 1;
            }
        }
        // Very large input inventories retain their remaining lights.
        for (uint i = MaskWords * 32; i < n; i++)
            local += LocalLight(i, rel, toCam, g);
        light += local * VOL_LOCAL;
    }
#endif
    float4 value = float4(light * sigma * 1000.0, vis);
    if (any(!isfinite(value)))
        value = float4(0.0, 0.0, 0.0, 1.0);
    // Keep bright cells representable in the half-precision history texture.
    value.rgb = clamp(value.rgb, 0.0, MaxStoredScattering);

    uOut[id] = currentShare < 1.0 ? lerp(history, value, currentShare) : value;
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
        L = float4(clamp(L.rgb, 0.0, MaxStoredScattering), saturate(L.a));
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
