// FFXIV Lumina, Water feature, reflections: the water's reflection (include file, functions only). For now only the
// sky: the sky map (Sky feature) above the horizon, else the game's baked environment. Scenery (screen-space reflection,
// an environment cube) is future work: the earlier SSR and env cube were removed after the cube's relight hung an AMD
// GPU (docs/features/water.md). Include it after the water's constant buffers, resources and helpers (Decode,
// ToWorldDir, ToViewDir, Luma601).

// ---------------------------------------------------------------------------------------------------------------
// Constants

#define ENV_SCALE             1.0     // reflection strength (the game's sky cube and sky light, as it weights them)

#if defined(HAS_g_SamplerReflectionArray_T)
TextureCubeArray<float4> tEnv    : register(REG_g_SamplerReflectionArray_T);
SamplerState      sEnv           : register(REG_g_SamplerReflectionArray_S);
#elif defined(HAS_g_SamplerReflection_T)
TextureCube<float4> tEnv         : register(REG_g_SamplerReflection_T);
SamplerState      sEnv           : register(REG_g_SamplerReflection_S);
#endif

// The reflection as the game weights it: its sky terms (g_AmbientParam[0..2], [6..8], view space) blended with the
// environment cube by the cube's alpha, then toward the plain cube by g_AmbientParam[5].z
float3 Environment(float3 reflView, float roughness)
{
    float4 r1 = float4(reflView, 1);
    float3 sky = saturate(float3(dot(r1, Ambient[0]), dot(r1, Ambient[1]), dot(r1, Ambient[2]))) * Ambient[3].w;
    float3 fill = saturate(float3(dot(r1, Ambient[6]), dot(r1, Ambient[7]), dot(r1, Ambient[8]))) * Ambient[9].x;
    float k = min(Luma601(fill) / max(Luma601(sky) + Luma601(fill), 1e-6), 0.5);
    float3 around = lerp(fill, sky, k);
#if defined(HAS_g_SamplerReflectionArray_T) || defined(HAS_g_SamplerReflection_T)
    float3 dir = normalize(ToWorldDir(reflView));
    float lod = 2.16 + roughness * 4.0;   // the game's blur level, plus roughness
#if defined(HAS_g_SamplerReflectionArray_T)
    float4 s = tEnv.SampleLevel(sEnv, float4(dir, Ambient[5].w), lod);
#else
    float4 s = tEnv.SampleLevel(sEnv, dir, lod);
#endif
    float3 cube = s.rgb * s.rgb / (s.a + 1e-4) * Ambient[5].x + Ambient[5].y;   // the game's cube encoding
    float3 lit = lerp(around, sky * cube, s.a);
    return lerp(lit * 2.35619449, cube, Ambient[5].z) * ENV_SCALE;
#else
    return around * 2.35619449 * ENV_SCALE;
#endif
}

// the Sky feature's map of the game's sky (SkyRadiance), sampled with the environment's sampler
#if defined(HAS_g_SamplerReflectionArray_T) || defined(HAS_g_SamplerReflection_T)
#define SKY_SAMPLER sEnv
#define SKY_FALLBACK(dir, lod) Environment(ToViewDir(dir), (lod) / 5.0)
#define SKY_SWITCHED 1   // the sky map's slot is not ours while the Sky feature is off: LUMINA_SWITCHES.y says
#endif
#include "../../Sky/sky.hlsli"

// What the water reflects along R (view space, normalised): the sky map above the horizon, blended into the game's
// baked environment at it; without the sky map, the game's environment. hitDist: how far what it shows is (1e4: the
// sky), for the atmosphere over the reflected segment.
float3 WaterReflection(float3 R, float roughness, out float hitDist)
{
    hitDist = 1e4;
#ifdef SKY_MAP
    float3 Rw = normalize(ToWorldDir(R));
    return lerp(Environment(R, roughness), SkyRadiance(Rw, roughness * 5.0), saturate(Rw.y * 20.0));
#else
    return Environment(R, roughness);
#endif
}
