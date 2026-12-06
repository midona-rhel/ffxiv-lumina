// FFXIV Lumina, Water feature, reflections: the water's reflection (include file, functions only): SSR where it hits
// (Lumina's own, ssr.hlsli), elsewhere the env cube where it has seen something (../EnvProbe/probe.hlsli), else the
// sky map (Sky feature) or the game's baked environment. Include it after the water's constant buffers, resources and
// helpers (Decode, ToWorldDir, Luma601) and its debug switches REFL_VIEW / REFL_SPLIT (water_surface.hlsl WATER_VIEW).
// While Lumina's SSR is what the water uses, the game's own water reflection passes are stopped
// (Features/Water/Reflections/GameWaterReflection.cs).

// ---------------------------------------------------------------------------------------------------------------
// Constants

#define ENV_SCALE             1.0     // reflection strength (the game's sky cube and sky light, as it weights them)

// Debug switches, set by water_surface.hlsl from WATER_VIEW. REFL_SPLIT: 1 SSR alone (× its confidence), 3 which: red
// SSR hit, green SSR's on-screen sky, blue what is under it (× its share); 6 SSR's on-screen sky against the unblurred
// sky map: cyan > 4×, magenta > 3×, white > 2× brighter, yellow > 1.5×, red > 1.1×, green within 10%, blue darker
// (black: no SSR); 5 SSR's hits against the env cube where both are used (bands as 6 up to 2×; WATER_VIEW 19).
#ifndef REFL_VIEW
#define REFL_VIEW             0
#endif
#ifndef REFL_SPLIT
#define REFL_SPLIT            0
#endif

#if defined(HAS_g_SamplerReflectionArray_T)
TextureCubeArray<float4> tEnv    : register(REG_g_SamplerReflectionArray_T);
SamplerState      sEnv           : register(REG_g_SamplerReflectionArray_S);
#elif defined(HAS_g_SamplerReflection_T)
TextureCube<float4> tEnv         : register(REG_g_SamplerReflection_T);
SamplerState      sEnv           : register(REG_g_SamplerReflection_S);
#endif

#include "ssr.hlsli"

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

// the env cube (after Environment and SkyRadiance: its water texels mirror the sky)
#if defined(HAS_g_SamplerReflectionArray_T) || defined(HAS_g_SamplerReflection_T)
#define REFLECTION_PROBES 1
#include "../EnvProbe/probe.hlsli"
#endif

// two hit distances blended by weight t, geometrically (a half-covered texel of a near object over the sky is not
// thousands of units away)
float BlendDistance(float a, float b, float t) { return exp2(lerp(log2(max(a, 1e-3)), log2(max(b, 1e-3)), saturate(t))); }

// The sky fallback: the sky (Sky feature) where the env cube saw nothing in that direction (without it: above the
// horizon), else the game's baked environment. R: view space, normalised.
float3 SkyFallback(float3 R, float roughness)
{
#ifdef SKY_MAP
    // the sky in every direction the probes saw nothing in (their coverage weights them in over it below); where their
    // cube face is not drawn yet, the game's baked environment up to the horizon
    float3 Rw = normalize(ToWorldDir(R));
    float3 reflection = SkyRadiance(Rw, roughness * 5.0);
#ifdef REFLECTION_PROBES
    bool ready = ProbeFace[ProbeDirFace(Rw)].w > 0;
#else
    bool ready = false;
#endif
    [branch] if (!ready)
        reflection = lerp(Environment(R, roughness), reflection, saturate(Rw.y * 20.0));
#else
    float3 reflection = Environment(R, roughness);
#endif
    return reflection;
}

// What the water reflects where SSR finds nothing: what the env cube saw along the ray, over a fallback that depends on
// why the cube has nothing to show: where it saw nothing (sky, beyond its far plane), the sky fallback; where it saw a
// surface the ray does not meet (one nearer than the ray's real hit, from the cube's centre), the game's baked
// environment (the vanilla look). R: view space, normalised; P: the surface point (view space). hitDist: how far what it
// shows is (1e4: the sky).
float3 Background(float3 P, float3 R, float roughness, out float hitDist)
{
    hitDist = 1e4;
    float3 reflection = SkyFallback(R, roughness);
#ifdef REFLECTION_PROBES
    float probeDist, seen;
    float4 probe = ProbeReflection(P, R, roughness, probeDist, seen);
    [branch] if (seen > probe.a)
        reflection = lerp(reflection, Environment(R, roughness), seen);
    reflection = lerp(reflection, probe.rgb, probe.a);
    hitDist = BlendDistance(hitDist, probeDist, probe.a);
#endif
    return reflection;
}

// The reflection along R (view space, normalised, wave-bent) at surface point P: SSR where it hit, the background
// elsewhere. V: toward the camera, Ng: the geometric normal, uv: P's screen uv. traceSsr: false for a ray below the
// horizon (the background only, one call site of it for both cases).
// sunVisible: how much of the sun glint is left: out where SSR found geometry along R, kept where it found sky.
// hitDist: how far what it shows is, along R (1e4: the sky), for the atmosphere over the reflected segment.
// SSR is traced first: where it hit with full confidence the background (up to 10 dependent cube fetches) is skipped.
float3 WaterReflection(float3 P, float3 R, float3 V, float3 Ng, float roughness, float2 uv, bool traceSsr,
                       out float sunVisible, out float hitDist)
{
    hitDist = 1e4;
    sunVisible = 1.0;
    float4 ssr = 0;
    [branch] if (traceSsr)
    {
        ssr = LuminaSSR(P, R, Ng, hitDist);
        sunVisible = hitDist < 1e4 ? 1.0 - saturate(ssr.a) : 1.0;
    }
#if REFL_SPLIT == 1
    return ssr.rgb * ssr.a;
#elif REFL_SPLIT == 3
    bool ssrHit = hitDist < 1e4;
    hitDist = 0.0;   // no atmosphere over the code colours
    return float3(ssrHit ? ssr.a : 0.0, ssrHit ? 0.0 : ssr.a, 1.0 - ssr.a) * 0.5;
#elif REFL_SPLIT >= 4
    {
        bool ssrHit = hitDist < 1e4;
        float ignored;
        float3 under = Background(P, R, roughness, ignored);
        bool underShown = true;
#if REFL_SPLIT == 5 && defined(REFLECTION_PROBES)
        {
            float seen;
            float4 probe = ProbeReflection(P, R, roughness, ignored, seen);
            under = probe.rgb;
            underShown = probe.a > 0.5;   // SSR hits against the env cube alone, where the cube is used
        }
#endif
#if REFL_SPLIT == 6 && defined(SKY_MAP)
        under = SkyRadiance(normalize(ToWorldDir(R)), 0.0);   // the sky map unblurred
#endif
        hitDist = 0.0;
        float ratio = Luma601(ssr.rgb) / max(Luma601(under), 1e-6);
        bool shown = ssr.a > 0.5 && ssrHit == (REFL_SPLIT == 5) && underShown;
        // bands: white > 2×, yellow 1.5–2×, red 1.1–1.5×, green within ±10%, blue darker
        float3 band = ratio > 2.0 ? 0.5 : ratio > 1.5 ? float3(0.5, 0.5, 0) : ratio > 1.1 ? float3(0.5, 0, 0)
                    : ratio < 1.0 / 1.1 ? float3(0, 0, 0.5) : float3(0, 0.5, 0);
#if REFL_SPLIT == 6
        // above 2× split further: cyan > 4×, magenta 3–4×, white 2–3×
        band = ratio > 4.0 ? float3(0, 0.5, 0.5) : ratio > 3.0 ? float3(0.5, 0, 0.5) : band;
#endif
        return shown ? band : 0.0;
    }
#else
    [branch] if (ssr.a >= 1.0)
        return ssr.rgb;
#endif
    float backDist;
    float3 back = Background(P, R, roughness, backDist);
    hitDist = BlendDistance(backDist, hitDist, ssr.a);
    return lerp(back, ssr.rgb, ssr.a);
}
