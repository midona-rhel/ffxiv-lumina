// FFXIV Lumina: water surface (PASS_WATER, stage 9) replacement pixel shader.
//
// Compiled once per game variant (water/psN). The plugin reads the original's resource table and defines
// REG_<name> (its register: b0, t3, s2…) and HAS_<name> for every resource it binds ('.' → '_'), so this file binds
// exactly what the engine binds for that variant. Inputs are the game's water VS / Lumina's DS outputs.
//
// Everything is in view space (camera at the origin, looking down -z), like the game's water shaders.
// Scene colour targets hold sqrt(linear) * k (k = g_CommonParameter.m_Misc2.x); this shader reads and writes them so.
//
//  - normal: only the wave field (Waves/waves.hlsli): normalize(-Σ slopes, 1).
//  - roughness: base + (½ slope variance)^¼, the variance what the field's mips averaged away (LEAN, Olano & Baker
//    2010), so distant water, whose waves are smaller than a pixel, turns rough instead of aliasing.
//  - reflection: off the true normal, the reflected ray flattened onto the horizon where it points below it; its share
//    by Karis' environment BRDF approximation (2014) with F0 0.02 at that roughness. What it reflects: Reflections/.
//  - sun and lamp highlights, as the game's water/ps10 makes them: the game's own lighting of the water
//    (LightSpecular, its semitransparent lighting pass: sun with its shadow and cloud shadow, moon, point and spot lights)
//    × the game's Fresnel table at N·V; lit on our wave normal and roughness (water_gbuffer.hlsl, stage 4).
//  - water body: coastal sea water as a medium that absorbs and scatters, lit by the light that actually reaches it
//    (dark at night). It has no colour of its own to show: its blue is the sky in the reflection (Fresnel).
//    Per channel (R, G, B at 615, 545, 465 nm), per metre:
//      pure water: absorption a_w (Pope & Fry 1997), scattering b_w (Morel 1974), half of it backward
//      particles: attenuation c_p, ∝ λ^-1 (×0.9, 1, 1.15), from the visibility V: c(545 nm) = 4.8 / V (the sighting
//        range of a dark target, Zaneveld & Pegau 2003); 85% of c_p scatters, B(g) of that backward (Henyey-Greenstein g)
//      c = a + b the beam attenuation; kd = a + b_b the diffuse light's
//      the view's path in the water s = depth / μv (μv, μl: the refracted view's and sun's vertical cosines; at grazing
//        views the path is long)
//      T = exp(-(c + kd μv / μd) s), μd 0.8 the diffuse light's way down: what of the bed comes through
//      in-scatter = b_b (1 - T) / (c + kd μv / μd) · ambient                                  ≤ b_b / c < 1 of it
//                 + β(ψ) (1 - exp(-(c + kd μv / μl) s)) / (c + kd μv / μl) · sun_in · shadow   ≤ β / c
//        β = b_w · Rayleigh(ψ) + b_p · HG(g, ψ), ψ the angle between the refracted sun and view rays
//      ambient: the game's (g_AmbientParam colour × the vertex's ambient visibility) × 0.9333, the share of the diffuse
//        light that passes the surface; sun_in: sun · π · (1 - Schlick(0.02, μs)), the direct sun less what the surface
//        reflects (Schlick 1994); shadow: sun mask · the horizon fade
//      colour = (1 - F) in-scatter + reflection · F + bed · T · (1 - Schlick(0.02, H·V) · horizon), + highlights × alpha
//  - refraction: the bed seen shifted by the slope, 0.005 of the screen per yard of depth (at most 50 yards); the
//    slope taken into screen axes; shifted only onto points behind the surface.
//  - the soft shore edge (the material's width). No game water texture is read.
//
// Material constants read: [15].y soft edge (opacity per unit of thickness), [15].w (reflection.hlsli).

// ---------------------------------------------------------------------------------------------------------------
// Tunables: the Water tab of the Lumina window, the only ones the water has (Features/Water/WaterFeature.cs). The
// shader files of the water's parts (Waves/, Reflections/, EnvProbe/, Caustics/, foam.hlsli) have constants only.
// WAVE_HEIGHT and WAVE_WIND are read by Features/Water/Waves/WavesPart.cs and reach the shaders through cbuffer
// WavesFrame (Waves/ocean_params.hlsli); FOAM_SHORE and WHITECAPS are read by foam.hlsli, CAUSTICS by Caustics/caustics.hlsli.

// ## Water
#define VISIBILITY            25.0    // [2, 40] metres one sees through the water (coastal sea: 3 to 15, clear tropical: 20 to 30)
#define WAVE_HEIGHT           2.632   // [0, 5] how far the waves move the mesh (height and choppy shift), 1 = the spectra's own heights; the normals never change with it
#define WAVE_WIND             0.7398  // [0, 1] how strongly the waves follow the weather's wind (the spectra's wind speed, yards/s, per unit of the game's wind)
#define FOAM_SHORE            1.0     // [0, 2] how much foam forms where the waves meet rocks, piers and the shore
#define WHITECAPS             1.0     // [0, 2] how much foam forms on the crests of the waves in strong wind
#define CAUSTICS              1.0     // [0, 2] caustics on the bed, 1 = all of the direct light redistributed by the waves
#define SUN_GLINT             1.0     // [0, 2] × the sun's glint on the waves (1: the sun as the game lights with it)
#define GLINT_SIZE            1.5     // [0.27, 20] how easily the waves catch the sun: the size of its bright reflection (degrees)
#define HIGHLIGHTS            1.0     // [0, 2] × the game's own highlights on the water (its LightSpecular: lamps, the moon)
#define REFLECTION            1.0     // [0, 1.5] × the Fresnel reflection (1: real water)
#define GLARE                 1.0     // [0, 1] × the water's highlights' share in the game's glare pass (1: as the game's water)
#define CUBE_NEAR             25.0    // [0, 100] yalms: scenery entirely this near the camera stays out of the env cube (it is on screen for SSR; nearer than what the water's reflected rays meet)

// ---------------------------------------------------------------------------------------------------------------
// Constants

#define ROUGHNESS             0.013   // calm water's base roughness, before the waves add theirs
#define REFRACTION            1.0     // × the refraction shift (REFRACT_PER_YARD of the screen per yard of depth and slope)
#define SHORE_SOFTNESS        1.0     // × the material's soft-edge width at the shoreline

#define WATER_F0              0.02    // ((1.33 - 1) / (1.33 + 1))²
#define UNITS_PER_YARD        1.0     // a yalm is a yard
#define REFRACT_PER_YARD      0.005   // refraction's screen shift per yard of depth, per unit of slope
#define REFRACT_DEEP          50.0    // the shift stops growing beyond this depth (yards)
#define LIQUID_ENV            1.0     // scale of the whole Fresnel reflection
#define METRES_PER_UNIT       0.9144  // a yalm is a yard
#define MU_DOWN               0.8     // the diffuse light's mean vertical cosine on its way down in the water
#define MAX_WATER_DEPTH       200.0   // units: anything deeper behind the water is not a bed (infinitely deep)
#define A_WATER               float3(0.27, 0.048, 0.010)     // pure water's absorption per metre (Pope & Fry 1997)
#define B_WATER               float3(0.0012, 0.0020, 0.0039) // pure sea water's scattering per metre (Morel 1974)
#define PARTICLE_SPECTRUM     float3(0.9, 1.0, 1.15)         // particle attenuation ∝ λ^-1, 1 at 545 nm
#define PARTICLE_ALBEDO       0.85    // of the particles' attenuation, what scatters
#define PARTICLE_G            0.81    // the particles' Henyey-Greenstein g: strongly forward scattering

// ---------------------------------------------------------------------------------------------------------------
// The water's one debug view, WATER_VIEW (the Water feature's setting "view", bridge: setting water view=N; never
// restored on load). Defined by the plugin when compiling; 0 the final image. 12..15 change only the mesh (the domain
// shader, through cbuffer WavesFrame gDebug.y); the rest are drawn here:
//   1 waves: the shading normal (world) as colour, r = x, g = up, b = z (x, z: 0.5 = level)
//   2 Fresnel of the shading normal (Schlick, F0 0.02) as grey, the waves only (world up as the base normal)
//   3 reflection: what the surface reflects, before Fresnel
//   4 SSR alone (× its confidence)
//   5 the env cube alone (× its coverage)
//   6 the sky fallback alone (the sky map, or the game's environment where the cube's face is not drawn yet)
//   7 reflection source: red SSR hit, green SSR's on-screen sky, blue what is under it (× its share)
//   8 SSR's on-screen sky against the unblurred sky map: cyan > 4×, magenta > 3×, white > 2× brighter, yellow > 1.5×,
//     red > 1.1×, green within 10%, blue darker (black: no SSR)
//   9 foam coverage as white over black, left half of the view
//  10 caustics: the light they add × 10, left half of the view
//  11 caustics: the bed's direct light × the pattern (no albedo), left half of the view
//  12 flat (no displacement), 13 no shore guard, 14 the water deep everywhere (no shore fade, no guard, foam's shore
//     depth too), 15 the tessellation before the sliver fix
//  16 the highlights alone (Fresnel × the game's LightSpecular, + the sun glint: what they add, before the shore fade)
//  17 the roughness as grey, as water_gbuffer.hlsl writes it for the game's lighting (base + the waves' (½ variance)^¼)
//  18 the game's LightSpecular as it is (t1, before Fresnel)
//  19 SSR's hits against the env cube, where both are used: bands as 8 (green within 10%)
//  20 the sun glint alone, banded by its luminance (scene units, before the tonemap): grey ×0.5 below 1, green 1–10,
//     yellow 10–100, red 100–1000, white above
//  21 the foam's sources, left half: green whitecaps, blue the wavelet strips (amounts, before the sliders)
#ifndef WATER_VIEW
#define WATER_VIEW 0
#endif
// the reflection's internal switches (Reflections/reflection.hlsli REFL_VIEW / REFL_SPLIT)
#if WATER_VIEW == 3
#define REFL_VIEW 1
#elif WATER_VIEW == 4
#define REFL_VIEW 1
#define REFL_SPLIT 1
#elif WATER_VIEW == 5
#define REFL_VIEW 2
#elif WATER_VIEW == 6
#define REFL_VIEW 5
#elif WATER_VIEW == 7
#define REFL_VIEW 1
#define REFL_SPLIT 3
#elif WATER_VIEW == 8
#define REFL_VIEW 1
#define REFL_SPLIT 6
#elif WATER_VIEW == 19
#define REFL_VIEW 1
#define REFL_SPLIT 5
#endif
#ifndef REFL_VIEW
#define REFL_VIEW 0
#endif
#ifndef REFL_SPLIT
#define REFL_SPLIT 0
#endif

// ---------------------------------------------------------------------------------------------------------------
// Resources (registers from the original variant)

cbuffer g_MaterialParameter : register(REG_g_MaterialParameter) { float4 Mat[30]; }
cbuffer g_CommonParameter   : register(REG_g_CommonParameter)   { float4 Common[4]; }
cbuffer g_CameraParameter   : register(REG_g_CameraParameter)   { float4 Camera[59]; }
cbuffer g_AmbientParam      : register(REG_g_AmbientParam)      { float4 Ambient[10]; }
cbuffer g_AmbientExtra      : register(REG_g_AmbientExtra)      { float4 AmbientExtra[4]; }
cbuffer g_WaterParameter    : register(REG_g_WaterParameter)    { float4 Water[19]; }

Texture2D<float4> tVPosition     : register(REG_g_SamplerVPosition);       // view-space position of the scene behind
Texture2D<float4> tRefraction    : register(REG_g_SamplerRefractionMap_T); // scene colour before water (encoded)
SamplerState      sRefraction    : register(REG_g_SamplerRefractionMap_S);
// Bound by Lumina (Features/Water/WaterFeature.cs, TextureSlots.SunMask): the water's sun-shadow mask, RTM+0xC0, 1 = lit
Texture2D<float>  tSunMask       : register(SLOT_SUN_MASK);
// Bound by Lumina (WaterFeature.cs, TextureSlots.CloudShadow): the game's cloud-shadow map, RTM+0x250 (.xy near, .zw far)
Texture2D<float4> tCloudShadow   : register(SLOT_CLOUD_SHADOW);
// The game's own: its lighting of the water surface (LightSpecular RTM+0xD8, written in stage 5 from the
// water's G-buffer) and its Fresnel table, as the game's water/ps10 reads them (t1 with LightDiffuse's sampler, t3)
#ifdef HAS_g_SamplerLightSpecular
Texture2D<float4> tLightSpecular : register(REG_g_SamplerLightSpecular);
SamplerState      sLight         : register(REG_g_SamplerLightDiffuse_S);
#endif
#ifdef HAS_g_SamplerLightDiffuse_T
Texture2D<float4> tLightDiffuse  : register(REG_g_SamplerLightDiffuse_T);   // the game's LightDiffuse of the water (RTM+0xD0)
#endif
#ifdef HAS_g_SamplerFresnel_T
Texture2D<float4> tFresnel       : register(REG_g_SamplerFresnel_T);
SamplerState      sFresnel       : register(REG_g_SamplerFresnel_S);
#endif
struct PSInput
{
    float4 position : SV_POSITION;
    float4 normal   : TEXCOORD0;  // view space, geometric; w: the layers' fade x (through Lumina's DS: waves.hlsli LuminaWaveFade)
    float4 tangent  : TEXCOORD1;  // view space; w: the fade's y
    float4 t2       : TEXCOORD2;  // wavelet meshes: x along the shore, y toward it (0 → 1)
    float4 waveUv   : TEXCOORD3;  // xy: wave map coordinates, zw: whitecap map coordinates
    float4 color    : TEXCOORD4;  // vertex colour: x open-water whitecaps, y wavelets, z shore foam, w water (wavelets)
    float4 viewPos  : TEXCOORD5;  // xyz: view-space position; w: ambient visibility
    float4 t6       : TEXCOORD6;  // xz: world position (the whitecap drift); w: wave amplitude (Waves/water_tess.hlsl)
    float4 t7       : TEXCOORD7;
};

static const float PI = 3.14159265;

float Luma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

// The game's cloud shadow at world position Pw, as its directional lighting (directionallighting ps2) computes it, its
// two channels (x diffuse, y specular): xy = (M0·P, M1·P) / (M3·P) (LUMINA_CLOUD*: world → map,
// WaterFeature.ReadDirectionalLight), the map read at (0.5 x + 0.5, 0.5 − 0.5 y) (the game's −0.5 y − 0.5 through its
// sampler's wrap; clamped here, bilinear by Load: no sampler slot is left), its .xy toward .zw by min(10 |xy|², 1); 1
// when the game has them off
float2 CloudShadow(float3 Pw)
{
#ifdef LUMINA_CLOUD_ON
    [branch] if (LUMINA_CLOUD_ON.x > 0.5)
    {
        float4 p = float4(Pw, 1.0);
        float2 xy = float2(dot(LUMINA_CLOUD0, p), dot(LUMINA_CLOUD1, p)) / dot(LUMINA_CLOUD3, p);
        float2 size;
        tCloudShadow.GetDimensions(size.x, size.y);
        float2 t = saturate(float2(0.5 * xy.x + 0.5, 0.5 - 0.5 * xy.y)) * size - 0.5;
        float2 f = t - floor(t);
        int2 hi = int2(size) - 1;
        int2 a = clamp(int2(floor(t)), 0, hi), b = clamp(int2(floor(t)) + 1, 0, hi);
        float4 c = lerp(lerp(tCloudShadow.Load(int3(a, 0)), tCloudShadow.Load(int3(b.x, a.y, 0)), f.x),
                        lerp(tCloudShadow.Load(int3(a.x, b.y, 0)), tCloudShadow.Load(int3(b, 0)), f.x), f.y);
        return lerp(c.xy, c.zw, min(10.0 * dot(xy, xy), 1.0));
    }
#endif
    return 1.0;
}
float Luma601(float3 c) { return dot(c, float3(0.29891, 0.58661, 0.11448)); }   // the game's
float3 Decode(float3 stored) { float3 v = stored / Common[3].x; return v * v; }
float3 Encode(float3 value) { return sqrt(max(value, 0.0)) * Common[3].x; }
// Schlick's Fresnel with water's F0 at cosine c
float Schlick(float c) { float x = 1.0 - saturate(c); float x2 = x * x; return WATER_F0 + (1.0 - WATER_F0) * x2 * x2 * x; }

// view-space position of the scene behind, at screen uv (point fetch: positions must not be blended across edges)
float3 ScenePosition(float2 uv)
{
    float w, h;
    tVPosition.GetDimensions(w, h);
    return tVPosition.Load(int3(clamp(uv * float2(w, h), 0, float2(w, h) - 1), 0)).xyz;
}

// world = InverseViewMatrix (rows 3..5) · view
float3 ToWorldDir(float3 v) { return float3(dot(Camera[3].xyz, v), dot(Camera[4].xyz, v), dot(Camera[5].xyz, v)); }
float3 ToWorldPos(float3 p) { return float3(dot(Camera[3], float4(p, 1)), dot(Camera[4], float4(p, 1)), dot(Camera[5], float4(p, 1))); }
// Screen uv of view-space point p (ProjectionMatrix rows 18, 19, 21, as the game's refraction does). Below 100%
// render scale the image fills only the top-left sub-rect of the targets: g_WaterParameter[3].xy is the render size
// (pixels), .zw 1 / the targets' size, [18].xy the sub-rect's largest uv (the game's ps22 refraction: round(ndc ·
// [3].xy) · [3].zw, clamped to [18].xy). SV_Position · [3].zw is then a target uv too.
float2 ProjectToUv(float3 p)
{
    float4 p4 = float4(p, 1);
    float w = dot(Camera[21], p4);
    float2 ndc01 = float2(dot(Camera[18], p4) / w * 0.5 + 0.5, dot(Camera[19], p4) / w * -0.5 + 0.5);
    return ndc01 * Water[3].xy * Water[3].zw;
}
// view = transpose of its rotation · world
float3 ToViewDir(float3 w) { return Camera[3].xyz * w.x + Camera[4].xyz * w.y + Camera[5].xyz * w.z; }

// How much of what is around the surface it reflects at roughness r, NdotV the cosine to the view: Karis' mobile
// approximation of the environment BRDF ("Physically Based Shading on Mobile", 2014) with water's F0
float EnvironmentFresnel(float f0, float roughness, float NdotV)
{
    const float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
    const float4 c1 = float4(1.0, 0.0425, 1.04, -0.04);
    float4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * NdotV)) * r.x + r.y;
    float2 ab = float2(-1.04, 1.04) * a004 + r.zw;
    return f0 * ab.x + ab.y;
}

// the water's parts (Features/Water: one feature, all of them on while it is)
#include "Waves/waves.hlsli"
#include "Reflections/reflection.hlsli"
// the atmosphere over the reflected segment (Fog feature; needs SkyRadiance, Encode, Decode above it)
#include "../Fog/atmosphere.hlsli"
// caustics on the bed
#include "Caustics/caustics.hlsli"
#include "foam.hlsli"

float4 main(PSInput i) : SV_Target0
{
    float2 uv = i.position.xy * Water[3].zw;
    int2 pixel = int2(i.position.xy);
    float3 P = i.viewPos.xyz;
    float dist = length(P);
    float3 V = -P / max(dist, 1e-4);
    float3 Ng = normalize(i.normal.xyz);

    // --- scene behind, unrefracted: its thickness and depth ---
    float3 back0 = ScenePosition(uv);
    bool sky0 = back0.z > -1e-3;
    float thick0 = sky0 ? 1e4 : max(P.z - back0.z, 0.0);
    float depth0 = sky0 ? 1e4 : max(dot(ToWorldDir(P - back0), float3(0, 1, 0)), 0.0);   // vertical

    // --- the normal: the wave field's slopes alone ---
    // t6.w > 2048: this draw went through Lumina's domain shader (water_tess.hlsl tags it: material + 4096),
    // so t6.xz is its rest position. Otherwise the draw was not tessellated by us (the game's own HS/DS, or none) and t6
    // holds the game's values (its wave weight in w, 0 over most harbours: no waves at all): the waves are read at this
    // pixel's own world position, at full amplitude
    bool viaDs = i.t6.w > 2048.0;
    float waveAmp = viaDs ? i.t6.w - 4096.0 : 1.0;
    float2 waveX = viaDs ? i.t6.xz : ToWorldPos(P).xz;
    float4 waveFade = LuminaWaveFade(viaDs, i.normal, i.tangent, i.t7, waveX, ToWorldPos(P).y);
    float4 waves = LuminaWaves(waveX, waveFade, waveAmp, P);
#if WATER_VIEW == 2
    return float4(Encode(LuminaWavesFresnel(i.t6, P)), 0);
#endif
    float2 slope = waves.xy;
    float mipVariance = waves.w;
    float3 N = LuminaWaveNormal(Ng, slope);
#if WATER_VIEW == 1
    {
        float3 nw = ToWorldDir(N);
        return float4(Encode(float3(0.5 + 0.5 * nw.x, saturate(nw.y), 0.5 + 0.5 * nw.z)), 0);
    }
#endif
    float NdotV = clamp(dot(N, V), 1e-5, 1.0);

    // --- roughness: the base plus (½ variance)^¼, the variance what the field's mips averaged away ---
    float roughness = saturate(ROUGHNESS + pow(max(0.5 * mipVariance, 1e-12), 0.25));

    // --- refraction: the bed shifted by the slope, 0.005 of the screen per yard of depth ---
    float3 Nw = ToWorldDir(N);
    float3 tilt = ToViewDir(float3(Nw.x, 0, Nw.z) / max(Nw.y, 1e-3));   // the slope in screen axes
    // nothing behind the water (sky0: depth0 is the 1e4 placeholder) gives no shift: the full 50-yard shift (a quarter
    // of the screen × the slope) would copy islands and piers from far up the screen onto the sea
    float shiftScale = sky0 ? 0.0 : REFRACT_PER_YARD * min(depth0 / UNITS_PER_YARD, REFRACT_DEEP) * REFRACTION;
    float2 ruv = clamp(uv + float2(tilt.x, -tilt.y) * shiftScale * Water[3].xy * Water[3].zw, 0.0, Water[18].xy);
    float3 back = ScenePosition(ruv);
    bool sky = back.z > -1e-3;
    // landed on something in front of the water, on sky, or on a surface much farther from the water than the
    // bed straight behind it (another object up the screen): the unshifted bed
    if (sky != sky0 || (!sky && (back.z > P.z || length(back - P) > 2.0 * length(back0 - P) + 1.0)))
    {
        ruv = uv;
        back = back0;
        sky = sky0;
    }
    float3 scene = Decode(tRefraction.SampleLevel(sRefraction, ruv, 0).rgb);
    float3 scene0 = Decode(tRefraction.SampleLevel(sRefraction, uv, 0).rgb);
    // --- light ---
    float3 L = normalize(AmbientExtra[0].xyz);                     // toward the sun (view space)
    float3 sunColor = AmbientExtra[1].rgb;
#ifdef LUMINA_LIGHT_DIFFUSE
    // [FFXIV directionallighting] the game's directional light as its own lighting of land used it this frame (its
    // diffuse colour × its distance fade): the weather's and the hour's direct sun, 0 when the game draws none
    float2 lightFade = LUMINA_LIGHT_FADE.xy * P.z + LUMINA_LIGHT_FADE.z;   // as directionallighting ps2: cubed, between [4].w and 1
    lightFade = clamp(lightFade * lightFade * lightFade, LUMINA_LIGHT_FADE.w, 1.0);
    sunColor = LUMINA_LIGHT_DIFFUSE.rgb * lightFade.x;
#endif
    float3 up = ToViewDir(float3(0, 1, 0));
    float mu = dot(up, L);                                          // the sun's elevation (sine)
    float horizon = smoothstep(0.0, 1.0, saturate((mu + 0.1) * 5.0));   // the sun sets into the horizon
    // the sun's visibility, as the game's directional lighting takes it (directionallighting ps2): its
    // sun-shadow mask (RTM+0xC0: cascades and the vertex visibility, no clouds: directionalshadow and shadowmask do not
    // read them) at the pixel's translucent uv (the target may be half size: TranslucentQuality), × the cloud shadow;
    // x diffuse (the body, the foam), y specular (the glint)
    float sunMask = 1.0;
#ifdef HAS_g_SamplerLightSpecular
    sunMask = tSunMask.SampleLevel(sLight, uv, 0);
#else
    sunMask = tSunMask.Load(int3(pixel, 0));
#endif
    float2 sunVisibility = sunMask * CloudShadow(ToWorldPos(P));
    float shadow = sunVisibility.x * horizon;                      // the body's: × the horizon

    // --- the water body (see the header): coastal sea water ---
    float3 cp = max(4.8 / VISIBILITY - (A_WATER.g + B_WATER.g), 0.0) * PARTICLE_SPECTRUM;
    float3 bp = PARTICLE_ALBEDO * cp;
    const float gp = PARTICLE_G;
    const float backFraction = (1.0 - gp) / (2.0 * gp) * ((1.0 + gp) * rsqrt(1.0 + gp * gp) - 1.0);   // HG's B(g)
    float3 c = (A_WATER + B_WATER + cp) * METRES_PER_UNIT;                     // per unit of length
    float3 bb = (0.5 * B_WATER + backFraction * bp) * METRES_PER_UNIT;
    float3 kd = (A_WATER + (1.0 - PARTICLE_ALBEDO) * cp) * METRES_PER_UNIT + bb;
    float3 inV = refract(-V, N, 0.75);                                        // the view ray and the sunlight in the water
    float3 inL = refract(-L, N, 0.75);
    float muV = max(-dot(inV, up), 0.05);
    float muL = max(-dot(inL, up), 0.05);
    // the bed's vertical depth. Nothing to see through, so infinitely deep: sky or the far plane behind; a sample above
    // the water plane (no point on the ray through the water is: sky, distant land, or a refraction offset landing
    // above the surface); or deeper than any water
    float bedR = dot(P - back, up), bed0 = dot(P - back0, up);
    bool open = sky || sky0 || min(bedR, bed0) < -0.05 || max(bedR, bed0) > MAX_WATER_DEPTH;
    float depth = open ? 1e4 : max(max(bedR, bed0), 0.0);
    scene += LuminaCaustics(ruv, back, depth, L);                              // light on the bed, before the water takes its share
    float path = depth / muV;
    float3 kAmb = c + kd * (muV / MU_DOWN);
    float3 kSun = c + kd * (muV / muL);
    float3 T = exp(-kAmb * path);
    float3 sunIn = sunColor * PI * (1.0 - Schlick(mu));                     // the sun through the surface
    float cosPsi = dot(inL, -inV);
    float hgD = 1.0 + gp * gp - 2.0 * gp * cosPsi;
    float hg = (1.0 - gp * gp) / (hgD * sqrt(hgD) * 4.0 * PI);                // Henyey-Greenstein, per sr
    float3 beta = (B_WATER * (3.0 / (16.0 * PI)) * (1.0 + cosPsi * cosPsi) + bp * hg) * METRES_PER_UNIT;
    float3 ambient = Ambient[3].rgb * saturate(i.viewPos.w) * 0.93333;   // the share of the diffuse light that passes the surface
    float3 inscatter = bb * (1.0 - T) / kAmb * ambient + beta * (1.0 - exp(-kSun * path)) / kSun * sunIn * shadow;

    // --- reflection: off the wave normal; a ray below the horizon is projected onto it (R - (R.up) up, renormalised)
    // for the environment lookup only. Screen-space reflection is never traced along the flattened ray: it runs along
    // the water plane and would smear the horizon across the water. SSR is per pixel, so a pixel whose ray points
    // below the horizon gets no SSR: it reads the environment (probes, the game's cube) at the horizon.
    float3 Rw = ToWorldDir(reflect(-V, N));
    bool belowHorizon = Rw.y < 0.0;
    Rw.y = max(Rw.y, 0.0);
    float3 R = ToViewDir(Rw * rsqrt(max(dot(Rw, Rw), 1e-12)));
    float sunVisible = 1.0;   // the glint is taken out where SSR found something in the way
    float3 reflection;
    float reflectDist;
    reflection = WaterReflection(P, R, V, Ng, roughness, uv, !belowHorizon, sunVisible, reflectDist);
    // the fog between the water and what it reflects: the game's fog pass (stage A) fogs the water surface by
    // its own distance only, so a reflected cliff would stay clear while the cliff itself is fogged
    reflection = ApplyAtmosphere(reflection, ToWorldPos(P), normalize(ToWorldDir(R)), reflectDist);
#if REFL_VIEW
    {
        // WATER_VIEW 3..8 and 19: 1 the reflection (with REFL_SPLIT: one of its parts), 2 the env cube × its coverage, 5 the sky
        // fallback
        float4 pr = 0;
        float prDist = 1e4;
#if REFL_VIEW == 2 && defined(REFLECTION_PROBES)
        float prSeen;
        pr = ProbeReflection(P, R, roughness, prDist, prSeen);
#endif
        float3 dc = REFL_VIEW == 1 ? reflection : REFL_VIEW == 2 ? pr.rgb * pr.a : SkyFallback(R, roughness);
        return float4(Encode(dc), 0);
    }
#endif
    float F = saturate(EnvironmentFresnel(WATER_F0, roughness, NdotV) * REFLECTION) * LIQUID_ENV;

    // --- the highlights, as the game's water/ps10 makes them: the game's own lighting of the
    // water surface, LightSpecular (t1, RTM+0xD8: its semitransparent lighting pass, stage 5, from the water's G-buffer
    // that water_gbuffer.hlsl writes with our wave normal and roughness: the sun or moon × its shadow (sun mask RTM+0xC0)
    // and cloud shadow, every point and spot light) × the game's Fresnel table at (N·V, 0.25). Read at the pixel's uv
    // (the translucent targets may be half size: TranslucentQuality). Added × alpha before the shore fade, as ps10 ---
    float4 foam = LuminaFoam(i, uv, P, waveX, waveAmp, sunVisibility.x);
#if WATER_VIEW == 9 || WATER_VIEW == 21
    if (uv.x < 0.5 * Water[18].x)
        return float4(Encode(foam.rgb), 0);   // debug views: the foam's coverage (9) / its sources (21), left half
#endif
    float3 lightSpecular = 0;
#ifdef HAS_g_SamplerLightSpecular
    lightSpecular = tLightSpecular.Sample(sLight, uv).rgb;
#endif
    float fresnel = 0.0;
#ifdef HAS_g_SamplerFresnel_T
    fresnel = tFresnel.Sample(sFresnel, float2(saturate(dot(V, N)), 0.25)).w;   // the table's w, as the game's water/ps10
#endif
    float3 specular = lightSpecular * fresnel * HIGHLIGHTS;

    // --- the sun's glint: a mirror test against the sun's cone ---
    // Water is a smooth mirror; the waves only bend the sun's image. A pixel glints where its mirror direction
    // R = reflect(−V, N) lies within θ = GLINT_SIZE of the sun's direction, so the image has a hard edge wherever it
    // is: one shape per wave near the camera, many small ones along the waves that make the column far away.
    // θ is wider than the sun's disc (0.27°): a camera or an eye saturates on the disc and on the bright aureole around
    // it alike, so glints come from a much wider range of wave normals than the bare disc (the default 1.5° makes a 3°
    // saturated spot).
    // Edge: the only soft edge is the pixel's own footprint w (how far R turns across one pixel, from its screen
    // derivatives): the share of the footprint that sees the cone, an edge w wide while w < 2θ; beyond that the cone is
    // smaller than the footprint and covers (2θ / w)² of it.
    // Energy: the sun's light is spread over the cone, not multiplied by it: radiance π × light / (π θ²) in the game's
    // units (its directional specular is BRDF × π × N·L × light, so a source of solid angle Ω has radiance π light / Ω).
    // The glint carries the sun's light whatever the cone's size; a wider cone gives more, dimmer specks (SUN_GLINT 1:
    // the sun as the game lights with it). No roughness, no added slope variance, no cap.
    // Ripples, for the sun alone: capillary ripples a few cm long (well below the wave field's finest texel) break each
    // wave's image into hard-edged pieces. Five sines around the wind (gWind), riding the water's rest position, tilt R
    // by at most P = θ / 2, and the cone shrinks by as much (c = θ − P, used in place of θ above), so nothing outside the
    // plain cone can light (|R' − R| ≤ P, so angle' < c only where angle < θ). Each moves at the capillary-gravity speed
    // ω² = g k + (σ/ρ) k³, rounded to the wave loop's ω quantum (gTime) so the loop has no seam, and fades out as the
    // pixel's footprint grows from a quarter to half its wavelength: slopes the pixel cannot resolve belong to the BRDF
    // (Bruneton, Neyret & Holzschuch 2010), here the plain cone. Off with the waves (gTime.w).
    // Masks: the game's Fresnel table at N·V (above); the game's sun-shadow mask squared (RTM+0xC0, stage 5: vertex
    // visibility and cascades; its directional lighting squares the visibility) × its cloud shadow (sunVisibility.y);
    // out where SSR found geometry in the mirror direction (sunVisible, Reflections/reflection.hlsli), kept where it
    // found sky.
    // Light: the game's directional light as its own directional lighting used it this frame (its specular colour × its
    // distance fade, LUMINA_LIGHT_SPECULAR / _FADE: the weather's and the hour's sun or moon, 0 when the game draws none;
    // WaterFeature.ReadDirectionalLight), its direction LUMINA_SUN_DIR.
    float3 glint = 0;
#ifdef LUMINA_SUN
    {
        float3 Ls = normalize(ToViewDir(LUMINA_SUN_DIR.xyz));
        float3 R = reflect(-V, N);
        float size = max(GLINT_SIZE, 0.27) * (PI / 180.0);       // the angular radius that counts as the sun
        // the ripples: x wavelength (yards), y angle from the wind (rad), z share of the slope, w ω (rad/s, for that
        // wavelength in metres: ω² = 9.81 k + 7.28e-5 k³)
        static const float4 RIPPLES[5] = {
            float4(0.071,  0.0, 0.26, 31.9), float4(0.058, 0.5, 0.22, 35.8), float4(0.047, -0.8, 0.20, 40.7),
            float4(0.039,  1.1, 0.17, 46.1), float4(0.033, -1.4, 0.15, 51.9) };
        float footprint = max(max(length(ddx(waveX)), length(ddy(waveX))), 1e-6);   // units
        float2 rippleSlope = 0;
        float rippleOn = 0;
        [unroll] for (int k = 0; k < 5; k++)
        {
            float wavelength = RIPPLES[k].x * gScreen.z;
            float on = saturate(0.5 * wavelength / footprint - 1.0) * RIPPLES[k].z;
            float c, s;
            sincos(RIPPLES[k].y, s, c);
            float2 dir = float2(gWind.x * c - gWind.y * s, gWind.x * s + gWind.y * c);
            float cycles = max(round(RIPPLES[k].w / max(gTime.x, 1e-4)), 1.0);
            float phase = frac(dot(dir, waveX) / wavelength) - frac(cycles * gWind.w / max(gTime.y, 1e-3));
            rippleSlope += dir * (on * cos(2.0 * PI * phase));
            rippleOn += on;
        }
        float turn = 0.5 * size * rippleOn * gTime.w;              // P: the most the ripples turn R
        float3 Nw = ToWorldDir(N);
        float3 Nr = ToViewDir(normalize(Nw - float3(rippleSlope.x, 0, rippleSlope.y) * (0.25 * size * gTime.w)));
        float3 dR = reflect(-V, Nr) - R;
        R += dR * min(1.0, turn / max(length(dR), 1e-9));
        size -= turn;                                              // c
        float3 dRx = ddx(R);
        float3 dRy = ddy(R);
        float w = max(max(length(dRx), length(dRy)), 1e-6);   // the footprint in directions (radians)
        float angle = length(R - Ls);                          // the chord: the angle for small angles
        float edge = min(w, 2.0 * size);
        float reach = max(size, 0.5 * w);
        float share = saturate((reach - angle) / edge + 0.5) * min(1.0, (2.0 * size / w) * (2.0 * size / w));
        float mask = sunVisibility.y;   // [FFXIV ps2] the specular visibility, squared
        float3 glintLight = LUMINA_SUN.rgb;
#ifdef LUMINA_LIGHT_SPECULAR
        glintLight = LUMINA_LIGHT_SPECULAR.rgb * lightFade.y;
#endif
        glint = glintLight * (share / (size * size) * fresnel * mask * mask * sunVisible * SUN_GLINT);
    }
#endif
#if WATER_VIEW == 16
    return float4(Encode(specular + glint), 0);
#elif WATER_VIEW == 17
    return float4(Encode(roughness.xxx), 0);
#elif WATER_VIEW == 18
    return float4(Encode(lightSpecular), 0);
#elif WATER_VIEW == 20
    {
        float l = Luma(glint);
        float3 band = l > 1000.0 ? 1.0 : l > 100.0 ? float3(1, 0, 0) : l > 10.0 ? float3(1, 1, 0) : l > 1.0 ? float3(0, 1, 0)
                    : (0.5 * l).xxx;
        return float4(Encode(band), 0);
    }
#endif

    // what comes through the surface: the bed absorbed, less what the surface reflects of the sun's
    // direction (Schlick at H·V), as the sun is up
    float3 H = normalize(L + V);
    float3 color = inscatter * (1.0 - F) + reflection * F + scene * T * (1.0 - Schlick(dot(H, V)) * horizon);

    // --- shoreline: fade to the unrefracted scene over the material's soft-edge width ---
    float alpha = saturate(thick0 * Mat[15].y / SHORE_SOFTNESS);
#ifdef HAS_g_SamplerWaveletMap0_T
    alpha *= i.color.w;   // the shore strip mesh's own vertex alpha (no texture)
#endif
    // as the game's water/ps10 and ps26: the highlights go in before the foam: the foam covers them
    color += (specular + glint) * alpha;
    color = lerp(scene0, color, alpha);
    // the foam after the soft shoreline fade (the game's ps26 lerps it before, which fades the foam out exactly
    // where the water meets the shore): foam lies on the water's edge at full strength. foam.a: its coverage
    color = lerp(color, foam.rgb, foam.a);
    // the glare weight (alpha), as the game's water/ps10 writes it: the highlights' largest channel as added (× the
    // edge factor, here alpha) × g_CommonParameter[2].x over the colour's largest channel (at least 0.001), × that
    // factor again; not saturated. The highlights as they are in that colour: our foam is a lerp
    // over them (the game's ps26 adds its foam), so they are × (1 − foam.a) there, or the share would pass 1 under foam
    float3 added = (specular + glint) * alpha * (1.0 - foam.a);
    float glare = GLARE * alpha * Common[2].x * max(max(added.r, added.g), added.b)
                / max(max(max(color.r, color.g), color.b), 0.001);
    return float4(Encode(color), glare);
}
