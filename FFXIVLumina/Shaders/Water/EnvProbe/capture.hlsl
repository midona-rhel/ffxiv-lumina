// FFXIV Lumina, Water feature, env cube: turns the faces the game drew this frame (Features/EnvProbe/CaptureViews.cs:
// static scenery into our G-buffer, one 90° view per face) into the cube's surfaces (CSResolve), and lights them into
// the radiance cube the water reads (CSRelight, probe.hlsli). Runs at stage 9 order 0x40310 of the main view, after the
// capture views (spliced at key 0 of view 0x1E) and before the water surface (0x4070A).
//
// CSResolve, per cube texel of the face: its direction d; the capture pixel d projects to (same 90° frustum and size,
// so one pixel per texel); the G-buffer there decoded as the game's BG composite decodes it: G0.rgb world normal
// ·0.5+0.5, G2.rgb √albedo with the wet darkening lerp(a, a², 0.7·G1.g·sat(G1.a·2.857)), G3.b the baked visibility,
// G4 √emissive where G4.a > 0; depth (reverse Z, 0 = nothing drawn) → view z through the face camera's projection →
// distance along d. Written to two face arrays: albedo (√, rgb) and V (a); geometry: octahedral normal, emissive (a
// multiple of the albedo), distance.
// Water: the capture views draw none, so a plane at the height of the water the camera sees (water_level.hlsl) is put
// in front of whatever lies under it (the sea bed); its texels carry a negative distance. The sky stays empty (0).
//
// CSRelight, per texel of the faces listed: lit as the game lights a BG pixel, with the game's own constants of the last
// published frame (EnvProbeService.ReadLighting), in that frame's view space:
//   albedo × (ambient + sun) + emissive
// sun: directionallighting/ps11's diffuse (stage 3, 0xC3000032): m_DiffuseColor × sat(N·m_Direction) × visibility² ×
//   clamp((m_Attenuation.x · z + m_Attenuation.z)³, m_Attenuation.w, 1); visibility is its shadow mask × cloud shadow.
// ambient: bg_composite/ps0's (stage 6): up to three of g_AmbientParamArray's probes, chosen and weighted by their
//   volumes at the texel's position; each probe's L1 SH at the normal × shRecipScale × its depth fade, scaled by the
//   baked visibility (G3.b) and blended toward g_BGAmbientParameter.rgb as the game does (VanillaAmbient below).
// What exists only on screen is replaced: SSAO by no occlusion (the capture views have no AO pass), the shadow mask by
// RELIGHT_SHADOW (the cascade atlas where it covers the texel, 1 elsewhere), the cloud shadow by none; the local
// lights the game adds to its diffuse light and the specular term are left out. Output: (radiance, distance) in the
// radiance cube.

#define PROBE_CAPTURE 1
#include "probe.hlsli"

cbuffer Resolve : register(b0)
{
    float4 Right;        // the face camera's axes (world)
    float4 Up;
    float4 Forward;
    float4 DepthTerms;   // its projection's P33, P43, P34, P44 (row vectors): view z from depth
    float4 Centre;       // where it was drawn from (world)
    uint Face;
    uint Size;
    uint2 Pad;
};

cbuffer Relight : register(b1)
{
    uint4 RelightFaces;  // the faces to light (RelightCount of them)
    uint RelightCount;
    uint RelightSize;
    uint2 RelightPad;
    float4 View[3];      // world → view rows (w: translation) of the frame the constants below were recorded in
    float4 FaceCentre[6];// where each face was drawn from (world)
    float4 BgAmbient;    // g_BGAmbientParameter
    float4 LightDirection, LightColour, LightAttenuation;   // g_LightParam: m_Direction (view, toward the light), m_DiffuseColor, m_Attenuation
    float4 ShadowDistance, ShadowMap;                       // g_DirectionalShadowParameter: m_ShadowDistance, m_ShadowMapParameter
    row_major float4x4 Cascade[5];   // world → cascade i's clip (this frame's cascade cameras, as the atlas was drawn)
    float4 CascadeInfo;  // x: cascades found, y: tiles in the atlas
};
Texture2D<float> tAtlas : register(t19);              // the game's cascade atlas (RTM+0x128: D16, standard Z, tiles in y)
SamplerComparisonState sCompare : register(s0);       // bilinear, LESS_EQUAL, clamped

// the game's g_AmbientParamArray (bg_composite/ps0 cb2, same layout)
struct AmbientProbe
{
    float4 Sh[3];        // L1 SH per channel (view space)
    float4 Colour;       // .w shRecipScale
    float4 Attenuation;  // slope, intercept, value, skyVisibility
    float4 Reflection;   // reflectionScale, reflectionOffset, bakeLightRate, envLocationIndex
    float4 InvMatrix[3]; // view space → the probe's volume ([-1, 1]³)
    float4 RangeMinus;   // interpInvRange -X, -Y, -Z, +X
    float4 RangePlus;    // interpInvRange +Y, +Z, priority, envSpaceType (int: 0 everywhere, 1 sphere, 3 cylinder, else box)
    float4 Sky;          // skyVisibilityScale, ssaoMask
};
cbuffer AmbientParamArray : register(b2)
{
    uint ProbeCount;
    float SkyShRecipScale;
    uint2 AmbientPad;
    float4 SkySh[3];
    AmbientProbe Probe[64];
};

Texture2D<float4> tG0    : register(t0);
Texture2D<float4> tG1    : register(t1);
Texture2D<float4> tG2    : register(t2);
Texture2D<float4> tG3    : register(t3);
Texture2D<float4> tG4    : register(t4);
Texture2D<float>  tDepth : register(t5);
Texture2D<float4> tWaterLevel : register(t6);   // water_level.hlsl: (height, found, …)
RWTexture2DArray<unorm float4> uAlbedo : register(u0);   // √albedo, V
RWTexture2DArray<float4> uGeometry     : register(u1);   // octahedral normal, emissive / albedo, distance

Texture2DArray<float4> tAlbedo   : register(t7);
Texture2DArray<float4> tGeometry : register(t8);
RWTexture2DArray<float4> uRadiance : register(u2);

float Luma601(float3 c) { return dot(c, float3(0.29891, 0.58661, 0.11448)); }   // the game's

[numthreads(8, 8, 1)]
void CSResolve(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= Size))
        return;
    uint3 texel = uint3(id.xy, Face);
    float3 d = ProbeFaceDir(Face, (id.xy + 0.5) / Size * 2.0 - 1.0);
    float along = dot(d, Forward.xyz);
    float2 ndc = float2(dot(d, Right.xyz), dot(d, Up.xyz)) / along;
    int2 px = clamp(int2(floor(float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * Size)), 0, int(Size) - 1);
    float z = tDepth.Load(int3(px, 0));
    float dist = 0.0;
    if (z > 0.0)
    {
        // row vectors: clip.z = vz·P33 + P43, clip.w = vz·P34 + P44, z = clip.z / clip.w
        float vz = (DepthTerms.y - z * DepthTerms.w) / (z * DepthTerms.z - DepthTerms.x);
        dist = -vz / max(along, 1e-3);
    }
    float4 level = tWaterLevel.Load(int3(0, 0, 0));
    if (level.y > 0 && d.y < -1e-4 && Centre.y > level.x)
    {
        float water = (Centre.y - level.x) / -d.y;
        if (water < PROBE_WATER_FAR && (dist <= 0.0 || water < dist - 0.05))
        {
            uAlbedo[texel] = 0;
            uGeometry[texel] = float4(OctEncode(float3(0, 1, 0)), 0.0, -water);
            return;
        }
    }
    if (dist <= 0.0)
    {
        uAlbedo[texel] = 0;
        uGeometry[texel] = 0;
        return;
    }
    float4 g1 = tG1.Load(int3(px, 0));
    float3 g2 = tG2.Load(int3(px, 0)).rgb;
    float3 albedo = g2 * g2;
    albedo = lerp(albedo, albedo * albedo, 0.7 * g1.g * saturate(g1.a * 2.857));   // wet darkening (bg_composite)
    float visibility = tG3.Load(int3(px, 0)).b;
    float3 n = normalize(tG0.Load(int3(px, 0)).rgb * 2.0 - 1.0);
    float4 g4 = tG4.Load(int3(px, 0));
    // BG writes √emissive into G4 where G4.a > 0 (bg/ps9); kept as a multiple of the albedo, which it mostly is
    // (specMap.a · albedo² · emissive colour), so it fits one channel
    float emissive = g4.a > 0.0 ? min(Luma601(g4.rgb * g4.rgb) / max(Luma601(albedo), 1e-3), 64.0) : 0.0;
    uAlbedo[texel] = float4(sqrt(albedo), saturate(visibility));
    uGeometry[texel] = float4(OctEncode(n), emissive, dist);
}

// RELIGHT_SHADOW: what stands in for the game's shadow mask (its cascades cover the main view only). 0: no shadow
// (1), with the game's own fade of the mask toward m_ShadowMapParameter.w kept; 1: the baked visibility G3.b (not what
// the game does: its mask, directionalshadow/ps15, reads no G3); 2: the game's cascade atlas where it covers the texel,
// 1 elsewhere (CubeSunMask).
#ifndef RELIGHT_SHADOW
#define RELIGHT_SHADOW 2
#endif

// The sun's visibility at world point Pw (normal N, at distance dist from the cube's centre) for the relight:
// RELIGHT_SHADOW 2: the game's cascade atlas of this frame, where a cascade covers the point (its camera's matrix, one
// bilinear comparison tap, as Fog/volume.hlsli), offset along the normal by half a cube texel so the cube's coarse
// surface does not shadow itself; 1 outside the cascades (the cube's back faces), where the game's own mask is 1 too.
// 1: the baked visibility g3b; 0: none.
float CubeSunMask(float3 Pw, float3 N, float dist, float g3b)
{
#if RELIGHT_SHADOW == 2
    float3 p = Pw + N * (0.05 + dist * 0.5 * 1.5708 / RelightSize);
    uint count = (uint)CascadeInfo.x;
    float tiles = max(CascadeInfo.y, 1.0);
    [loop]
    for (uint i = 0; i < count; i++)
    {
        float4 c = mul(float4(p, 1.0), Cascade[i]);
        float3 q = c.xyz / c.w;
        float2 uv = q.xy * float2(0.5, -0.5) + 0.5;
        if (all(uv > 0.002) && all(uv < 0.998) && q.z > 0.0 && q.z < 1.0)
            return tAtlas.SampleCmpLevelZero(sCompare, float2(uv.x, (uv.y + i) / tiles), q.z - 0.0005);
    }
    return 1.0;
#elif RELIGHT_SHADOW == 1
    return g3b;
#else
    return 1.0;
#endif
}

// bg_composite/ps0's ambient at view-space position Pv, normal Nv, baked visibility g3b (decoded from its DXBC; the SSAO
// term is 1 here)
float3 VanillaAmbient(float3 Pv, float3 Nv, float g3b)
{
    // up to three probes; until found, the last one at full weight
    uint last = ProbeCount > 0 ? ProbeCount - 1 : 0;
    uint index[3] = { last, last, last };
    float weight[3] = { 1, 1, 1 }, flag[3] = { 1, 1, 1 }, scale[3] = { g3b, g3b, g3b };
    uint found = 0;
    [loop]
    for (uint i = 0; i < min(ProbeCount, 64u); ++i)
    {
        AmbientProbe p = Probe[i];
        float w = 1.0;
        int type = asint(p.RangePlus.w);
        if (type != 0)
        {
            float4 P1 = float4(Pv, 1.0);
            float3 l = float3(dot(p.InvMatrix[0], P1), dot(p.InvMatrix[1], P1), dot(p.InvMatrix[2], P1));
            float3 range = l >= 0.0 ? float3(p.RangeMinus.w, p.RangePlus.xy) : p.RangeMinus.xyz;
            float3 edge = range * (1.0 - abs(l));
            float wy = min(edge.y, 1.0);
            w = min(min(edge.x, edge.z), wy);
            if (w <= 0.0)
                continue;
            if (type == 1)
            {
                float r2 = dot(l, l);
                if (r2 >= 1.0)
                    continue;
                float r = sqrt(r2);
                w = saturate((1.0 - r) / dot(1.0 / range, abs(l) / r));
            }
            else if (type == 3)
            {
                float r2 = dot(l.xz, l.xz);
                if (r2 >= 1.0)
                    continue;
                float r = sqrt(r2);
                w = min(wy, (1.0 - r) / dot(1.0 / range.xz, abs(l.xz) / r));
            }
        }
        float f = 1.0, g = g3b;
        if ((1.0 - p.Reflection.z) * p.Attenuation.w < 0.5)
        {
            f = 0.0;
            g = p.Sky.x * (1.0 - g3b) + g3b;
            w *= 1.0 - g3b * g3b * p.Sky.x;
        }
        if (w <= 0.0)
            continue;
        index[found] = i;
        weight[found] = w;
        flag[found] = f;
        scale[found] = g;
        ++found;
        if (found >= 3 || w >= 1.0)
            break;
    }
    // each probe's irradiance, then blended: lerp(lerp(E2, E1, w1), E0, w0); the share kept from the probes against the
    // BG ambient the same way
    float keep = 1.0 - min(g3b * BgAmbient.w, 1.0);
    float3 E[3];
    float B[3];
    [unroll]
    for (uint k = 0; k < 3; ++k)
    {
        AmbientProbe p = Probe[index[k]];
        float s = p.Attenuation.x * Pv.z + p.Attenuation.y;
        float fade = min(max(s * abs(s), p.Attenuation.z), 1.0);
        float4 N1 = float4(Nv, 1.0);
        E[k] = saturate(float3(dot(N1, p.Sh[0]), dot(N1, p.Sh[1]), dot(N1, p.Sh[2]))) * p.Colour.w * fade * scale[k];
        B[k] = 1.0 - keep * flag[k];
    }
    float3 e = lerp(lerp(E[2], E[1], weight[1]), E[0], weight[0]);
    float b = lerp(lerp(B[2], B[1], weight[1]), B[0], weight[0]);
    return lerp(BgAmbient.rgb, e, b);
}

[numthreads(8, 8, 1)]
void CSRelight(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= RelightSize) || id.z >= RelightCount)
        return;
    uint face = RelightFaces[id.z];
    uint3 texel = uint3(id.xy, face);
    float4 g = tGeometry.Load(int4(texel, 0));
    if (g.w <= 0.0)
    {
        uRadiance[texel] = float4(0, 0, 0, g.w);   // nothing seen (0) or the water plane (< 0)
        return;
    }
    float4 s = tAlbedo.Load(int4(texel, 0));
    float3 albedo = s.rgb * s.rgb;
    float g3b = s.a;
    float3 Pw = FaceCentre[face].xyz + ProbeFaceDir(face, (id.xy + 0.5) / RelightSize * 2.0 - 1.0) * g.w;
    float4 P1 = float4(Pw, 1.0);
    float3 Pv = float3(dot(View[0], P1), dot(View[1], P1), dot(View[2], P1));
    float3 N = OctDecode(g.xy);
    float3 Nv = float3(dot(View[0].xyz, N), dot(View[1].xyz, N), dot(View[2].xyz, N));

    // directionallighting/ps11: the shadow mask, faded toward m_ShadowMapParameter.w near the camera, × cloud (none)
    float mask = CubeSunMask(Pw, N, g.w, g3b);
    float near = 1.0 - saturate((Pv.z + ShadowDistance.z) * ShadowMap.z);
    float visibility = min(mask, lerp(mask, ShadowMap.w, near * near));
    float a = LightAttenuation.x * Pv.z + LightAttenuation.z;
    float lightFade = clamp(a * a * a, LightAttenuation.w, 1.0);
    float3 sun = LightColour.rgb * saturate(dot(Nv, LightDirection.xyz)) * visibility * visibility * lightFade;

    float3 ambient = VanillaAmbient(Pv, Nv, g3b);
    uRadiance[texel] = float4(albedo * (ambient + sun + g.z), g.w);
}
