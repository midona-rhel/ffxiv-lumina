// FFXIV Lumina: water G-buffer (PASS_G_SEMITRANSPARENCY, stage 4) replacement pixel shader, for water.shpk's stage-4
// variant (water/ps1). Compiled with the original's registers (REG_/HAS_ defines, as water_surface.hlsl).
//
// The game lights the water's own highlight in its semitransparent lighting pass (stage 5): this pass
// writes the water into the semitransparent G-buffer (RTM+0x98.., depth +0xE8), stage 5 shadows it (sun mask RTM+0xC0:
// the vertex visibility, the cascades) and lights it (directionallighting with its shadow and cloud shadow, point and
// spot lights) into LightSpecular RTM+0xD8, which the surface pass (water_surface.hlsl) adds × Fresnel, as the game's
// own water/ps10 does. The game's ps1 writes its wave maps' normal and roughness 0.3; here the normal is the
// FFT wave field's, the same the surface shades with (Waves/waves.hlsli), so the game's lights follow our waves.
// Outputs as the game's ps1: o0 = (world normal × 0.5 + 0.5, 1), o1 = (shading id 0, roughness, 0 metal, 0 wet).

cbuffer g_CameraParameter : register(REG_g_CameraParameter) { float4 Camera[59]; }

struct PSInput
{
    float4 position : SV_POSITION;
    float4 normal   : TEXCOORD0;  // view space, geometric; w: the layers' fade x (through Lumina's DS)
    float4 tangent  : TEXCOORD1;  // w: the fade's y
    float4 t2       : TEXCOORD2;
    float4 waveUv   : TEXCOORD3;
    float4 color    : TEXCOORD4;
    float4 viewPos  : TEXCOORD5;  // xyz: view-space position
    float4 t6       : TEXCOORD6;  // xz: rest position (world), w: material + 4096 when through Lumina's DS
    float4 t7       : TEXCOORD7;
};

struct PSOutput
{
    float4 g0 : SV_Target0;
    float4 g1 : SV_Target1;
};

// world = InverseViewMatrix (rows 3..5) · view; view = its transpose · world (as water_surface.hlsl)
float3 ToWorldDir(float3 v) { return float3(dot(Camera[3].xyz, v), dot(Camera[4].xyz, v), dot(Camera[5].xyz, v)); }
float3 ToWorldPos(float3 p) { return float3(dot(Camera[3], float4(p, 1)), dot(Camera[4], float4(p, 1)), dot(Camera[5], float4(p, 1))); }
float3 ToViewDir(float3 w) { return Camera[3].xyz * w.x + Camera[4].xyz * w.y + Camera[5].xyz * w.z; }

#include "Waves/waves.hlsli"

PSOutput main(PSInput i)
{
    float3 P = i.viewPos.xyz;
    // the same reads as the surface (water_surface.hlsl): through Lumina's DS the rest position and amplitude, else the
    // pixel's own world position at full amplitude
    bool viaDs = i.t6.w > 2048.0;
    float waveAmp = viaDs ? i.t6.w - 4096.0 : 1.0;
    float2 waveX = viaDs ? i.t6.xz : ToWorldPos(P).xz;
    float4 waves = LuminaWaves(waveX, LuminaWaveFade(viaDs, i.normal, i.tangent, i.t7, waveX, ToWorldPos(P).y), waveAmp, P);
    float3 N = LuminaWaveNormal(normalize(i.normal.xyz), waves.xy);
    PSOutput o;
    o.g0 = float4(normalize(ToWorldDir(N)) * 0.5 + 0.5, 1.0);
    o.g1 = float4(0.0, LuminaWaterRoughness(waves.w), 0.0, 0.0);
    return o;
}
