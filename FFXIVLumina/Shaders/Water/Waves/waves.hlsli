// FFXIV Lumina, Water feature, waves: the water pixel shader's side of the wave field (include file, functions only),
// for the water surface (../water_surface.hlsl). The game's wave maps are not used: the normal comes from this field
// alone.
// Needs ToWorldPos, ToWorldDir, ToViewDir (view ↔ world, from the camera constants).
//
// The normal and height here are read from the same field the domain shader (water_tess.hlsl) displaces the mesh
// with, so the shading follows the geometry (ocean.hlsli).
//
//   float4 LuminaWaveFade(viaDs, normal, tangent, t7, X, y)  the layers' fade at the pixel (from the domain shader's)
//   float4 LuminaWaves(float2 X, float4 fade, float amp, float3 P)  at rest position X (world xz): xy world slope,
//          z height (units), w the slope variance the mips averaged away
//   float3 LuminaWaveNormal(float3 ng, float2 slope)       view-space normal: the geometric one tilted by the slope
// amp: the draw's wave amplitude, TEXCOORD6.w of the domain shader's output (material × vertex weight).
// The layers fade in shallow water (ocean.hlsli OceanShoreFade), from the bed under the point (the zone bed map: the
// static scenery under the water, Shore/ZoneBakeService.cs).

// The sea's settings (the Water tab's WAVE_HEIGHT and WAVE_WIND, and the fixed scale, spread, slope match, cutoff,
// layer weights and tessellation density) are worked out by Features/Water/Waves/WavesPart.cs and reach every stage in
// cbuffer WavesFrame (ocean_params.hlsli); no shader reads them by name.

#include "ocean.hlsli"

// X: the rest position (world xz) the domain shader moved the surface from (TEXCOORD6.xz)
// P: the pixel's view-space position. The field's footprint is the flat water's under this pixel: the pixel's ray and its
// neighbours' meet the level plane through P (exact for a plane, no hardware derivatives), so a displaced triangle that
// folds or turns edge-on cannot spike the mip for a frame.
// fade: the layers' fade there (LuminaWaveFade)
float4 LuminaWaves(float2 X, float4 fade, float amp, float3 P)
{
    float3 u = ToViewDir(float3(0, 1, 0));        // world up in view space
    float3 r = P / max(-P.z, 1e-4);               // the pixel's ray, r.z = -1
    float k = dot(u, P);                          // the plane through P: dot(u, x) = k
    float ur = dot(u, r);
    ur = abs(ur) < 1e-3 ? (ur < 0 ? -1e-3 : 1e-3) : ur;   // the horizon: the footprint stays finite
    float a = 1.0 / max(gTess.x, 1e-3);           // one pixel's step of the ray (view units at distance 1)
    // d(r k / dot(u, r)) for a step a of r along view x (screen x) and along -view y (screen y runs down)
    float3 dx = (k / (ur * ur)) * (float3(a, 0, 0) * ur - r * (u.x * a));
    float3 dy = (k / (ur * ur)) * (float3(0, -a, 0) * ur - r * (-u.y * a));
    return OceanSurfaceGrad(X, amp, fade, ToWorldDir(dx).xz, ToWorldDir(dy).xz);
}

// The layers' fade at the pixel (the shore fade × the noise mask): through Lumina's domain shader its value at
// the vertices, interpolated (water_tess.hlsl passes it in TEXCOORD0.w, 1.w, 7.xy); otherwise built here at the pixel's
// own world xz X and surface height y (the bed's depth is measured from it)
float4 LuminaWaveFade(bool viaDs, float4 normal, float4 tangent, float4 t7, float2 X, float y)
{
    [branch] if (viaDs)
        return float4(normal.w, tangent.w, t7.xy);
    return OceanLayerScale(X, y);
}

// the surface's roughness: the base (water_surface.hlsl ROUGHNESS) plus (½ variance)^¼, the variance what the
// field's mips averaged away (LEAN, Olano & Baker 2010). Written to the water's G-buffer for the game's lighting
// (water_gbuffer.hlsl).
#ifndef ROUGHNESS
#define ROUGHNESS 0.013
#endif
float LuminaWaterRoughness(float variance) { return saturate(ROUGHNESS + pow(max(0.5 * variance, 1e-12), 0.25)); }

// normalize(-slope, 1) on level water, tilted from the mesh's own normal so sloped water (falls) keeps its orientation
// and vertical sheets get none
float3 LuminaWaveNormal(float3 ng, float2 slope)
{
    float3 nw = ToWorldDir(ng);
    return normalize(ToViewDir(nw - float3(slope.x, 0, slope.y) * nw.y));
}

// ---------------------------------------------------------------------------------------------------------------
// Debug view (the water's WATER_VIEW 2): the shading normal's Fresnel (Schlick, F0 0.02) as grey, the waves
// only (world up as the base normal), the slopes as the surface reads them (filtered). t6: the domain shader's rest
// position and tag; P: the pixel's view position. Magenta: a draw that did not go through Lumina's domain shader.
float3 LuminaWavesFresnel(float4 t6, float3 P)
{
    if (t6.w <= 2048.0)
        return float3(1, 0, 1);
    float amp = t6.w - 4096.0;
    float2 slope = LuminaWaves(t6.xz, OceanLayerScale(t6.xz, ToWorldPos(P).y), amp, P).xy;
    float3 n = ToViewDir(normalize(float3(-slope.x, 1.0, -slope.y)));
    float nv = saturate(dot(n, normalize(-P)));
    return (0.02 + 0.98 * pow(1.0 - nv, 5.0)).xxx;
}
