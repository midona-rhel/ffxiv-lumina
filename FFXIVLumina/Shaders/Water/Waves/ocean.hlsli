// FFXIV Lumina, Water feature, waves: reading the wave field (include file, functions only), for the domain shader
// (water_tess.hlsl: displacement) and the water pixel shader (waves.hlsli: normal, height, slope variance), so
// geometry and shading come from the same field. Written by ocean_fft.hlsl, bound by Features/Water/Waves/WavesPart.cs.
//
// Every layer is read at the world position over its tile size and the layers add up: heights add, so do their
// slopes; the shading normal is normalize(-Σ slopes, 1). The mesh also moves horizontally (choppy); the shading reads
// the field at the rest position (the domain shader passes it on).

#ifndef LUMINA_OCEAN
#define LUMINA_OCEAN

#include "ocean_params.hlsli"

// slice c per layer: slope x, slope z (dimensionless), height (yards), the slope variance within the texel (0 at mip 0;
// the mips: ocean_fft.hlsl CSReduce, the LEAN reduction);
// slice 4 + c: the horizontal displacement x, z (yards), the layer's whitecap foam (0..1), the shift's Jacobian determinant;
// slice 2 · OCEAN_LAYERS: the foam pattern (x; written and mipped once)
Texture2DArray<float4> tOceanField : register(SLOT_WAVES_DISP);
// The field's sampler. Lumina's own (SLOT_WAVES_SAMPLER, anisotropic, wrap) is not what some water draws find in that slot
// (the game binds other samplers there between Lumina's binds), so the water pixel shader uses the game's own wave-map
// sampler instead: the engine binds it for every water draw. Every read still wraps its coordinate itself (frac).
// The domain shader names its own (OCEAN_SAMPLER_REG: the game's WaterDS g_SamplerWaveMap at DS s0).
#if defined(OCEAN_SAMPLER_REG)
SamplerState           sOcean      : register(OCEAN_SAMPLER_REG);
#elif defined(HAS_g_SamplerWaveMap_S)
SamplerState           sOcean      : register(REG_g_SamplerWaveMap_S);
#else
SamplerState           sOcean      : register(SLOT_WAVES_SAMPLER);
#endif
// The zone bed map (Features/Water/Shore/ZoneBakeService.cs, else Features/Skylighting/TopDownCapture.cs):
// per 2-yalm texel the world y of the highest opaque static surface below the water (BG and terrain, no water), -10000
// where nothing or not baked yet
Texture2D<float>       tOceanBed   : register(SLOT_WAVES_BED);

// Mip level of layer c for a point at distance dist: the spacing of the tessellated vertices there (the
// target edge in pixels, projected back) in texels, so the displacement never holds detail the mesh cannot follow
float OceanSpacing(float dist)
{
    return gTess.y * dist / max(gTess.x, 1e-3);
}
// mip of layer c for vertices spacing units apart
float OceanLod(int c, float spacing)
{
    return log2(max(spacing * OCEAN_N * gLayer[c].y, 1.0));
}

// Water depth (units) under the point at world xz X whose surface is at world height y: y minus the bed
// map's height, bilinear over the texel centres; never negative (land, and decks or hulls above the water, which the
// map takes for the bed: 0, calm); deep (1e4) where nothing is baked or no map is bound
float OceanBedTexel(int2 t, float y)
{
    float bed = tOceanBed.Load(int3(clamp(t, 0, 2047), 0));
    return bed > -9999.0 ? max(y - bed, 0.0) : 1e4;
}

float OceanDepth(float2 X, float y)
{
    // debug geometry 23 (water_tess.hlsl WDBG_DEEP): the water deep everywhere, for the domain, pixel and foam shaders alike
    if (gBed.w <= 0.0 || abs(gDebug.y - 23.0) < 0.5)
        return 1e4;
    float2 c = X * gBed.x + gBed.z - 0.5;
    int2 c0 = int2(floor(c));
    float2 f = c - c0;
    return lerp(lerp(OceanBedTexel(c0, y), OceanBedTexel(c0 + int2(1, 0), y), f.x),
                lerp(OceanBedTexel(c0 + int2(0, 1), y), OceanBedTexel(c0 + int2(1, 1), y), f.x), f.y);
}

// Each layer's weight in water of depth d (units): saturate(lerp(800 / L², 1, tanh(clamp(2 · (2π / L) · d, -40,
// 40)))), after the shallow-water dispersion term tanh(k d): the short layers reach the waterline, the long swell dies
// first; 1 in deep water. L is the layer's peak wavelength (gLayer.x), not its tile: the spectra peak at a quarter of
// the tile or less, and tanh(k d) is about the waves actually there
float4 OceanShoreFade(float depth)
{
    float d = depth / gScreen.z;
    float4 L = float4(gLayer[0].x, gLayer[1].x, gLayer[2].x, gLayer[3].x);   // the layers' peak wavelengths
    float4 floor0 = 800.0 / (L * L);
    float4 t = tanh(clamp(2.0 * (2.0 * 3.14159265 / L) * d, -40.0, 40.0));
    return saturate(lerp(floor0, 1.0, t));
}

// A world-space value noise per layer (two octaves, 400 and 150 units), weighting each layer 0.6 to 1.4 so no
// two patches of sea are alike. The domain shader and the pixel shader both multiply it into the shore fade, at the
// same rest position, so the mesh and the normals stay one surface.
float4 OceanHash4(int2 p)
{
    uint h = uint(p.x) * 0x8DA6B343u ^ uint(p.y) * 0xD8163841u;
    h = h * 747796405u + 2891336453u;
    uint4 v = uint4(h, h ^ 0x68E31DA4u, h ^ 0xB5297A4Du, h ^ 0x1B56C4E9u) * uint4(0x27D4EB2Fu, 0x165667B1u, 0x9E3779B1u, 0x85EBCA77u);
    v ^= v >> 15;
    v *= 0x2C1B3C6Du;
    v ^= v >> 12;
    return float4(v & 0xFFFF) * (1.0 / 65535.0);
}
float4 OceanNoise4(float2 x)
{
    float2 i = floor(x), f = x - i;
    float2 u = f * f * (3.0 - 2.0 * f);
    int2 c = int2(i);
    return lerp(lerp(OceanHash4(c), OceanHash4(c + int2(1, 0)), u.x),
                lerp(OceanHash4(c + int2(0, 1)), OceanHash4(c + int2(1, 1)), u.x), u.y);
}
float4 OceanMask(float2 X)
{
    float2 Y = X / gScreen.z;   // yards
    float4 n = 0.6 * OceanNoise4(Y * (1.0 / 400.0)) + 0.4 * OceanNoise4(Y * (1.0 / 150.0) + 37.5);
    return 0.6 + 0.8 * n;
}

// Per-layer scale at rest position X (world xz) on water whose surface is at world height y: the shore fade × the mask
float4 OceanLayerScale(float2 X, float y)
{
    return OceanShoreFade(OceanDepth(X, y)) * OceanMask(X);
}

// Weight of layer c: its weight (gLayer.z) × amp (the draw's amplitude) × its shore fade.
// The material's amplitude (the game's HeightMapScale over the open sea's; 0 on calm lagoons) only scales
// the long layers (the 512-yard layer and the swell): the wind's short waves (layers 0, 1) are on every water, as on
// real water; depth calms them only through the shore fade, by their own wavelength.
float OceanWeight(int c, float amp, float4 fade)
{
    return gLayer[c].z * (c >= 2 ? amp : 1.0) * fade[c];
}

// Displacement (units) of the water at world xz X (domain shader: explicit mips): the layers'
// heights and horizontal (choppy) shifts added, x / z the shift, y the height
// spacing: the mesh's vertex spacing there (units; picks the mips); shift: 0 drops the horizontal part (debug)
float3 OceanDisplacement(float2 X, float spacing, float amp, float4 fade, bool shift)
{
    float3 d = 0;
    [unroll]
    for (int c = 0; c < OCEAN_LAYERS; ++c)
    {
        if (!OceanLayerOn(c))
            continue;
        // wrapped here: never trust a sampler's address mode for the field; in the layer's rotated frame
        float2 uv = frac(OceanToLayer(c, X) * gLayer[c].y);
        float lod = OceanLod(c, spacing);
        float w = OceanWeight(c, amp, fade) * gLayer[c].w;   // heights and shifts × the wave scale
        d.y += tOceanField.SampleLevel(sOcean, float3(uv, c), lod).z * w;
        if (shift)
            d.xz += tOceanField.SampleLevel(sOcean, float3(uv, OCEAN_LAYERS + c), lod).xy * w;
    }
    return d * gScreen.z;   // yards → units
}

// Slope (xy: d up / d x, d up / d z), height (z, units) and the slope variance the mips averaged away (w, LEAN: Olano
// & Baker 2010: the variance channel as reduced, the layers independent) at world xz X (pixel shader), with explicit
// footprints (world xz per screen pixel, gx along x, gy along y): the pixel shader passes the flat water's footprint
// (waves.hlsli LuminaWaves), not hardware derivatives of the rest position, which blow up where the displaced triangles
// fold or turn edge-on and pick a far too coarse, stretched mip for that frame (the fans).
float4 OceanSurfaceGrad(float2 X, float amp, float4 fade, float2 gx, float2 gy)
{
    float2 slope = 0;
    float height = 0, variance = 0;
    [unroll]
    for (int c = 0; c < OCEAN_LAYERS; ++c)
    {
        if (!OceanLayerOn(c))
            continue;
        // in the layer's rotated frame (its footprint too); the stored slopes are already in world axes
        float4 s = tOceanField.SampleGrad(sOcean, float3(frac(OceanToLayer(c, X) * gLayer[c].y), c),
                                          OceanToLayer(c, gx) * gLayer[c].y, OceanToLayer(c, gy) * gLayer[c].y);
        float w = OceanWeight(c, amp, fade);
        slope += s.xy * w;
        height += s.z * w * gLayer[c].w;   // × the wave scale (the slopes keep theirs)
        variance += max(s.w, 0.0) * w * w;   // the stored variance (CSReduce), filtered
    }
    return float4(slope, height * gScreen.z, variance);
}

// The whitecap foam at world xz X (pixel shader; foam.hlsli): each wind layer's foam
// kept from frame to frame by ocean_fft.hlsl CSPost (it grows where the layer's waves squeeze together, decays behind
// them, only while the wind is strong) × the layer's fade (shallow water, the noise mask, the domain shader's shore guard:
// as the mesh is moved) and the material's amplitude on the long layers (0 on the game's calm waters), added
// over the layers. Same footprint as OceanSurfaceGrad; the mips average the foam
float OceanWhitecaps(float2 X, float amp, float4 fade, float2 gx, float2 gy)
{
    float f = 0.0;
    [unroll]
    for (int c = 0; c < OCEAN_LAYERS; ++c)
    {
        if (!OceanLayerOn(c) || c == SWELL_LAYER)
            continue;
        float layer = tOceanField.SampleGrad(sOcean, float3(frac(OceanToLayer(c, X) * gLayer[c].y), OCEAN_LAYERS + c),
                                             OceanToLayer(c, gx) * gLayer[c].y, OceanToLayer(c, gy) * gLayer[c].y).z;
        f += layer * fade[c] * (c >= 2 ? amp : 1.0);
    }
    return saturate(f);
}

// The foam pattern (ocean_fft.hlsl CSPattern: field slice 2 · OCEAN_LAYERS) at pattern coordinates t (one tile
// per unit; wrapped here: never trust the sampler's address mode), gx, gy: t's change per screen pixel
float OceanFoamPattern(float2 t, float2 gx, float2 gy)
{
    return tOceanField.SampleGrad(sOcean, float3(frac(t), 2 * OCEAN_LAYERS), gx, gy).x;
}

#endif
