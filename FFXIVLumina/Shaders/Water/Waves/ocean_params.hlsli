// FFXIV Lumina, Water feature, waves: the wave field's per-frame constants (cbuffer WavesFrame), shared by the compute passes
// (ocean_fft.hlsl), the water hull/domain shaders (water_tess.hlsl) and the water pixel shader (waves.hlsli).
// Filled every frame by Features/Water/Waves/WavesPart.cs (struct Frame, same layout) from the tunables, the weather's
// wind and the camera, so every stage sees the same values; it is bound at SLOT_WAVES_FRAME (CS, HS, DS, PS).

#ifndef LUMINA_OCEAN_PARAMS
#define LUMINA_OCEAN_PARAMS

#define OCEAN_N         256   // FFT size per layer; ocean_fft.hlsl's thread groups follow it
#define OCEAN_LOG2N     8
#define OCEAN_LAYERS    4     // three wind layers (non-commensurate tiles) + the swell (WavesPart.cs)
// The amplitudes A (WavesPart.cs Layer) are set for an inverse FFT that divides by N² at N = 512: at 256 the same A
// would give a 512-yard swell of 2.2 yards rms and rms slope 0.18, mountains in game; at 512 the rms slope is 0.044.
// Our 256² grid holds the same long waves; the heights are scaled by (256 / 512)².
#define REFERENCE_FFT_N 512
#define SWELL_LAYER     3     // WavesPart.cs Swell

cbuffer WavesFrame : register(SLOT_WAVES_FRAME)
{
    // per layer: x the shore fade's wavelength (units: the spectrum's peak, 2π√2 Lw), y 1/tile (units), z weight (1 =
    // the spectrum's own slopes and heights; the swell's 1 or 0),
    // w the wave scale (WavesPart.cs WaveScale): the field's heights and choppy shifts (yards at the spectra's own size)
    // × it, its slopes as they are
    float4 gLayer[OCEAN_LAYERS];
    // per layer, the spectrum: x amplitude A, y Lw = (wind × the layer's wind multiplier)² / g (yards),
    // z direction exponent, w tile size (yards)
    float4 gSpectrum[OCEAN_LAYERS];
    float4 gWind;        // xy wind direction (world x, z; unit), z the spectra's wind speed (yards/s), w time (s, wraps
                         // at gTime.y)
    float4 gTess;        // x pixels per projected unit at distance 1 (P11 · height / 2), y target edge (pixels),
                         // z max tessellation factor, w largest displacement (units: 6 σ; culling margin)
    float4 gFrustum;     // x P00, y P11, z shore bed cell size (units; 0: no bed map, deep everywhere),
                         // w displacement scale (WAVE_HEIGHT)
    float4 gTime;        // x ω quantum 2π/T (rad/s), y loop period T (s), z per-material reference, w 1 = on
    float4 gScreen;      // xy render size (pixels: the scene position target's used sub-rect), z units per yard, w g
    // per layer the rotation of its read coordinates (cos, sin): layers 0, 1 in xy, zw of [0]; 2, 3 of [1].
    // The layer is read at M X (M the rotation by its angle) and its spectrum's wind is M wind, so the waves keep the
    // wind's direction while each layer's tiling lattice points elsewhere (no shared repeat axes)
    float4 gRot[2];
    float4 gDebug;       // x unused, y debug geometry change (water_tess.hlsl WDBG_*: the water's WATER_VIEW 12..15; 0 off)
    float4 gDamp;        // per layer the spectrum's high-k damping length (yards, the spectra's size): P × e^{-(k d)²}; 0 none
    float4 gMesh;        // x the shortest tessellated segment (units: a quarter of the shortest active peak wavelength),
                         // y the shore guard's depth (units: 3 σ of the summed height as displaced), zw unused
    float4 gBed;         // the zone bed map (WavesPart.cs: the zone bake's, else TopDownCapture's): texel = world xz · x + z
                         // (x = y), w 1 when bound, 0: none
    // the whitecap foam's update (WavesPart.cs FoamBias, FoamGrowth, FoamDecay): x frame time (s), y bias, z growth
    // (/s), w decay (/s)
    float4 gFoam;
};

// layer c's rotation (cos, sin)
float2 OceanRot(int c)
{
    float4 r = gRot[c >> 1];
    return (c & 1) ? r.zw : r.xy;
}
// world xz → layer c's frame (M X), and a layer-frame vector back to world (Mᵀ v)
float2 OceanToLayer(int c, float2 X)
{
    float2 cs = OceanRot(c);
    return float2(cs.x * X.x - cs.y * X.y, cs.y * X.x + cs.x * X.y);
}
float2 OceanFromLayer(int c, float2 v)
{
    float2 cs = OceanRot(c);
    return float2(cs.x * v.x + cs.y * v.y, -cs.y * v.x + cs.x * v.y);
}
// layers of weight 0 are skipped everywhere (spectrum, post, DS, PS): uniform branches on the constants
bool OceanLayerOn(int c) { return gLayer[c].z > 0.0; }

#endif
