// FFXIV Lumina, Water feature: the water's foam for the water surface pixel shader (water_surface.hlsl), include file.
// Needs from the including shader: PSInput, Mat[] (g_MaterialParameter), Water[] (g_WaterParameter), Ambient[]
// (g_AmbientParam), AmbientExtra[] (g_AmbientExtra), tSunMask, ToWorldPos, ToWorldDir, ToViewDir, the tunables FOAM_SHORE, WHITECAPS
// and WATER_VIEW; Waves/waves.hlsli included before it.
//
//   float4 LuminaFoam(PSInput i, float2 uv, float3 P, float2 waveX, float waveAmp, float sunVisibility)
//     uv: the pixel's target uv; P: its view-space position; waveX, waveAmp: the rest position and amplitude the waves
//     were read with (LuminaWaves); sunVisibility: the sun's diffuse visibility at the pixel (the game's mask × its
//     cloud shadow, water_surface.hlsl).
//     Returns rgb the foam's light (linear), a its coverage: color = lerp(color, foam.rgb, foam.a) before the shoreline
//     fade.
//
// One foam, one look: two sources give an amount (0..1, the share of the surface the foam covers), added as
// 1 - Π(1 - amount), each × its tunable
// (FOAM_SHORE: the wavelet strips; WHITECAPS), and one pattern turns the amount into coverage.
//   - whitecaps (growth and decay: ocean_fft.hlsl CSPost): the FFT's foam kept from frame to frame (it
//     grows where a wind layer's waves squeeze together, Jacobian below 0.71, decays at 0.9/s so it trails behind the
//     crests; it grows only in strong wind, Monahan's U^3.41) × the layers' fade (ocean.hlsli OceanWhitecaps).
//   - the wavelet strips, as the game's water/ps51 draws them (the game's shore wave meshes): their foam (0..1) is
//     used as an amount.
// The pattern: ocean_fft.hlsl CSPattern's cellular lace, read twice in world yalms (FOAM_TILE_A, and FOAM_TILE_B
// turned 37° so the repeats do not line up), drifting with the wind at 3% of its speed (the surface drift, Wu 1975).
// Coverage = smoothstep around the pattern's quantile for the amount (the measured quantiles, so that coverage ≈
// amount): crisp lace that thins out, not a fading sheet. The mips' lost contrast is restored (Heitz & Neyret 2018: a filtered pattern keeps its mean, not its spread),
// and past FOAM_FAR_LOD the coverage is the amount itself: no blocks, no speckle in the distance.
// Colour: thick sea foam's albedo, about 0.55 and grey across the visible (Whitlock, Bartlett & Gurney 1982;
// Frouin et al. 1996), lit as a rough layer on the surface: the sun on a level surface (× its shadow mask, the horizon
// fade and the daylight weights, as the water's glint) plus the sky's ambient.
// Dropped from the game's own foam: the painted placement in the vertex colour (x open-water whitecaps, z shore foam:
// it lies over calm water as well) and its whitecap/noise maps (not in every water variant).

#ifndef LUMINA_FOAM
#define LUMINA_FOAM

// ---------------------------------------------------------------------------------------------------------------
// Constants (the amounts are the Water tab's FOAM_SHORE and WHITECAPS; the wind's onset is ocean_fft.hlsl FOAM_WIND_*)

#define FOAM_TILE_A           9.0     // yalms per repeat of the pattern, first read
#define FOAM_TILE_B           3.46    // second read (9 / 2.6: no common repeat with the first)
#define FOAM_DRIFT            0.03    // the foam's drift: × the wind speed (Wu 1975: the surface moves at ~3% of the wind)
#define FOAM_FEATHER          0.03    // the coverage edge's narrowest width (in the pattern's 0..1)
#define FOAM_FAR_LOD          4.5     // pattern mip from which the coverage fades to the amount (over 2 mips)
#define FOAM_ALBEDO           0.55    // thick sea foam (Whitlock 1982, Frouin 1996)
#define FOAM_DAY              6.75    // the game's daylight weights in clear daylight (g_AmbientExtra[0].w + [1].w = 0.75 + 6)

// The pattern's statistics, measured offline from a numpy copy of CSPattern: its mean; the standard
// deviation of its mips 0..7 over mip 0's; the quantiles of 0.6 A + 0.4 B (the two reads) at 1 - k/16, k = 0..16
#define FOAM_PATTERN_MEAN     0.4288
static const float FoamMipContrast[8] = { 1.000, 0.969, 0.884, 0.708, 0.477, 0.335, 0.213, 0.156 };
static const float FoamQuantile[17] = { 0.9755, 0.6823, 0.6194, 0.5751, 0.5389, 0.5070, 0.4778, 0.4506, 0.4245,
                                        0.3989, 0.3730, 0.3464, 0.3186, 0.2879, 0.2512, 0.2026, 0.0446 };

#if defined(HAS_g_SamplerWaveletMap0_T) && defined(HAS_g_SamplerWaveletMap1_T) && defined(HAS_g_SamplerWaveletNoise_T)
#define FOAM_WAVELETS 1
Texture2D<float4> tFoamWavelet0 : register(REG_g_SamplerWaveletMap0_T);
SamplerState      sFoamWavelet0 : register(REG_g_SamplerWaveletMap0_S);
Texture2D<float4> tFoamWavelet1 : register(REG_g_SamplerWaveletMap1_T);
SamplerState      sFoamWavelet1 : register(REG_g_SamplerWaveletMap1_S);
Texture2D<float4> tFoamWaveletN : register(REG_g_SamplerWaveletNoise_T);
SamplerState      sFoamWaveletN : register(REG_g_SamplerWaveletNoise_S);
#endif

// [Game ps51] the wavelet strips' foam (0..1), before the vertex colour
float FoamWavelets(float4 t2)
{
#if FOAM_WAVELETS
    float time = Water[0].x;
    float sx = t2.x * 0.5;
    float2 n = tFoamWaveletN.Sample(sFoamWaveletN, float2(time * 0.001 + t2.x * 0.003, 0.5)).xy * 0.15
             + float2(sin(2.0 * t2.x), cos(2.0 * t2.x)) * 0.1;
    float a0 = tFoamWavelet1.Sample(sFoamWavelet1, float2(sx, t2.y + Water[8].z)).y;
    float a1 = tFoamWavelet1.Sample(sFoamWavelet1, float2(sx, t2.y + Water[8].w)).y;
    float4 s1 = tFoamWavelet0.Sample(sFoamWavelet0, float2(sx, t2.y + Water[8].x + n.x + Mat[17].w - 0.5));
    float4 s2 = tFoamWavelet0.Sample(sFoamWavelet0, float2(sx, t2.y + Water[8].y + n.y + Mat[17].w - 0.5));
    float f = saturate((1.0 - t2.y) * 3.333333);
    float4 k = f * float4(s1.w, s2.w, s1.w, s2.w) * Water[10];
    float lower = saturate(a0 * k.z + a1 * k.w);
    float2 top = lerp(float2(s1.z, s2.z), float2(s1.x, s2.x), Water[12].xy);
    return min(saturate(dot(top, k.xy)) + lower, 1.0);
#else
    return 0.0;
#endif
}

// One read of the pattern at world xz X (units) on a tile of `tile` yalms, turned by m, drifting by `drift`
// (tiles, already wrapped), gx, gy: X's change per screen pixel. Its contrast restored for the mip it is read at; lod out
float FoamRead(float2 X, float tile, float2x2 m, float2 drift, float2 gx, float2 gy, out float lod)
{
    float k = 1.0 / (tile * gScreen.z);
    float2 t = mul(m, X) * k - drift;   // the foam moves downwind: the pattern is read upwind of X
    float2 tx = mul(m, gx) * k, ty = mul(m, gy) * k;
    lod = log2(max(max(length(tx), length(ty)) * OCEAN_N, 1.0));
    int l = min(int(lod), 6);
    float c = lerp(FoamMipContrast[l], FoamMipContrast[l + 1], saturate(lod - l));
    float p = OceanFoamPattern(t, tx, ty);
    return FOAM_PATTERN_MEAN + (p - FOAM_PATTERN_MEAN) / max(c, 0.15);
}

// The drift of a read (tiles): the wind's 3% along the wind, in the read's frame, quantised to whole tiles per
// loop of the sea's clock (gWind.w wraps at gTime.y) so the clock's wrap is no jump
float2 FoamDrift(float tile, float2x2 m)
{
    float T = gTime.y;
    float2 v = mul(m, gWind.xy) * (FOAM_DRIFT * gWind.z / tile);   // tiles/s (gWind.z: yards/s, a yalm a yard)
    v = round(v * T) / T;
    return frac(v * gWind.w);
}

float4 LuminaFoam(PSInput i, float2 uv, float3 P, float2 waveX, float waveAmp, float sunVisibility)
{
    // --- the flat water's footprint under this pixel (world xz per screen pixel, as waves.hlsli LuminaWaves) ---
    float3 u = ToViewDir(float3(0, 1, 0));
    float3 r = P / max(-P.z, 1e-4);
    float kp = dot(u, P);
    float ur = dot(u, r);
    ur = abs(ur) < 1e-3 ? (ur < 0 ? -1e-3 : 1e-3) : ur;
    float a = 1.0 / max(gTess.x, 1e-3);
    float2 gx = ToWorldDir((kp / (ur * ur)) * (float3(a, 0, 0) * ur - r * (u.x * a))).xz;
    float2 gy = ToWorldDir((kp / (ur * ur)) * (float3(0, -a, 0) * ur - r * (-u.y * a))).xz;

    // --- the domain shader's shore guard (its whole displacement × saturate(depth / gMesh.y)): the waves as the mesh has them ---
    float y = ToWorldPos(P).y;
    float guard = saturate(OceanDepth(waveX, y) / max(gMesh.y, 1e-3));

    // the layers' fade as the mesh is moved (the domain shader's, × its shore guard)
    float4 fade = LuminaWaveFade(i.t6.w > 2048.0, i.normal, i.tangent, i.t7, waveX, y) * guard;
    float amp = saturate(waveAmp);

    // --- whitecaps: the FFT's kept foam ---
    float whitecaps = 0.0;
    [branch] if (WHITECAPS > 0.0)
        whitecaps = OceanWhitecaps(waveX, amp, fade, gx, gy);

    // --- [Game ps51] the wavelet strips ---
    float wavelets = 0.0;
#if FOAM_WAVELETS
    wavelets = FoamWavelets(i.t2) * saturate(i.color.y);
#endif

    float amount = saturate(1.0 - (1.0 - saturate(whitecaps * WHITECAPS)) * (1.0 - saturate(wavelets * FOAM_SHORE)));

    // --- the pattern: coverage ≈ amount, crisp lace ---
    float cover = 0.0;
    [branch] if (amount > 1e-3)
    {
        const float2x2 m0 = float2x2(1, 0, 0, 1);
        const float2x2 m1 = float2x2(0.8, -0.6, 0.6, 0.8);
        float lodA, lodB;
        float pa = FoamRead(waveX, FOAM_TILE_A, m0, FoamDrift(FOAM_TILE_A, m0), gx, gy, lodA);
        float pb = FoamRead(waveX, FOAM_TILE_B, m1, FoamDrift(FOAM_TILE_B, m1), gx, gy, lodB);
        float p = 0.6 * pa + 0.4 * pb;
        float q = amount * 16.0;
        int k = min(int(q), 15);
        float threshold = lerp(FoamQuantile[k], FoamQuantile[k + 1], q - k);
        float edge = max(fwidth(p), FOAM_FEATHER);
        float near = smoothstep(threshold - 0.5 * edge, threshold + 0.5 * edge, p);
        cover = lerp(near, amount, saturate((lodB - FOAM_FAR_LOD) * 0.5));
    }

    // --- colour: thick foam's albedo, lit as a rough white layer lying on the surface (not the body's light) ---
    float3 L = normalize(AmbientExtra[0].xyz);
    float mu = dot(u, L);
    float horizon = smoothstep(0.0, 1.0, saturate((mu + 0.1) * 5.0));
    float shadow = sunVisibility * horizon;
    float day = saturate((AmbientExtra[0].w + AmbientExtra[1].w) / FOAM_DAY);
    float3 light = AmbientExtra[1].rgb * (saturate(mu) * shadow * day) + Ambient[3].rgb * saturate(i.viewPos.w);
    if (WATER_VIEW == 4 || WATER_VIEW == 15)
    {
        // Debug views on the left half of the screen, which water_surface.hlsl returns unchanged.
        // - View 4 shows the foam coverage.
        // - View 15 shows each source's amount before the sliders: green whitecaps, blue wavelet strips.
        if (uv.x < 0.5 * Water[18].x)
            return float4(WATER_VIEW == 4 ? cover.xxx : float3(0.0, whitecaps, wavelets), 1.0);
    }
    return float4(FOAM_ALBEDO * light, cover);
}

#endif
