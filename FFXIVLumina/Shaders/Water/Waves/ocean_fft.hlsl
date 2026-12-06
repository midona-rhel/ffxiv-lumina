// FFXIV Lumina, Water feature, waves: the wave field's compute passes, run once a frame before the water is drawn
// (Features/Water/Waves/WavesPart.cs: one type-0xE callback, end of stage 3).
//
// The sea is four FFT layers, each a Phillips spectrum (Tessendorf 2001) of its own amplitude A, wind multiplier and
// direction exponent (Lumina's chosen values for the three wind layers and the swell, WavesPart.cs Layers; waves
// running against the wind keep 0.07 of their energy):
//   P(k) = A e^{-1/(k Lw)²} / k⁴ |k̂·ŵ|^exponent, × 0.07 against the wind, 0 below |k| = 0.001; Lw = (V × mult)² / g
// h0(k) = ξ √(P/2) (ξ complex Gaussian), carried in time with deep-water waves ω = √(g k), made real
// (h(k) = h0 e^{iωt} + conj(h0(-k)) e^{-iωt}), inverse FFT over N² at N = 256 gives heights in yards; slopes are
// central differences of the height. Horizontal (choppy) displacement D = i k̂ H per layer (Tessendorf 2001), λ = 1.
// The four layers' real fields are packed into complex RGBA fields (layer 0 + i layer 1, layer 2 + i layer 3), one
// slice each for the height, Dx and Dz, so one FFT pass over a 3-slice 256² array carries all twelve. ω is quantised
// to whole multiples of 2π/T so the sea loops exactly after T and the phase stays precise with a wrapped clock. The
// Gaussian noise is a hash.
//
// Passes (entry points):
//   CSSpectrum  (N/8, N/8, 1)   h(k, t), Dx, Dz of the four layers, packed in pairs, slices 0, 1, 2
//   CSFFT       (N lines, 3)    one radix-2 inverse FFT per row (FFT_VERTICAL 0) or column (1) of a slice
//   CSPost      (N/8, N/8, 1)   per layer: slopes by central differences, height, slope² (slice c; for the mips'
//                               variance), the horizontal displacement and the whitecap foam (slice 4 + c)
//   CSPattern   (N/8, N/8, 1)   the foam pattern (slice 8), once when the field is created; mipped once by
//                               CSReduce over 9 slices (every other frame CSReduce runs over slices 0-7 only)
//   CSReduce    the field's mips

#include "ocean_params.hlsli"

static const float PI = 3.14159265358979;

float2 CMul(float2 a, float2 b) { return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
float2 Conj(float2 a) { return float2(a.x, -a.y); }
// a + i·b for complex a, b: packs two fields whose transforms are real into one complex FFT
float2 PackI(float2 a, float2 b) { return float2(a.x - b.y, a.y + b.x); }

// ---------------------------------------------------------------------------------------------------------------
#ifdef PASS_SPECTRUM

RWTexture2DArray<float4> uSpectrum : register(u0);   // slice 0 heights, 1 Dx, 2 Dz: (layer 0 + i layer 1, 2 + i 3)

uint PcgHash(uint v)
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Two independent standard normal numbers for wave vector index m of layer c (Box-Muller), fixed per k
float2 Gauss(int2 m, uint c)
{
    uint h = PcgHash(uint(m.x + 4096) + PcgHash(uint(m.y + 4096) + PcgHash(c * 7919u + 17u)));
    uint h2 = PcgHash(h ^ 0x9E3779B9u);
    float u1 = max((h & 0xFFFFFF) / 16777216.0, 1e-7);
    float u2 = (h2 & 0xFFFFFF) / 16777216.0;
    float r = sqrt(-2.0 * log(u1));
    return r * float2(cos(2.0 * PI * u2), sin(2.0 * PI * u2));
}

// Phillips spectrum of layer c at k (rad/yard), × 0.07 against the wind (Tessendorf 2001)
float Phillips(float2 k, uint c)
{
    float kl = length(k);
    if (kl < 0.001)
        return 0;
    float Lw = gSpectrum[c].y;
    // k is in the layer's rotated frame (ocean_params.hlsli gRot): the wind taken into that frame
    float along = dot(k / kl, OceanToLayer(c, gWind.xy));
    float kLw = kl * Lw;
    // × e^{-(k d)²}: the swell's spectrum ends above twice its peak (gDamp, 0 for the wind layers)
    float p = gSpectrum[c].x * exp(-1.0 / max(kLw * kLw, 1e-12) - kl * kl * gDamp[c] * gDamp[c]) / (kl * kl * kl * kl)
            * pow(abs(along), gSpectrum[c].z);
    return along < 0.0 ? p * 0.07 : p;
}

// h(k, t) of layer c at FFT index m (yards, before the 1/N² of the transform)
float2 Height(int2 m, uint c)
{
    // the Nyquist row and column (m = -N/2) have no mirror -k in the tile: left out, so the field stays real
    if (any(m == -OCEAN_N / 2) || gTime.w <= 0.0 || !OceanLayerOn(c))
        return 0;
    float2 k = float2(m) * (2.0 * PI / gSpectrum[c].w);
    float kl = length(k);
    if (kl < 0.001)
        return 0;
    float2 h0 = Gauss(m, c) * sqrt(Phillips(k, c) * 0.5);
    float2 h0m = Gauss(-m, c) * sqrt(Phillips(-k, c) * 0.5);
    // ω = √(g k), quantised to whole multiples of 2π/T
    float n = max(round(sqrt(gScreen.w * kl) / gTime.x), 1.0);
    // minus: the inverse FFT's e^{+ikx} with h0(k) e^{-iωt} runs along +k, and the spectrum's energy is at k·wind > 0,
    // so the waves travel downwind (gWind.xy is the way the wind blows; with +ωt they ran upwind)
    float phase = -2.0 * PI * frac(n * (gWind.w / gTime.y));
    float2 e = float2(cos(phase), sin(phase));
    // the amplitudes A are set for the form H = (h(k) + conj(h'(-k))) / 2 with the mirror drawn from independent noise,
    // which has half the power of this direct Hermitian form: × 1/√2 keeps the same statistics for the same amplitudes
    return (CMul(h0, e) + CMul(Conj(h0m), Conj(e))) * 0.70710678;
}

[numthreads(8, 8, 1)]
void CSSpectrum(uint3 id : SV_DispatchThreadID)
{
    int2 m = int2(id.xy);
    m = m >= OCEAN_N / 2 ? m - OCEAN_N : m;   // FFT order: index n holds wave number n (n < N/2) or n - N
    float2 H[OCEAN_LAYERS], Dx[OCEAN_LAYERS], Dz[OCEAN_LAYERS];
    [unroll]
    for (uint c = 0; c < OCEAN_LAYERS; ++c)
    {
        H[c] = Height(m, c);
        // D = i k̂ H (with +h as the height: crests sharpen), λ = 1
        float2 k = float2(m) * (2.0 * PI / gSpectrum[c].w);
        float kl = length(k);
        float2 khat = kl > 1e-6 ? k / kl : 0;
        float2 iH = float2(-H[c].y, H[c].x);
        Dx[c] = iH * khat.x;
        Dz[c] = iH * khat.y;
    }
    uSpectrum[uint3(id.xy, 0)] = float4(PackI(H[0], H[1]), PackI(H[2], H[3]));
    uSpectrum[uint3(id.xy, 1)] = float4(PackI(Dx[0], Dx[1]), PackI(Dx[2], Dx[3]));
    uSpectrum[uint3(id.xy, 2)] = float4(PackI(Dz[0], Dz[1]), PackI(Dz[2], Dz[3]));
}

#endif

// ---------------------------------------------------------------------------------------------------------------
#ifdef PASS_FFT

Texture2DArray<float4>   tLines : register(t0);
RWTexture2DArray<float4> uLines : register(u0);

groupshared float4 gsLine[2][OCEAN_N];   // two complex numbers per element; ping-pong between the stages

// One line of N two-field elements: bit-reversed load, log2 N radix-2 decimation-in-time stages with the inverse
// transform's e^{+2πi jk/N} twiddles (unscaled; CSPost divides by N²).
[numthreads(OCEAN_N, 1, 1)]
void CSFFT(uint3 group : SV_GroupID, uint i : SV_GroupIndex)
{
#if FFT_VERTICAL
    uint3 at = uint3(group.x, i, group.y);
#else
    uint3 at = uint3(i, group.x, group.y);
#endif
    gsLine[0][reversebits(i) >> (32 - OCEAN_LOG2N)] = tLines[at];
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint s = 0; s < OCEAN_LOG2N; ++s)
    {
        uint src = s & 1;
        uint span = 1u << s;
        uint j = i & (span - 1);
        uint top = (i & ~(2 * span - 1)) + j;
        float4 a = gsLine[src][top];
        float4 b = gsLine[src][top + span];
        float angle = PI * j / span;
        float2 w = float2(cos(angle), sin(angle));
        float4 wb = float4(CMul(w, b.xy), CMul(w, b.zw));
        gsLine[src ^ 1][i] = (i & span) == 0 ? a + wb : a - wb;
        GroupMemoryBarrierWithGroupSync();
    }
    uLines[at] = gsLine[OCEAN_LOG2N & 1][i];
}

#endif

// ---------------------------------------------------------------------------------------------------------------
#ifdef PASS_POST

Texture2DArray<float4>   tFields : register(t0);
// slice c (a layer): slope x, slope z, height (yards), slope variance; slice 4 + c: Dx, Dz (yards), the layer's whitecap
// foam (0..1, below; read by foam.hlsli through ocean.hlsli OceanWhitecaps) and the shift's Jacobian determinant
RWTexture2DArray<float4> uField  : register(u0);
// the whitecap foam kept from frame to frame, one slice per layer (R32F: loaded and stored in place)
RWTexture2DArray<float>  uFoam   : register(u1);

// The wind's gate on the foam's growth: whitecaps only where the wind is strong. [Monahan & O'Muircheartaigh 1980]
// the sea's whitecap coverage grows as U^3.41 (U the wind speed, m/s; none below Beaufort 3, about 3.4 m/s: "crests
// begin to break"). Gate = (U^3.41 - ONSET^3.41) / (FULL^3.41 - ONSET^3.41), 0..1, U = gWind.z (the spectra's wind: the
// weather's × WAVE_WIND, yards/s, as in Lw = U² / g). ONSET lies just above clear weather's wind (the game's 8 ×
// WAVE_WIND 0.74 = 5.9: no whitecaps), FULL is the largest wind the spectra get (WavesPart.cs MaxSpectrumWind); both are
// chosen, not measured.
#define FOAM_WIND_ONSET   6.0
#define FOAM_WIND_FULL    8.0
#define FOAM_WIND_POWER   3.41
float FoamWindGate(float U)
{
    float a = pow(FOAM_WIND_ONSET, FOAM_WIND_POWER), b = pow(FOAM_WIND_FULL, FOAM_WIND_POWER);
    return saturate((pow(max(U, 0.0), FOAM_WIND_POWER) - a) / (b - a));
}

// the four layers' values (yards) of field slice s at texel p: the packed field's real and imaginary parts, over N²
// at the N the amplitudes are set for (REFERENCE_FFT_N), so they keep their meaning at this grid size
float4 Fields(int2 p, uint s)
{
    return tFields[uint3(p & (OCEAN_N - 1), s)] * (1.0 / (float(REFERENCE_FFT_N) * float(REFERENCE_FFT_N)));
}
float4 Heights(int2 p) { return Fields(p, 0); }

[numthreads(8, 8, 1)]
void CSPost(uint3 id : SV_DispatchThreadID)
{
    int2 p = int2(id.xy);
    float4 h = Heights(p);
    float4 dx = Heights(p + int2(1, 0)) - Heights(p - int2(1, 0));
    float4 dz = Heights(p + int2(0, 1)) - Heights(p - int2(0, 1));
    float4 Dx = Fields(p, 1), Dz = Fields(p, 2);
    // the choppy shift's derivatives (layer frame, per 2 texels): its divergence and determinant are the same in
    // world axes (the rotation leaves trace and determinant alone)
    float4 Dxx = Fields(p + int2(1, 0), 1) - Fields(p - int2(1, 0), 1), Dxz = Fields(p + int2(0, 1), 1) - Fields(p - int2(0, 1), 1);
    float4 Dzx = Fields(p + int2(1, 0), 2) - Fields(p - int2(1, 0), 2), Dzz = Fields(p + int2(0, 1), 2) - Fields(p - int2(0, 1), 2);
    float gate = FoamWindGate(gWind.z);
    [unroll]
    for (uint c = 0; c < OCEAN_LAYERS; ++c)
    {
        if (!OceanLayerOn(c))
            continue;   // weight 0: never read
        // central differences: (h[x+1] - h[x-1]) / (2 texels), a texel being tile / N yards; slopes and shifts are
        // stored in world axes (the layer's frame rotated back, ocean_params.hlsli)
        float2 slope = OceanFromLayer(c, float2(dx[c], dz[c]) * (0.5 * OCEAN_N / gSpectrum[c].w));
        // w: the slope variance within the texel, 0 at the full resolution (CSReduce builds it for the mips)
        uField[uint3(id.xy, c)] = float4(slope, h[c], 0.0);
        float g = 0.5 * OCEAN_N / gSpectrum[c].w;   // per yard
        float xx = Dxx[c] * g, xz = Dxz[c] * g, zx = Dzx[c] * g, zz = Dzz[c] * g;
        // whitecap foam: the Jacobian J of the choppy shift (Tessendorf 2001: 1 flat, < 1 squeezed, < 0 folded; here as
        // the deep sea moves it, × the layer's weight and WAVE_HEIGHT, the pixel shader fades it by depth), and the
        // layer's foam f grows where J < 1 + bias and decays: f += growth (1 - f) max(1 + bias - J, 0) dt - decay f dt,
        // with Lumina's foam constants (gFoam, WavesPart.cs) on the wind layers; none on the swell. The growth × the
        // wind's gate (FoamWindGate): calm air lets the foam decay away
        float w = gLayer[c].z * gFrustum.w;
        float J = 1.0 + w * (xx + zz) + w * w * (xx * zz - xz * zx);
        uint3 at = uint3(id.xy, c);
        float f = uFoam[at];
        f = c == SWELL_LAYER ? 0.0
          : saturate(f + gFoam.z * gate * (1.0 - f) * max(1.0 + gFoam.y - J, 0.0) * gFoam.x - gFoam.w * f * gFoam.x);
        uFoam[at] = f;
        uField[uint3(id.xy, OCEAN_LAYERS + c)] = float4(OceanFromLayer(c, float2(Dx[c], Dz[c])), f, xx * zz - xz * zx);
    }
}

#endif

// ---------------------------------------------------------------------------------------------------------------
#ifdef PASS_PATTERN

// The foam pattern, one tileable 256² texture (field slice 2 · OCEAN_LAYERS, x), written once when the field
// is created (WavesPart.cs) and mipped once (CSReduce: the plain mean): every foam of the water (whitecaps, the
// game's wavelet strips) is this one pattern thresholded by its amount (foam.hlsli). Cellular (Worley 1996) lace:
// bright along the cells' borders (F2 - F1 small) at two cell sizes (8 and 20 per tile: the net and the bubbles) over a
// smooth value noise (4 per tile: denser and thinner patches), the cells' coordinates warped by a value noise (5 per
// tile) so the net is not regular. Its statistics (mean, the mips' contrast, the two reads' quantiles) are measured
// from a numpy copy of this generator and written into foam.hlsli: change one, re-measure the other.
RWTexture2DArray<float4> uPattern : register(u0);

uint PatternHash(uint2 c, uint s)
{
    uint h = (c.x * 0x8DA6B343u) ^ (c.y * 0xD8163841u) ^ (s * 0xCB1AB31Fu);
    h = h * 747796405u + 2891336453u;
    h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; h ^= h >> 16;
    return h;
}
float2 PatternRand(int2 c, int n, uint s)
{
    uint h = PatternHash(uint2((c % n + n) % n), s);
    return float2(h & 0xFFFF, h >> 16) * (1.0 / 65535.0);
}
// periodic value noise, n cells per tile, x in [0, 1)
float PatternValue(float2 x, int n, uint s)
{
    float2 g = x * n, i = floor(g), f = g - i;
    float2 u = f * f * (3.0 - 2.0 * f);
    int2 c = int2(i);
    return lerp(lerp(PatternRand(c, n, s).x, PatternRand(c + int2(1, 0), n, s).x, u.x),
                lerp(PatternRand(c + int2(0, 1), n, s).x, PatternRand(c + int2(1, 1), n, s).x, u.x), u.y);
}
// periodic Worley distances F2 - F1 (cell units), n cells per tile
float PatternEdge(float2 x, int n, uint s)
{
    float2 g = x * n, i = floor(g);
    float f1 = 9.0, f2 = 9.0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx)
        {
            int2 c = int2(i) + int2(dx, dy);
            float d = length(float2(c) + PatternRand(c, n, s) - g);
            f2 = d < f1 ? f1 : min(f2, d);
            f1 = min(f1, d);
        }
    }
    return f2 - f1;
}

[numthreads(8, 8, 1)]
void CSPattern(uint3 id : SV_DispatchThreadID)
{
    float2 x = (float2(id.xy) + 0.5) / OCEAN_N;
    float2 w = x + 0.08 * (float2(PatternValue(x, 5, 4u), PatternValue(x, 5, 5u)) - 0.5);
    float lace = 1.0 - smoothstep(0.0, 0.3, PatternEdge(w, 8, 1u));
    float bubbles = 1.0 - smoothstep(0.0, 0.4, PatternEdge(w, 20, 2u));
    float patch = PatternValue(x, 4, 3u);
    uPattern[uint3(id.xy, 2 * OCEAN_LAYERS)] = float4(0.45 * lace + 0.3 * bubbles + 0.25 * patch, 0, 0, 0);
}

#endif

// ---------------------------------------------------------------------------------------------------------------
#ifdef PASS_REDUCE

// The field's mips (replaces the hardware box mips): each texel of mip k from the 2 × 2 of mip k - 1. Layer slices (c < 4): the mean slope and height, and the slope variance (LEAN, Olano & Baker 2010) as the mean
// of (the children's variance + their slope²) minus the mean slope², never below 0: what the mip averaged away, kept
// exactly (no E[s²] - E[s]² of filtered values at read time). Shift slices (4 + c): the plain mean.
Texture2DArray<float4>   tFine   : register(t0);   // mip k - 1 alone (all slices)
RWTexture2DArray<float4> uCoarse : register(u0);   // mip k (all slices)

[numthreads(8, 8, 1)]
void CSReduce(uint3 id : SV_DispatchThreadID)
{
    uint w, h, n;
    uCoarse.GetDimensions(w, h, n);
    if (id.x >= w || id.y >= h)
        return;
    int2 p = int2(id.xy) * 2;
    float4 a = tFine.Load(int4(p, id.z, 0));
    float4 b = tFine.Load(int4(p + int2(1, 0), id.z, 0));
    float4 c = tFine.Load(int4(p + int2(0, 1), id.z, 0));
    float4 d = tFine.Load(int4(p + int2(1, 1), id.z, 0));
    float4 m = (a + b + c + d) * 0.25;
    if (id.z < OCEAN_LAYERS)
    {
        float second = (a.w + dot(a.xy, a.xy) + b.w + dot(b.xy, b.xy) + c.w + dot(c.xy, c.xy) + d.w + dot(d.xy, d.xy)) * 0.25;
        m.w = max(second - dot(m.xy, m.xy), 0.0);
    }
    uCoarse[id] = m;
}

#endif
