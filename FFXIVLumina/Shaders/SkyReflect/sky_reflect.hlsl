// FFXIV Lumina, Sky reflections: the game's reflection cube array (g_SamplerReflectionArray, EnvScene+0x8D0: one
// 256² cube of 8 mips per EnvLocation, baked .tex copied in by CopyEnvLocation.shcd) with the live sky put into the sky
// directions (bake alpha 0) of every slice, so Fresnel surfaces reflect the sky's colour and brightness instead of the
// probe's ambient light; a bake without sky (interiors) comes out unchanged. Features/SkyReflect/SkyReflectFeature.cs swaps the array's SRV for ours (RGBA16F, same
// shape) and runs this at stage 9 order 0x40318 (after the env cube and the sky map); the game reads ours from the next
// frame's composite on.
//
// How the game reads a texel (bg_composite/ps0; character/ps10 alike) [disassembly]: R the reflected direction (view),
//   c   = tex.rgb² / (tex.a + 1e-4) · scale + offset                          (scale, offset, mode = record o+9.xyz)
//   P   = sat(SH · R) · o+7.w   (the record's probe SH),  Sk = sat(skySH · R) · [0].y
//   sh  = lerp(Sk, P, min(luma(Sk) / (luma(P) + 0.001), 0.5))
//   env = lerp(3π/4 · w · lerp(sh, P · c, tex.a), lerp(sh, c, tex.a), mode)  (w a per-pixel factor)
// The baked cubes hold geometry with a = 1 and the sky as a = 0, rgb = 0 [decoded from the zone's evl*.tex: whole
// upper hemispheres at a = 0, interiors a = 1 everywhere], so where the bake saw sky the game shows its ambient SH (sh).
//
// Both write one cube (6 layers) of a scratch texture, which the feature then copies into ours (ours may be bound as an
// SRV anywhere when this runs: a UAV of it would make D3D11 unbind that SRV).
// CSCopy: one cube of the game's array, one mip, texel for texel.
// CSCount: per cube, its sky texels at mip 3 (debug: the sky share).
// CSLive: one mip of one slice (Slice, with its record's constants). Per texel direction d, over a GGX lobe of the mip's roughness (one sample at mip 0):
//   sky share  s = (1 − baked a) × (while the water holds the env cube: it saw nothing there either)
//   S = ∫ s · sky radiance (the sky map, linear),  Sa = ∫ s
// written with a = 1 and c' such that env equals the bake's geometry, plus the live sky where s, plus the game's own
// SH for the rest of the bake's sky:
//   c' = a·c + S / D + max(1 − a − Sa, 0) · sh · E / D,   D = lerp(3π/4 · P, 1, mode),  E = lerp(3π/4, 1, mode)
// (in mode 0 w cancels from the last term; the sky term comes out as w · S, as the geometry's w · …). Where no sky
// applies (Sa ≈ 0), the scale is ≈ 0 or the probe SH is about 0 (D < DENOM_MIN, mode < 1: no division toward
// infinity), or c' would fall below the offset (a = 1 cannot hold it), the baked texel is written unchanged.

#define PROBE_CAPTURE 1
#include "../Water/EnvProbe/probe.hlsli"

// ## Debug
// SKYREFLECT_DEBUG: CSLive writes it here into the live slices.
// - Reflections show it from the next frame on, as the round robin reaches each mip.
// - To show colour X in the reflection, it writes c = X / D (see above).
#define SKYREFLECT_DEBUG 0 // [0, 2] Debug view | 0 Off; 1 Live sky only: Reflections show only the live sky, everything else dark.; 2 Sky share: Reflections show red where they take the live sky.

#define DENOM_MIN   0.02    // smallest D (per channel) the sky is divided by; below it the texel stays baked
#define SKY_MIN     0.001   // smallest sky share written (else the texel stays baked)
#define SKY_W       128.0   // the sky map (Shaders/Sky/sky_map.hlsl): longitude × elevation of the upper hemisphere
#define SKY_H       64.0
#define SKY_MIPS    6.0
#define ARRAY_SIZE  256.0   // the reflection array's face edge (mip 0)

cbuffer Live : register(b0)
{
    uint Slice;          // CSLive: the live cube's index (record o+9.w)
    uint Mip;            // the mip written
    uint Size;           // its edge in texels
    uint Samples;        // CSLive: lobe samples (1: d itself)
    uint FirstLayer;     // CSCopy: the first array layer (6 · cube)
    uint ReadyMask;      // CSLive: env cube faces that hold this place (bit per face)
    float Alpha;         // CSLive: GGX α of this mip
    uint UseProbe;       // CSLive: 1 when the env cube is bound (the water holds it), else the bake's alpha alone
    float SceneScale;    // k: the sky map stores √linear · k (g_CommonParameter[3].x)
    float RefScale;      // the live record's o+9.x, .y, .z
    float RefOffset;
    float Mode;
    float ShScale;       // o+7.w
    float SkyScale;      // [0].y
    float2 Pad1;
    float4 Sh[3];        // the live record's probe SH (view space)
    float4 SkySh[3];     // [1..3]
    float4 View[3];      // world → view rows of the frame the array was read from
};

Texture2DArray<float4> tBaked        : register(t0);   // the game's array (B8G8R8A8), as layers
TextureCubeArray<float4> tBakedCube  : register(t1);   // the same, as cubes
TextureCube<float4> tProbe           : register(t2);   // the env cube: rgb radiance, a distance (0: nothing seen)
Texture2D<float4> tSkyMap            : register(t3);   // the sky map (encoded; a = 0: not built yet)
SamplerState sLinear                 : register(s0);   // trilinear, clamped
RWTexture2DArray<float4> uOut        : register(u0);   // the scratch cube's mip Mip (6 layers), copied into ours after
RWTexture2D<uint> uCount             : register(u1);   // CSCount: per cube (x), its sky texels at COUNT_MIP

static const float PI = 3.14159265;

float Luma601(float3 c) { return dot(c, float3(0.29891, 0.58661, 0.11448)); }   // the game's

[numthreads(8, 8, 1)]
void CSCopy(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= Size))
        return;
    uOut[id] = tBaked.Load(int4(id.xy, FirstLayer + id.z, Mip));
}

#define COUNT_MIP   3       // 32² per face: 6144 texels per cube
#define COUNT_N     32

groupshared uint skyTexels;

// one group per cube (group x = cube index): texels of its 6 faces whose bake alpha says sky
[numthreads(256, 1, 1)]
void CSCount(uint3 g : SV_GroupID, uint i : SV_GroupIndex)
{
    if (i == 0)
        skyTexels = 0;
    GroupMemoryBarrierWithGroupSync();
    uint n = 0;
    for (uint k = i; k < COUNT_N * COUNT_N * 6; k += 256)
    {
        uint face = k / (COUNT_N * COUNT_N), t = k % (COUNT_N * COUNT_N);
        if (tBaked.Load(int4(t % COUNT_N, t / COUNT_N, g.x * 6 + face, COUNT_MIP)).a < 0.02)
            n++;
    }
    InterlockedAdd(skyTexels, n);
    GroupMemoryBarrierWithGroupSync();
    if (i == 0)
        uCount[uint2(g.x, 0)] = skyTexels;
}

// the sky along world direction d, linear (as Shaders/Sky/sky.hlsli SkyRadiance); -1 when the map is not built
float3 Sky(float3 d, float lod)
{
    float el = asin(saturate(d.y));
    float2 uv = float2(frac(atan2(d.z, d.x) * (0.5 / PI)), 1.0 - el / (0.5 * PI));
    lod = clamp(lod, 0.0, SKY_MIPS - 1.0);
    float h = max(SKY_H * exp2(-ceil(lod)), 1.0);
    uv.y = clamp(uv.y, 0.5 / h, 1.0 - 0.5 / h);
    float4 m = tSkyMap.SampleLevel(sLinear, uv, lod);
    if (m.a < 0.5)
        return -1.0;
    float3 v = m.rgb / SceneScale;
    return v * v;
}

// the share of the four env-cube texels around d that saw nothing (0 where its face does not hold this place); 1 without
// the env cube (the bake's alpha alone decides)
float Nothing(float3 d)
{
    if (UseProbe == 0)
        return 1.0;
    if (((ReadyMask >> ProbeDirFace(d)) & 1) == 0)
        return 0.0;
    float4 a = tProbe.GatherAlpha(sLinear, d);
    return dot(a == 0.0 ? 1.0 : 0.0, 0.25);
}

// Hammersley point i of n
float2 Hammersley(uint i, uint n)
{
    return float2((i + 0.5) / n, reversebits(i) * 2.3283064365386963e-10);
}

[numthreads(8, 8, 1)]
void CSLive(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= Size))
        return;
    uint face = id.z;
    uint3 texel = uint3(id.xy, face);
    float4 b = tBaked.Load(int4(id.xy, Slice * 6 + face, Mip));
    float3 d = ProbeFaceDir(face, (id.xy + 0.5) / Size * 2.0 - 1.0);

    float3 S = 0;
    float Sa = 0;
    bool sky = true;
    if (Samples <= 1)
    {
        float3 L = Sky(d, 0);
        sky = L.x >= 0;
        float s = (1.0 - b.a) * Nothing(d);
        S = s * max(L, 0);
        Sa = s;
    }
    else
    {
        // GGX lobe around d (N = V = d, split-sum prefiltering) with filtered importance sampling (Křivánek and Colbert
        // 2008): each sample reads the sources at the mip its solid angle covers
        float3 up = abs(d.y) < 0.999 ? float3(0, 1, 0) : float3(1, 0, 0);
        float3 tx = normalize(cross(up, d));
        float3 ty = cross(d, tx);
        float a2 = Alpha * Alpha;
        float texelBaked = 4.0 * PI / (6.0 * ARRAY_SIZE * ARRAY_SIZE);
        float texelSky = (2.0 * PI / SKY_W) * (0.5 * PI / SKY_H);
        float total = 0;
        [loop]
        for (uint i = 0; i < Samples; ++i)
        {
            float2 xi = Hammersley(i, Samples);
            float phi = 2.0 * PI * xi.x;
            float cosT = sqrt((1.0 - xi.y) / (1.0 + (a2 - 1.0) * xi.y));
            float sinT = sqrt(1.0 - cosT * cosT);
            float3 h = tx * (sinT * cos(phi)) + ty * (sinT * sin(phi)) + d * cosT;
            float3 l = 2.0 * dot(d, h) * h - d;
            float nl = dot(d, l);
            if (nl <= 0.0)
                continue;
            float q = cosT * cosT * (a2 - 1.0) + 1.0;
            float pdf = a2 / (PI * q * q) * 0.25;
            float omega = 1.0 / (Samples * pdf + 1e-6);
            float3 L = Sky(l, 0.5 * log2(omega / texelSky));
            sky = sky && L.x >= 0;
            float ab = tBakedCube.SampleLevel(sLinear, float4(l, Slice), clamp(0.5 * log2(omega / texelBaked), 0.0, 7.0)).a;
            float s = (1.0 - ab) * Nothing(l);
            S += nl * s * max(L, 0);
            Sa += nl * s;
            total += nl;
        }
        S /= max(total, 1e-6);
        Sa /= max(total, 1e-6);
    }

    float3 Rv = float3(dot(View[0].xyz, d), dot(View[1].xyz, d), dot(View[2].xyz, d));
    float4 R1 = float4(Rv, 1.0);
    float3 P = saturate(float3(dot(R1, Sh[0]), dot(R1, Sh[1]), dot(R1, Sh[2]))) * ShScale;
    float3 D = lerp(2.356194 * P, 1.0, Mode);
    if (!sky || Sa < SKY_MIN || RefScale < 1e-3 || (Mode < 1.0 && min(D.x, min(D.y, D.z)) < DENOM_MIN))
    {
        uOut[texel] = SKYREFLECT_DEBUG != 0 ? float4(0.0, 0.0, 0.0, 1.0) : b;   // debug: dark, c is just the offset
        return;
    }
    float3 Sk = saturate(float3(dot(R1, SkySh[0]), dot(R1, SkySh[1]), dot(R1, SkySh[2]))) * SkyScale;
    float3 sh = lerp(Sk, P, min(Luma601(Sk) / (Luma601(P) + 0.001), 0.5));
    float E = lerp(2.356194, 1.0, Mode);
    float3 cb = b.rgb * b.rgb / (b.a + 1e-4) * RefScale + RefOffset;
    float3 c = b.a * cb + S / D + max(1.0 - b.a - Sa, 0.0) * sh * E / D;
    if (SKYREFLECT_DEBUG != 0)
        c = max((SKYREFLECT_DEBUG == 1 ? S : float3(Sa, 0.0, 0.0)) / D, RefOffset);
    if (any(c < RefOffset))
    {
        uOut[texel] = b;   // below the offset: not representable with a = 1
        return;
    }
    float3 dec = (c - RefOffset) / RefScale;
    uOut[texel] = float4(sqrt(dec * (1.0 + 1e-4)), 1.0);
}
