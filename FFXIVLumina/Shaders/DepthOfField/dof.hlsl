// Lumina depth of field: a thin-lens circle of confusion and a half-resolution scatter-as-gather bokeh with separate
// near and far fields (the published scheme of Jimenez 2014, SIGGRAPH Advances in Real-Time Rendering course, and
// Sousa 2013, SIGGRAPH Advances in Real-Time Rendering course; written here from those descriptions).
//
// CoC (signed, render pixels; negative = in front of the focus plane):
//   coc(z) = Scale · (1/s − 1/z),  Scale = (H·P22/2) · (f²/N) · s/(s − f),  f = 0.012 m · P22
// i.e. a 24 mm high sensor whose focal length follows the game's vertical field of view (P22 = 1/tan(fovY/2)), so
// zooming in lengthens the lens as on a real camera. DepthOfFieldFeature picks s and N (the game's focus values while
// its own DoF runs, else autofocus on the GPose target / local player) and sends Scale and 1/s.
//
// Passes (compute, 8×8 groups):
//   1 prep: 2×2 full-res pixels → one half-res texel (colour, CoC in half-res pixels); per 16×16 half-res tile the
//     largest near and far CoC.
//   2 neighbour: largest near / far CoC of the 3×3 tiles around (the longest blur reaches one tile).
//   3 gather: 49 taps on 3 rings (8/16/24) scaled to the neighbourhood's largest CoC, rotated per pixel. Far field:
//     samples behind the focus whose blur reaches this texel, limited by this texel's own blur (sharp things do not
//     smear into the background). Near field: samples in front of the focus whose blur reaches this texel, weighted
//     by the area they spread over, which gives the coverage with which the foreground covers what is behind it.
//   4 composite (full res, a full-screen draw blended into the image: ONE, INV_SRC_ALPHA, rgb only): sharp → far by
//     this pixel's CoC, then near over it by its coverage; pixels with nothing to change are discarded.
// Early-out (GPU-driven, no readback): 5 reset, 6 reduce (nearest and farthest depth of the frame), 7 args. When the
// largest CoC those depths give is under 1 render px, where the composite would return the sharp pixel unchanged,
// 7 writes zero groups / zero vertices into the indirect arguments of passes 1–4, so none of them runs.

// ## Lens
// DOF_FNUMBER_SCALE: multiplies the f-number (the game's own while its DoF runs, else f/1.4): lower = shallower focus
#define DOF_FNUMBER_SCALE 1.0 // [0.05, 8] Aperture scale | Reduces blur outside the focus distance.
// ## Debug
// DOF_DEBUG: 1 CoC (red near, blue far, green in focus); 2 DoF depth nearer than the main depth +0x70 (red); 3 stencil: red = DoF depth's, green = +0x70's, blue = DoF depth nearer
#define DOF_DEBUG 0 // [0, 3] Debug view | 0 Off; 1 Blur amount: Red is blurred in front, blue behind, green is in focus.; 2 Depth mismatch: Red where the blur's depth is nearer than the scene's.; 3 Depth sources: Compares the two depths the blur reads.

#define PASS_PREP 1
#define PASS_NEIGHBOR 2
#define PASS_GATHER 3
#define PASS_COMPOSITE 4
#define PASS_RESET 5
#define PASS_REDUCE 6
#define PASS_ARGS 7

// indirect arguments buffer (uints): 0..2 prep, 3..5 neighbour, 6..8 gather (groups), 9..12 composite draw,
// 13 nearest depth (largest reverse-Z bits), 14 farthest depth (smallest bits)
#define ARG_DEPTH_MAX 13
#define ARG_DEPTH_MIN 14

static const int TILE = 16;   // half-res texels per tile side; the largest CoC (half-res) must not exceed it
static const float PI = 3.14159265;

cbuffer DofFrame : register(b0)
{
    float4 g_InvProjZ;   // columns 2 and 3 of inverse(Projection): view z and w of float4(ndc, depth, 1)
    float4 g_InvProjW;
    float4 g_Lens;       // x: Scale (render px · m); y: 1/s (1/m); z: largest CoC (render px); w: frame index (noise)
    uint4 g_Size;        // xy: render size; zw: half-res size
    uint4 g_Tiles;       // xy: tile count
};

float LinearDepth(float2 uv, float depth)
{
    float4 p = float4(uv.x * 2 - 1, 1 - uv.y * 2, depth, 1);
    float w = dot(p, g_InvProjW);
    return abs(w) > 1e-9 ? abs(dot(p, g_InvProjZ) / w) : 1e9;
}

// signed CoC in render pixels; reverse Z, depth 0 = sky (infinitely far)
float Coc(float2 uv, float depth)
{
    float invZ = depth > 0 ? 1.0 / max(LinearDepth(uv, depth), 0.01) : 0.0;
    float coc = g_Lens.x / max(DOF_FNUMBER_SCALE, 1e-3) * (g_Lens.y - invZ);
    return clamp(coc, -g_Lens.z, g_Lens.z);
}

// the depth the DoF uses at a pixel: the nearer of the DoF depth and the main depth (reverse Z: larger = nearer)
float SceneDepth(float dDof, float dMain)
{
    return max(dDof, dMain);
}

float3 Clean(float3 c)
{
    // NaN by its bits (isnan() is optimised away without /Gis); ±inf goes to the clamp
    bool3 bad = (asuint(c) & 0x7FFFFFFF) > 0x7F800000;
    return any(bad) ? 0 : min(max(c, 0), 60000.0);
}

#if DOF_PASS == PASS_PREP

Texture2D<float4> tImage : register(t0);
Texture2D<float> tDepth : register(t1);       // the DoF depth (slot dependent: +0xE8 or +0x88)
Texture2D<float> tDepthMain : register(t2);   // +0x70
RWTexture2D<float4> uPrep : register(u0);      // rgb, CoC in half-res px
RWTexture2D<float2> uTile : register(u1);      // largest near CoC, largest far CoC (half-res px, ≥ 0)

groupshared float2 gsMax[64];

[numthreads(8, 8, 1)]
void CSPrep(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex)
{
    float2 best = 0;
    int2 size = int2(g_Size.xy);
    [unroll]
    for (int y = 0; y < TILE / 8; y++)
    {
        [unroll]
        for (int x = 0; x < TILE / 8; x++)
        {
            int2 hp = int2(gid.xy) * TILE + int2(gtid.xy) + int2(x, y) * 8;
            if (any(hp >= int2(g_Size.zw)))
                continue;
            float3 sum = 0;
            float cocSum = 0, cocMin = 1e9;
            [unroll]
            for (int i = 0; i < 4; i++)
            {
                int2 fp = min(hp * 2 + int2(i & 1, i >> 1), size - 1);
                float2 uv = (float2(fp) + 0.5) / float2(size);
                float d = SceneDepth(tDepth.Load(int3(fp, 0)), tDepthMain.Load(int3(fp, 0)));
                float coc = Coc(uv, d);
                sum += Clean(tImage.Load(int3(fp, 0)).rgb);
                cocSum += coc;
                cocMin = min(cocMin, coc);
            }
            // a foreground edge in the 2×2 keeps its blur (it spreads over what is behind it)
            float coc = (cocMin < -1.0 ? cocMin : cocSum * 0.25) * 0.5;
            uPrep[hp] = float4(sum * 0.25, coc);
            best = max(best, float2(-coc, coc));
        }
    }
    gsMax[gi] = best;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint s = 32; s > 0; s >>= 1)
    {
        if (gi < s)
            gsMax[gi] = max(gsMax[gi], gsMax[gi + s]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0)
        uTile[gid.xy] = gsMax[0];
}

#elif DOF_PASS == PASS_NEIGHBOR

Texture2D<float2> tTile : register(t0);
RWTexture2D<float2> uNeighbor : register(u0);

[numthreads(8, 8, 1)]
void CSNeighbor(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= g_Tiles.xy))
        return;
    float2 best = 0;
    for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++)
        {
            int2 t = int2(id.xy) + int2(dx, dy);
            if (all(t >= 0) && all(t < int2(g_Tiles.xy)))
                best = max(best, tTile.Load(int3(t, 0)));
        }
    uNeighbor[id.xy] = best;
}

#elif DOF_PASS == PASS_GATHER

Texture2D<float4> tPrep : register(t0);
Texture2D<float2> tNeighbor : register(t1);
RWTexture2D<float4> uFar : register(u0);    // rgb far field
RWTexture2D<float4> uNear : register(u1);   // rgb near field, a coverage

float Ign(float2 p)
{
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

[numthreads(8, 8, 1)]
void CSGather(uint3 id : SV_DispatchThreadID)
{
    int2 hp = int2(id.xy);
    int2 halfSize = int2(g_Size.zw);
    if (any(hp >= halfSize))
        return;
    float4 center = tPrep.Load(int3(hp, 0));
    float2 nm = tNeighbor.Load(int3(uint2(hp) / TILE, 0));
    float radius = max(max(nm.x, nm.y), abs(center.a));
    if (radius < 0.5)
    {
        uFar[hp] = float4(center.rgb, 1);
        uNear[hp] = 0;
        return;
    }
    float centerFar = max(center.a, 0);
    float3 farSum = center.rgb;
    float farW = 1;
    float3 nearSum = 0;
    float nearW = 0;
    float r2 = radius * radius;
    if (center.a < 0)
    {
        float c = -center.a;
        float w = smoothstep(0.5, 1.5, c) * r2 / max(c * c, 1);
        nearSum += w * center.rgb;
        nearW += w;
    }
    float angle0 = Ign(float2(hp) + 5.588238 * g_Lens.w) * 2 * PI;
    [unroll]
    for (int ring = 1; ring <= 3; ring++)
    {
        int count = ring * 8;
        float d = radius * ring / 3.0;
        [loop]
        for (int i = 0; i < count; i++)
        {
            float a = angle0 + (i + 0.5 * ring) * (2 * PI / count);
            int2 sp = clamp(int2(floor(float2(hp) + 0.5 + d * float2(cos(a), sin(a)))), 0, halfSize - 1);
            float4 s = tPrep.Load(int3(sp, 0));
            if (s.a > 0)
            {
                float w = saturate(min(s.a, centerFar) - d + 1);
                farSum += w * s.rgb;
                farW += w;
            }
            else
            {
                float c = -s.a;
                float w = saturate(c - d + 1) * smoothstep(0.5, 1.5, c) * r2 / max(c * c, 1);
                nearSum += w * s.rgb;
                nearW += w;
            }
        }
    }
    uFar[hp] = float4(farSum / farW, 1);
    uNear[hp] = float4(nearW > 1e-4 ? nearSum / nearW : 0, saturate(nearW / 49.0));
}

#elif DOF_PASS == PASS_COMPOSITE

Texture2D<float> tDepth : register(t0);
Texture2D<float> tDepthMain : register(t1);
Texture2D<float4> tFar : register(t2);
Texture2D<float4> tNear : register(t3);
Texture2D<uint2> tStencil : register(t4);       // stencil (.g) of the DoF depth (debug 3)
Texture2D<uint2> tStencilMain : register(t5);   // stencil (.g) of +0x70 (debug 3)
SamplerState sLinear : register(s0);

// a 4-tap tent around the half-res position (smooths the gather's sampling noise)
float4 Tent(Texture2D<float4> t, float2 pos, float2 texSize, float2 hi)
{
    float4 sum = 0;
    [unroll]
    for (int i = 0; i < 4; i++)
    {
        float2 o = float2((i & 1) ? 0.5 : -0.5, (i >> 1) ? 0.5 : -0.5);
        sum += t.SampleLevel(sLinear, clamp(pos + o, 0.5, hi) / texSize, 0);
    }
    return sum * 0.25;
}

// a triangle covering the viewport (render size)
float4 VSComposite(uint id : SV_VertexID) : SV_Position
{
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}

// premultiplied over the image: rgb = what replaces it, a = how much of the sharp pixel goes
float4 PSComposite(float4 position : SV_Position) : SV_Target0
{
    int2 px = int2(position.xy);
    float2 uv = (float2(px) + 0.5) / float2(g_Size.xy);
    float dDof = tDepth.Load(int3(px, 0));
    float dMain = tDepthMain.Load(int3(px, 0));
    float coc = Coc(uv, SceneDepth(dDof, dMain));
    if (DOF_DEBUG == 1)
    {
        float m = saturate(abs(coc) / max(g_Lens.z, 1));
        return float4(coc < 0 ? m : 0, abs(coc) < 1 ? 0.5 : 0, coc > 0 ? m : 0, 1);
    }
    else if (DOF_DEBUG == 2)
    {
        float zD = LinearDepth(uv, dDof), zM = LinearDepth(uv, dMain);
        float nearer = dDof > dMain ? saturate((zM - zD) / max(zM, 0.01) * 4) : 0;
        return float4(nearer, (dDof > dMain ? 0 : 0.25) * saturate(log2(1 + zM) / 10), 0, 1);
    }
    else if (DOF_DEBUG == 3)
    {
        return float4(tStencil.Load(int3(px, 0)).g / 255.0, tStencilMain.Load(int3(px, 0)).g / 255.0, dDof > dMain ? 1 : 0, 1);
    }
    float2 texSize;
    tFar.GetDimensions(texSize.x, texSize.y);
    float2 hi = float2(g_Size.zw) - 0.5;
    float2 pos = (float2(px) + 0.5) * 0.5;
    float4 nearF = Tent(tNear, pos, texSize, hi);
    float farBlend = saturate((coc - 1.0) * 0.5);
    float keep = (1 - farBlend) * (1 - nearF.a);
    if (keep > 0.999)
        discard;
    float3 color = nearF.rgb * nearF.a;
    if (farBlend > 0)
        color += Tent(tFar, pos, texSize, hi).rgb * farBlend * (1 - nearF.a);
    return float4(color, 1 - keep);
}

#elif DOF_PASS == PASS_RESET

RWByteAddressBuffer uArgs : register(u0);

[numthreads(1, 1, 1)]
void CSReset()
{
    uArgs.Store2(ARG_DEPTH_MAX * 4, uint2(0, 0xFFFFFFFF));
}

#elif DOF_PASS == PASS_REDUCE

Texture2D<float> tDepth : register(t0);
Texture2D<float> tDepthMain : register(t1);
RWByteAddressBuffer uArgs : register(u0);

groupshared uint gsMax, gsMin;

// a group per 32×32 render pixels, 2×2 per thread; depths in [0, 1] compare as their bits
[numthreads(16, 16, 1)]
void CSReduce(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex)
{
    if (gi == 0)
    {
        gsMax = 0;
        gsMin = 0xFFFFFFFF;
    }
    GroupMemoryBarrierWithGroupSync();
    uint hi = 0, lo = 0xFFFFFFFF;
    [unroll]
    for (int i = 0; i < 4; i++)
    {
        int2 px = int2(gid.xy) * 32 + int2(gtid.xy) * 2 + int2(i & 1, i >> 1);
        if (any(px >= int2(g_Size.xy)))
            continue;
        // the DoF depth alone: +0xE8 is never farther than +0x70 (transparency probe, verified in game), so it equals
        // SceneDepth there at half the bandwidth (+0x88 at the game slot is a copy of +0x70)
        uint d = asuint(saturate(tDepth.Load(int3(px, 0))));
        hi = max(hi, d);
        lo = min(lo, d);
    }
    InterlockedMax(gsMax, hi);
    InterlockedMin(gsMin, lo);
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0)
    {
        uint unused;
        uArgs.InterlockedMax(ARG_DEPTH_MAX * 4, gsMax, unused);
        uArgs.InterlockedMin(ARG_DEPTH_MIN * 4, gsMin, unused);
    }
}

#elif DOF_PASS == PASS_ARGS

RWByteAddressBuffer uArgs : register(u0);

[numthreads(1, 1, 1)]
void CSArgs()
{
    uint2 bits = uArgs.Load2(ARG_DEPTH_MAX * 4);
    float dNear = asfloat(bits.x), dFar = bits.y == 0xFFFFFFFF ? 0 : asfloat(bits.y);
    // CoC is monotonic in depth: the largest on each side is at the nearest and the farthest depth
    float largest = max(abs(Coc(0.5, dNear)), abs(Coc(0.5, dFar)));
    bool run = largest >= 1.0 || DOF_DEBUG != 0;
    uint3 tiles = run ? uint3(g_Tiles.xy, 1) : uint3(0, 1, 1);
    uint3 neighbor = run ? uint3((g_Tiles.xy + 7) / 8, 1) : uint3(0, 1, 1);
    uint3 gather = run ? uint3((g_Size.zw + 7) / 8, 1) : uint3(0, 1, 1);
    uArgs.Store3(0, tiles);
    uArgs.Store3(12, neighbor);
    uArgs.Store3(24, gather);
    uArgs.Store4(36, uint4(run ? 3 : 0, 1, 0, 0));
    uArgs.Store(60, asuint(largest)); // 15: the frame's largest CoC (render px), for debugging
}

#endif
