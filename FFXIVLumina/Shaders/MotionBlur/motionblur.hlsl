// Lumina motion blur: the tile / neighbour-max reconstruction filter of Jimenez 2014 (SIGGRAPH Advances in Real-Time
// Rendering course), with the camera / object split done with the game's own matrices.
//
// Velocity. The game's velocity target (RTM+0x650, R16G16F, written by ScreenSpaceVelocity at C/3/0) holds the whole
// screen motion, (previous UV - current UV) * RTM+0x728, without jitter: characters write prevUV - curUV + jitterDeltaUV
// into G3.rg; static BG writes a sentinel there and the compute fills in the reprojection of its depth. Multiplying by
// g_VelocityUnscale (1 / RTM+0x728) recovers exact prevUV - curUV at any render scale.
// Camera motion = this pixel's depth reprojected from this frame's clip space into the previous frame's
// (ClipToPrevClip = inverse(ViewProj) * PrevViewProj, built by MotionBlurFeature from the camera), un-jittered by the
// jitter delta exactly as the game's own velocity is.
// Moving objects: G3.r (RTM+0x38) is the 65504 sentinel on static BG (GetVelocityStatic) and real motion on characters,
// mounts, movable props and wind-animated plants; sky (depth 0) is static too. Of those pixels, the ones whose screen
// motion differs from the camera reprojection by more than about a pixel per frame count as moving (a soft ramp): an
// idle NPC or swaying grass then goes with the static world, the character the camera follows and its limbs do not.
// Modes (all screen space, relative to the camera):
//   both    = the velocity buffer everywhere.
//   objects = the velocity buffer on moving objects, nothing on the static world. A character the camera follows only
//             blurs where it moves on screen (limbs), not along its run.
//   camera  = the camera reprojection on the static world; on moving objects the shorter of their screen motion and
//             the camera reprojection, so the camera's motion blurs them only as far as it moves them on screen: an
//             idle NPC blurs with the world when the camera turns, the character the camera follows stays sharp.
//
// Where: at C/3/4, right after the velocity pass, with the depth copy RTM+0x88 (opaque depth, the same surface the
// velocity describes): tile max, neighbour max and the tile lists, then the packed per-pixel data of the listed tiles
// in display-resolution tile coordinates; at 0xCE000001, on RTM+0x4E0 (UiComposite) after tone mapping and upscaling
// (FSR / DLSS) and before UI draws: the blur of the listed tiles and their copy back. Running after temporal upscaling
// keeps the upscaler's inputs sharp and prevents directional motion blur from poisoning temporal history.
// Work scales with the moving area: tiles whose neighbour max is under half a pixel are neither packed, blurred nor
// copied (indirect dispatches and an indirect draw with counts from the GPU), so a still view costs the tile max only.
//
//   1. tile max (a group per TILE×TILE tile): per pixel the blur vector of the chosen mode (radius in pixels, clamped
//      to TILE); the longest vector of the tile. In "both" mode only the velocity is read. A tile whose longest vector
//      is half a pixel or more then packs its own pixels (blur vector, linear depth, moving weight).
//   2. neighbour max: the longest vector of the 3×3 tiles around (diagonal tiles only when their blur runs along the
//      diagonal, so it can reach this tile). Tiles with a neighbour max of half a pixel or more are listed for the
//      blur; still tiles within 2 tiles of a moving one are listed for packing (the blur of a listed tile reads the
//      3×3 tiles around it; the moving ones were packed in pass 1). Then the indirect arguments.
//   3. pack (listed still tiles): blur vector, linear depth and moving weight per pixel.
//   4. blur (listed tiles) into Lumina's own texture, then a full-screen draw (only when a tile is listed) copies the
//      listed tiles back over the image and discards the rest.
//   Blur: the filter's sampling along the neighbour max: mirrored sample pairs, depth and spread comparison, 2×2
//      dither. Each blur counts by its length along the sampling direction. A pixel moving across the neighbour max
//      (beside a spinning wheel, whose tile max is the rim's motion) takes half its pairs along its own motion (its
//      own blur) and half along the neighbour max, nearer pixels only (the fast object's smear over it); sampled along
//      the neighbour max alone, it would be blurred by its own length in the wheel's direction, in tile-shaped blocks.
//      Colour taps are bilinear at the exact offset, depth and velocity come from the nearest pixel, and the resolve
//      is sum / n + (1 − weight / n) · centre. Offsets and spreads are both compared in sample units, depths as
//      linear depth, blur vectors in pixels (isotropic, the same at any resolution), tiles are TILE render pixels
//      square, and the diagonal neighbour test is symmetric (the blur runs both ways).

// ## Look
// MB_SHUTTER: exposure as a share of the frame time (0.5 = 180° shutter)
#define MB_SHUTTER 0.5 // [0, 2] Blur length | Changes the length of the motion blur.
// MB_SAMPLES: samples per pixel along the blur (an even count)
#define MB_SAMPLES 8.0 // [4, 32] Blur samples | Smooths the blur along moving edges.
// ## Debug
// MB_DEBUG: 1 blur vector of the chosen mode (black = no motion); 2 neighbour-max tiles; 3 moving objects (white); 4 own blur across the neighbour max (red, 8 px = full)
#define MB_DEBUG 0 // [0, 4] Debug view | 0 Off; 1 Blur direction: Shows how each pixel is smeared.; 2 Blur tiles: Shows the largest blur in each tile.; 3 Moving objects: Moving objects show white.; 4 Own blur: Red where a pixel's own blur is large.

// Tile size in display pixels = the longest blur radius (neighbour max reaches one tile). MotionBlurFeature.Tile matches.
static const int TILE = 40;
static const float MAX_DEPTH = 60000.0;     // RGBA16F; sky depth is infinite
static const float SOFT_Z_RELATIVE = 0.02;  // depth comparison softness, share of the centre's depth (+ 5 cm)
static const float MOVING_PIXELS = 1.0;     // screen motion beyond the camera's, per frame, that marks a moving object
static const float PARALLEL = 0.9;          // cos 25°: a pixel moving within this of the neighbour max blurs along it

// MB_PASS is defined by MotionBlurFeature per compiled entry point.
#define PASS_RESET 1
#define PASS_TILEMAX 2
#define PASS_NEIGHBOR 3
#define PASS_ARGS 4
#define PASS_PACK 5
#define PASS_BLUR 6
#define PASS_COPY 7

cbuffer MotionBlurFrame : register(b0)
{
    float4 g_ClipToPrev0;  // columns of ClipToPrevClip (row vector: prevClip = float4(ndc, depth, 1) · M)
    float4 g_ClipToPrev1;
    float4 g_ClipToPrev2;
    float4 g_ClipToPrev3;
    float4 g_InvProjZ;     // columns 2 and 3 of inverse(Projection): view z and w of float4(ndc, depth, 1)
    float4 g_InvProjW;
    float4 g_Jitter;       // xy: (jitter − previous jitter) in UV, as g_CameraParameter[58].zw; zw: this frame's jitter in UV
    uint4 g_Size;             // xy: display size; z: mode (0 both, 1 camera, 2 objects); w: 1 when tColor is already linear HDR
    uint4 g_Tiles;            // xy: tile count; z: capacity of each tile list
    uint4 g_RenderSize;       // xy: active render size (RTM+0x428)
    float4 g_VelocityUnscale; // xy: 1 / RTM+0x728 (undoes ScreenSpaceVelocity's prev Actual/Allocated scale)
};

// The arguments buffer (MotionBlurFeature: 16 uints, raw, DRAWINDIRECT_ARGS): pack dispatch (listed tiles, 25 groups
// of 8×8 per tile, 1), blur dispatch (the same), the copy draw (3 vertices, 0 or 1 instance, 0, 0), then the two
// list counters. The tile lists (raw, 2 × capacity uints): x | y << 16, pack list first, blur list after it.
static const uint ARG_PACK = 0, ARG_BLUR = 12, ARG_DRAW = 24, ARG_PACK_COUNT = 40, ARG_BLUR_COUNT = 44;
static const uint GROUPS_PER_TILE = (TILE / 8) * (TILE / 8);
static const float LISTED = 0.25;   // squared half pixel: a blur vector at least this long lists its tile

float3 Viz(float2 v)
{
    float l = length(v);
    if (l < 0.01)
        return 0;
    float2 d = v / l;
    return saturate(sqrt(l / TILE)) * float3(0.5 + 0.5 * d.x, 0.5 + 0.5 * d.y, 0.5 - 0.5 * d.x);
}

// The pixel of a listed tile's group: group (i, j) is the j-th 8×8 block of tile i of the list.
uint2 ListedPixel(uint tile, uint block, uint2 thread)
{
    uint2 t = uint2(tile & 0xFFFF, tile >> 16);
    return t * TILE + uint2(block % (TILE / 8), block / (TILE / 8)) * 8 + thread;
}

#if MB_PASS == PASS_TILEMAX || MB_PASS == PASS_PACK

Texture2D<float2> tVelocity : register(t0);  // RTM+0x650: previous UV − current UV, no jitter
Texture2D<float> tDepth : register(t1);      // RTM+0x88: opaque depth, reverse Z
Texture2D<float4> tG3 : register(t2);        // RTM+0x38: .r = 65504 on static BG, real motion on moving objects

// previous UV − current UV of a static point at this depth
float2 CameraMotion(float2 uv, float depth)
{
    float4 p = float4(uv.x * 2 - 1, 1 - uv.y * 2, depth, 1);
    float4 c = float4(dot(p, g_ClipToPrev0), dot(p, g_ClipToPrev1), dot(p, g_ClipToPrev2), dot(p, g_ClipToPrev3));
    if (c.w <= 1e-6)
        return 0; // behind the previous camera
    float2 prevUv = float2(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
    return prevUv - uv + g_Jitter.xy;
}

// Maps a display pixel to the render texel its content was drawn into, and that texel's centre UV (jittered, as the
// depth was rendered). The upscaled image is un-jittered: a point at UV u was rendered at u + jitter.
uint2 RenderPixel(uint2 px, out float2 renderUv)
{
    float2 uv = (float2(px) + 0.5) / float2(g_Size.xy) + g_Jitter.zw;
    uint2 rpx = uint2(clamp(int2(floor(uv * float2(g_RenderSize.xy))), 0, int2(g_RenderSize.xy) - 1));
    renderUv = (float2(rpx) + 0.5) / float2(g_RenderSize.xy);
    return rpx;
}

// The render texel nearest the camera in a cross around RenderPixel (reverse Z: the largest depth).
// - The image is anti-aliased by the upscaler, the depth and velocity are not: an edge pixel's colour is part
//   foreground, while its own render texel may be background.
// - Taking the nearest depth, as temporal AA does for its motion vectors, makes those pixels move with the foreground.
uint2 NearestRenderPixel(uint2 px, out float2 renderUv)
{
    uint2 rpx = RenderPixel(px, renderUv);
    int2 maxPx = int2(g_RenderSize.xy) - 1;
    static const int2 cross[4] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };
    uint2 best = rpx;
    float bestDepth = tDepth.Load(int3(rpx, 0));
    [unroll]
    for (int i = 0; i < 4; i++)
    {
        uint2 q = uint2(clamp(int2(rpx) + cross[i], 0, maxPx));
        float d = tDepth.Load(int3(q, 0));
        if (d > bestDepth)
        {
            bestDepth = d;
            best = q;
        }
    }
    renderUv = (float2(best) + 0.5) / float2(g_RenderSize.xy);
    return best;
}

// The blur radius vector (display px) of the chosen mode at render texel rpx (centre ruv); moving = the moving-object
// weight, depth = the device depth (both left 0 in "both" mode unless full is set: its vector is the velocity alone).
float2 BlurVectorAt(uint2 rpx, float2 ruv, bool full, out float moving, out float depth)
{
    float2 displaySize = float2(g_Size.xy);
    float2 renderSize = float2(g_RenderSize.xy);
    float2 raw = tVelocity.Load(int3(rpx, 0));
    float2 total = any(!(abs(raw) < 4.0)) ? 0 : raw * g_VelocityUnscale.xy;
    if (any(!(abs(total) < 4.0)))
        total = 0; // NaN, inf or a sentinel: nothing usable
    moving = 0;
    depth = 0;
    float2 v = total;
    [branch]
    if (full || g_Size.z != 0)
    {
        depth = tDepth.Load(int3(rpx, 0));
        float2 camera = CameraMotion(ruv, depth);
        if (depth > 0 && tG3.Load(int3(rpx, 0)).r < 60000.0)
            moving = smoothstep(MOVING_PIXELS * 0.5, MOVING_PIXELS * 1.5, length((total - camera) * renderSize));
        if (g_Size.z == 1)
            v = lerp(camera, dot(total, total) < dot(camera, camera) ? total : camera, moving);
        else if (g_Size.z == 2)
            v = total * moving;
    }
    v *= displaySize * (0.5 * MB_SHUTTER); // UV per frame -> radius in display pixels (the blur runs both ways)
    float l = length(v);
    return l > TILE ? v * (TILE / l) : v;
}

// The blur radius vector of display pixel px, from its own render texel (the tile max: only its length matters).
float2 BlurVector(uint2 px, bool full, out float moving, out float depth)
{
    float2 ruv;
    uint2 rpx = RenderPixel(px, ruv);
    return BlurVectorAt(rpx, ruv, full, moving, depth);
}

// The packed data of one display pixel: blur vector (display px), linear depth, moving-object weight, all from the
// nearest render texel around it.
float4 PackPixel(uint2 px)
{
    float moving, depth;
    float2 ruv;
    uint2 rpx = NearestRenderPixel(px, ruv);
    float2 v = BlurVectorAt(rpx, ruv, true, moving, depth);
    float4 p = float4(ruv.x * 2 - 1, 1 - ruv.y * 2, depth, 1);
    float w = dot(p, g_InvProjW);
    float linDepth = abs(w) > 1e-9 ? min(abs(dot(p, g_InvProjZ) / w), MAX_DEPTH) : MAX_DEPTH;
    return float4(v, linDepth, moving);
}

#endif

#if MB_PASS == PASS_RESET

RWByteAddressBuffer uArgs : register(u0);

[numthreads(1, 1, 1)]
void CSReset()
{
    uArgs.Store2(ARG_PACK_COUNT, uint2(0, 0));
}

#elif MB_PASS == PASS_TILEMAX

RWTexture2D<float2> uTileMax : register(u0);
RWTexture2D<float4> uPacked : register(u1);  // xy blur radius vector (px), z linear depth, w moving-object weight

groupshared float3 gsMax[64];

[numthreads(8, 8, 1)]
void CSTileMax(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex)
{
    float3 best = 0; // xy vector, z squared length
    [unroll]
    for (int y = 0; y < TILE / 8; y++)
    {
        [unroll]
        for (int x = 0; x < TILE / 8; x++)
        {
            uint2 px = gid.xy * TILE + gtid.xy + uint2(x, y) * 8;
            if (any(px >= g_Size.xy))
                continue;
            float moving, depth;
            float2 v = BlurVector(px, false, moving, depth);
            float l2 = dot(v, v);
            if (l2 > best.z)
                best = float3(v, l2);
        }
    }
    gsMax[gi] = best;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint s = 32; s > 0; s >>= 1)
    {
        if (gi < s && gsMax[gi + s].z > gsMax[gi].z)
            gsMax[gi] = gsMax[gi + s];
        GroupMemoryBarrierWithGroupSync();
    }
    // the reduction ends on a barrier: gsMax[0] is final for every thread
    float3 tileMax = gsMax[0];
    if (gi == 0)
        uTileMax[gid.xy] = tileMax.xy;
    // a moving tile packs its own pixels here (their velocity is still in the cache); the still tiles around moving
    // ones are packed by PASS_PACK
    [branch]
    if (tileMax.z >= LISTED || MB_DEBUG != 0)
    {
        [unroll]
        for (int y = 0; y < TILE / 8; y++)
        {
            [unroll]
            for (int x = 0; x < TILE / 8; x++)
            {
                uint2 px = gid.xy * TILE + gtid.xy + uint2(x, y) * 8;
                if (all(px < g_Size.xy))
                    uPacked[px] = PackPixel(px);
            }
        }
    }
}

#elif MB_PASS == PASS_NEIGHBOR

Texture2D<float2> tTileMax : register(t0);
RWTexture2D<float2> uNeighborMax : register(u0);
RWByteAddressBuffer uArgs : register(u1);
RWByteAddressBuffer uLists : register(u2);

void Append(uint counter, uint listStart, uint2 tile)
{
    uint index;
    uArgs.InterlockedAdd(counter, 1, index);
    uLists.Store((listStart + index) * 4, tile.x | (tile.y << 16));
}

[numthreads(8, 8, 1)]
void CSNeighbor(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= g_Tiles.xy))
        return;
    float2 best = 0;
    float bestL2 = 0;
    bool pack = false;
    float ownL2 = 0;
    for (int dy = -2; dy <= 2; dy++)
    {
        for (int dx = -2; dx <= 2; dx++)
        {
            int2 t = int2(id.xy) + int2(dx, dy);
            if (any(t < 0) || any(t >= int2(g_Tiles.xy)))
                continue;
            float2 v = tTileMax.Load(int3(t, 0));
            float l2 = dot(v, v);
            pack = pack || l2 >= LISTED;
            if (dx == 0 && dy == 0)
                ownL2 = l2;
            if (abs(dx) == 2 || abs(dy) == 2)
                continue;
            // the blur is symmetric: a diagonal tile reaches this one only along the diagonal, either way
            if (dx != 0 && dy != 0 && abs(dot(v, float2(dx, dy))) < 0.5 * sqrt(2 * l2))
                continue;
            if (l2 > bestL2)
            {
                best = v;
                bestL2 = l2;
            }
        }
    }
    uNeighborMax[id.xy] = best;
    // a moving tile (and every tile with MB_DEBUG) was packed by PASS_TILEMAX; a still one within 2 tiles of a moving
    // one is read by the blur of its neighbours and is packed here
    if (pack && ownL2 < LISTED && MB_DEBUG == 0)
        Append(ARG_PACK_COUNT, 0, id.xy);
    if (bestL2 >= LISTED || MB_DEBUG != 0)
        Append(ARG_BLUR_COUNT, g_Tiles.z, id.xy);
}

#elif MB_PASS == PASS_ARGS

RWByteAddressBuffer uArgs : register(u0);

[numthreads(1, 1, 1)]
void CSArgs()
{
    uint2 n = uArgs.Load2(ARG_PACK_COUNT);
    uArgs.Store3(ARG_PACK, uint3(n.x, GROUPS_PER_TILE, 1));
    uArgs.Store3(ARG_BLUR, uint3(n.y, GROUPS_PER_TILE, 1));
    uArgs.Store4(ARG_DRAW, uint4(3, n.y > 0 ? 1 : 0, 0, 0));
}

#elif MB_PASS == PASS_PACK

ByteAddressBuffer tLists : register(t3);
RWTexture2D<float4> uPacked : register(u0);  // xy blur radius vector (px), z linear depth, w moving-object weight

[numthreads(8, 8, 1)]
void CSPack(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint2 px = ListedPixel(tLists.Load(gid.x * 4), gid.y, gtid.xy);
    if (all(px < g_Size.xy))
        uPacked[px] = PackPixel(px);
}

#elif MB_PASS == PASS_BLUR

Texture2D<float4> tColor : register(t0);       // the post-upscale display image (RTM+0x4E0)
Texture2D<float4> tPacked : register(t1);
Texture2D<float2> tNeighborMax : register(t2);
ByteAddressBuffer tLists : register(t3);
RWTexture2D<float4> uOut : register(u0);        // copied back over the image (PASS_COPY)
SamplerState sLinear : register(s0);            // linear, clamped: colour taps at their exact offsets

// Post-upscale UiComposite is gamma-encoded sRGB LDR. Converting to linear sRGB before gathering preserves
// linear-light mixing without boosting undersampled bright glare/VFX taps into isolated dots.
float3 SrgbToLinear(float3 c)
{
    float3 lo = c / 12.92;
    float3 hi = pow(max((c + 0.055) / 1.055, 0.0), 2.4);
    return c <= 0.04045 ? lo : hi;
}

float3 LinearToSrgb(float3 c)
{
    c = max(c, 0.0);
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(c, 1.0 / 2.4) - 0.055;
    return c <= 0.0031308 ? lo : hi;
}

float4 ToBlurSpace(float4 c)
{
    return g_Size.w != 0 ? float4(max(c.rgb, 0.0), c.a) : float4(SrgbToLinear(saturate(c.rgb)), c.a);
}

float4 FromBlurSpace(float4 c)
{
    return g_Size.w != 0 ? float4(max(c.rgb, 0.0), c.a) : float4(LinearToSrgb(c.rgb), c.a);
}

// Jimenez 2014: (x) the sample is behind the centre and the centre's blur covers it; (y) the sample is in front and its
// own blur covers the centre. Extents in pixels, the offset in sample units.
float SampleWeight(float centerDepth, float sampleDepth, float offset, float centerExtent, float sampleExtent,
                   float toSamples, float depthScale)
{
    float2 depthCmp = saturate(0.5 + float2(depthScale, -depthScale) * (sampleDepth - centerDepth));
    float2 spreadCmp = saturate(toSamples * float2(centerExtent, sampleExtent) - max(offset - 1.0, 0.0));
    return dot(depthCmp, spreadCmp);
}

// Only a sample clearly in front of the centre whose own blur reaches it: a nearer object's smear over this pixel.
float FrontWeight(float centerDepth, float sampleDepth, float offset, float sampleExtent, float toSamples,
                  float depthScale)
{
    return saturate(depthScale * (centerDepth - sampleDepth))
         * saturate(toSamples * sampleExtent - max(offset - 1.0, 0.0));
}

// `pairs` mirrored sample pairs along dir out to `radius` px. Extents are each blur's length along dir, so a pixel
// moving across dir neither blurs along it nor smears over the centre along it. front: FrontWeight only.
float4 Gather(int2 px, int2 size, float2 colorSize, float4 center, float2 dir, float radius, int pairs, bool front,
              float dither, float depthScale, out float weight)
{
    float toSamples = pairs / radius;
    float centerExtent = abs(dot(center.xy, dir));
    float2 origin = float2(px) + 0.5;
    float2 lo = 0.5, hi = float2(size) - 0.5;
    float4 sum = 0;
    weight = 0;
    [loop]
    for (int i = 0; i < pairs; i++)
    {
        float offset = i + 0.5 + dither; // sample units
        float2 step = dir * (offset / toSamples);
        int2 p1 = clamp(int2(floor(origin + step)), 0, size - 1);
        int2 p2 = clamp(int2(floor(origin - step)), 0, size - 1);
        float4 s1 = tPacked.Load(int3(p1, 0));
        float4 s2 = tPacked.Load(int3(p2, 0));
        float e1 = abs(dot(s1.xy, dir)), e2 = abs(dot(s2.xy, dir));
        float w1, w2;
        if (front)
        {
            w1 = FrontWeight(center.z, s1.z, offset, e1, toSamples, depthScale);
            w2 = FrontWeight(center.z, s2.z, offset, e2, toSamples, depthScale);
        }
        else
        {
            w1 = SampleWeight(center.z, s1.z, offset, centerExtent, e1, toSamples, depthScale);
            w2 = SampleWeight(center.z, s2.z, offset, centerExtent, e2, toSamples, depthScale);
        }
        // mirroring (Jimenez 2014): a foreground object's blur reaches both sides
        bool2 mirror = bool2(s1.z > s2.z, e2 > e1);
        w1 = all(mirror) ? w2 : w1;
        w2 = any(mirror) ? w2 : w1;
        // colour bilinear at the exact tap, depth and spread from the nearest pixel
        float4 c1 = ToBlurSpace(tColor.SampleLevel(sLinear, clamp(origin + step, lo, hi) / colorSize, 0));
        float4 c2 = ToBlurSpace(tColor.SampleLevel(sLinear, clamp(origin - step, lo, hi) / colorSize, 0));
        sum += w1 * c1 + w2 * c2;
        weight += w1 + w2;
    }
    return sum;
}

[numthreads(8, 8, 1)]
void CSBlur(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    int2 px = int2(ListedPixel(tLists.Load((g_Tiles.z + gid.x) * 4), gid.y, gtid.xy));
    int2 size = int2(g_Size.xy);
    if (any(px >= size))
        return;
    float4 color = tColor.Load(int3(px, 0));
    float4 center = tPacked.Load(int3(px, 0));
    float2 nm = tNeighborMax.Load(int3(px / TILE, 0));
    float nmLength = length(nm);
    if (MB_DEBUG == 1)
    {
        uOut[px] = float4(Viz(center.xy), color.a);
        return;
    }
    else if (MB_DEBUG == 2)
    {
        uOut[px] = float4(Viz(nm), color.a);
        return;
    }
    else if (MB_DEBUG == 3)
    {
        uOut[px] = float4(center.www, color.a);
        return;
    }
    else if (MB_DEBUG == 4)
    {
        // the part of this pixel's own blur that runs across the neighbour max (what a gather along it alone misplaces)
        float across = nmLength < 0.5 ? 0 : abs(center.x * nm.y - center.y * nm.x) / nmLength;
        float grey = 0.25 * dot(color.rgb / (1 + color.rgb), float3(0.3, 0.6, 0.1));
        uOut[px] = float4(grey + saturate(across / 8.0), grey, grey, color.a);
        return;
    }
    if (nmLength < 0.5)
    {
        uOut[px] = color;
        return;
    }
    int pairs = max(2, (int)MB_SAMPLES / 2);
    float2 dirN = nm / nmLength;
    float centerSpread = length(center.xy);
    float2 dirC = centerSpread >= 0.5 ? center.xy / centerSpread : dirN;
    float depthScale = 1.0 / (center.z * SOFT_Z_RELATIVE + 0.05);
    // Interleaved gradient noise (Jimenez 2014), [-0.25, 0.25] in sample units: breaks up 2x2 scanline combing.
    // Nothing temporal runs after this pass, so the dither stays at the strength of the earlier 2x2 pattern.
    float dither = (frac(52.9829189 * frac(dot(float2(px), float2(0.06711056, 0.00583715)))) - 0.5) * 0.5;
    float2 colorSize;
    tColor.GetDimensions(colorSize.x, colorSize.y);   // allocated size; the image covers its top-left render size

    float weight;
    float4 result;
    float4 centerColor = ToBlurSpace(color);
    // Moving across the neighbour max (a pixel beside a spinning wheel, the wheel's own rim): half the pairs along
    // this pixel's own motion over its own length, both SampleWeight terms (its own blur); half along the neighbour max,
    // nearer pixels only (a faster object's smear over it). Same tap count as one direction.
    [branch]
    if (abs(dot(dirC, dirN)) < PARALLEL)
    {
        int ownPairs = pairs / 2, nmPairs = pairs - ownPairs;
        float4 s = Gather(px, size, colorSize, center, dirC, centerSpread, ownPairs, false, dither, depthScale, weight);
        float4 own = s / (2.0 * ownPairs) + (1.0 - weight / (2.0 * ownPairs)) * centerColor;
        s = Gather(px, size, colorSize, center, dirN, nmLength, nmPairs, true, dither, depthScale, weight);
        result = s / (2.0 * nmPairs) + (1.0 - weight / (2.0 * nmPairs)) * own;
    }
    else
    {
        float4 s = Gather(px, size, colorSize, center, dirN, nmLength, pairs, false, dither, depthScale, weight);
        result = s / (2.0 * pairs) + (1.0 - weight / (2.0 * pairs)) * centerColor;
    }
    uOut[px] = FromBlurSpace(result);
}

#elif MB_PASS == PASS_COPY

Texture2D<float4> tBlurred : register(t0);
Texture2D<float2> tNeighborMax : register(t1);

void VSCopy(uint vertex : SV_VertexID, out float4 position : SV_Position)
{
    float2 uv = float2((vertex << 1) & 2, vertex & 2);
    position = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}

// The blurred pixels of the listed tiles (the viewport is the display size at (0, 0)); the others keep the image.
float4 PSCopy(float4 position : SV_Position) : SV_Target
{
    uint2 px = uint2(position.xy);
    float2 nm = tNeighborMax.Load(int3(px / TILE, 0));
    if (dot(nm, nm) < LISTED && MB_DEBUG == 0)
        discard;
    return tBlurred.Load(int3(px, 0));
}

#endif
