// FFXIV Lumina, Water feature, reflections: the depth pyramid the reflection march walks (compute; built by
// Features/Water/Reflections/HiZPass.cs at stage 9 order 0x40300, after the game's scene-colour copy and before the
// water).
//
// Why our own and not the game's Hi-Z (RTM+0x5E8): that one is half resolution, 4 mips, in device depth, and the game
// builds it only while its own SSR or water reflection runs, so it disappears when the player turns those off. Ours:
// mip 0 is half resolution (march level 1; level 0 is the position buffer itself, read by the march) and mip 7 has
// 256-pixel cells, so a ray over the sky climbs to them and ends in a handful of steps.
//
// Content: k = 1 / w of the opaque scene (w = clip w, the projection's last row: the quantity SsrProject interpolates
// linearly along the ray), 0 for the sky. Mip L holds the LARGEST k (the closest surface) of its 2^L × 2^L pixels:
// a ray whose k stays below it is in front of everything in that cell (Uludag, "Hi-Z Screen-Space Cone-Traced
// Reflections", GPU Pro 5, 2014, with a closest-depth max pyramid).

cbuffer HiZLevel : register(b0)
{
    uint2 DstSize;      // this level's size
    uint2 SrcSize;      // the level below's size (level 0: the position buffer's)
    float4 ClipW;       // projection row giving clip w from a view-space point
    uint2 RenderSize;   // the part of the targets drawn this frame (render scale < 1: a top-left sub-rect)
    uint2 Pad;
};

Texture2D<float4> tPosition : register(t0);   // level 0: g_SamplerVPosition, RTM+0x110
Texture2D<float>  tBelow    : register(t1);   // other levels: mip L-1 of the pyramid
RWTexture2D<float> uLevel   : register(u0);

// k of the position buffer's pixel px: 0 for the sky and outside the render rect (stale pixels: no surfaces)
float KAt(int2 px)
{
    if (any(px >= int2(RenderSize)))
        return 0.0;
    float3 p = tPosition.Load(int3(px, 0)).xyz;
    return p.z > -1e-3 ? 0.0 : 1.0 / max(dot(ClipW, float4(p, 1)), 1e-4);
}

// mip 0 = half resolution, the closest of 2×2 full-resolution pixels (the march reads full resolution itself)
[numthreads(8, 8, 1)]
void CSLevel0(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= DstSize))
        return;
    int2 base = int2(id.xy) * 2;
    int2 last = int2(SrcSize) - 1;
    int2 extra = int2(id.xy == DstSize - 1 && (SrcSize & 1) != 0);
    float k = 0.0;
    [unroll] for (int y = 0; y < 3; ++y)
        [unroll] for (int x = 0; x < 3; ++x)
            if ((x < 2 || extra.x) && (y < 2 || extra.y))
                k = max(k, KAt(min(base + int2(x, y), last)));
    uLevel[id.xy] = k;
}

[numthreads(8, 8, 1)]
void CSDown(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= DstSize))
        return;
    // 2×2 below, plus the third row/column where the size below is odd, so no pixel is left out of every cell
    int2 base = int2(id.xy) * 2;
    int2 last = int2(SrcSize) - 1;
    int2 extra = int2(id.xy == DstSize - 1 && (SrcSize & 1) != 0);
    float k = 0.0;
    [unroll] for (int y = 0; y < 3; ++y)
        [unroll] for (int x = 0; x < 3; ++x)
            if ((x < 2 || extra.x) && (y < 2 || extra.y))
                k = max(k, tBelow.Load(int3(min(base + int2(x, y), last), 0)));
    uLevel[id.xy] = k;
}
