// Both opaque paths evaluate the same point and spot lights and preserve the game's other diffuse passes.
// ## Debug
#define CLUSTERED_LIGHTS_VIEW 0 // [0, 3] 0 Off; 1 Full light loop; 2 Difference; 3 Cluster grid: White shows candidates and green shows contributing lights.
#define CLUSTERED_LIGHTS_SLICE -1 // [-1, 23] Fixed slices show candidates only. -1 also shows which lights contribute at each tile's center.

cbuffer Frame : register(b0)
{
    uint2 Viewport;
    uint2 Tiles;
    uint SliceCount;
    uint LightCount;
    float Near;
    float Far;
    float2 RayScale;
    float2 RayOffset;
    float4 DepthTerms;
    float4 ViewRow0;
    float4 ViewRow1;
    float4 ViewRow2;
    int DebugSlice;
    float StockReach;
};

struct Light
{
    float4 PositionRange;
    float4 AxisCosOuter;
    float4 ColourExponent;
    float4 Falloff; // inverse falloff, cosine of inner cone
};

StructuredBuffer<Light> Lights : register(t0);
StructuredBuffer<uint> LightMasks : register(t1);
Texture2D<float> Depth : register(t2);
Texture2D<float4> GBufferNormal : register(t3);
Texture2D<float3> DirectionalDiffuse : register(t4);
Texture2D<float3> GamePunctualDiffuse : register(t5); // directional and punctual, before line/plane lights
Texture2D<float3> GameDiffuse : register(t6);       // all stock diffuse
StructuredBuffer<uint2> GridCounts : register(t7);
RWStructuredBuffer<uint> BuildMasks : register(u0);
RWStructuredBuffer<uint2> BuildCounts : register(u1);

#include "cluster_grid.hlsli"

float4 Fullscreen(uint id : SV_VertexID) : SV_Position
{
    return float4(id == 1 ? 3.0 : -1.0, id == 2 ? -3.0 : 1.0, 0.0, 1.0);
}

float3 Diffuse(uint index, float3 p, float3 n)
{
    Light light = Lights[index];
    float3 delta = light.PositionRange.xyz - p;
    float d2 = dot(delta, delta);
    float range2 = light.PositionRange.w * light.PositionRange.w;
    if (d2 >= range2)
        return 0.0;

    // Same range window and angular falloff used by Lumina's rain lighting.
    float3 toLight = delta * rsqrt(max(d2, 1e-8));
    float window = 1.0 - d2 / range2;
    float att = saturate(window * window * light.Falloff.x / pow(max(sqrt(d2), 1e-4), light.ColourExponent.w));
    if (light.AxisCosOuter.w > -1.5)
        att *= saturate((dot(-toLight, light.AxisCosOuter.xyz) - light.AxisCosOuter.w)
                        / max(light.Falloff.y - light.AxisCosOuter.w, 1e-4));
    return light.ColourExponent.rgb * (saturate(dot(n, toLight)) * att);
}

float3 Reference(float3 p, float3 n)
{
    float3 sum = 0.0;
    for (uint i = 0; i < LightCount; i++)
        sum += Diffuse(i, p, n);
    return sum;
}

float SurfaceDepth(uint2 pixel)
{
    float raw = Depth.Load(int3(pixel, 0));
    if (raw <= 0.0)
        return 0.0;
    // View space uses positive depth here. The game's row-vector view matrix looks down −Z.
    return (DepthTerms.z - raw * DepthTerms.w) / (DepthTerms.x - raw * DepthTerms.y);
}

float3 SurfaceNormal(uint2 pixel)
{
    float3 worldNormal = GBufferNormal.Load(int3(pixel, 0)).xyz * 2.0 - 1.0;
    float3 n = float3(dot(ViewRow0.xyz, worldNormal), dot(ViewRow1.xyz, worldNormal), dot(ViewRow2.xyz, worldNormal));
    return n * rsqrt(max(dot(n, n), 1e-6));
}

float3 MixPunctual(uint2 pixel, float3 local)
{
    float3 directional = DirectionalDiffuse.Load(int3(pixel, 0));
    float3 punctual = GamePunctualDiffuse.Load(int3(pixel, 0));
    float3 original = GameDiffuse.Load(int3(pixel, 0));
    float3 replacement = directional + local;
    // The stock punctual result also carries lights outside our inventory, cookies, and shadowing. Use the
    // clustered result where it matches that interval to R11G11B10F precision, preserving later light passes.
    float3 ulp = exp2(floor(log2(max(punctual, exp2(-14.0)))) - float3(6, 6, 5));
    if (!all(isfinite(replacement)) || any(abs(replacement - punctual) > 0.5 * ulp))
        return original;
    return max(0.0, original + (replacement - punctual));
}

float4 ShadeOpaque(float4 screen : SV_Position) : SV_Target0
{
    uint2 pixel = (uint2)screen.xy;
    float z = SurfaceDepth(pixel);
    if (!(z > 0.0 && z <= Far))
    {
#if CLUSTERED_LIGHTS_PASS == 2
        return 0.0;
#else
        return float4(GameDiffuse.Load(int3(pixel, 0)), 1.0);
#endif
    }
    float3 p = float3(RayAt(screen.xy) * z, z);
#if CLUSTERED_LIGHTS_PASS != 2
    // The local inventory is complete only to StockReach from the camera.
    if (dot(p, p) >= StockReach * StockReach)
        return float4(GameDiffuse.Load(int3(pixel, 0)), 1.0);
#endif
    float3 n = SurfaceNormal(pixel);

#if CLUSTERED_LIGHTS_PASS == 1
    return float4(MixPunctual(pixel, Reference(p, n)), 1.0);
#else
    uint words = MaskWords();
    uint start = ClusterForPixel(pixel, z) * words;
    float3 sum = 0.0;
    for (uint word = 0; word < words; word++)
    {
        uint mask = LightMasks[start + word];
        while (mask != 0)
        {
            uint bit = firstbitlow(mask);
            sum += Diffuse(word * 32 + bit, p, n);
            mask &= mask - 1;
        }
    }
#if CLUSTERED_LIGHTS_PASS == 2
    return float4(abs(sum - Reference(p, n)) * 64.0, 1.0);
#else
    return float4(MixPunctual(pixel, sum), 1.0);
#endif
#endif
}

// Each 3×5 digit is packed in row order, starting at its top left, with one column of spacing.
static const uint Digits[10] =
{
    0x7b6f, 0x749a, 0x73e7, 0x79e7, 0x49ed, 0x79cf, 0x7bcf, 0x24a7, 0x7bef, 0x79ef,
};

uint ContributingLights(uint cluster, uint2 centre, float z)
{
    float3 p = float3(RayAt(centre + 0.5) * z, z);
    float3 n = SurfaceNormal(centre);
    uint words = MaskWords();
    uint count = 0;
    for (uint word = 0; word < words; word++)
    {
        uint mask = LightMasks[cluster * words + word];
        while (mask != 0)
        {
            uint bit = firstbitlow(mask);
            count += any(Diffuse(word * 32 + bit, p, n) > 0.0) ? 1 : 0;
            mask &= mask - 1;
        }
    }
    return count;
}

[numthreads(8, 8, 1)]
void CountGrid(uint2 tile : SV_DispatchThreadID)
{
    if (any(tile >= Tiles))
        return;
    uint address = tile.y * Tiles.x + tile.x;
    uint2 origin = tile * TileSize;
    uint2 centre = origin + min(Viewport - origin, TileSize) / 2;
    float z = SurfaceDepth(centre);
    if (DebugSlice < 0 && !(z > 0.0 && isfinite(z)))
    {
        BuildCounts[address] = uint2(0xffffffffu, 0);
        return;
    }
    if (LightCount == 0 || (DebugSlice < 0 && z > Far))
    {
        BuildCounts[address] = uint2(0, 0);
        return;
    }

    uint cluster = DebugSlice < 0 ? ClusterForPixel(centre, z) : ClusterIndex(tile, (uint)DebugSlice);
    uint words = MaskWords();
    uint candidates = 0;
    for (uint word = 0; word < words; word++)
        candidates += countbits(LightMasks[cluster * words + word]);
    BuildCounts[address] = uint2(candidates, DebugSlice < 0 && candidates != 0 ? ContributingLights(cluster, centre, z) : 0);
}

float4 DrawGrid(float4 screen : SV_Position) : SV_Target0
{
    uint2 pixel = (uint2)screen.xy;
    uint2 tile = pixel / TileSize;
    uint2 origin = tile * TileSize;
    uint2 size = min(Viewport - origin, TileSize);
    uint2 local = pixel - origin;
    if (local.x == 0 || local.y == 0)
        return float4(0.10, 0.52, 0.66, 0.9);
    if (local.x == 1 || local.y == 1)
        return float4(0.01, 0.02, 0.03, 0.7);

    uint2 counts = GridCounts[tile.y * Tiles.x + tile.x];
    if (counts.x == 0xffffffffu)
        return 0.0;
    uint count = counts.x;
    float density = saturate(log2(1.0 + count) / 6.0);
    float4 tint = float4(lerp(float3(0.06, 0.48, 0.70), float3(0.95, 0.22, 0.04), density), density * 0.35);
    // Surface view has a second row. The count uses the same center, normal, and light tests as the diffuse pass.
    bool contributing = false;
    if (DebugSlice < 0 && size.y >= 28)
    {
        uint firstRow = size.y / 2;
        contributing = local.y >= firstRow;
        if (contributing)
        {
            size.y -= firstRow;
            local.y -= firstRow;
            if (local.y < 2 || local.y + 2 >= size.y)
                return tint;
            count = counts.y;
        }
        else
            size.y = firstRow;
    }

    uint slots = count >= 1000 ? 4 : count >= 100 ? 3 : count >= 10 ? 2 : 1;
    uint glyphWidth = slots * 4 - 1;
    int scale = size.x >= glyphWidth * 2 + 4 && size.y >= 16 ? 2 : 1;
    int2 labelSize = int2(glyphWidth * scale, 5 * scale);
    if (any((int2)size < labelSize + 4))
        return tint;
    int2 q = (int2)local - ((int2)size - labelSize) / 2;
    if (any(q < -1) || any(q > labelSize))
        return tint;
    if (all(q >= 0) && all(q < labelSize))
    {
        uint2 glyph = (uint2)(q / scale);
        uint column = glyph.x % 4;
        uint place = slots - 1 - glyph.x / 4;
        uint divisor = place == 3 ? 1000 : place == 2 ? 100 : place == 1 ? 10 : 1;
        uint digit = (count / divisor) % 10;
        if (column < 3 && ((Digits[digit] >> (glyph.y * 3 + column)) & 1))
            return contributing ? float4(0.54, 1.0, 0.49, 1.0) : float4(1.0, 0.96, 0.82, 1.0);
    }
    return float4(0.012, 0.018, 0.022, 0.84);
}
