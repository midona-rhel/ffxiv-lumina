// Frustum grid shared by the D3D11 test and the live opaque lighting pass.
static const uint TileSize = 32;

float2 RayAt(float2 pixel)
{
    return (pixel / Viewport * 2.0 - 1.0) * RayScale + RayOffset;
}

uint ClusterIndex(uint2 tile, uint slice)
{
    return (slice * Tiles.y + tile.y) * Tiles.x + tile.x;
}

float DepthAt(float slice)
{
    return Near * exp2(log2(Far / Near) * (slice / SliceCount));
}

uint MaskWords()
{
    return (LightCount + 31) / 32;
}

[numthreads(32, 1, 1)]
void Build(uint3 cell : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint words = MaskWords();
    if (lane >= words)
        return;
    uint2 tile = cell.xy;
    uint slice = cell.z;
    uint id = ClusterIndex(tile, slice);
    float z0 = DepthAt(slice);
    float z1 = DepthAt(slice + 1);
    float2 rayA = RayAt(tile * TileSize);
    float2 rayB = RayAt(min((tile + 1) * TileSize, Viewport));
    float2 lo = min(rayA, rayB);
    float2 hi = max(rayA, rayB);
    float3 lower = float3(min(lo * z0, lo * z1), z0);
    float3 upper = float3(max(hi * z0, hi * z1), z1);

    // Both light types are enclosed by their range sphere. Test the actual spot cone during shading.
    // Pad the box to keep range and slice boundary tests conservative under floating-point rounding.
    float pad = z1 * 1e-5;
    // One bit per active light. Every intersecting light keeps its bit even in the densest cluster.
    for (uint word = lane; word < words; word += 32)
    {
        uint mask = 0;
        uint first = word * 32;
        uint count = min(LightCount - first, 32);
        for (uint bit = 0; bit < count; bit++)
        {
            float4 sphere = Lights[first + bit].PositionRange;
            float3 delta = sphere.xyz - clamp(sphere.xyz, lower - pad, upper + pad);
            if (dot(delta, delta) <= sphere.w * sphere.w)
                mask |= 1u << bit;
        }
        BuildMasks[id * words + word] = mask;
    }
}

uint ClusterForPixel(uint2 pixel, float z)
{
    float depthCoord = log2(max(z, Near) / Near) / log2(Far / Near);
    uint slice = min((uint)(saturate(depthCoord) * SliceCount), SliceCount - 1);
    return ClusterIndex(pixel / TileSize, slice);
}
