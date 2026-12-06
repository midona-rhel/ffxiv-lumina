// Standalone D3D11 experiment. Positive view Z and an asymmetric perspective projection.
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
};

struct Light
{
    float4 PositionRange;
    float4 AxisCosOuter; // -2 for a point light
    float4 ColourIntensity;
};

StructuredBuffer<Light> Lights : register(t0);
StructuredBuffer<uint> LightMasks : register(t1);
RWStructuredBuffer<uint> BuildMasks : register(u0);
RWStructuredBuffer<float4> Result : register(u1); // RGB light sum and number of light evaluations

#include "../../FFXIVLumina/Shaders/ClusteredLighting/cluster_grid.hlsli"

float3 Contribution(uint index, float3 position)
{
    Light light = Lights[index];
    float3 delta = position - light.PositionRange.xyz;
    float distanceSquared = dot(delta, delta);
    float range = light.PositionRange.w;
    if (distanceSquared >= range * range)
        return 0.0;
    float falloff = 1.0 - sqrt(distanceSquared) / range;
    float cone = 1.0;
    if (light.AxisCosOuter.w > -1.5)
    {
        float angle = dot(delta, light.AxisCosOuter.xyz) * rsqrt(max(distanceSquared, 1e-8));
        cone = saturate((angle - light.AxisCosOuter.w) / (1.0 - light.AxisCosOuter.w));
    }
    return light.ColourIntensity.rgb * (light.ColourIntensity.w * falloff * falloff * cone);
}

void Shade(uint2 pixel, bool useClusters)
{
    if (any(pixel >= Viewport))
        return;
    // Mix depths within each tile, including receivers at the near and far limits.
    uint pattern = (pixel.x * 17 + pixel.y * 29) % 257;
    float z = Near * exp2(log2(Far / Near) * (pattern / 256.0));
    float3 position = float3(RayAt(pixel + 0.5) * z, z);
    float3 energy = 0.0;
    uint count = 0;
    if (useClusters)
    {
        uint words = MaskWords();
        uint base = ClusterForPixel(pixel, z) * words;
        for (uint word = 0; word < words; word++)
        {
            uint mask = LightMasks[base + word];
            count += countbits(mask);
            while (mask != 0)
            {
                uint bit = firstbitlow(mask);
                energy += Contribution(word * 32 + bit, position);
                mask &= mask - 1;
            }
        }
    }
    else
    {
        count = LightCount;
        for (uint i = 0; i < count; i++)
            energy += Contribution(i, position);
    }
    Result[pixel.y * Viewport.x + pixel.x] = float4(energy, count);
}

[numthreads(8, 8, 1)]
void BruteForce(uint2 pixel : SV_DispatchThreadID)
{
    Shade(pixel, false);
}

[numthreads(8, 8, 1)]
void Clustered(uint2 pixel : SV_DispatchThreadID)
{
    Shade(pixel, true);
}
