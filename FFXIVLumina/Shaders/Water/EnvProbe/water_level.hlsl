// FFXIV Lumina, Water feature, env cube: the height of the water the camera sees, for the cube's water plane (capture.hlsl).
// The capture views draw no water (the game's water queue runs only in the main view), so
// the cube would show the sea bed where the sea is. Measured on the GPU, never read back: at stage A order 0x200,
// after the water Z draws (0xCA000000) and the depth copy that follows them (0xCA000001, RTM+0x88), a pixel whose depth
// is nearer than the opaque scene behind it (g_SamplerVPosition, RTM+0x110, made before the water) is water. Of a
// 32×18 grid of such pixels the one nearest the camera gives the height (world y); the next frame's resolve reads it.
// Nothing found (no water on screen): the last height is kept.

cbuffer Level : register(b0)
{
    float4 Proj;         // the main camera's projection P11, P22, P31, P32 (row vectors)
    float4 DepthTerms;   // P33, P43, P34, P44: view z from depth
    float4 WorldY;       // world y = dot(view, WorldY.xyz) + WorldY.w
    float2 RenderSize;   // pixels drawn this frame
    float2 Pad;
};

Texture2D<float>  tDepth    : register(t0);   // RTM+0x88 after the water Z copy (reverse Z)
Texture2D<float4> tPosition : register(t1);   // RTM+0x110 (view space, before the water)
RWTexture2D<float4> uLevel  : register(u0);   // (height, 1, distance, 0)

groupshared uint nearest;

[numthreads(32, 18, 1)]
void CSLevel(uint3 id : SV_GroupThreadID)
{
    if (all(id.xy == 0))
        nearest = 0x7F7FFFFF;
    GroupMemoryBarrierWithGroupSync();
    float2 uv = (id.xy + 0.5) / float2(32, 18);
    int2 px = int2(uv * RenderSize);
    float z = tDepth.Load(int3(px, 0));
    float3 behind = tPosition.Load(int3(px, 0)).xyz;
    float dist = 3.4e38, y = 0;
    if (z > 0.0)
    {
        float vz = (DepthTerms.y - z * DepthTerms.w) / (z * DepthTerms.z - DepthTerms.x);
        bool sky = behind.z > -1e-3;
        if (vz < -0.1 && (sky || vz > behind.z + 0.05))   // nearer than what is behind: the water surface
        {
            float2 ndc = float2(uv.x * 2 - 1, 1 - uv.y * 2);
            float3 v = float3((ndc.x * -vz - vz * Proj.z) / Proj.x, (ndc.y * -vz - vz * Proj.w) / Proj.y, vz);
            dist = length(v);
            y = dot(v, WorldY.xyz) + WorldY.w;
        }
    }
    InterlockedMin(nearest, asuint(dist));
    GroupMemoryBarrierWithGroupSync();
    if (dist < 3.4e38 && asuint(dist) == nearest)
        uLevel[uint2(0, 0)] = float4(y, 1, dist, 0);
}
