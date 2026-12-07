// The lighting and fog shaders share this layout so they use the same grid when writing and reading the volume.
// The grid covers the screen and divides view depth into slices. Cubic spacing gives more detail near the camera.
// Multiply the ray through a screen coordinate by its view depth to get a world position relative to the camera.

cbuffer VolumeFrame : register(SLOT_VOLUME_FRAME)
{
    float4 VolGrid;        // x, y, z froxel counts; w far (m)
    float4 VolCamera;      // xyz camera (world); w frame number (jitter)
    float4 VolRay0;        // xyz camera-relative ray of screen uv (0, 0) at view depth 1; w 1 = valid
    float4 VolRayU;        // xyz d ray / du; w the scene colour's encoding scale k (sqrt(linear) * k)
    float4 VolRayV;        // xyz d ray / dv; w share of this frame in the history blend (1 = no history)
    float4 VolForward;     // xyz camera forward (unit); w sign of the previous clip w in front of the camera
    float4 VolSunDir;      // xyz toward the directional light (sun or moon); w cascades in the atlas
    float4 VolPrev;        // x previous far, y 1 = cloud shadow valid, z tiles stacked in the cascade atlas
    row_major float4x4 VolPrevClip;      // camera-relative world -> previous frame's clip
    row_major float4x4 VolShadow[5];     // camera-relative world -> cascade i's clip (z 0 near .. 1 far, standard Z)
    row_major float4x4 VolCloud;         // camera-relative world -> cloud-shadow map (x, y, -, w)
    float4 VolHeight[3];                 // the game fog's cExpHeightFogParam (last frame)
    float4 VolCounts;                    // x number of local lights, w volume marker
};

// Check the marker before using this data because another draw can leave its buffer bound here.
#define VOL_MAGIC 7919.0
bool VolValid() { return VolCounts.w == VOL_MAGIC && VolRay0.w == 1.0; }

// Convert between normalized slice position and view depth in metres.
float VolDepth(float t) { return VolGrid.w * t * t * t; }
float VolSliceT(float viewDepth) { return pow(saturate(viewDepth / VolGrid.w), 1.0 / 3.0); }

float3 VolRay(float2 uv) { return VolRay0.xyz + uv.x * VolRayU.xyz + uv.y * VolRayV.xyz; }

// Use the first shadow cascade that contains the point. The atlas stacks one tile per cascade vertically.
// A point outside all cascades receives full directional light.
float VolCascadeVisibility(Texture2D<float> atlas, SamplerComparisonState cmp, float3 rel)
{
    uint n = (uint)VolSunDir.w;
    float tiles = max(VolPrev.z, 1.0);
    [loop]
    for (uint i = 0; i < n; i++)
    {
        float4 c = mul(float4(rel, 1.0), VolShadow[i]);
        float3 p = c.xyz / c.w;
        float2 uv = p.xy * float2(0.5, -0.5) + 0.5;
        if (all(uv > 0.002) && all(uv < 0.998) && p.z > 0.0 && p.z < 1.0)
            return atlas.SampleCmpLevelZero(cmp, float2(uv.x, (uv.y + i) / tiles), p.z - 0.0005);
    }
    return 1.0;
}
