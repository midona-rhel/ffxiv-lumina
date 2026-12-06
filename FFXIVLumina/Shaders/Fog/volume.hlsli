// FFXIV Lumina, Fog feature: volumetric light, shared by the froxel passes (volume.hlsl, compute, at 0xCA1FFFF0) and
// the composite in the fog pass (fog.hlsl, the game's fog draw at 0xCA200000). Features/Fog/FogVolume.cs fills
// cbuffer VolumeFrame and binds it at b8 for both. Include file: the constants and the grid mapping only.
//
// Grid: VolGrid.x × VolGrid.y froxels across the screen (screen uv), VolGrid.z slices in view depth out to VolGrid.w
// metres, cubic: view depth = far t^3 (t = slice / count), so the slices are thinnest near the camera; the composite
// inverts it, t = (d / far)^(1/3).
// Positions are camera-relative world (rel = world - VolCamera.xyz): rel = viewDepth * (VolRay0 + u VolRayU + v VolRayV).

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
    float4 VolLightPos[8];               // xyz camera-relative, w range
    float4 VolLightColour[8];            // rgb colour × intensity, w falloff exponent
    float4 VolLightSpot[8];              // xyz axis, w cos outer (-2: point light)
    float4 VolLightExtra[8];             // x 1 / falloff factor, y cos inner
    float4 VolCounts;                    // x lights, w VOL_MAGIC
};

// The cbuffer holds this frame's volume (another draw's constant buffer may be left at b8 when ours is not bound).
#define VOL_MAGIC 7919.0
bool VolValid() { return VolCounts.w == VOL_MAGIC && VolRay0.w == 1.0; }

// view depth of slice coordinate t in [0, 1], and back
float VolDepth(float t) { return VolGrid.w * t * t * t; }
float VolSliceT(float viewDepth) { return pow(saturate(viewDepth / VolGrid.w), 1.0 / 3.0); }

float3 VolRay(float2 uv) { return VolRay0.xyz + uv.x * VolRayU.xyz + uv.y * VolRayV.xyz; }

// The sun's visibility at rel from the game's cascade atlas (RTM+0x128, D16, standard Z, one W × W tile per cascade
// stacked in y, VolPrev.z of them): the first cascade whose box holds the point, one comparison tap; 1 outside every
// cascade (VolSunDir.w: the cascades with a camera, which may be fewer than the tiles).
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
