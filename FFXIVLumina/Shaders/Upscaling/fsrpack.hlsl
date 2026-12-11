// Lumina FSR: copies the game's inputs, render size, into the textures shared with the D3D12 device.
// Velocity: the game's RTM+0x650 (ScreenSpaceVelocity.shcd) is (previous UV - current UV) * RTM+0x728 (render /
// allocated size), already without the jitter (the game takes the jitter delta from the matrices, Lumina's included);
// FSR gets it scaled by the velocity texture's allocated size to recover render-pixel motion.

Texture2D<float4> tColor : register(t0);     // tone-mapped scene at render size, before upscaling
Texture2D<float> tDepth : register(t1);      // RTM+0x88 depth copy, R24 reverse Z
Texture2D<float2> tVelocity : register(t2);  // RTM+0x650

RWTexture2D<float4> uColor : register(u0);
RWTexture2D<float> uDepth : register(u1);
RWTexture2D<float2> uMotion : register(u2);

cbuffer FsrPack : register(b0)
{
    uint2 Size;
    float InvScale; // > 0: decode sqrt(linear) * k -> linear HDR; 0: pass through SDR
    uint Pad;
};

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= Size))
        return;
    int3 p = int3(id, 0);
    float3 c = tColor.Load(p).rgb;
    if (InvScale > 0.0)
    {
        c = max(c, 0.0) * InvScale;
        c *= c;
        c = isfinite(c) ? min(c, 65504.0) : 0.0;
    }
    uColor[id] = float4(c, 1);
    uDepth[id] = tDepth.Load(p);
    uMotion[id] = tVelocity.Load(p);
}
