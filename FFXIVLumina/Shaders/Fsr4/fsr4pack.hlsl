// Lumina FSR 4: the game's inputs, render size, into the textures shared with the D3D12 device (Native/Fsr4Pass.cs).
// Velocity: the game's RTM+0x650 is previous UV - current UV with the game's own jitter delta removed. The game
// knows nothing of the jitter Lumina adds to the projection, so that delta is still in it: JitterDeltaUv
// (this frame's jitter - last frame's, in UV) takes it out. FSR gets the result scaled by the render size.

Texture2D<float4> tColor : register(t0);     // the game's FSR 1 input: tone mapped, after its FXAA / TSCMAA
Texture2D<float> tDepth : register(t1);      // RTM+0x88 depth copy, R24 reverse Z
Texture2D<float2> tVelocity : register(t2);  // RTM+0x650

RWTexture2D<float4> uColor : register(u0);
RWTexture2D<float> uDepth : register(u1);
RWTexture2D<float2> uMotion : register(u2);

cbuffer Fsr4Pack : register(b0)
{
    uint2 Size;
    float2 JitterDeltaUv;
};

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= Size))
        return;
    int3 p = int3(id, 0);
    uColor[id] = float4(tColor.Load(p).rgb, 1);
    uDepth[id] = tDepth.Load(p);
    uMotion[id] = tVelocity.Load(p) + JitterDeltaUv;
}
