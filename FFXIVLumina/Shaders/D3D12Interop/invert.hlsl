// D3D12 interop test (Features/D3D12Interop): runs on Lumina's D3D12 device over a copy of the stage-C image shared
// with the game's D3D11 device. Inverting the image shows that the D3D12 pass ran (tools/d3d12-interop checks it);
// the game feature compiles with INTEROP_NOOP = 1, so in game it measures the crossing alone (copies, fence waits and
// an empty dispatch) and leaves the image as it was.
// cs_5_1 with the root signature embedded, so the D3D12 side needs no separate root signature description.

RWTexture2D<float4> Image : register(u0);

[RootSignature("DescriptorTable(UAV(u0))")]
[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
#if !INTEROP_NOOP
    uint width, height;
    Image.GetDimensions(width, height);
    if (id.x >= width || id.y >= height)
        return;
    float4 c = Image[id];
    Image[id] = float4(1.0 - saturate(c.rgb), c.a);
#endif
}
