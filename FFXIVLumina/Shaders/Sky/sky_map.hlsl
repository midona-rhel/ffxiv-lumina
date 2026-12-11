// FFXIV Lumina, Sky feature: the game's sky as a small map the water reflects where SSR and the env probes find
// nothing (Shaders/Sky/sky.hlsli SkyRadiance). Runs once per frame at stage 9, before the water.
//
// The sky is the game's own: Sky.shcd / Sky2.shcd (posteffect, stage 7, a full-screen pass into RTM+0x298, then
// composited) evaluate, for a world direction d (normalised):
//   u = dot(d, cSkyParam[1].xyz),  v = |d.y + cSkyParam[1].w| / (1 + cSkyParam[1].w)
//   uv1 = cSkyParam[3].xy · (u, v) + cSkyParam[2].xy,  colour1 = sSky1(uv1, cSkyParam[4].x) · cSkyParam[4].z
//   Sky2 only: uv2 = cSkyParam[3].zw · (u, v) + cSkyParam[2].zw,  + sSky2(uv2, cSkyParam[4].y) · cSkyParam[4].w
//   out = lerp(colour, cSkyParam[5].xyz, cSkyParam[5].w)
// [verified: disassembly of Sky.shcd and Sky2.shcd]. Weathers with a flat sky (fog) draw Clear.shcd instead: one
// colour, cClearColor (b0) [verified: disassembly]. Its output is in the scene colour's encoding (it is copied into
// the scene colour), so the map keeps it encoded and the water decodes after filtering.
//
// The map: the upper hemisphere, longitude × elevation (x: azimuth atan2(z, x) over 2π, y: elevation 0 at the bottom
// row … 90° at the top row), RGBA16F, MIPS mips (each the 2×2 average of the one below).
// A different sky model would replace only CSSky; the map layout and SkyRadiance stay.
// Clouds are not in the map (the game draws them after the sky, into its own target RTM+0xE0).

// ## Debug
// SKY_DEBUG: drawn in the map's own pass, stage 9 order 0x40301 to 0x40305 (see Features/Sky/SkyMapFeature.cs).
// - Views 1 and 2 copy the map into the scene colour's top-left corner right after it is built.
// - View 2 also fills the map with its own directions, to check how water and Sky reflections look it up.
#define SKY_DEBUG 0 // [0, 2] Debug view | 0 Off; 1 Sky map: Shows the captured sky map in the top-left corner.; 2 Direction check: Fills the sky map with its directions as colours (red along x, green up, blue along z).

cbuffer SkyMap : register(b0)
{
    float4 SkyParam[6];   // cSkyParam of the game's sky draw this frame
    uint2 Size;           // of the mip written
    uint Level;           // CSDown: the mip written
    uint Two;             // 0: Sky, 1: Sky2 (two weathers), 2: Clear.shcd (SkyParam[0] = cClearColor)
};

Texture3D<float4> tSky1 : register(t0);
Texture3D<float4> tSky2 : register(t1);
Texture2D<float4> tBelow : register(t2);   // CSDown: the mip below
SamplerState sLinear : register(s0);
RWTexture2D<float4> uMap : register(u0);

static const float PI = 3.14159265;

// the game's sky along world direction d (normalised), in the scene colour's encoding
float3 SkyFormula(float3 d)
{
    if (Two == 2)
        return max(SkyParam[0].rgb, 0.0);   // Clear.shcd: one flat colour (cClearColor)
    float h = SkyParam[1].w;
    float2 uv = float2(dot(d, SkyParam[1].xyz), abs(d.y + h) / (1.0 + h));
    float4 c = SkyParam[3] * uv.xyxy + SkyParam[2];
    float3 colour = tSky1.SampleLevel(sLinear, float3(c.xy, SkyParam[4].x), 0).rgb * SkyParam[4].z;
    if (Two != 0)
        colour += tSky2.SampleLevel(sLinear, float3(c.zw, SkyParam[4].y), 0).rgb * SkyParam[4].w;
    return max(lerp(colour, SkyParam[5].xyz, SkyParam[5].w), 0.0);
}

[numthreads(8, 8, 1)]
void CSSky(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= Size))
        return;
    float2 t = (id.xy + 0.5) / Size;
    float az = t.x * 2.0 * PI;
    float el = (1.0 - t.y) * 0.5 * PI;
    float3 d = float3(cos(el) * cos(az), sin(el), cos(el) * sin(az));
    uMap[id.xy] = float4(SKY_DEBUG == 2 ? d * 0.5 + 0.5 : SkyFormula(d), 1.0);
}

[numthreads(8, 8, 1)]
void CSDown(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= Size))
        return;
    int2 b = int2(id.xy) * 2;
    float4 s = tBelow.Load(int3(b, 0)) + tBelow.Load(int3(b + int2(1, 0), 0))
             + tBelow.Load(int3(b + int2(0, 1), 0)) + tBelow.Load(int3(b + int2(1, 1), 0));
    uMap[id.xy] = s * 0.25;
}
