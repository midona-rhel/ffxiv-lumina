// FFXIV Lumina, Parallax feature: hull (HSMain) and domain (DSMain) shaders added to the game's terrain.shpk G-buffer
// draws whose pixel shader has the game's parallax (Features/Parallax/TerrainTessellation.cs), which is switched off in
// those shaders: the mesh is split near the camera and moved by the same height maps instead, so outlines change too.
//
// Interfaces kept exactly: control points and DS output are the game's VS output (terrain.shpk vs8, vs9, vs10:
// LAYOUT), which its pixel shaders read: SV_POSITION, TEXCOORD0 normal (view space; w instance), TEXCOORD1 tangent,
// [TEXCOORD2 second tangent], TEXCOORD3 uv (xy layer 0, zw layer 1), TEXCOORD4 view-space position (w dither),
// [COLOR0 (w the layer-1 weight)]. Bound by the engine from lists TerrainTessellation builds per draw: b0
// g_CameraParameter and b1 g_MaterialParameter (the draw's own), b2 TessParams (ours); DS t0/s0 g_SamplerNormalMap0,
// t1/s1 g_SamplerNormalMap1 (LAYERS 2).
//
// SHADOW 1: the shadow cascades' draws of the same meshes (subviews 0-4, stage 1). Their b0 is the cascade's camera, whose
// m_MainViewToProjectionMatrix (rows 22..25) takes the main view's space (where TEXCOORD4 still is: the instancing data
// is the main view's) to the cascade's clip space, z clamped as the game's shadow VS does. Everything else (splitting,
// fade, height) is the main view's, so the shadow moves with the visible surface; nothing is culled (casters behind the
// camera still cast).
//
// LAYERS 0 (SHADOW only): a submesh without the parallax, split out of a terrain plate's shadow draw (the game draws a
// plate's shadow in one call over its own shadow mesh; TerrainTessellation draws its submeshes one by one instead so
// the parallax ones can be displaced): projected with the cascade's camera, not displaced; no material, no maps.
//
// The game's parallax, per layer: height = the normal map's blue channel, depth = g_MaterialParameter[14].w (layer 1:
// [15].w) in uv units, centred on 0.5; the layers blend by COLOR0.w. Here: depth in yalms = that × the texture's
// tile size (TileYalms).

cbuffer g_CameraParameter : register(b0) { float4 Camera[26]; }    // 18..21 m_ProjectionMatrix, 22..25 m_MainViewToProjectionMatrix (row major)
cbuffer g_MaterialParameter : register(b1) { float4 Material[16]; } // [2] uv tiling (xy, zw), [14].w/[15].w depths
cbuffer TessParams : register(b2)
{
    float PixelsPerUnit;    // P11 · render height / 2: pixels per view unit at distance 1
    float TargetPixels;     // edge length the mesh is split to, on screen
    float MaxFactor;        // most splits per edge
    float FadeStart;        // yalms: full displacement up to here
    float FadeEnd;          // yalms: none (and no splitting) from here
    float TileYalms;        // world size of one texture repeat
    float DepthScale;       // × the material's depth
    float Center;           // the height that stays in place
};
#if LAYERS > 0
Texture2D NormalMap0 : register(t0);
SamplerState NormalSampler0 : register(s0);
#endif
#if LAYERS == 2
Texture2D NormalMap1 : register(t1);
SamplerState NormalSampler1 : register(s1);
#endif

struct ControlPoint
{
    float4 position : SV_POSITION;
    float4 normal   : TEXCOORD0;
    float4 tangent  : TEXCOORD1;
#if LAYOUT == 10
    float4 tangent2 : TEXCOORD2;
#endif
    float4 uv       : TEXCOORD3;
    float4 viewPos  : TEXCOORD4;
#if LAYOUT != 8
    float4 color    : COLOR0;
#endif
};

struct PatchConstants
{
    float edge[3] : SV_TessFactor;
    float inside  : SV_InsideTessFactor;
};

#ifndef SHADOW
#define SHADOW 0
#endif
#define PROJ_ROW (SHADOW ? 22 : 18)

#if LAYERS == 0
float MaxDepth() { return 0.0; }
#else
float MaxDepth() { return max(Material[14].w, LAYERS == 2 ? Material[15].w : 0.0) * TileYalms * DepthScale; }
#endif
float Fade(float dist) { return saturate((FadeEnd - dist) / max(FadeEnd - FadeStart, 1e-3)); }

// ---------------------------------------------------------------------------------------------------------------
// Hull

// Segments for the edge a-b from its own end points only (both patches sharing it agree: no cracks)
float EdgeFactor(float3 a, float3 b)
{
    float dist = length((a + b) * 0.5);
    if (Fade(dist) <= 0.0)
        return 1.0;
    return clamp(length(a - b) * PixelsPerUnit / max(dist, 0.5) / max(TargetPixels, 1.0), 1.0, MaxFactor);
}

// Outside the near or side planes by more than the patch's radius plus the largest displacement
bool Culled(float3 a, float3 b, float3 c, float margin)
{
    float3 center = (a + b + c) / 3.0;
    float r = sqrt(max(max(dot(a - center, a - center), dot(b - center, b - center)), dot(c - center, c - center)))
              + margin;
    if (center.z - r > 0.0)
        return true;   // behind the camera (view space looks down -z)
    float2 px = normalize(float2(Camera[18].x, 1.0)), py = normalize(float2(Camera[19].y, 1.0));
    return px.x * center.x + px.y * center.z > r || -px.x * center.x + px.y * center.z > r
        || py.x * center.y + py.y * center.z > r || -py.x * center.y + py.y * center.z > r;
}

PatchConstants HSPatch(InputPatch<ControlPoint, 3> p)
{
    PatchConstants o;
    float3 a = p[0].viewPos.xyz, b = p[1].viewPos.xyz, c = p[2].viewPos.xyz;
    if (!SHADOW && Culled(a, b, c, MaxDepth()))
    {
        o.edge[0] = o.edge[1] = o.edge[2] = o.inside = 0.0;
        return o;
    }
    if (MaxDepth() <= 0.0 || PixelsPerUnit <= 0.0)
    {
        o.edge[0] = o.edge[1] = o.edge[2] = o.inside = 1.0;
        return o;
    }
    // edge i is opposite vertex i (the domain's u = 0 edge runs from vertex 1 to 2)
    o.edge[0] = EdgeFactor(b, c);
    o.edge[1] = EdgeFactor(c, a);
    o.edge[2] = EdgeFactor(a, b);
    // the largest edge's: long thin triangles keep the target spacing along their long side
    o.inside = max(o.edge[0], max(o.edge[1], o.edge[2]));
    return o;
}

[domain("tri")]
[partitioning("fractional_odd")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(3)]
[patchconstantfunc("HSPatch")]
ControlPoint HSMain(InputPatch<ControlPoint, 3> p, uint i : SV_OutputControlPointID)
{
    return p[i];
}

// ---------------------------------------------------------------------------------------------------------------
// Domain

#define INTERP(f) (p[0].f * bc.x + p[1].f * bc.y + p[2].f * bc.z)

#if LAYERS > 0
// A layer's displacement (yalms): its height at uv, sampled at the mip of the vertex spacing the hull aims at (a function
// of the point's own distance, so every patch sharing the point reads the same texel)
float Layer(Texture2D map, SamplerState s, float2 uv, float depth, float spacing)
{
    uint w, h;
    map.GetDimensions(w, h);
    float mip = max(log2(spacing * max(w, h) / max(TileYalms, 1e-3)), 0.0);
    return (map.SampleLevel(s, uv, mip).b - Center) * depth * TileYalms * DepthScale;
}
#endif

[domain("tri")]
ControlPoint DSMain(PatchConstants pc, float3 bc : SV_DomainLocation, const OutputPatch<ControlPoint, 3> p)
{
    ControlPoint o;
    o.normal = INTERP(normal);
    o.tangent = INTERP(tangent);
#if LAYOUT == 10
    o.tangent2 = INTERP(tangent2);
#endif
    o.uv = INTERP(uv);
#if LAYOUT != 8
    o.color = INTERP(color);
#endif
    float4 viewPos = INTERP(viewPos);
    float3 P = viewPos.xyz;
    float dist = length(P);
    float fade = Fade(dist);
#if LAYERS > 0
    if (fade > 0.0 && MaxDepth() > 0.0)
    {
        float spacing = dist * TargetPixels / max(PixelsPerUnit, 1.0);
        float d = Layer(NormalMap0, NormalSampler0, o.uv.xy * Material[2].xy, Material[14].w, spacing);
#if LAYERS == 2
        float d1 = Layer(NormalMap1, NormalSampler1, o.uv.zw * Material[2].zw, Material[15].w, spacing);
        d = lerp(d, d1, saturate(o.color.w));
#endif
        P += normalize(o.normal.xyz) * (d * fade);
    }
#endif
    o.viewPos = float4(P, viewPos.w);
    o.position = float4(dot(Camera[PROJ_ROW], float4(P, 1)), dot(Camera[PROJ_ROW + 1], float4(P, 1)),
                        dot(Camera[PROJ_ROW + 2], float4(P, 1)), dot(Camera[PROJ_ROW + 3], float4(P, 1)));
#if SHADOW
    o.position.z = max(o.position.z, 0.00001);   // as the game's shadow VS (casters in front of the cascade)
#endif
    return o;
}
