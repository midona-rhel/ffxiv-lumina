// FFXIV Lumina, Water feature, waves: replacement hull (HSMain) and domain (DSMain) shaders of the water
// (shader/sm5/shcd/WaterHS.shcd, WaterDS.shcd; every water.shpk draw of stages 4, 9 and A binds them while the game's
// tessellation option is on). Features/Water/Waves/TessellationReplacer.cs swaps their D3D objects.
//
// Interfaces kept exactly (the game's VS feeds the HS, the water PS variants link to the DS):
// control points and DS output = SV_POSITION, TEXCOORD0 normal (view), TEXCOORD1 tangent (view), TEXCOORD2..4,
// TEXCOORD5 view position (xyz) + ambient visibility (w), TEXCOORD6 world-ish position (y raised by the displacement
// as the game's DS does; w the vertex's wave weight), TEXCOORD7 clip position. The DS keeps the game's registers:
// b0 g_CameraParameter, b3 g_MaterialParameterDS (the engine binds them from the original shader's tables).
//
// What changes, from the game's WaterHS/WaterDS:
//  - tessellation: the game's factor is |edge| · 0.2 (view units), so a 50-unit edge gets 10 segments
//    wherever it is; here every edge is split to the target length on screen (projected from its midpoint's distance),
//    capped, and patches outside the view frustum (with the displacement as margin) are dropped.
//  - displacement: the game moves each vertex along its normal by (wave map product - 0.5) · 4 · |HeightMapScale| · w;
//    here it is moved by the wave field's height and horizontal shift (ocean.hlsli: the four FFT layers added) ×
//    WAVE_HEIGHT, faded in over 8 yards of view depth; × the material's amplitude and the mesh normal's up component.
//    Every water patch is tessellated.
//  - TEXCOORD6.xz carries the rest position (world) the waves were read at, w the material's amplitude (the game's
//    water pixel shaders read t6.xz as world xz only), for the pixel shader.

// The field's sampler: the game's own WaterDS declares g_SamplerWaveMap at DS s0 and the engine binds it for
// these draws from the original's tables (Lumina's s15 is not ours in every water draw). Every read still wraps itself.
#define OCEAN_SAMPLER_REG s0
#include "ocean.hlsli"

// The geometry debug views (the water's WATER_VIEW 12..15, passed as gDebug.y by WavesPart.cs; 0 off: uniform
// branches). They change the mesh only; the pixel shader shades it as usual.
#define WDBG_FLAT        15  // no displacement at all (WATER_VIEW 12)
#define WDBG_LEGACY      21  // the tessellation before the sliver fix (inside = mean of the edges, no shortest segment,
                             // mips at the vertex spacing): for A/B comparisons and timings (WATER_VIEW 15)
#define WDBG_NO_GUARD    22  // no shore guard (no depth fade of the whole move, troughs may pass the bed) (WATER_VIEW 13)
#define WDBG_DEEP        23  // the water deep everywhere (ocean.hlsli OceanDepth): no shore fade, no guard (WATER_VIEW 14)
int DebugMode() { return int(gDebug.y + 0.5); }   // the geometry change

cbuffer g_CameraParameter     : register(b0) { float4 Camera[22]; }   // 0..2 view, 3..5 inverse view, 18..21 projection
cbuffer g_MaterialParameterDS : register(b3) { float4 MaterialDS; }   // x WaveTime, y HeightMapScale, z HeightMapUVScale

struct ControlPoint
{
    float4 position : SV_POSITION;
    float3 normal   : TEXCOORD0;
    float3 tangent  : TEXCOORD1;
    float4 t2       : TEXCOORD2;
    float4 t3       : TEXCOORD3;
    float4 t4       : TEXCOORD4;
    float4 viewPos  : TEXCOORD5;
    float4 t6       : TEXCOORD6;
    float4 t7       : TEXCOORD7;
};

struct PatchConstants
{
    float edge[3] : SV_TessFactor;
    float inside  : SV_InsideTessFactor;
};

// ---------------------------------------------------------------------------------------------------------------
// Hull

// Segments for the edge a-b: its length on screen over the target, from its midpoint's distance (only the edge's own
// end points, so the two patches sharing it agree and no cracks open). No segment shorter than gMesh.x (a
// quarter of the shortest wave the mesh carries): finer would only follow displacement the mips have filtered away.
float EdgeFactor(ControlPoint a, ControlPoint b, bool legacy)
{
    float3 mid = (a.viewPos.xyz + b.viewPos.xyz) * 0.5;
    float len = length(a.viewPos.xyz - b.viewPos.xyz);
    float segments = len * gTess.x / max(length(mid), 0.5) / max(gTess.y, 1.0);
    if (!legacy && gMesh.x > 0.0)
        segments = min(segments, len / gMesh.x);
    return clamp(segments, 1.0, gTess.z);
}

// Outside the frustum's near and side planes (view space, -z forward) by more than the patch's radius plus the
// largest displacement
bool Culled(float3 a, float3 b, float3 c)
{
    float3 center = (a + b + c) / 3.0;
    float r = sqrt(max(max(dot(a - center, a - center), dot(b - center, b - center)), dot(c - center, c - center)))
              + gTess.w;
    if (center.z - r > 0.0)
        return true;   // behind the camera
    float2 px = normalize(float2(gFrustum.x, 1.0)), py = normalize(float2(gFrustum.y, 1.0));
    return px.x * center.x + px.y * center.z > r || -px.x * center.x + px.y * center.z > r
        || py.x * center.y + py.y * center.z > r || -py.x * center.y + py.y * center.z > r;
}

PatchConstants HSPatch(InputPatch<ControlPoint, 3> p)
{
    PatchConstants o;
    if (gTime.w <= 0.0)
    {
        // waves off (or this frame's constants missing): flat, one triangle per patch
        o.edge[0] = o.edge[1] = o.edge[2] = o.inside = 1.0;
        return o;
    }
    if (Culled(p[0].viewPos.xyz, p[1].viewPos.xyz, p[2].viewPos.xyz))
    {
        o.edge[0] = o.edge[1] = o.edge[2] = o.inside = 0.0;
        return o;
    }
    int mode = DebugMode();
    bool legacy = mode == WDBG_LEGACY;
    // edge i is opposite vertex i (the domain's u = 0 edge runs from vertex 1 to 2), as the game's HS pairs them
    o.edge[0] = EdgeFactor(p[1], p[2], legacy);
    o.edge[1] = EdgeFactor(p[2], p[0], legacy);
    o.edge[2] = EdgeFactor(p[0], p[1], legacy);
    // the inside factor is the largest edge's, not their mean: the game's water is fans of long thin triangles,
    // and a mean leaves their interior spaced ~1.5× coarser along the long side than the target (the sawtooth rows);
    // the tessellator subdivides evenly in barycentric space, so only the long side's factor keeps it at the target
    o.inside = legacy ? (o.edge[0] + o.edge[1] + o.edge[2]) / 3.0 : max(o.edge[0], max(o.edge[1], o.edge[2]));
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

struct DSOutput
{
    float4 position : SV_POSITION;
    float4 normal   : TEXCOORD0;  // w: the layers' fade, x (below)
    float4 tangent  : TEXCOORD1;  // w: the fade's y
    float4 t2       : TEXCOORD2;
    float4 t3       : TEXCOORD3;
    float4 t4       : TEXCOORD4;
    float4 viewPos  : TEXCOORD5;
    float4 t6       : TEXCOORD6;
    float4 t7       : TEXCOORD7;
};

#define INTERP(f) (p[0].f * bc.x + p[1].f * bc.y + p[2].f * bc.z)

float3 ToWorld(float3 v)
{
    float4 v4 = float4(v, 1);
    return float3(dot(Camera[3], v4), dot(Camera[4], v4), dot(Camera[5], v4));
}

float3 WorldDirToView(float3 d) { return float3(dot(Camera[0].xyz, d), dot(Camera[1].xyz, d), dot(Camera[2].xyz, d)); }

// The material's wave amplitude relative to the reference the waves are tuned for (gTime.z; 0: every material alike)
float MaterialAmplitude()
{
    return gTime.z > 0.0 ? min(abs(MaterialDS.y) / gTime.z, 1.5) : 1.0;
}

[domain("tri")]
DSOutput DSMain(PatchConstants pc, float3 bc : SV_DomainLocation, const OutputPatch<ControlPoint, 3> p)
{
    DSOutput o;
    o.normal = float4(normalize(INTERP(normal)), 1.0);
    o.tangent = float4(normalize(INTERP(tangent)), 1.0);
    o.t2 = INTERP(t2);
    o.t3 = INTERP(t3);
    o.t4 = INTERP(t4);
    float4 viewPos = INTERP(viewPos);
    float4 t6 = INTERP(t6);

    float3 Pv = viewPos.xyz;
    // the material's amplitude. The game's own vertex wave weight (t6.w, 0 over much of its harbours and
    // shores) is not used: the water's depth (the shore fade and guard below) and the near-camera fade hold the
    // displacement back instead
    float material = gTime.w > 0.0 ? MaterialAmplitude() : 0.0;
    float amp = material;
    float3 X3 = ToWorld(Pv);   // the rest position (world): the pixel shader reads the waves there (TEXCOORD6.xz)
    int mode = DebugMode();
    float dist = length(Pv);
    bool legacy = mode == WDBG_LEGACY;
    // the vertex spacing here (the target's, never under the shortest segment, as the HS sizes them)
    float assumed = legacy ? OceanSpacing(dist) : max(OceanSpacing(dist), gMesh.x);
    float3 d = 0;
    float up = 0, nearFade = 0, guard = 1;
    // the layers' fade (the shore fade × the noise mask, ocean.hlsli OceanLayerScale) at the vertex, also passed
    // to the pixel shaders (waves.hlsli LuminaWaveFade) so they need not rebuild it per pixel: in TEXCOORD0.w, 1.w and
    // 7.xy, which none of the game's water pixel shaders read (its Z pass reads TEXCOORD7.zw only)
    float depth = OceanDepth(X3.xz, X3.y);
    float4 fade = OceanShoreFade(depth) * OceanMask(X3.xz);
    if (gTime.w > 0.0 && mode != WDBG_FLAT)   // amp 0 (calm materials) still carries the short layers (OceanWeight)
    {
        // the whole displacement (height and horizontal shift) × WAVE_HEIGHT (gFrustum.w, a global displacement
        // scale), faded in over the first 8 yards of view depth (saturate(depth / 8)) so the camera never ends up under
        // a crest, each layer faded by the water's depth below the point (the per-layer shore fade, ocean.hlsli; the
        // depth from the zone's bed map, never the view). Level water only (falls and their sheets stay put)
        up = saturate(dot(Camera[4].xyz, o.normal.xyz));
        nearFade = saturate(-Pv.z / (8.0 * gScreen.z));
        // the mips cut the displacement at twice the vertex spacing (texel = 2 × spacing: 4 vertices per shortest
        // wave, Nyquist for the mesh's vertices)
        float spacing = legacy ? assumed : 2.0 * assumed;
        float3 raw = OceanDisplacement(X3.xz, spacing, amp, fade, true);
        d = raw * (up * nearFade * gFrustum.w);
        // a safety bound only: gTess.w is 6 σ of the sea state (never reached in practice), the HS's culling margin
        d = clamp(d, -gTess.w, gTess.w);
        // the shore guard: the whole move fades out with the depth over 3 σ of the sea (gMesh.y), and no
        // trough reaches below the bed, so the thin water at the waterline stays at or above its rest height. The game's
        // shore (the pixel shader's thickness fade) is drawn where the water is thin: troughs there pulled it off the beach
        if (mode != WDBG_NO_GUARD)
        {
            guard = saturate(depth / max(gMesh.y, 1e-3));
            d *= guard;
            d.y = max(d.y, -depth);
        }
        Pv += WorldDirToView(d);
    }
    float dy = d.y;
    o.viewPos = float4(Pv, viewPos.w);
    float4 clip = float4(dot(Camera[18], float4(Pv, 1)), dot(Camera[19], float4(Pv, 1)),
                         dot(Camera[20], float4(Pv, 1)), dot(Camera[21], float4(Pv, 1)));
    o.position = clip;
    o.t7 = float4(fade.zw, clip.zw);
    o.normal.w = fade.x;
    o.tangent.w = fade.y;
    // w: material + 4096 tags the draw as Lumina-tessellated for the pixel shader
    o.t6 = float4(X3.x, t6.y + dy, X3.z, material + 4096.0);
    return o;
}
