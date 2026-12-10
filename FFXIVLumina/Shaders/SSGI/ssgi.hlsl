// Lumina SSGI: one bounce of indirect diffuse light from what is on screen, added into the game's LightDiffuse.
//
// Where: callbacks at main view C, stage 3, orders 0x5C4..0x5D0 (one per pass): after the last local light (plane lights
// at 0x442) and before the subsurface blur (0x5DC), a slot the game leaves free. LightDiffuse (RTM+0x58, R11G11B10F,
// RT+SRV, no UAV) then holds this frame's complete direct diffuse irradiance, and the composites of stage 6 compute
// diffColour × (ambient × AO + LightDiffuse) + …. So light added to LightDiffuse here is multiplied by albedo (and
// 1 − metalness, sheen) exactly as the game's own lights are, for BG and characters alike, and skin gets the SSS blur
// on it. LightDiffuse has no UAV, so the last pass is a full-screen PS with additive blend.
//
// What bounces: this frame's direct diffuse radiance, B = albedo² × (1 − metal) × LightDiffuse (+ BG emissive), read
// at the same point. It is current (no reprojection, no ghosting, no feedback loop), in the same light units as
// LightDiffuse (the lighting pass writes without exposure), and leaves out the ambient term, which the game's probes
// already approximate. The lit scene colour (RTM+0x68) is not usable here: at stage 3 it still holds
// the previous frame's post-processed image.
//
// How (all at half resolution, compute):
//   1. prep: per half-res pixel the view depth (from the depth copy RTM+0x88) and view normal of the quad's top-left
//      pixel, and the quad's B.
//   2. trace: a horizon search with a visibility bitmask (the "screen-space indirect lighting with visibility bitmask"
//      technique, Therrien et al. 2023, on the slice parameterisation of GTAO, Jimenez et al. 2016). Each slice keeps
//      32 sectors; a sample covers the sectors between its front surface and the same surface pushed back by a
//      thickness, and adds its radiance for the sectors nothing nearer covered yet. Lumina's sectors are of equal
//      cosine-weighted measure (the GTAO slice integral is inverted), so a count of sectors is directly the share of
//      the cosine lobe; slices are weighted by their projected-normal length × slice integral.
//   3. a separable bilateral blur (plane distance + normal), then a joint-bilateral upsample in the full-res PS.
// No history: nothing to reproject, nothing to ghost; the 4×4 dither of the slice angle is what the blur averages.
//
// Ambient occlusion stays the game's own (its option, its pass, RTM+0x5F0 untouched). The composite computes
// diffColour × (ambient × AO + LightDiffuse), so this bounce, added to LightDiffuse, is not darkened by the game's AO,
// and it only adds light from the sectors the trace found occluded: the open part of the hemisphere keeps the game's
// (AO-scaled) ambient, the blocked part gets the light of what blocks it. The trace's own visibility is kept in .a for
// the debug view only.

// ## Strength
#define SSGI_INTENSITY 1.0 // [0, 4] Bounce strength | Brightens light reflected onto nearby surfaces.
#define SSGI_EMISSIVE 1.0 // [0, 4] Emissive strength | Makes glowing surfaces light their surroundings more strongly.
// ## Sampling
#define SSGI_RADIUS 3.0 // [0.5, 20] Bounce distance (yalms) | Lets light reach farther from nearby surfaces.
#define SSGI_SLICES 1 // [1, 4] Trace directions | Samples bounce light from more directions.
#define SSGI_STEPS 8 // [2, 16] Trace steps | Samples more points along each direction.
#define SSGI_THICKNESS 0.5 // [0.05, 4] Surface thickness (yalms) | Blocks more light behind thin surfaces.
// ## Debug
#define SSGI_DEBUG 0 // [0, 3] Debug view | 0 Off; 1 Bounce light; 2 Trace visibility; 3 View normals

// Float tunables are runtime parameters (cbuffer LuminaParams, b13, bound by SsgiFeature for CS and PS); whole ones
// are compile-time. Fixed choices that are not worth a slider:
static const float SSGI_MAX_SCREEN = 0.15;      // search radius cap, share of the screen height (close-ups)
static const float SSGI_FADE_DISTANCE = 150.0;  // receivers fade out towards this view distance (yalms)
static const float SSGI_BLUR_PLANE = 0.03;      // plane-distance tolerance of blur and upsample, relative to view depth
static const int SSGI_BLUR_RADIUS = 3;          // half-width of each bilateral blur pass (half-res pixels; > 0)

// SSGI_PASS is defined by SsgiFeature per compiled entry point.
#define PASS_PREP 1
#define PASS_TRACE 2
#define PASS_BLUR_H 3
#define PASS_BLUR_V 4
#define PASS_APPLY 5

cbuffer SsgiFrame : register(b0)
{
    float4 g_ViewRow0;  // world → view rotation as HLSL rows: column i of the engine's row-vector View (Camera+0x10)
    float4 g_ViewRow1;
    float4 g_ViewRow2;
    float4 g_Proj;      // Projection M11, M22, M31, M32 (Camera+0x50, row-vector, jittered)
    float4 g_Unproj;    // half-res texel h at view depth d is view ((h·xy + zw)·d, −d) (SsgiFeature.Record)
    uint4 g_Size;       // x, y: render size (RTM+0x428); z, w: half of it, rounded up
    float4 g_DepthTerms; // Projection M33, M34, M43, M44 (same matrix): view depth from the depth copy (ViewDepth)
};

static const float PI = 3.14159265;
static const float HALF_PI = 1.57079633;
// View positions of sky pixels are huge (reverse-Z depth 0); RGBA16F tops out at 65504.
static const float MAX_DEPTH = 4000.0;

float3 ToView(float3 w)
{
    return float3(dot(g_ViewRow0.xyz, w), dot(g_ViewRow1.xyz, w), dot(g_ViewRow2.xyz, w));
}

// View depth d (> 0) from the reverse-Z depth copy RTM+0x88: a view point at z = −d has clip z = −d·M33 + M43 and
// clip w = −d·M34 + M44 (row vectors), so depth = clip z / clip w gives d = (M43 − depth·M44) / (M33 − depth·M34).
// Depth 0 is the far plane (sky, nothing drawn): 0 = no surface, as the half-res depth stores it.
float ViewDepth(float depth)
{
    if (depth <= 0)
        return 0;
    float d = (g_DepthTerms.z - depth * g_DepthTerms.w) / (g_DepthTerms.x - depth * g_DepthTerms.y);
    return d > 0.01 && d < MAX_DEPTH ? d : 0;
}

// Half-res texels keep only the view depth (R32F, 0 = no surface): texel h is the full-res pixel 2h of its quad, so
// its view position follows from the projection (x = (ndc.x + M31)·d / M11, likewise y; folded into g_Unproj).
float3 HalfViewPosition(float2 h, float d)
{
    return float3((h * g_Unproj.xy + g_Unproj.zw) * d, -d);
}

// Normal and plane weight of the bilateral blur and upsample: (n·nq)⁸ by squaring (nq from 8 bits is unit enough).
float NormalWeight(float3 n, float3 nq)
{
    float c = saturate(dot(n, nq));
    c *= c;
    c *= c;
    return c * c;
}

#if SSGI_PASS == PASS_PREP

Texture2D<float4> tG0 : register(t0);           // RTM+0x20: world normal n*0.5+0.5; a = (128 + id)/255 BG, (32 + id)/255 chara
Texture2D<float4> tG1 : register(t1);           // RTM+0x28: b = metalness (BG)
Texture2D<float4> tG2 : register(t2);           // RTM+0x30: sqrt(albedo)
Texture2D<float4> tG4 : register(t3);           // RTM+0x40: BG with a > 0: sqrt(emissive)
Texture2D<float4> tLightDiffuse : register(t4); // RTM+0x58: direct diffuse irradiance, untinted
Texture2D<float> tDepthCopy : register(t5);     // RTM+0x88: reverse-Z depth (R24_UNORM_X8), copied at C/2/0xFFFFFF
RWTexture2D<float3> uRadiance : register(u0);  // R11G11B10F (LightDiffuse's own format)
RWTexture2D<float> uDepth : register(u1);       // R32F view depth, 0 = no surface
RWTexture2D<float4> uNormal : register(u2);     // RGBA8 view normal

// What the stage-6 composite would make of this pixel's direct diffuse light:
// diffColour = albedo² × (1 − metal), emissive = G4² when G4.a > 0 on BG. Characters: G1.b is a subsurface amount for
// SSS IDs and their G4.a is always > 0 (a per-instance byte), so neither is read for them.
float3 Outgoing(int3 q)
{
    float4 g0 = tG0.Load(q);
    float4 g2 = tG2.Load(q);
    bool bg = g0.a * 255.0 >= 127.5;
    float metal = bg ? tG1.Load(q).b : 0.0;
    float3 b = g2.rgb * g2.rgb * (1.0 - metal) * tLightDiffuse.Load(q).rgb;
    if (bg)
    {
        float4 g4 = tG4.Load(q);
        if (g4.a > 0.0)
            b += g4.rgb * g4.rgb * SSGI_EMISSIVE;
    }
    return b;
}

[numthreads(8, 8, 1)]
void CSPrep(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= g_Size.zw))
        return;
    int2 last = int2(g_Size.xy) - 1;
    int2 base = int2(id.xy) * 2;
    int3 corner = int3(min(base, last), 0);
    float d = ViewDepth(tDepthCopy.Load(corner));
    float3 n = normalize(ToView(tG0.Load(corner).rgb - 0.5));
    float3 radiance = 0;
    float count = 0;
    [unroll] for (int i = 0; i < 4; i++)
    {
        int3 q = int3(min(base + int2(i & 1, i >> 1), last), 0);
        if (ViewDepth(tDepthCopy.Load(q)) == 0)
            continue;
        radiance += Outgoing(q);
        count += 1;
    }
    uRadiance[id.xy] = count > 0 ? radiance / count : 0;
    uDepth[id.xy] = d;
    uNormal[id.xy] = float4(n * 0.5 + 0.5, 0);
}

#elif SSGI_PASS == PASS_TRACE

Texture2D<float3> tRadiance : register(t0);
Texture2D<float> tDepth : register(t1);
Texture2D<float4> tNormal : register(t2);
RWTexture2D<float4> uOut : register(u0);

// atan2 by a degree-7 minimax polynomial on [0, 1] (max error about 1e-5 rad): two per sample, the trace's main ALU.
float FastAtan2(float y, float x)
{
    float ax = abs(x), ay = abs(y);
    float a = min(ax, ay) / max(max(ax, ay), 1e-20);
    float s = a * a;
    float r = ((-0.0464964749 * s + 0.15931422) * s - 0.327622764) * s * a + a;
    r = ay > ax ? HALF_PI - r : r;
    r = x < 0 ? PI - r : r;
    return y < 0 ? -r : r;
}

static const float BAYER4[16] = { 0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5 };

// Cosine-weighted measure of a GTAO slice from h = 0 to h (h measured from V, n = projected normal angle):
// ∫ cos(t − n)·|sin t| dt. Monotonic over the hemisphere [n − π/2, n + π/2].
float SliceCdf(float h, float n, float sn, float cn)
{
    return sign(h) * 0.25 * (-cos(2.0 * h - n) + cn + 2.0 * h * sn);
}

// Sectors [round(32·u0), round(32·u1)) of a 32-bit mask.
uint SectorMask(float u0, float u1)
{
    uint a = (uint)round(saturate(u0) * 32.0);
    uint b = (uint)round(saturate(u1) * 32.0);
    if (b <= a)
        return 0;
    uint hi = b >= 32 ? 0xFFFFFFFFu : (1u << b) - 1u;
    return hi & ~((1u << a) - 1u);
}

[numthreads(8, 8, 1)]
void CSTrace(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= g_Size.zw))
        return;
    float depth = tDepth.Load(int3(id.xy, 0));
    if (depth == 0)
    {
        uOut[id.xy] = float4(0, 0, 0, 1);
        return;
    }
    float3 p = HalfViewPosition(id.xy, depth);
    float3 n = normalize(tNormal.Load(int3(id.xy, 0)).xyz * 2.0 - 1.0);
    float3 v = normalize(-p);

    // World radius → half-res pixels: |M22| is NDC per view unit at depth 1, the half-res height spans NDC 2.
    float pxPerUnit = abs(g_Proj.y) * 0.5 * g_Size.w / depth;
    float radiusPx = min(SSGI_RADIUS * pxPerUnit, SSGI_MAX_SCREEN * g_Size.w);
    float fade = saturate((SSGI_FADE_DISTANCE - depth) / (0.25 * SSGI_FADE_DISTANCE));
    if (radiusPx < 1.5 || fade <= 0)
    {
        uOut[id.xy] = float4(0, 0, 0, 1);
        return;
    }
    float radiusWorld = radiusPx / pxPerUnit;
    float radius2 = radiusWorld * radiusWorld;

    float jitterAngle = (BAYER4[(id.y & 3) * 4 + (id.x & 3)] + 0.5) / 16.0;
    // interleaved gradient noise (Jimenez 2014) for the step offsets, decorrelated from the 4×4 angle pattern
    float jitterStep = frac(52.9829189 * frac(dot(float2(id.xy), float2(0.06711056, 0.00583715))));

    float3 gi = 0;
    float visibility = 0;
    float weightSum = 0;
    [loop] for (uint s = 0; s < SSGI_SLICES; s++)
    {
        float phi = (s + jitterAngle) * PI / SSGI_SLICES;
        float2 dirPx = float2(cos(phi), sin(phi));                       // screen, y down
        // the view-space offset at p's depth that this screen direction is (any projection sign)
        float3 d = float3(dirPx * g_Unproj.xy, 0);
        float3 t = normalize(d - v * dot(d, v));                         // slice plane = span(v, t)
        float3 axis = cross(v, t);
        float3 np = n - axis * dot(n, axis);
        float npLength = length(np);
        float sliceN = atan2(dot(np, t), dot(np, v));
        float sn = sin(sliceN), cn = cos(sliceN);
        float lo = SliceCdf(sliceN - HALF_PI, sliceN, sn, cn);
        float total = SliceCdf(sliceN + HALF_PI, sliceN, sn, cn) - lo;    // = cos n + n·sin n ≥ 1
        float invTotal = 1.0 / total;

        uint occluded = 0;
        float3 light = 0;
        [unroll] for (int side = 0; side < 2; side++)
        {
            float2 dir = side == 0 ? dirPx : -dirPx;
            [loop] for (uint j = 0; j < SSGI_STEPS; j++)
            {
                float f = (j + jitterStep) / SSGI_STEPS;
                float2 q = float2(id.xy) + 0.5 + dir * (1.0 + f * f * (radiusPx - 1.0));
                if (any(q < 0) || any(q >= float2(g_Size.zw)))
                    break;
                int3 qi = int3(q, 0);
                float sd = tDepth.Load(qi);
                if (sd == 0)
                    continue;
                float3 sp = HalfViewPosition(qi.xy, sd);
                float3 front = sp - p;
                float dist2 = dot(front, front);
                if (dist2 > radius2 || dist2 < 1e-8)
                    continue;
                float3 back = front + normalize(sp) * SSGI_THICKNESS;      // the same surface, pushed away from the camera
                float hf = FastAtan2(dot(front, t), dot(front, v));
                float hb = FastAtan2(dot(back, t), dot(back, v));
                float h0 = clamp(min(hf, hb), sliceN - HALF_PI, sliceN + HALF_PI);
                float h1 = clamp(max(hf, hb), sliceN - HALF_PI, sliceN + HALF_PI);
                uint mask = SectorMask((SliceCdf(h0, sliceN, sn, cn) - lo) * invTotal,
                                       (SliceCdf(h1, sliceN, sn, cn) - lo) * invTotal);
                uint fresh = mask & ~occluded;
                if (fresh != 0)
                {
                    // a diffuse emitter only lights what is in front of it; seen from behind it only occludes
                    float3 ns = tNormal.Load(qi).xyz * 2.0 - 1.0;
                    float facing = saturate(dot(ns, -front) * rsqrt(dist2) * 2.0 + 0.5);
                    light += (countbits(fresh) / 32.0) * facing * tRadiance.Load(qi);
                }
                occluded |= mask;
            }
        }
        float w = npLength * total;
        gi += w * light;
        visibility += w * (1.0 - countbits(occluded) / 32.0);
        weightSum += w;
    }
    gi = weightSum > 0 ? gi / weightSum : 0;
    visibility = weightSum > 0 ? visibility / weightSum : 1;
    uOut[id.xy] = float4(gi * fade, lerp(1.0, visibility, fade));
}

#elif SSGI_PASS == PASS_BLUR_H || SSGI_PASS == PASS_BLUR_V

Texture2D<float4> tInput : register(t0);
Texture2D<float> tDepth : register(t1);
Texture2D<float4> tNormal : register(t2);
RWTexture2D<float4> uOut : register(u0);

[numthreads(8, 8, 1)]
void CSBlur(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= g_Size.zw))
        return;
#if SSGI_PASS == PASS_BLUR_H
    const int2 axis = int2(1, 0);
#else
    const int2 axis = int2(0, 1);
#endif
    float depth = tDepth.Load(int3(id.xy, 0));
    float4 c = tInput.Load(int3(id.xy, 0));
    if (depth == 0)
    {
        uOut[id.xy] = c;
        return;
    }
    float3 centre = HalfViewPosition(id.xy, depth);
    float3 nc = normalize(tNormal.Load(int3(id.xy, 0)).xyz * 2.0 - 1.0);
    float invTolerance = 1.0 / (SSGI_BLUR_PLANE * depth);
    float4 sum = c;
    float weightSum = 1;
    [unroll] for (int i = -SSGI_BLUR_RADIUS; i <= SSGI_BLUR_RADIUS; i++)
    {
        if (i == 0)
            continue;
        int2 q = int2(id.xy) + axis * i;
        if (any(q < 0) || any(q >= int2(g_Size.zw)))
            continue;
        float dq = tDepth.Load(int3(q, 0));
        if (dq == 0)
            continue;
        float3 nq = tNormal.Load(int3(q, 0)).xyz * 2.0 - 1.0;
        float w = exp(-0.5 * i * i / (SSGI_BLUR_RADIUS * SSGI_BLUR_RADIUS))   // constant per unrolled tap
                * saturate(1.0 - abs(dot(nc, HalfViewPosition(q, dq) - centre)) * invTolerance)
                * NormalWeight(nc, nq);
        sum += w * tInput.Load(int3(q, 0));
        weightSum += w;
    }
    sum /= weightSum;
    uOut[id.xy] = sum;
}

#elif SSGI_PASS == PASS_APPLY

Texture2D<float4> tGi : register(t0);           // half res: rgb bounce light, a visibility
Texture2D<float> tDepth : register(t1);         // half res
Texture2D<float4> tNormal : register(t2);       // half res
Texture2D<float> tDepthCopy : register(t3);     // RTM+0x88
Texture2D<float4> tG0 : register(t4);           // RTM+0x20

void VSApply(uint vertex : SV_VertexID, out float4 position : SV_Position)
{
    float2 uv = float2((vertex << 1) & 2, vertex & 2);
    position = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}

// Viewport at (0, 0), so SV_Position = pixel + 0.5. Half-res texel h was taken from full-res pixel 2h, so pixel p sits
// at half-res coordinate p/2: even pixels on a texel, odd ones between two.
float4 PSApply(float4 position : SV_Position) : SV_Target
{
    int2 pixel = int2(position.xy);
    float d = ViewDepth(tDepthCopy.Load(int3(pixel, 0)));
    if (d == 0)
        discard;
    // full-res pixel p is half-res coordinate p/2 (see below), so HalfViewPosition places it the same way
    float3 p = HalfViewPosition(pixel * 0.5, d);
    float3 n = normalize(ToView(tG0.Load(int3(pixel, 0)).rgb - 0.5));
    if (SSGI_DEBUG == 3)
    {
        return float4(n * 0.5 + 0.5, 0);
    }
    float2 f = pixel * 0.5;
    int2 i0 = int2(floor(f));
    float2 fr = f - i0;
    int2 last = int2(g_Size.zw) - 1;
    float invTolerance = 1.0 / (SSGI_BLUR_PLANE * -p.z);
    float4 sum = 0;
    float weightSum = 0;
    [unroll] for (int k = 0; k < 4; k++)
    {
        int2 o = int2(k & 1, k >> 1);
        int3 q = int3(min(i0 + o, last), 0);
        float bilinear = (o.x ? fr.x : 1 - fr.x) * (o.y ? fr.y : 1 - fr.y);
        float dq = tDepth.Load(q);
        float w = 0;
        if (dq != 0)
        {
            float3 nq = tNormal.Load(q).xyz * 2.0 - 1.0;
            w = saturate(1.0 - abs(dot(n, HalfViewPosition(q.xy, dq) - p)) * invTolerance) * NormalWeight(n, nq);
        }
        // a small plain-bilinear share, so a pixel no neighbour matches still gets their average
        w = bilinear * (w + 1e-3);
        sum += w * tGi.Load(q);
        weightSum += w;
    }
    float4 gi = sum / max(weightSum, 1e-6);
    if (SSGI_DEBUG == 2)
    {
        return float4(saturate(gi.aaa), 0);   // the trace's visibility (diagnostic: not applied anywhere)
    }
    else
    {
        return float4(gi.rgb * SSGI_INTENSITY, 0);
    }
}

#endif
