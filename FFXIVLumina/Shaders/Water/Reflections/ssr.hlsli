// FFXIV Lumina, Water feature, reflections: per-pixel screen-space reflection (include file, functions only).
//
// Two parts:
// - SsrMarch: the march itself, written against SsrProject / SsrScene / SsrHiZ only.
// - LuminaSSR: the water's use of it (g_CameraParameter rows 18, 19, 21, g_WaterParameter[3], [18], tVPosition,
//   tRefraction, Decode(), and Lumina's depth pyramid at SLOT_SSR_HIZ).
// Everything is view space (camera at the origin, looking down -z).
//
// The ray's two ends are projected; uv and k = 1/w are linear along it in screen space (McGuire & Mara, "Efficient
// GPU Screen-Space Ray Tracing", JCGT 2014). It is walked through a closest-surface pyramid (hiz.hlsl; Uludag, "Hi-Z
// Screen-Space Cone-Traced Reflections", GPU Pro 5): in each cell, if the ray stays in front of the closest surface
// it skips to the cell's exit and climbs a level, otherwise it first moves along the ray to where it reaches the cell's
// closest depth (the min-depth plane intersection; the part in front of it cannot hit anything there) and then
// descends; at single pixels it is tested exactly. The march starts at level 2 (4-pixel cells) and climbs to level 8
// (256-pixel cells). A ray over the sky thus ends in a few steps instead of a full linear march (most of the cost of
// reflecting open water), and nothing thin between two steps is jumped over.
//
// Hit validation: a depth buffer is one layer, so a ray that passes BEHIND a near object (the player's mount) finds
// itself "behind the scene" there although it never touched it. Accepting any sample behind the scene by less than the
// depth one step covers would accept the mount (far steps cover tens of units) and smear its silhouette into the
// water. So a pixel is a hit only if the ray's nearest point inside that pixel is at most SSR_THICKNESS behind the
// surface there. A ray behind an occluder fails that, is flagged occluded and walks on: it can still hit what lies
// beyond the occluder's silhouette, and if it hits nothing the reflection falls back to the environment. (Thickness
// validation as in Stachowiak, "Stochastic Screen-Space Reflections", SIGGRAPH 2015 Advances.)
//
// Depth source: g_SamplerVPosition, the view-space position of the opaque scene before the water (RGBA16F, full
// resolution; the pyramid above it is Lumina's own, hiz.hlsl). The water itself is not in it, nor transparents drawn
// after it. Colour: g_SamplerRefractionMap, the scene colour copied before the water.

// ---------------------------------------------------------------------------------------------------------------
// Constants

#define SSR_STEPS             40      // most steps per ray through the depth pyramid (a ray over open sky needs a few;
                                      // fewer let rays under piers run out and draw vertical drips; rays that still
                                      // run out are left to the background: LuminaSSR's exhausted)
#define SSR_DISTANCE          300.0   // longest reflected ray (units)
#define SSR_THICKNESS         1.0     // how far (units) behind a surface a ray still counts as hitting it; larger: fewer holes, more smearing behind objects
#define SSR_EDGE_FADE         0.08    // share of the screen over which hits fade at its edges

// pyramid level the march starts at and the highest it climbs to (hiz.hlsl builds 8 mips
// from half resolution: levels 1..8), plane advance on (see above), pixels walked behind an occluder before giving up,
// fade of rays toward the camera
#define SSR_START_LEVEL       2
#define SSR_TOP_LEVEL         8
#define SSR_PLANE_ADVANCE     1
#define SSR_BEHIND_PIXELS     12
#define SSR_FACING_FADE       0.6

Texture2D<float> tSsrHiZ : register(SLOT_SSR_HIZ);   // Lumina's depth pyramid (hiz.hlsl)

// Homogeneous screen position of view-space p: xy = uv, z = k = 1 / w (w = clip w, > 0 in front of the camera)
float3 SsrProject(float3 p)
{
    float4 p4 = float4(p, 1);
    float k = 1.0 / dot(Camera[21], p4);
    return float3(dot(Camera[18], p4) * k * 0.5 + 0.5, dot(Camera[19], p4) * k * -0.5 + 0.5, k);
}

// view-space position of the opaque scene at pixel px
float3 SsrScene(int2 px) { return tVPosition.Load(int3(px, 0)).xyz; }

// closest k (1/w) of the scene in cell c of march level l: level 0 is the pixel itself, level l ≥ 1 is pyramid mip l - 1
float SsrHiZ(int2 c, int l)
{
    float k = 0.0;
    [branch] if (l > 0)
        k = tSsrHiZ.Load(int3(c, l - 1));
    else
    {
        float3 p = SsrScene(c);
        k = p.z > -1e-3 ? 0.0 : 1.0 / max(dot(Camera[21], float4(p, 1)), 1e-4);
    }
    return k;
}

// What the march needs besides the ray
struct SsrSetup
{
    float2 size;        // render size in pixels (viewport uv · size = pixel of the position buffer)
    float2 maxUv;       // valid viewport uv rect [0, maxUv]
    float3 planeN;      // scene points more than planeBias below the plane through the ray's origin with this
    float planeBias;    //   normal are not surfaces for the ray (the water's bed); planeN = 0: no plane
    float4 exclude;     // view-space sphere (xyz, radius w) whose scene points the ray passes through (w = 0: none)
    float thickness;
    int steps;
    int startLevel;     // pyramid level the march starts at
    int topLevel;       // highest pyramid level it climbs to
    bool planeAdvance;  // move to a blocked cell's closest depth before descending
};

struct SsrResult
{
    float2 uv;
    float3 pos;       // view-space hit point (the scene's)
    bool found;
    bool occluded;    // the ray went behind something it could not be shown to hit (the answer is hidden)
    bool complete;    // no hit, and the whole ray was on screen and walked to its end: nothing is in the way
    bool degenerate;  // the ray runs along a view ray (less than a pixel on screen): uv is that pixel
    bool exhausted;   // no hit, and the march ran out of steps before the ray's end: what is in the way is unknown
    float2 endUv;     // where the ray ends on screen
    int steps;        // march steps taken
};

// The first surface along P + t·R, t in (0, tMax] (view space, R normalised), as far as the screen shows it
SsrResult SsrMarch(float3 P, float3 R, float tMax, SsrSetup st)
{
    SsrResult res = (SsrResult)0;

    // shorten the ray so its end stays in front of the camera (clip w is affine in the point: w0 + t·dw)
    float3 a = SsrProject(P);
    float t = tMax;
    float w0 = 1.0 / a.z;
    float dw = 1.0 / SsrProject(P + R).z - w0;
    if (dw < 0.0)
        t = min(t, (w0 - 0.2) / -dw);
    if (t <= 0.0 || w0 <= 0.0)
        return res;
    float3 b = SsrProject(P + R * t);

    // clip the screen segment to the valid rect [0, maxUv] at both ends (Liang-Barsky; uv and k stay linear)
    float2 d = b.xy - a.xy;
    bool2 flat = abs(d) < 1e-7;
    float2 inv = 1.0 / (flat ? 1.0 : d);
    float2 e0 = flat ? (a.xy >= 0.0 && a.xy <= st.maxUv ? -1e9 : 1e9) : (0.0 - a.xy) * inv;
    float2 e1 = flat ? 1e9 : (st.maxUv - a.xy) * inv;
    float sIn = max(0.0, max(min(e0.x, e1.x), min(e0.y, e1.y)));
    float sOut = min(1.0, min(max(e0.x, e1.x), max(e0.y, e1.y)));
    if (sIn >= sOut)
        return res;
    float3 a0 = a;
    a = lerp(a0, b, sIn);
    b = lerp(a0, b, sOut);
    res.endUv = b.xy;

    // in pixels: p(s) = A + s·D, k(s) = lerp(a.z, b.z, s), s in [0, 1]
    float2 A = a.xy * st.size;
    float2 D = (b.xy - a.xy) * st.size;
    float len = max(abs(D.x), abs(D.y));
    if (len < 1.0)
    {
        res.degenerate = true;
        res.uv = a.xy;
        return res;
    }
    float2 invD = 1.0 / (abs(D) < 1e-6 ? 1e-6 : D);   // a zero component: that boundary is never the nearest
    float2 forward = D >= 0.0 ? 1.0 : 0.0;
    float nudge = 0.02 / len;                           // 0.02 pixel past a boundary, so the next cell is entered

    // start past the origin's own pixel (or at the screen edge where the ray enters)
    float2 sb0 = (floor(A) + forward - A) * invD;
    float s = sIn > 0.0 ? nudge : min(sb0.x, sb0.y) + nudge;
    int level = st.startLevel;
    int behind = 0;
    [loop]
    for (int i = 0; i < st.steps && s < 1.0; ++i)
    {
        float2 p = A + D * s;
        float cellSize = exp2((float)level);
        float2 cell = floor(p / cellSize);
        float2 sb = ((cell + forward) * cellSize - A) * invD;
        float sExit = min(min(sb.x, sb.y), 1.0);
        float kIn = lerp(a.z, b.z, s), kOut = lerp(a.z, b.z, sExit);
        float kCell = SsrHiZ(int2(cell), level);
        if (min(kIn, kOut) >= kCell)
        {
            // in front of everything in this cell: skip it, look wider
            s = sExit + nudge;
            level = min(level + 1, st.topLevel);
            continue;
        }
        if (level > 0)
        {
            // the part of the ray still in front of the cell's closest surface cannot hit anything in it: move to
            // where it reaches that depth (k = 1/w falls along a ray going away from the camera) before looking
            // closer (Uludag, GPU Pro 5, 2014: the min-depth plane intersection)
            if (st.planeAdvance && kIn > kCell && b.z < a.z)
                s = clamp((kCell - a.z) / (b.z - a.z), s, sExit);
            level--;   // something in this cell may be hit: look closer
            continue;
        }
        // one pixel, the ray reaches behind its surface: a hit if its nearest point here is within the thickness
        float3 scene = SsrScene(int2(cell));
        bool below = dot(scene - P, st.planeN) < -st.planeBias;
        float3 e = scene - st.exclude.xyz;
        bool excluded = dot(e, e) < st.exclude.w * st.exclude.w;
        if (!below && !excluded)
        {
            float wScene = 1.0 / kCell;
            float wNear = 1.0 / max(kIn, kOut);
            if (wNear - wScene < st.thickness + 0.002 * wScene)   // + the half-float precision of positions
            {
                res.uv = (cell + 0.5) / st.size;
                res.pos = scene;
                res.found = true;
                res.steps = i + 1;
                return res;
            }
            res.occluded = true;   // behind an occluder: walk on, it may come out on the other side
        }
        else if (excluded)
            res.occluded = true;   // what is behind an excluded object is not known
        // Behind something, the walk goes pixel by pixel. Past a thin thing (a post) the ray may still hit what is
        // beyond it; behind a large one (a boat, the mount) it rarely comes out, so give up after a few pixels.
        if (res.occluded && ++behind > SSR_BEHIND_PIXELS)
            break;
        s = sExit + nudge;         // stay at full resolution while behind it
    }
    res.complete = s >= 1.0 && sIn == 0.0 && sOut == 1.0;
    res.exhausted = s < 1.0 && i >= st.steps;
    res.steps = i;
    return res;
}

// Screen-space reflection of the ray from surface point P along R (both view space, R normalised, the wave-bent
// reflected direction), Ng the water's geometric normal (view space).
// Returns the decoded linear colour of the scene where the ray hits and the confidence (0: no hit); hitDist: the
// distance from P to the hit (1e4 for the sky or no hit).
float4 LuminaSSR(float3 P, float3 R, float3 Ng, out float hitDist)
{
    hitDist = 1e4;
    // Render scale (dynamic resolution, FSR/DLSS): the game's water shaders map a viewport uv to a pixel with
    // g_WaterParameter[3].xy (the render size) and a pixel to a texture uv with [3].zw (1 / the allocated size),
    // clamped to [18].xy. The march works in viewport uv and render pixels; only the colour fetch uses texture uv.
    SsrSetup st;
    st.size = Water[3].xy;
    st.maxUv = 1.0 - 0.5 / Water[3].xy;
    st.planeN = Ng;
    st.planeBias = 0.05 + 0.002 * -P.z;   // the bed and anything under the surface are not reflected
    st.exclude = 0;
    st.thickness = SSR_THICKNESS;
    st.steps = SSR_STEPS;
    st.startLevel = SSR_START_LEVEL;
    st.topLevel = SSR_TOP_LEVEL;
    st.planeAdvance = SSR_PLANE_ADVANCE != 0;
    SsrResult h = SsrMarch(P, R, SSR_DISTANCE, st);
    float2 toTexture = Water[3].xy * Water[3].zw;   // viewport uv → texture uv
    if (!h.found)
    {
        // Nothing in the way: what lies beyond the ray is the sky or far land. For a direction at infinity the
        // camera sees it at the projection of (R, 0), so if that pixel is sky, or scenery farther than the ray
        // reached, it is what the water reflects there (open water at grazing angles reflects the real sky instead
        // of the blurred baked cube). Not where the ray went behind something, ran out of steps before its end (the
        // vertical drips under piers: the background, with its occluded fallback, decides there) or the direction is
        // off screen.
        if (h.occluded || h.exhausted)
            return 0;
        float w = dot(Camera[21].xyz, R);
        if (w <= 1e-3)
            return 0;
        float2 uvInf = float2(dot(Camera[18].xyz, R) / w * 0.5 + 0.5, dot(Camera[19].xyz, R) / w * -0.5 + 0.5);
        if (any(uvInf < 0.0) || any(uvInf > st.maxUv))
            return 0;
        float3 far = SsrScene(int2(uvInf * st.size));
        if (far.z <= -1e-3 && length(far) < length(P) + SSR_DISTANCE)
            return 0;
        float3 sky = Decode(tRefraction.SampleLevel(sRefraction, min(uvInf * toTexture, Water[18].xy), 0).rgb);
        float2 skyEdge = saturate(min(uvInf, st.maxUv - uvInf) / max(st.maxUv * SSR_EDGE_FADE, 1e-4));
        return float4(sky, skyEdge.x * skyEdge.y);
    }

    float3 color = Decode(tRefraction.SampleLevel(sRefraction, min(h.uv * toTexture, Water[18].xy), 0).rgb);

    // fades: near the screen edges, toward the end of the ray, and for rays heading toward the camera (their
    // continuation is behind the camera or off screen, so what they find is the least reliable)
    float2 edge = saturate(min(h.uv, st.maxUv - h.uv) / max(st.maxUv * SSR_EDGE_FADE, 1e-4));
    float conf = edge.x * edge.y;
    conf *= 1.0 - smoothstep(0.75, 1.0, length(h.pos - P) / SSR_DISTANCE);
    conf *= saturate(1.0 - R.z / SSR_FACING_FADE);
    hitDist = length(h.pos - P);
    return float4(color, conf);
}
