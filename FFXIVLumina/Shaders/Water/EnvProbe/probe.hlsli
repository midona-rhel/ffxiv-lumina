// FFXIV Lumina, Water feature, env cube: a cube map around the camera, rasterized by the game itself, that the water reflects
// where its SSR finds nothing (reflection.hlsli), so what is behind or beside the camera, never on screen, shows up.
// Include file: the constants, the cube-face math both sides share, and (unless PROBE_CAPTURE is defined) the water's
// lookup, which needs the water's helpers (ToWorldPos/ToWorldDir) and its cube sampler (sEnv).
//
// How it is filled (Features/EnvProbe/CaptureViews.cs, capture.hlsl): a view slot the game never uses gets a 90°
// camera looking down one cube face, and the game culls and draws its static scenery into a small G-buffer of ours, as
// for the main view. Only basic static geometry: terrain, and BG objects that are static, not small from the cube's
// centre and not entirely near it (Features/EnvProbe/StaticFilter.cs); no characters, VFX, ships, flags or doors. A
// face is drawn only when it is missing, the camera has moved 6 units from where it was drawn, or the weather or the
// Eorzea hour changed.
// The resolve keeps each face's surfaces (albedo, the baked sun visibility, normal, emissive, distance); a relight pass
// lights them as the game's BG composite lights its pixels: albedo × (sun × V² × N·L + ambient SH × its depth fade) +
// emissive, into one radiance cube (rgb, a = distance) that the water reads with one fetch per step. No fog: the water
// fogs the reflection over its whole length (ApplyAtmosphere). Sun shadows: the game's cascade atlas of the frame the
// face is relit in, where a cascade covers the texel (they cover only the main view); unshadowed elsewhere, as the
// game's own mask is outside its cascades (capture.hlsl CubeSunMask).
// Each texel keeps its distance, so the lookup is parallax-corrected: the reflected ray is intersected with the stored
// surface by a linear search along the ray and a secant refine of each change of side (distance impostors: Szirmay-Kalos, Aszódi, Lazányi,
// Premecz, "Approximate Ray-Tracing on the GPU with Distance Impostors", Eurographics 2005, §3), not treated as
// infinitely far as a plain cube map is.

// ---------------------------------------------------------------------------------------------------------------
// Constants. CUBE_RESOLUTION and CUBE_FAR must match Features/EnvProbe/EnvProbeService.cs (CubeResolution, CubeFar),
// which also fixes the faces per frame (1) and the camera move that makes a face due.

#define CUBE_RESOLUTION       256     // texels per face edge
#define CUBE_FAR              700.0   // how far (units) the cube's faces see (beyond it the water falls back to the sky map or the game's environment)
#define CUBE_STRENGTH         1.0     // how far the cube replaces the fallback where it saw something
#define PROBE_WATER_FAR       3000.0  // the water plane reaches this far (units)
#define PROBE_STEPS           16      // linear search steps along the reflected ray (log-spaced from PROBE_NEAR to CUBE_FAR)
#define PROBE_NEAR            0.25    // the first step's distance (units)
#define PROBE_REFINE          3       // secant steps per sign change
#define PROBE_CROSSINGS       2       // sign changes refined at most (each PROBE_REFINE fetches)

// D3D cube face texel → direction (world axes; u, v in [-1, 1] across the face, v down)
float3 ProbeFaceDir(uint face, float2 uv)
{
    float u = uv.x, v = uv.y;
    float3 d;
    if (face == 0)      d = float3(1, -v, -u);
    else if (face == 1) d = float3(-1, -v, u);
    else if (face == 2) d = float3(u, 1, v);
    else if (face == 3) d = float3(u, -1, -v);
    else if (face == 4) d = float3(u, -v, 1);
    else                d = float3(-u, -v, -1);
    return normalize(d);
}

// the face a direction lands on (the inverse of ProbeFaceDir's face choice)
uint ProbeDirFace(float3 d)
{
    float3 a = abs(d);
    if (a.x >= a.y && a.x >= a.z)
        return d.x > 0 ? 0 : 1;
    if (a.y >= a.z)
        return d.y > 0 ? 2 : 3;
    return d.z > 0 ? 4 : 5;
}

// unit normal ↔ octahedral coordinates in [-1, 1]² (Cigolle et al., "A Survey of Efficient Representations for
// Independent Unit Vectors", JCGT 2014)
float2 OctEncode(float3 n)
{
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    float2 o = n.xy;
    if (n.z < 0)
        o = (1.0 - abs(n.yx)) * float2(n.x >= 0 ? 1 : -1, n.y >= 0 ? 1 : -1);
    return o;
}
float3 OctDecode(float2 o)
{
    float3 n = float3(o, 1.0 - abs(o.x) - abs(o.y));
    float t = saturate(-n.z);
    n.xy += float2(n.x >= 0 ? -t : t, n.y >= 0 ? -t : t);
    return normalize(n);
}

#ifndef PROBE_CAPTURE
// Bound by EnvProbeService.RecordBind around the water surface draws (TextureSlots.ProbeColor / ProbeFrame).
TextureCube<float4> tProbeRadiance : register(SLOT_PROBE_COLOR);   // rgb lit radiance (0 where nothing was seen); a distance: 0 nothing, < 0 the water plane
cbuffer ProbeFrame : register(SLOT_PROBE_FRAME)
{
    float4 ProbeFace[6];   // per face: world position it was drawn from; w: 1 if it holds this zone's surroundings
};

// The distance the cube saw along dir: the mean of the four texels around it that saw a surface (the water plane and
// nothing count as nothing), 0 if none did; coverage: how many of the four did (0..1). One fetch.
float ProbeSeen(float3 dir, out float coverage)
{
    float4 d = tProbeRadiance.GatherAlpha(sEnv, dir);
    float4 seen = d > 0.0 ? 1.0 : 0.0;
    float n = dot(seen, 1.0);
    coverage = n * 0.25;
    return n > 0.0 ? dot(d * seen, 1.0) / n : 0.0;
}

// The stored-surface test at distance t along the ray from Pw: f = |q - C| - (the distance the cube stored towards q),
// q = Pw + Rw t, C the position the face q falls on was drawn from (chosen by q's direction from C0). f < 0: q is in front
// of what the cube saw there, f >= 0: behind it, hidden from the cube; a texel that saw nothing gives -1e4 (in front).
float ProbeTest(float3 Pw, float3 Rw, float3 C0, float t, out float3 C, out float3 dir, out float dist, out float c)
{
    float3 q = Pw + Rw * t;
    C = ProbeFace[ProbeDirFace(q - C0)].xyz;
    dir = normalize(q - C);
    dist = ProbeSeen(dir, c);
    return dist > 0 ? length(q - C) - dist : -1e4;
}

// The cube's reflection along R (view space, normalised) from water point P (view space): linear colour (rgb) and how
// much of it to use (a); hitDist: the distance from P to what it shows (1e4: nothing). seen: how much the caller should
// fall back to the game's own environment rather than the sky: 1 where the ray ends hidden from the cube behind a surface
// near its end (what the ray meets there is unknown), and where a surface it meets is not used (the edge of what the cube
// saw, under the water); 0 where the ray ends in front of everything the cube saw, or hidden behind a surface much nearer
// (less than half the way: the ray most likely passed behind it into open sky).
float4 ProbeReflection(float3 P, float3 R, float roughness, out float hitDist, out float seen)
{
    hitDist = 1e4;
    seen = 0;
    float3 Pw = ToWorldPos(P);
    float3 Rw = normalize(ToWorldDir(R));
    // A linear search along the ray (log-spaced: near steps short, far ones long) for where f changes sign, each change
    // refined by a secant search (Szirmay-Kalos et al. 2005, §3) and kept only if the stored surface there lies on the
    // ray: a change of sign is a hit only where the stored surface is continuous across it. Where the ray passes behind
    // a silhouette (into or out of space the cube cannot see) the stored distance jumps and the refined point is off the
    // ray; the search goes on past it. A change from behind to in front is a hit too: the ray leaving hidden space
    // through the surface that hides it (a ray from under a pier, through its deck).
    // Why a search rather than one lookup: a single guess from the cube's centre along R sees sky for rays rising past
    // nearby scenery and misses the hit; and taking the first change of sign as the hit takes rays passing behind a
    // silhouette for hits on its near face, which shows as a pale strip beside the object.
    float3 C0 = ProbeFace[ProbeDirFace(Rw)].xyz;
    float3 C = C0, dir = Rw;
    float c = 0, dist = 0;
    float3 Cj, dirj;
    float dj, cj;
    float tPrev = 0;
    float fPrev = ProbeTest(Pw, Rw, C0, PROBE_NEAR * 0.5, Cj, dirj, dj, cj);
    bool hit = false;
    int refines = 0;
    [loop]
    for (int j = 0; j < PROBE_STEPS && !hit; ++j)
    {
        float tj = PROBE_NEAR * pow(CUBE_FAR / PROBE_NEAR, j / (PROBE_STEPS - 1.0));
        float fj = ProbeTest(Pw, Rw, C0, tj, Cj, dirj, dj, cj);
        // a sign change between two steps that both saw a surface (sky to surface is a silhouette, never a hit)
        if ((fj >= 0) != (fPrev >= 0) && fj > -1e3 && fPrev > -1e3 && refines < PROBE_CROSSINGS)
        {
            ++refines;
            float ta = tPrev, fa = fPrev, tb = tj, fb = fj;
            [unroll]
            for (int k = 0; k < PROBE_REFINE; ++k)
            {
                float t = ta + (tb - ta) * saturate(fa / (fa - fb));
                float f = ProbeTest(Pw, Rw, C0, t, C, dir, dist, c);
                if ((f >= 0) == (fa >= 0)) { ta = t; fa = f; }
                else                       { tb = t; fb = f; }
            }
            // on the ray: the stored point ahead of the water point and within about two texels of the ray (a texel
            // spans (π/2) / CUBE_RESOLUTION radians)
            float3 e = C + dir * dist - Pw;
            float along = dot(e, Rw);
            float tol = 0.5 + 3.0 * dist * 1.5708 / CUBE_RESOLUTION;
            hit = dist > 0 && along > 0 && length(e - Rw * along) < 2.0 * tol;
        }
        tPrev = tj;
        fPrev = fj;
    }
    if (!hit)
    {
        // ends hidden behind a surface much nearer the cube than the ray's end: the ray passed behind it (its crossing was
        // off the ray), so what it meets is most likely open sky, as for rays that end in front; hidden behind a surface
        // near its end: unknown, the game's environment
        seen = fPrev >= 0 && dj >= 0.5 * length(Pw + Rw * tPrev - Cj) ? 1.0 : 0.0;
        return 0;
    }
    if (ProbeFace[ProbeDirFace(dir)].w <= 0)
        return 0;
    seen = smoothstep(0.0, 0.5, c);
    // how much of it to use: every test a soft weight, never a cut (a hard accept/reject per texel draws the cube's
    // texels as square, stair-stepped patches on the water)
    float3 e = C + dir * dist - Pw;
    float along = dot(e, Rw);
    float off = length(e - Rw * along);
    float tol = 0.5 + 3.0 * dist * 1.5708 / CUBE_RESOLUTION;
    float w = smoothstep(0.25, 0.75, c)                         // coverage: edges of what the cube saw fade out
            * (1.0 - smoothstep(tol, 2.0 * tol, off))           // on the ray, within the texels' size
            * (1.0 - smoothstep(0.15, 0.3, off / along))        // ahead of the water point, not beside it
            * smoothstep(-0.5, -0.25, e.y);                     // not under the water
    if (w <= 0)
        return 0;
    hitDist = length(e);
    // unseen texels hold 0: the bilinear colour over the seen share is the seen texels' colour
    float3 radiance = tProbeRadiance.SampleLevel(sEnv, dir, 0).rgb / max(c, 0.25);
    return float4(radiance, w * CUBE_STRENGTH);
}
#endif
