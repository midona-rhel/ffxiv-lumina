// Lumina Wetness: rain-wet background surfaces, with the game's own wet look, written into the game's own G-buffer before its
// lighting reads it. WetnessFeature runs it as one callback at C/3/0x10 (after the view-position pass at 0x0A, before
// the sun mask at 0x14 and every light): blob-map update and splat (compute), then a full-screen draw.
//
// The wet-surface model is Lagarde's "Water drop 3b - Physically based wet surfaces" (2013, seblagarde.wordpress.com),
// with one global porosity WET_POROSITY instead of his roughness proxy: the game's G-buffer roughness is ≈ 1 on almost
// all background (checked in the debug view), so "rough = absorbent" would call everything absorbent. Until a per-pixel
// signal that separates materials is found, every surface absorbs alike:
//   factor   = lerp(1, 0.2, (1 - metalness) · porosity)
//   albedo  *= lerp(1, factor, wetLevel)                       (porous surfaces darken; metals and smooth ones do not)
//   gloss    = lerp(1, gloss, lerp(1, factor, 0.5 · wetLevel)) (here: roughness · lerp(1, factor, 0.5 · wetLevel))
// and his accumulated-water stage on top: once a surface holds more water than it absorbs, a thin water film forms
// (roughness → WATER_ROUGHNESS, specular → water's F0 0.02, i.e. G1.r 0.5 with the game's F0 of 0.04). Porous surfaces
// absorb first (dark, then shiny); non-porous ones get the film almost at once.
//
// The game's own wet look is KEPT, and this model only adds what the game lacks (drops, splash blobs, running water,
// standing-water film). The game keeps a wetness w in G1.a (background: upward facing × baked sky visibility ×
// g_WetnessParameter[0].x; characters: raised in rain, stopped under a roof or an umbrella, dried after), which its
// lights and composites turn into:
//   roughness  lerp(G1.g, 0.2, wetR),  wetR = saturate((w − 0.2) · 1.25)
//   albedo     lerp(a, a², 0.7 · G1.g · saturate(w · 2.857))      (a = G2², linear)
// Where both change the same property the stronger is taken, not both (Combine): this pass writes the G1.g and G2 that
// the game's own remap turns into min(game's, this model's), G1.a written back as it was. Characters are left to the
// game entirely (this model adds nothing to them). The background's soak (g_Rain.x) is the game's own
// g_WetnessParameter[0].x (WetnessFeature, GameEnvironment.State), so it wets and dries when the game does.
// Floor: where the game's wetness is full (wetR = 1) its roughness is 0.2 whatever G1.g says, so this model's water
// film (WATER_ROUGHNESS) and drops (DROP_ROUGHNESS) cannot get smoother than that there.
//
// Where water comes from:
// - background: the game's soak (its background wetness, WetnessFeature) × the share of rain a face catches × sky exposure;
//   exposure from the rain feature's occlusion map (static scenery height from above; covered when y < height − 0.3),
//   or the G-buffer's baked sky visibility G3.b while that map is not ready;
// - dark blobs: the rain feature's splash hits (world position, landing time) are splatted into a world-anchored
//   top-down blob map around the camera (1 cm texels, toroidal), which spreads each blob a few texels, merges
//   neighbours and dries them from the edge in over WET_DRY_TIME; read on up-facing background with a height check;
// - running water: drops sliding down steep background faces stick-slip along wobbling world-fixed paths, leaving a
//   trail that thins and dries over TRAIL_DRY; on very smooth faces drops gather into beads that grow with the rain,
//   merge and, on steep faces, slide off once full-sized. Drops and beads are water caps (normal from a spherical
//   cap, roughness DROP_ROUGHNESS, water's F0), so they take the game's sun, light and reflection highlights. Sources:
//     · stick-slip motion: Tatarchuk, "Artist-Directable Real-Time Rain Rendering in City Environments", SIGGRAPH 2006
//       course, ch. 3 §3.8, after Kaneda et al. 1999: a drop holds while static friction beats gravity, then slides;
//       the course simulates that on a lattice per window plane. Here it is a stateless function of world position and
//       time (no planes exist in a G-buffer), so the paths cannot swim;
//     · drops are placed by a world-space projection, gated by the face's inclination and masked into streaks. Drip
//       speed is not tied to permeability: roughness varies per texel here, so a per-pixel speed would tear drops
//       apart; drops form on every steep face alike;
//     · scrolling droplet textures (Lagarde, "Water drop 2a", 2012) were not used: they swim on non-planar walls.
//   Not on characters: the G-buffer has no position that moves with an animated body, so world-anchored streaks would
//   slide over it.
// Pixels left alone: everything that is neither background (G0.a·255 in 128..191) nor character (32..95): grass (0)
// keeps the game's look.

// ## Wetness
#define WET_DROP_SIZE 6.0 // [2.0, 20.0] Diameter of the drops running down walls, in millimetres
#define WET_DRY_TIME 120.0 // [10.0, 600.0] Seconds a rain blob (the dark mark where a drop landed) takes to dry; surfaces dry as the game dries them
#define WET_SHEEN 1.0 // [0.0, 1.0] How shiny wet surfaces get in rain.
#define WET_DROPS 1.0 // [0.0, 1.0] How many water droplets sparkle on surfaces.
#define WET_POROSITY 0.5 // [0.0, 1.0] How absorbent surfaces are: 0 sealed (gets a water film at once), 1 like dry sandstone (darkens a lot, film late)
// ## Debug
#define WET_DEBUG 0 // [0, 4] 0 Off; 1 Surface wetness: Shows wetness in red, sky exposure in green and water film in blue.; 2 Game wetness; 3 Water beading; 4 Roof-map comparison

// WET_PASS is defined by WetnessFeature per compiled entry point.
#define PASS_APPLY 1
#define PASS_DEBUG 2
#define PASS_MAP 3
#define PASS_SPLAT 4

static const float MAX_DEPTH = 4000.0;
static const float DEBUG_SCALE = 0.6;
static const float WATER_ROUGHNESS = 0.07;
static const float RUNOFF = 0.8;           // water share a steep face gets from the surface above it
static const float DROP_ROUGHNESS = 0.03;  // a drop's or bead's cap: calm water
static const float TRAIL_DRY = 15.0;       // seconds a drop's wet trail takes to dry to 1/e (re-wetted while it rains)
static const float BEAD_GROW = 30.0;       // seconds of rain at intensity 1 for a bead to reach its full size (×0.67..2)
static const float WATER_SPECULAR = 0.5;   // G1.r: with the lights' F0 0.04 that is water's 0.02
// Geometric specular antialiasing (Kaplanyan et al. 2016, Tokuyoshi & Kaplanyan 2019/2021): a pixel
// whose normal differs from its neighbours' covers many facets, so the lobe widens: α² += min(2σ², κ), α = rough²
// (the game's GGX), σ² = SPEC_AA_SIGMA2 · (|Δn_x|² + |Δn_y|²). Without it a water film (WATER_ROUGHNESS) on a bumpy
// normal map aliases into single-pixel glints that read as glitter.
static const float SPEC_AA_SIGMA2 = 0.25;
static const float SPEC_AA_KAPPA = 0.18;
static const float DARKEST = 0.2;          // Lagarde: a fully porous, soaked surface keeps 0.2 of its albedo
static const float COVER_MARGIN = 0.3;     // yalms below the occlusion height that count as covered (rain feature's rule)

// the blob map (WetnessFeature.MapSize, MapCell): value in bits 20..31 (0..4095), world height in bits 0..19
static const int MAP = 2048;
static const float CELL = 0.01;            // yalms per texel
static const uint VALUE_MAX = 4095;
static const uint SPREAD = 1640;           // value lost per texel of spreading: a blob grows to (0.8..1 − EDGE)/0.4,
static const uint SPREAD_DIAGONAL = 2319;  // 1.25..1.75 cm radius (2.5..3.5 cm across, a drop's splash mark); √2 · SPREAD
static const float EDGE = 0.3;             // value at the blob's edge
static const float HEIGHT_RANGE = 1024.0;  // world y in [-1024, 1024) at 1/512 yalm
static const float HIT_PERIOD = 600.0;     // the rain clock wraps here

cbuffer WetFrame : register(b0)
{
    float4 g_InvView0;   // rows of the main view's rotation (world.j = dot(view − T, row j))
    float4 g_InvView1;
    float4 g_InvView2;
    float4 g_ViewT;      // xyz: the view's translation row
    float4 g_Rain;       // x soak 0..1 (the game's background wetness), y running water 0..1 (the game's rain), z time in seconds, w pixel size per unit view depth
    uint4 g_Size;        // xy render size, z blob decay this frame (value units), w flags (1 spread, 2 occlusion map, 4 blob map)
    int4 g_Origin;       // xy: the blob map's first cell (x, z) this frame; zw: at the last update
    float4 g_Bed;        // occlusion map: uv = world.xz · xy + zw
    float4 g_Hits;       // x: splat hits landed after this time, y: … up to this much later (rain clock), z: 1 = hits bound
    float4 g_Clock;      // x: rain clock (seconds of rain at intensity 1; 0 once dry)
};

uint Mix(uint x)
{
    x ^= x >> 16; x *= 0x7FEB352Du;
    x ^= x >> 15; x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

float4 Rand4(int2 c, uint salt)
{
    uint h = Mix(asuint(c.x) * 0x9E3779B1u ^ Mix(asuint(c.y) + salt * 0x85EBCA77u));
    uint h2 = Mix(h + 0x27D4EB2Fu);
    return float4(h & 0xFFFF, h >> 16, h2 & 0xFFFF, h2 >> 16) / 65536.0;
}

bool InWindow(int2 cell, int2 origin)
{
    int2 r = cell - origin;
    return all(r >= 0) && all(r < MAP);
}

int2 MapTexel(int2 cell)
{
    return cell & (MAP - 1);   // power of two: a positive modulo for negative cells too
}

#if WET_PASS == PASS_MAP

RWTexture2D<uint> uMap : register(u0);

void Grow(int2 t, int2 o, uint cost, inout uint value, inout uint height)
{
    uint n = uMap[(t + o) & (MAP - 1)];
    uint nv = n >> 20;
    if (nv > value + cost)
    {
        value = nv - cost;
        height = n & 0xFFFFF;
    }
}

// Every texel: cleared if its cell entered the window, dried by this frame's decay, and on spread frames grown from
// its 8 neighbours (value − SPREAD per texel of distance, that neighbour's height): each blob widens to a cone that the
// read thresholds at EDGE, so it grows to a round mark, merges with its neighbours, and as every texel decays alike it
// dries from the edge in. Spread frames read neighbours this dispatch may already have grown: the cone's final shape
// is the same, only how many frames it takes varies.
[numthreads(8, 8, 1)]
void CSMap(uint3 id : SV_DispatchThreadID)
{
    int2 t = int2(id.xy);
    int2 cell = g_Origin.xy + ((t - g_Origin.xy) & (MAP - 1));
    uint v = InWindow(cell, g_Origin.zw) ? uMap[t] : 0;
    uint value = v >> 20, height = v & 0xFFFFF;
    value = value > g_Size.z ? value - g_Size.z : 0;
    if (g_Size.w & 1)
    {
        Grow(t, int2(1, 0), SPREAD, value, height);
        Grow(t, int2(-1, 0), SPREAD, value, height);
        Grow(t, int2(0, 1), SPREAD, value, height);
        Grow(t, int2(0, -1), SPREAD, value, height);
        Grow(t, int2(1, 1), SPREAD_DIAGONAL, value, height);
        Grow(t, int2(-1, 1), SPREAD_DIAGONAL, value, height);
        Grow(t, int2(1, -1), SPREAD_DIAGONAL, value, height);
        Grow(t, int2(-1, -1), SPREAD_DIAGONAL, value, height);
    }
    uMap[t] = value == 0 ? 0 : (value << 20) | height;
}

#elif WET_PASS == PASS_SPLAT

Texture2D<float4> tHits : register(t0);
RWTexture2D<uint> uMap : register(u0);

// One thread per ring-buffer slot: hits that landed in the window g_Hits.xy start a blob (one texel; CSMap spreads it).
[numthreads(64, 1, 1)]
void CSSplat(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    tHits.GetDimensions(w, h);
    if (id.x >= w)
        return;
    float4 hit = tHits.Load(int3(id.x, 0, 0));
    if (!(hit.w > 0.0))
        return;
    float age = fmod(hit.w - g_Hits.x + 2.0 * HIT_PERIOD, HIT_PERIOD);
    if (age <= 0.0 || age > g_Hits.y)
        return;
    int2 cell = int2(floor(hit.xz / CELL));
    if (!InWindow(cell, g_Origin.xy))
        return;
    uint hq = (uint)clamp((hit.y + HEIGHT_RANGE) * 512.0, 0.0, 1048575.0);
    float r = Rand4(cell, asuint(hit.w)).x;
    uint value = (uint)(VALUE_MAX * (0.8 + 0.2 * r));
    InterlockedMax(uMap[MapTexel(cell)], (value << 20) | hq);
}

#else   // full-screen passes

Texture2D<float4> tG0 : register(t0);            // copy of G0 taken this frame (normal, shading ID)
Texture2D<float4> tG1 : register(t1);            // copy of G1 (specular, roughness, metal/SSS, the game's wetness)
Texture2D<float4> tG3 : register(t2);            // G3 (b: baked sky visibility)
Texture2D<float4> tViewPosition : register(t3);  // RTM+0x110
Texture2D<float4> tG1Now : register(t4);         // debug: G1 as this pass left it
Texture2D<float> tBed : register(t5);            // the rain feature's occlusion map
Texture2D<uint> tMap : register(t6);             // the blob map
Texture2D<float4> tG2 : register(t7);            // apply: copy of G2 (√albedo)

void VSFull(uint vertex : SV_VertexID, out float4 position : SV_Position)
{
    float2 uv = float2((vertex << 1) & 2, vertex & 2);
    position = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}

float3 ToWorld(float3 v)
{
    float3 u = v - g_ViewT.xyz;
    return float3(dot(u, g_InvView0.xyz), dot(u, g_InvView1.xyz), dot(u, g_InvView2.xyz));
}

float3 DirToWorld(float3 d)
{
    return float3(dot(d, g_InvView0.xyz), dot(d, g_InvView1.xyz), dot(d, g_InvView2.xyz));
}

bool IsSurface(float3 v)
{
    return v.z < -0.01 && v.z > -MAX_DEPTH;
}

uint ShadingId(float a)
{
    return uint(a * 255.0 + 0.5);
}

bool IsBgId(uint id) { return id >= 128 && id <= 191; }
bool IsCharaId(uint id) { return id >= 32 && id <= 95; }

// share of the sky's rain reaching p: the occlusion map (2×2 texels, filtered), else the baked sky visibility.
// The map holds the highest scenery per 2-yalm texel, so a point on a steep face, looked up where it is, is tested
// against its own object's top in the same or the neighbouring texel and counts as covered (horizontal bands down a
// rock). Steep faces are looked up one texel out along their normal instead: what is above the air in front of them.
float Exposure(float3 p, float3 n, float g3b, bool chara)
{
    if ((g_Size.w & 2) == 0)
        return chara ? 1.0 : smoothstep(0.2, 0.7, g3b);
    uint bw, bh;
    tBed.GetDimensions(bw, bh);
    float2 lookup = p.xz;
    if (WET_DEBUG != 4)
    {
        float out2 = dot(n.xz, n.xz);
        if (out2 > 1e-4)
            lookup += n.xz * rsqrt(out2) * saturate(sqrt(out2) * 1.5) / (g_Bed.x * bw);   // up to one texel
    }
    float2 st = (lookup * g_Bed.xy + g_Bed.zw) * float2(bw, bh) - 0.5;
    int2 i = int2(floor(st));
    float2 f = st - i;
    float4 open;
    [unroll] for (int k = 0; k < 4; k++)
    {
        float h = tBed.Load(int3(clamp(i + int2(k & 1, k >> 1), 0, int2(bw, bh) - 1), 0));
        open[k] = (h < -9000.0 || p.y >= h - COVER_MARGIN) ? 1.0 : 0.0;
    }
    return lerp(lerp(open.x, open.y, f.x), lerp(open.z, open.w, f.x), f.y);
}

// the blob map at p (bilinear over the texels whose blob height matches p), 0..1; fp = pixel size in yalms
float BlobValue(float3 p)
{
    float2 st = p.xz / CELL - 0.5;
    int2 i = int2(floor(st));
    float2 f = st - i;
    if (!InWindow(i, g_Origin.xy) || !InWindow(i + 1, g_Origin.xy))
        return 0;
    float4 v;
    [unroll] for (int k = 0; k < 4; k++)
    {
        uint m = tMap.Load(int3(MapTexel(i + int2(k & 1, k >> 1)), 0));
        float h = (m & 0xFFFFF) / 512.0 - HEIGHT_RANGE;
        v[k] = abs(p.y - h) < 0.25 ? (m >> 20) / (float)VALUE_MAX : 0.0;
    }
    // fade towards the window's border (the map recentres in steps)
    float2 r = (p.xz / CELL - g_Origin.xy) / MAP;
    float border = saturate(min(min(r.x, r.y), min(1.0 - r.x, 1.0 - r.y)) * 20.0);
    return border * lerp(lerp(v.x, v.y, f.x), lerp(v.z, v.w, f.x), f.y);
}

// ---- running water and beads (background) ----
//
// Drops are world-anchored: every position below is a function of world position and a clock, never of the screen,
// so nothing swims. Each is drawn as a spherical water cap (normal tilted out towards its rim) with calm-water
// roughness DROP_ROUGHNESS and water's F0; the wet path a drop leaves dries over TRAIL_DRY.

struct Frame
{
    float3 T, B;   // world directions of the plane's u (across) and v (up the face, or z on a flat face)
};

struct Drop
{
    float3 tilt;   // the cap's normal tilt in world space (T·q.x + B·q.y, q = offset from the centre in radii)
    float k;       // sqrt(1 − |q|²): the cap's normal component along the surface normal
    float m;       // coverage
};

void Keep(inout Drop d, float2 q, float m, Frame f)
{
    if (m > d.m)
    {
        q *= min(1.0, 0.95 / max(length(q), 1e-4));
        d.tilt = f.T * q.x + f.B * q.y;
        d.k = sqrt(max(1.0 - dot(q, q), 0.0));
        d.m = m;
    }
}

float Disc(float l, float r, float fp)
{
    return 1.0 - smoothstep(r - 0.5 * fp, r + 0.5 * fp, l);
}

float InvSmoothstep(float y)
{
    return 0.5 - sin(asin(1.0 - 2.0 * y) / 3.0);
}

// Runners down a steep face (Tatarchuk 2006 §3.8 / Kaneda 1999 behaviour, stateless): a drop's head holds while static
// friction beats gravity (frac(ph) < 0.6), then slides one length L. Fallen distance in units of L:
float Fallen(float ph)
{
    return floor(ph) + smoothstep(0.6, 1.0, frac(ph));
}

// uv: x across the face, y = world height. R radius, fp pixel footprint, amount 0..1 (share of columns with a runner).
// trail: the wet path above each head; its age is the exact time since the head passed (inverse of Fallen), so it
// dries and thins over TRAIL_DRY while the head stalls as well as while it slides.
void Runners(float2 uv, float R, float fp, float amount, float t, Frame f, inout Drop d, inout float trail)
{
    float W = 9.0 * R;
    float P = 600.0 * R;
    float col = floor(uv.x / W);
    float4 r = Rand4(int2(col, 0), 11u);
    if (r.x > amount * 0.75)
        return;
    float xc = W * (0.5 + 0.2 * sin(uv.y / R * 0.09 + r.w * 40.0) + 0.1 * sin(uv.y / R * 0.23 + r.x * 17.0));
    float dx = uv.x - col * W - xc;
    if (abs(dx) > 1.5 * R + fp)
        return;
    float L = R * (25.0 + 40.0 * r.y);
    float rate = 0.35 + 0.5 * r.z;
    float ph = t * rate + r.w * 31.0;
    float fall = Fallen(ph) * L;
    float head = P - fmod(fall + r.y * P, P);
    float dy0 = uv.y - P * floor(uv.y / P) - head;
    float dy = dy0 - P * round(dy0 / P);      // the nearest head, signed
    float above = dy0 - P * floor(dy0 / P);   // distance above the last head that passed, 0..P
    float2 q = float2(dx, dy * (dy > 0.0 ? 0.55 : 1.0)) / R;
    Keep(d, q, Disc(length(q) * R, R, fp), f);

    // when did the head pass this point? fallen distance then = fall − above
    float Fp = (fall - above) / L;
    float k = floor(Fp);
    float phPass = k + 0.6 + 0.4 * InvSmoothstep(saturate(Fp - k));
    float age = max(ph - phPass, 0.0) / rate;   // seconds
    float wet = exp(-age / TRAIL_DRY);
    trail = max(trail, Disc(abs(dx), R * (0.12 + 0.33 * wet), fp) * wet);
    // a few beads left behind in the fresh part of the trail
    float seg = 6.0 * R;
    float sk = floor(above / seg);
    float4 b = Rand4(int2(col, sk), 23u);
    if (b.x < 0.45 * WET_DROPS && wet > 0.2)
    {
        float rb = R * (0.2 + 0.25 * b.y) * wet;
        float2 qb = float2(dx - (b.z - 0.5) * 0.4 * R, above - (sk + 0.5) * seg) / max(rb, 1e-6);
        Keep(d, qb, Disc(length(qb) * rb, rb, fp), f);
    }
}

// Beads on very smooth faces (roughness is the only proxy we have for "non-absorbent, water-repellent": glass, metal,
// lacquer, polished stone). Lagarde 2b/3b: water that the surface does not absorb accumulates on it; on such faces it
// stands as drops rather than a film. One candidate bead per cell of a world grid, jittered; it grows with the rain
// clock (radius ∝ √(collected water), from 0 so none pops in), merges with overlapping neighbours (smooth union of
// the caps), and on a steep face, once at full size, slides down three cells (accelerating), shrinking and leaving a
// trail that dries over TRAIL_DRY, while a new bead grows in its place. On flat faces beads grow, merge and stay.
// clock: seconds of rain at intensity 1 (WetnessFeature), so growth follows the rain and stops when it stops.
void Beads(float2 uv, float R, float fp, float clock, bool slides, Frame f, inout Drop d, inout float trail)
{
    float W = 3.0 * R;
    float slideLen = 3.0 * W;
    int2 base = int2(floor(uv / W));
    float h = 1e9;            // smooth union of the beads' signed distances
    float2 grad = 0;          // its gradient (unit, outward)
    float rad = R;            // the blended radius, for the cap's shape
    int top = slides ? 3 : 1;
    [loop] for (int j = -1; j <= top; j++)
    {
        [unroll] for (int i = -1; i <= 1; i++)
        {
            int2 c = base + int2(i, j);
            float4 r = Rand4(c, 41u);
            float4 r2 = Rand4(c, 43u);
            float period = BEAD_GROW * (0.67 + 1.33 * r.z);
            float rmax = R * (0.55 + 0.45 * r.w);
            float2 centre = (c + 0.5 + (r.xy - 0.5) * 0.7) * W;
            float ph = clock / period - r2.x;
            if (ph <= 0.0 || r2.y >= WET_DROPS)   // WET_DROPS: the share of cells with a bead
                continue;
            float radius, fade = 1.0;
            float2 at = centre;
            if (!slides)
            {
                radius = rmax * sqrt(saturate(ph));
            }
            else
            {
                float p = frac(ph);
                if (p < 0.8)
                {
                    radius = rmax * sqrt(p / 0.8);
                }
                else
                {
                    float s = (p - 0.8) / 0.2;
                    at.y -= slideLen * s * s;
                    radius = rmax * (1.0 - 0.4 * s);
                    fade = 1.0 - smoothstep(0.85, 1.0, s);
                }
                // the trail of this cell's last slide: when did the bead pass this height?
                float down = centre.y - uv.y;
                float dxT = abs(uv.x - centre.x);
                if (down > 0.0 && down < slideLen && dxT < rmax)
                {
                    float pPass = 0.8 + 0.2 * sqrt(down / slideLen);
                    if (ph >= pPass)
                    {
                        float age = frac(p - pPass) * period;
                        float wet = exp(-age / TRAIL_DRY);
                        trail = max(trail, Disc(dxT, rmax * (0.15 + 0.3 * wet), fp) * wet);
                    }
                }
            }
            radius *= fade;
            if (radius < 0.05 * R)
                continue;
            float2 o = uv - at;
            float l = max(length(o), 1e-6);
            float sd = l - radius;
            float2 g = o / l;
            // polynomial smooth minimum (k = 0.4 r): overlapping beads join with a neck instead of a crease
            float kk = 0.4 * radius;
            float hm = saturate(0.5 + 0.5 * (h - sd) / kk);
            h = lerp(h, sd, hm) - kk * hm * (1.0 - hm);
            grad = normalize(lerp(grad, g, hm) + 1e-6);
            rad = lerp(rad, radius, hm);
        }
    }
    float m = 1.0 - smoothstep(-0.5 * fp, 0.5 * fp, h);
    if (m > 0.0)
        Keep(d, grad * saturate(1.0 + h / rad), m, f);
}

// faint vertical streaks where water has run, at a scale that survives distance
float Streaks(float2 uv, float R, float fp)
{
    float W = 30.0 * R;
    float col = floor(uv.x / W);
    float4 r = Rand4(int2(col, 0), 37u);
    float x = (uv.x - col * W) / W - 0.5;
    float y = uv.y / (0.8 + 1.2 * r.y) + r.z * 13.0;
    float along = 0.5 + 0.5 * sin(y * 6.2832 + 2.0 * sin(y * 2.7 + r.w * 9.0));
    float width = 0.15 + 0.25 * r.x;
    float lod = saturate(W / fp / 4.0 - 0.5);
    return lod * smoothstep(width, width * 0.4, abs(x)) * along * step(r.w, 0.7);
}

Frame PlaneFrame(float3 n, bool flat, out float3 tu, out float3 tv)
{
    if (flat)
    {
        tu = float3(1, 0, 0);
        tv = float3(0, 0, 1);
    }
    else
    {
        bool alongX = abs(n.x) > abs(n.z);
        tu = alongX ? float3(0, 0, n.x > 0 ? -1 : 1) : float3(n.z > 0 ? 1 : -1, 0, 0);
        tv = float3(0, 1, 0);
    }
    Frame f;
    f.T = normalize(tu - n * dot(n, tu));
    f.B = normalize(tv - n * dot(n, tv) + 1e-6);
    return f;
}

// Everything the model needs for one pixel.
struct Wet
{
    float level;      // Lagarde's WetLevel 0..1 (darkening, gloss)
    float film;       // accumulated water 0..1 (thin film)
    float exposure;
    float porosity;
    float blob;
    float beads;      // 0..1: how strongly this face beads (smoothness)
    float3 normal;    // world normal (encoded), changed only under drops
    bool changed;
    float4 g1;        // the new G1
    float albedo;     // albedo multiplier (linear)
};

// SPEC_AA: the kernel 2σ² (capped at κ) from the normal's change to the right and lower neighbours
float SpecularAaKernel(int2 pixel, float3 n)
{
    int2 last = int2(g_Size.xy) - 1;
    float3 nx = normalize(tG0.Load(int3(min(pixel + int2(1, 0), last), 0)).xyz * 2.0 - 1.0) - n;
    float3 ny = normalize(tG0.Load(int3(min(pixel + int2(0, 1), last), 0)).xyz * 2.0 - 1.0) - n;
    return min(2.0 * SPEC_AA_SIGMA2 * (dot(nx, nx) + dot(ny, ny)), SPEC_AA_KAPPA);
}

// a roughness widened by the kernel in α² = rough⁴
float AaRoughness(float rough, float kernel)
{
    float a2 = rough * rough * rough * rough;
    return sqrt(sqrt(a2 + kernel));
}

Wet Evaluate(int2 pixel, float3 v, float4 g0, float4 g1, bool chara)
{
    Wet o;
    float3 n = normalize(g0.xyz * 2.0 - 1.0);
    float3 p = ToWorld(v);
    float rough = g1.g;
    float metal = g1.b;   // characters with SSS IDs keep a subsurface amount here: they darken less (not porous)
    o.porosity = WET_POROSITY;
    o.exposure = Exposure(p, n, tG3.Load(int3(pixel, 0)).z, chara);
    o.blob = 0;
    o.beads = 0;
    o.normal = g0.xyz;

    // water arriving: background from the soak, the faces' share of the rain and the blobs; characters: the game's own
    float water;
    float runMask = 0, cap = 0, trail = 0;
    if (chara)
    {
        water = saturate(g1.a * 2.5);
    }
    else
    {
        // a face's water: the rain it catches itself (∝ how much it faces up), and on steep faces the runoff of the
        // surface above it, which in lasting rain keeps a wall about as wet as open ground (not on overhangs' undersides)
        float catchRain = saturate(0.3 + 0.7 * n.y);
        float runoff = RUNOFF * (1.0 - smoothstep(0.55, 0.85, abs(n.y))) * saturate((n.y + 0.85) / 0.3);
        water = g_Rain.x * o.exposure * max(catchRain, runoff);
        if ((g_Size.w & 4) && n.y > 0.5)
        {
            o.blob = smoothstep(EDGE, EDGE + 0.08, BlobValue(p));
            water = max(water, o.blob * 0.75);
        }

        float side = 1.0 - smoothstep(0.55, 0.85, abs(n.y));
        float runners = g_Rain.y * o.exposure * side * saturate(water * 2.0) * (1.0 - 0.5 * o.porosity);
        o.beads = (1.0 - smoothstep(0.25, 0.45, rough)) * o.exposure * saturate(g_Rain.x * 10.0);
        if (runners > 0.01 || (o.beads > 0.01 && g_Clock.x > 0.0))
        {
            float3 toEye = -DirToWorld(normalize(v));
            float fp = -v.z * g_Rain.w / max(abs(dot(n, toEye)), 0.25);
            float R = WET_DROP_SIZE * 0.0005;
            float lod = saturate((2.0 * R / fp - 1.5) / 2.5);
            Drop d;
            d.tilt = 0;
            d.k = 1;
            d.m = 0;
            float3 tu, tv;
            float streak = 0;
            if (runners > 0.01)
            {
                Frame f = PlaneFrame(n, false, tu, tv);
                float2 uv = float2(dot(p, tu), p.y);
                streak = Streaks(uv, R, fp) * runners;
                if (lod > 0.0)
                    Runners(uv, R, fp, runners * WET_DROPS, g_Rain.z, f, d, trail);
                trail *= lod;
            }
            if (o.beads > 0.01 && g_Clock.x > 0.0 && lod > 0.0)
            {
                bool flat = abs(n.y) > 0.7;
                Frame f = PlaneFrame(n, flat, tu, tv);
                float2 uv = float2(dot(p, tu), dot(p, tv));
                Drop b;
                b.tilt = 0;
                b.k = 1;
                b.m = 0;
                float bt = 0;
                Beads(uv, R, fp, g_Clock.x, side > 0.5, f, b, bt);
                b.m *= o.beads;
                if (b.m > d.m)
                    d = b;
                trail = max(trail, bt * o.beads * lod);
            }
            cap = d.m * lod;
            if (cap > 0.0)
            {
                float3 capN = normalize(n * d.k + 0.85 * d.tilt);
                o.normal = normalize(lerp(n, capN, cap)) * 0.5 + 0.5;
            }
            runMask = max(max(cap, trail), 0.5 * streak);
            water = max(water, trail);   // a trail is wetter than the face around it: porous faces darken under it
        }
    }

    // Lagarde 3b: wet level darkens (∝ porosity) and glosses; water beyond what the surface absorbs forms a film.
    // On beading faces standing water gathers into the beads instead of a film.
    o.level = saturate(water / 0.4);
    float absorbs = 0.2 + 0.4 * o.porosity;
    float film = saturate((water - absorbs) / 0.4) * (1.0 - 0.7 * o.beads);
    o.film = max(film, runMask);
    float factor = lerp(1.0, DARKEST, (1.0 - metal) * o.porosity);
    o.albedo = lerp(1.0, factor, o.level);
    float r1 = rough * lerp(1.0, factor, 0.5 * o.level);
    float kernel = SpecularAaKernel(pixel, n);
    float sheen = o.film * WET_SHEEN;
    r1 = lerp(r1, min(r1, AaRoughness(WATER_ROUGHNESS, kernel)), sheen);
    r1 = lerp(r1, min(r1, AaRoughness(DROP_ROUGHNESS, kernel)), cap);
    float spec = (!chara && g1.r < 1.0) ? lerp(g1.r, max(g1.r, WATER_SPECULAR), sheen) : g1.r;
    o.g1 = float4(spec, r1, g1.b, g1.a);   // G1.a: the game's own wetness, kept
    o.changed = o.level > 0.002 || o.film > 0.002;
    return o;
}

#if WET_PASS == PASS_APPLY

// The stronger of the game's wet look and this model's, per property (header): this model alone would give roughness
// w.g1.g and albedo a · w.albedo; the game alone lerp(G1.g, 0.2, wetR) and lerp(a, a², k). The targets are their minima;
// the G1.g written is the one the game's roughness remap turns into the target, and the albedo x written (per channel)
// the one its darkening x + k'(x² − x), k' from the G1.g written, turns into the target (the root of that quadratic;
// it is increasing on [0, 1] for k' ≤ 0.7, and x ≤ a since the G1.g written is never above the game's). Where this model
// is the weaker on both, the game's own G1 and G2 come out unchanged.
void Combine(Wet w, float4 g1, float3 g2, out float4 newG1, out float3 g2Mul)
{
    float wet = g1.a;
    float wetR = saturate((wet - 0.2) * 1.25);
    float roughTarget = min(lerp(g1.g, 0.2, wetR), w.g1.g);
    float roughWrite = wetR < 0.999 ? saturate((roughTarget - 0.2 * wetR) / (1.0 - wetR)) : roughTarget;
    roughWrite = min(roughWrite, g1.g);
    float3 a = g2 * g2;
    float3 target = min(lerp(a, a * a, 0.7 * g1.g * saturate(wet * 2.857)), a * w.albedo);
    float k = 0.7 * roughWrite * saturate(wet * 2.857);
    float3 x = k > 1e-4 ? (sqrt((1.0 - k) * (1.0 - k) + 4.0 * k * target) - (1.0 - k)) / (2.0 * k) : target;
    g2Mul = saturate(sqrt(x / max(a, 1e-6)));   // G2 is √albedo, multiplied: √a · √(x / a) = √x
    newG1 = float4(w.g1.r, roughWrite, g1.b, g1.a);
}

struct Targets
{
    float4 g0 : SV_Target0;   // rgb written (normal); alpha is the shading ID and masked off
    float4 g1 : SV_Target1;   // r, g, a written
    float4 g2 : SV_Target2;   // multiplies G2.rgb (√albedo)
};

Targets PSApply(float4 position : SV_Position)
{
    int2 pixel = int2(position.xy);
    float3 v = tViewPosition.Load(int3(pixel, 0)).xyz;
    if (!IsSurface(v))
        discard;
    float4 g0 = tG0.Load(int3(pixel, 0));
    uint id = ShadingId(g0.a);
    bool chara = IsCharaId(id);
    if (!IsBgId(id))
        discard;   // characters: the game's own wet look only
    float4 g1 = tG1.Load(int3(pixel, 0));
    Wet w = Evaluate(pixel, v, g0, g1, false);
    if (!w.changed)
        discard;
    Targets o;
    o.g0 = float4(w.normal, g0.a);
    float3 g2Mul;
    Combine(w, g1, tG2.Load(int3(pixel, 0)).rgb, o.g1, g2Mul);
    o.g2 = float4(g2Mul, 1);
    return o;
}

#elif WET_PASS == PASS_DEBUG

float4 PSDebug(float4 position : SV_Position) : SV_Target
{
    int2 pixel = int2(position.xy);
    float3 v = tViewPosition.Load(int3(pixel, 0)).xyz;
    if (!IsSurface(v))
        return float4(0.2, 0.3, 0.6, 1) * DEBUG_SCALE;
    float4 g0 = tG0.Load(int3(pixel, 0));
    float4 g1 = tG1.Load(int3(pixel, 0));
    if (WET_DEBUG == 2)
    {
        return float4(DEBUG_SCALE * g1.aaa, 1);
    }
    else
    {
        uint id = ShadingId(g0.a);
        bool chara = IsCharaId(id);
        if (!chara && !IsBgId(id))
            return float4(0.3, 0, 0.3, 1) * DEBUG_SCALE;
        Wet w = Evaluate(pixel, v, g0, g1, chara);
    if (WET_DEBUG == 3)
    {
        return float4(DEBUG_SCALE * float3(w.porosity, max(w.porosity, w.beads), max(w.porosity, w.blob)), 1);
    }
    else
    {
        return float4(DEBUG_SCALE * float3(w.level, 0.5 * w.exposure, w.film), 1);
    }
    }
}

#endif
#endif
