// Lumina Skylighting: how much of the sky each BG pixel sees, from orthographic depth captures of the scenery taken
// along sky directions around the camera, fed into the game's own sky-visibility channel so its ambient (diffuse SH and
// the probe-modulated environment specular) is occluded under roofs, overhangs, trees and in canyons.
//
// The technique:
// - An orthographic depth map of the static scenery is rendered along one sky direction d at a time, the directions
//   following an R2 low-discrepancy sequence over a cone around the zenith (here: the game's own renderer draws BG and
//   terrain into a capture view, Features/EnvProbe/CaptureViews.cs, aimed by TopDownCapture).
// - A 3D grid of probes around the camera (scrolling: a probe keeps its texel while its cell stays in the window) tests
//   each new map like a shadow map: V(d) = 1 if nothing in the map is between the probe and the sky along d. V·Y(d)
//   (L1 spherical harmonics, the sample weighted by the cone's solid angle) is averaged per probe over the captures, so
//   each probe holds the visible part of the sky as L1 SH. Probes entering the window start as the open sky.
// - Per pixel: the 8 probes around the point (offset half a cell along the normal), those behind the surface nearly
//   ignored (they sit inside the ground or wall), trilinear weights; the cosine-lobe irradiance of the probes' SH is
//   divided by that of the open cone with the same normal (so an open wall keeps the game's ambient as it is), and
//   remapped as Vmin + (1 − Vmin)·V.
// Captures are amortised by SkylightingFeature: a burst when the probes are new or the camera has moved, then none
// while the camera stays (only static scenery is captured, so converged probes stay right).
//
// Where it goes in: the game's BG composite (bg_composite/ps0, stage 6) scales each probe's ambient SH and the mode-0
// environment specular by the G-buffer's baked per-object sky visibility G3.b, and blends towards its occluded ambient
// colour (g_BGAmbientParameter.rgb) as G3.b falls. A full-screen pass at C/3/0x5E8 (after the sun-mask pass, which also
// reads G3.b, and after SSGI) writes G3.b = min(G3.b, Vmin + (1 − Vmin)·V) with a MIN blend on blue only. Characters'
// composite does not read G3 and is not affected. SSGI's AO multiplies on top in the composite; neither touches the other.

// ## Skylighting
// SKYLIGHT_MIN_VISIBILITY: share of the sky light still reaching fully covered surfaces (bounce off the surroundings)
#define SKYLIGHT_MIN_VISIBILITY 0.15 // [0, 1] Changes how dark fully covered places get.
// ## Debug
// SKYLIGHT_DEBUG: 1 sky visibility as grey; 2 the last capture as a shadow map; 3 G3.b = 0 everywhere; 4 the zone bed map (TopDownCapture): green matches, red something above, blue pixel above, grey nothing baked
#define SKYLIGHT_DEBUG 0 // [0, 4] 0 Off; 1 Sky visibility: Bright where the sky is visible.; 2 Last capture: Dark where something blocks the sky.; 3 No sky light: Removes the sky light everywhere.; 4 Ground map: Green where the ground map matches.

// SKY_PASS is defined by SkylightingFeature per compiled entry point.
#define PASS_UPDATE 1
#define PASS_APPLY 2
#define PASS_DEBUG 3

// The probe grid (SkylightingFeature.Grid*, Cell*): 128 × 32 × 128 probes, 1.5 yalms apart horizontally, 2 vertically,
// stored in one R32_UINT atlas: texel (x + 128·y, z + 128·band); band 0 = SH (c0, cx) as two halves, band 1 = (cy, cz),
// band 2 = the number of captures averaged.
static const int3 GRID = int3(128, 32, 128);
static const float3 CELL = float3(1.5, 2.0, 1.5);
static const float BIAS = 0.6;            // yalms: a probe this close behind the captured surface still counts as seeing
static const float MAX_DEPTH = 4000.0;    // view depth beyond this is sky
static const float Y0 = 0.282095, Y1 = 0.488603;
static const float PI = 3.14159265;
static const float DEBUG_SCALE = 0.6;   // debug views write the HDR scene colour (white is about 1 in daylight)

cbuffer SkyFrame : register(b0)
{
    float4 g_InvView0;   // world.j = dot(view − T, R row j): rows of the main view's rotation
    float4 g_InvView1;
    float4 g_InvView2;
    float4 g_ViewT;      // xyz: the main view's translation row
    float4 g_CapRight;   // the capture camera: right, up, forward (it looks along forward = −d), eye position
    float4 g_CapUp;
    float4 g_CapForward;
    float4 g_CapEye;
    float4 g_CapProj;    // its projection's P11, P22, P41, P42 (row vectors): NDC xy from view xy
    float4 g_CapDepth;   // P33, P43, P34, P44: view z from depth
    float4 g_Dir;        // xyz: the capture direction d (towards the sky); w: the cone's solid angle
    float4 g_Open;       // the open cone's SH (c0, cx, cy, cz)
    int4 g_Origin;       // xyz: the grid's first cell this update; w: 1 = a capture to add
    int4 g_OldOrigin;    // xyz: the grid's first cell at the previous update; w: 1 = reset every probe
    uint4 g_Size;        // xy render size, z capture resolution, w most captures averaged per probe
    float4 g_Bed;        // the bed map's uv = world.xz · xy + zw (debug view 4)
};

float3 ToWorld(float3 v)
{
    float3 u = v - g_ViewT.xyz;
    return float3(dot(u, g_InvView0.xyz), dot(u, g_InvView1.xyz), dot(u, g_InvView2.xyz));
}

bool IsSurface(float3 p)
{
    return p.z < -0.01 && p.z > -MAX_DEPTH;
}

// BG and terrain write (128 + id)/255 into G0.a; characters (32 + id)/255; grass 0
bool IsBg(float a)
{
    return a * 255.0 >= 127.5;
}

int2 Atlas(int3 cell, int band)
{
    int3 t = cell & (GRID - 1);   // power-of-two sizes: a positive modulo for negative cells too
    return int2(t.x + GRID.x * t.y, t.z + GRID.z * band);
}

bool InGrid(int3 cell, int3 origin)
{
    int3 r = cell - origin;
    return all(r >= 0) && all(r < GRID);
}

float4 Unpack(uint a, uint b)
{
    return float4(f16tof32(a), f16tof32(a >> 16), f16tof32(b), f16tof32(b >> 16));
}

// Cosine-lobe irradiance of L1 SH c around n (π·Y0·c0 + 2π/3·Y1·c1·n)
float Irradiance(float4 c, float3 n)
{
    return PI * Y0 * c.x + (2.0 * PI / 3.0) * Y1 * dot(c.yzw, n);
}

// Sky visibility for normal n from the probes' SH: their irradiance over the open cone's, faded to 1 where the open
// cone barely reaches the normal (L1 of a cap is no good for downward normals; the game's own value stays there).
float Visibility(float4 c, float3 n)
{
    float open = Irradiance(g_Open, n);
    float up = Irradiance(g_Open, float3(0, 1, 0));
    float ratio = saturate(Irradiance(c, n) / max(open, 1e-4));
    return lerp(1.0, ratio, saturate(open / (0.4 * up)));
}

// The capture's depth map as a shadow map: 1 = nothing between p and the sky along d (2×2 texels, filtered),
// -1 = p is outside the capture.
float CaptureVisible(Texture2D<float> depth, float3 p)
{
    float3 r = p - g_CapEye.xyz;
    float2 v = float2(dot(r, g_CapRight.xyz), dot(r, g_CapUp.xyz));
    float vz = -dot(r, g_CapForward.xyz);
    float2 ndc = v * g_CapProj.xy + g_CapProj.zw;
    if (any(abs(ndc) > 0.995))
        return -1;
    float2 st = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * g_Size.z - 0.5;
    int2 i = int2(floor(st));
    float2 f = st - i;
    float4 seen;
    [unroll] for (int k = 0; k < 4; k++)
    {
        int2 o = int2(k & 1, k >> 1);
        float z = depth.Load(int3(clamp(i + o, 0, int(g_Size.z) - 1), 0));
        // reverse Z, finite far: a cleared texel (0) is the far plane, nothing there
        float sz = (g_CapDepth.y - z * g_CapDepth.w) / (z * g_CapDepth.z - g_CapDepth.x);
        seen[k] = vz >= sz - BIAS ? 1.0 : 0.0;
    }
    return lerp(lerp(seen.x, seen.y, f.x), lerp(seen.z, seen.w, f.x), f.y);
}

#if SKY_PASS == PASS_UPDATE

Texture2D<float> tCapture : register(t0);
RWTexture2D<uint> uProbes : register(u0);

// One thread per probe (GRID.x·GRID.y × GRID.z): reset probes whose cell entered the window, add this capture.
[numthreads(8, 8, 1)]
void CSUpdate(uint3 id : SV_DispatchThreadID)
{
    int3 t = int3(id.x % GRID.x, id.x / GRID.x, id.y);
    if (t.y >= GRID.y || t.z >= GRID.z)
        return;
    int3 cell = g_Origin.xyz + ((t - g_Origin.xyz) & (GRID - 1));
    int2 a0 = Atlas(cell, 0), a1 = Atlas(cell, 1), a2 = Atlas(cell, 2);
    float4 c;
    float n;
    if (g_OldOrigin.w != 0 || !InGrid(cell, g_OldOrigin.xyz))
    {
        c = g_Open;
        n = 0;
    }
    else
    {
        c = Unpack(uProbes[a0], uProbes[a1]);
        n = asfloat(uProbes[a2]);
    }
    if (g_Origin.w != 0)
    {
        float v = CaptureVisible(tCapture, (cell + 0.5) * CELL);
        if (v >= 0)
        {
            float4 s = g_Dir.w * v * float4(Y0, Y1 * g_Dir.xyz);
            // a running mean that starts from the open sky as if it had 3 samples, capped so it keeps following
            n = min(n + 1, (float)g_Size.w);
            c += (s - c) / (n + 3.0 * saturate(1.0 - n / 16.0));
        }
    }
    uProbes[a0] = f32tof16(c.x) | (f32tof16(c.y) << 16);
    uProbes[a1] = f32tof16(c.z) | (f32tof16(c.w) << 16);
    uProbes[a2] = asuint(n);
}

#else   // full-screen passes

Texture2D<float4> tG0 : register(t0);
Texture2D<float4> tViewPosition : register(t1);
Texture2D<uint> tProbes : register(t2);
Texture2D<float> tCapture : register(t3);
Texture2D<float> tBed : register(t4);

void VSFull(uint vertex : SV_VertexID, out float4 position : SV_Position)
{
    float2 uv = float2((vertex << 1) & 2, vertex & 2);
    position = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}

// The probes' sky visibility at world point p with normal n; 1 outside the grid (faded over its outer 8 cells)
float SkyVisibility(float3 p, float3 n)
{
    float3 g = (p + n * 0.5 * CELL) / CELL - 0.5;
    int3 base = int3(floor(g));
    float3 f = g - base;
    float4 c = 0;
    float wsum = 0;
    [unroll] for (int k = 0; k < 8; k++)
    {
        int3 o = int3(k & 1, (k >> 1) & 1, k >> 2);
        int3 cell = base + o;
        if (!InGrid(cell, g_Origin.xyz))
            continue;
        float3 tri = lerp(1.0 - f, f, float3(o));
        float w = tri.x * tri.y * tri.z;
        // a probe behind the surface is inside the ground or wall: it sees no sky, nearly ignored
        w *= dot((cell + 0.5) * CELL - p, n) > 0 ? 1.0 : 0.02;
        c += w * Unpack(tProbes.Load(int3(Atlas(cell, 0), 0)), tProbes.Load(int3(Atlas(cell, 1), 0)));
        wsum += w;
    }
    if (wsum < 1e-4)
        return 1;
    float3 edge = min(g - g_Origin.xyz, g_Origin.xyz + GRID - 1 - g);
    float fade = saturate((min(min(edge.x, edge.z), edge.y * 2.0) - 2.0) / 8.0);
    return lerp(1.0, Visibility(c / wsum, n), fade);
}

#if SKY_PASS == PASS_APPLY

float4 PSApply(float4 position : SV_Position) : SV_Target
{
    if (SKYLIGHT_DEBUG == 3)
        return float4(1, 1, 0, 1);
    int2 pixel = int2(position.xy);
    float3 v = tViewPosition.Load(int3(pixel, 0)).xyz;
    if (!IsSurface(v))
        discard;
    float4 g0 = tG0.Load(int3(pixel, 0));
    if (!IsBg(g0.a))
        discard;
    float vis = SkyVisibility(ToWorld(v), normalize(g0.xyz * 2.0 - 1.0));
    if (vis >= 0.999)
        discard;
    return float4(1, 1, SKYLIGHT_MIN_VISIBILITY + (1.0 - SKYLIGHT_MIN_VISIBILITY) * vis, 1);
}

#elif SKY_PASS == PASS_DEBUG

float4 PSDebug(float4 position : SV_Position) : SV_Target
{
    int2 pixel = int2(position.xy);
    float3 v = tViewPosition.Load(int3(pixel, 0)).xyz;
    if (!IsSurface(v))
        return float4(0.2, 0.3, 0.6, 1);
    float4 g0 = tG0.Load(int3(pixel, 0));
    if (!IsBg(g0.a))
        return float4(0.5, 0, 0.5, 1);
    float3 n = normalize(g0.xyz * 2.0 - 1.0);
    float3 p = ToWorld(v);
    if (SKYLIGHT_DEBUG == 4)
    {
        uint bw, bh;
        tBed.GetDimensions(bw, bh);
        float bed = tBed.Load(int3(int2((p.xz * g_Bed.xy + g_Bed.zw) * bw), 0));
        if (bw < 2 || bed < -9000.0)
            return float4(0.3 * DEBUG_SCALE.xxx, 1);
        float dy = p.y - bed;
        return float4(DEBUG_SCALE * (abs(dy) < 0.75 ? float3(0, 1, 0) : dy < 0 ? float3(1, 0, 0) : float3(0, 0, 1)), 1);
    }
    if (SKYLIGHT_DEBUG == 2)
    {
        float seen = CaptureVisible(tCapture, p + n * 0.3);
        if (seen < 0)
            return float4(0, 0, DEBUG_SCALE, 1);
        return float4(DEBUG_SCALE * (0.1 + 0.9 * seen).xxx, 1);
    }
    float b = SKYLIGHT_MIN_VISIBILITY + (1.0 - SKYLIGHT_MIN_VISIBILITY) * SkyVisibility(p, n);
    return float4(DEBUG_SCALE * b.xxx, 1);
}

#endif
#endif
