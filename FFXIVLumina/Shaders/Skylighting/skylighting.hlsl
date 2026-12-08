// Depth captures sample the blocked sky at each probe. The game uses the
// interpolated visibility to shade scenery in its ambient composite.

// ## Skylighting
// SKYLIGHT_MIN_VISIBILITY: share of the sky light still reaching fully covered surfaces (bounce off the surroundings)
#define SKYLIGHT_MIN_VISIBILITY 0.15 // [0, 1] Changes how dark fully covered places get.
// ## Debug
#define SKYLIGHT_DEBUG 0 // [0, 4] 0 Off; 1 Applied skylight: Shows the ambient multiplier. White leaves ambient lighting at full strength.; 2 Last capture: Holds one sky capture until the view is reopened.; 3 No sky light: Removes the sky light everywhere.; 4 Ground map: Green where the ground map matches.

// SKY_PASS is defined by SkylightingFeature per compiled entry point.
#define PASS_UPDATE 1
#define PASS_APPLY 2
#define PASS_DEBUG 3

// Match the grid dimensions and spacing in SkylightingFeature.
// - The far grid covers a large area with coarse cells.
// - The near grid sits around the player with cells half as wide, for small details like eaves.
// - Its cells stay 2 yalms tall. Shorter cells put probes right on the ground, where they see the ground itself and go dark.
static const int3 GRID = int3(128, 128, 128);
static const int3 NEAR_GRID = int3(128, 64, 128);
static const int ATLAS_LAYERS_PER_ROW = 32;
static const int PUBLISHED = 0;
static const int PREVIOUS = 2;
static const int WORKING = 4;
static const int SAMPLE_COUNT = 6;
static const float3 CELL = float3(3.0, 2.0, 3.0);
static const float3 NEAR_CELL = float3(1.5, 2.0, 1.5);
static const float NEAR_SKIP = 18.0;   // yalms: matches MoveDistance in SkylightingFeature
static const float WARMUP_SAMPLES = 20.0;
static const float SLOPE_BIAS = 1.0;      // capture pixels of slope allowance on top of BIAS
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
    float4 g_Camera;     // xyz: camera position in world space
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
    uint4 g_Size;        // xy render size, z captures per batch
    float4 g_Bed;        // the bed map's uv = world.xz · xy + zw (debug view 4)
    float4 g_OcclusionPixelScale;
    float4 g_CaptureCentre;
    float4 g_PreviousCaptureCentre;
    float4 g_ProbeUpdate; // x fade blend, y publish flag, z first-capture flag
    float4 g_DebugOptions;
    row_major float4x4 g_RoofViewProjection;
    float4 g_RoofDepthOptions; // x roof depth available, y reversed depth, z depth margin
    int4 g_NearOrigin;    // the near grid's first cell this update
    int4 g_NearOldOrigin; // the near grid's first cell at the previous update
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

int2 Atlas(int3 cell, int band, int3 grid)
{
    int3 t = cell & (grid - 1);   // power-of-two sizes: a positive modulo for negative cells too
    return int2(t.x + grid.x * (t.y % ATLAS_LAYERS_PER_ROW),
                t.z + grid.z * (t.y / ATLAS_LAYERS_PER_ROW + band * (grid.y / ATLAS_LAYERS_PER_ROW)));
}

bool InGrid(int3 cell, int3 origin, int3 grid)
{
    int3 r = cell - origin;
    return all(r >= 0) && all(r < grid);
}

float4 Unpack(uint a, uint b)
{
    return float4(f16tof32(a), f16tof32(a >> 16), f16tof32(b), f16tof32(b >> 16));
}

uint2 Pack(float4 c)
{
    uint4 h = f32tof16(c);
    return h.xz | (h.yw << 16);
}

// Cosine-lobe irradiance of L1 SH c around n (π·Y0·c0 + 2π/3·Y1·c1·n)
float Irradiance(float4 c, float3 n)
{
    return PI * Y0 * c.x + (2.0 * PI / 3.0) * Y1 * dot(c.yzw, n);
}

// Use the total blocked fraction where directional irradiance is unreliable,
// including on undersides with little direct exposure to the sky.
float Visibility(float4 c, float3 n)
{
    float open = Irradiance(g_Open, n);
    float up = Irradiance(g_Open, float3(0, 1, 0));
    float blocked = saturate(c.x / g_Open.x);
    float directional = saturate(Irradiance(c, n) / max(open, 0.25 * up));
    return 1.0 - lerp(blocked, directional, smoothstep(0.25, 0.55, open / up));
}

SamplerComparisonState sCapture : register(s0);

// Compare the probe against the captured depth. A negative value marks an out-of-bounds probe.
float CaptureVisible(Texture2D<float> depth, float3 p)
{
    float3 r = p - g_CapEye.xyz;
    float2 v = float2(dot(r, g_CapRight.xyz), dot(r, g_CapUp.xyz));
    float2 ndc = v * g_CapProj.xy + g_CapProj.zw;
    if (any(abs(ndc) > 0.995))
        return -1;
    // Allow for slope as well as a fixed margin.
    // - The capture looks down at a slant, up to 70 degrees from straight down.
    // - One capture pixel then spans a range of depths on flat ground: its width times the slant.
    // - Without this, flat ground hides behind its own neighbouring pixels and shows dark stripes.
    uint width, height;
    depth.GetDimensions(width, height);
    float pixelYalms = 2.0 / (abs(g_CapProj.x) * width);
    float slant = sqrt(saturate(1.0 - g_CapForward.y * g_CapForward.y)) / max(abs(g_CapForward.y), 0.2);
    float vz = -dot(r, g_CapForward.xyz) + BIAS + SLOPE_BIAS * pixelYalms * slant;
    float reference = (vz * g_CapDepth.x + g_CapDepth.y) / (vz * g_CapDepth.z + g_CapDepth.w);
    return depth.SampleCmpLevelZero(sCapture, ndc * float2(0.5, -0.5) + 0.5, reference);
}

#if SKY_PASS == PASS_UPDATE

Texture2D<float> tCapture : register(t0);
RWTexture2D<uint> uProbes : register(u0);
RWTexture2D<uint> uNearProbes : register(u1);

// Updates one probe of a grid: resets it when it enters the grid, and adds this frame's capture.
void UpdateProbe(RWTexture2D<uint> probes, int3 t, int3 grid, float3 cellSize, int3 origin, int3 oldOrigin)
{
    int3 cell = origin + ((t - origin) & (grid - 1));
    int2 work0 = Atlas(cell, WORKING, grid), work1 = Atlas(cell, WORKING + 1, grid);
    int2 countSlot = Atlas(cell, SAMPLE_COUNT, grid);
    bool keepHistory = g_OldOrigin.w == 0 && InGrid(cell, oldOrigin, grid);
    bool publish = g_ProbeUpdate.y != 0.0;
    float4 c = 0;
    float n = keepHistory ? asfloat(probes[countSlot]) : 0;
    bool updated = !keepHistory;
    if (g_Origin.w != 0)
    {
        float3 position = (cell + 0.5) * cellSize;
        if (g_ProbeUpdate.z != 0.0)
        {
            // Reuse a full estimate until the probe enters the area near the player.
            float3 offset = position - g_CaptureCentre.xyz;
            float3 oldOffset = position - g_PreviousCaptureCentre.xyz;
            bool approached = dot(offset, offset) < 64.0 * 64.0 && dot(oldOffset, oldOffset) >= 64.0 * 64.0;
            if (n < g_Size.z || approached)
            {
                n = 0;
                updated = true;
            }
        }
        if (n < g_Size.z)
        {
            float v = CaptureVisible(tCapture, position);
            if (v >= 0)
            {
                float4 s = g_Dir.w * (1.0 - v) * float4(Y0, Y1 * g_Dir.xyz);
                if (n > 0)
                    c = Unpack(probes[work0], probes[work1]);
                n += 1;
                c = lerp(c, s, rcp(n));
                updated = true;
            }
        }
    }
    if (updated)
    {
        uint2 work = Pack(c);
        probes[work0] = work.x;
        probes[work1] = work.y;
        probes[countSlot] = asuint(n);
    }

    if (publish || !keepHistory)
    {
        int2 current0 = Atlas(cell, PUBLISHED, grid), current1 = Atlas(cell, PUBLISHED + 1, grid);
        // The visible estimates stay untouched until a whole batch has completed.
        probes[Atlas(cell, PREVIOUS, grid)] = keepHistory ? probes[current0] : 0;
        probes[Atlas(cell, PREVIOUS + 1, grid)] = keepHistory ? probes[current1] : 0;
        if (publish && !updated)
            c = Unpack(probes[work0], probes[work1]);
        uint2 published = publish ? Pack(c * smoothstep(0.0, WARMUP_SAMPLES, n)) : 0;
        probes[current0] = published.x;
        probes[current1] = published.y;
    }
}

// One dispatch updates both grids.
// - Layers below GRID.y belong to the far grid, the rest to the near grid.
[numthreads(8, 8, 1)]
void CSUpdate(uint3 id : SV_DispatchThreadID)
{
    if (id.z < uint(GRID.y))
        UpdateProbe(uProbes, int3(id.x, id.z, id.y), GRID, CELL, g_Origin.xyz, g_OldOrigin.xyz);
    else
        UpdateProbe(uNearProbes, int3(id.x, id.z - GRID.y, id.y), NEAR_GRID, NEAR_CELL,
                    g_NearOrigin.xyz, g_NearOldOrigin.xyz);
}

#else   // full-screen passes

Texture2D<float4> tG0 : register(t0);
Texture2D<float4> tViewPosition : register(t1);
Texture2D<uint> tProbes : register(t2);
Texture2D<float> tCapture : register(t3);
Texture2D<float> tBed : register(t4);
Texture2D<float> tRoof : register(t5);
Texture2D<uint> tNearProbes : register(t6);

void VSFull(uint vertex : SV_VertexID, out float4 position : SV_Position)
{
    float2 uv = float2((vertex << 1) & 2, vertex & 2);
    position = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}

float StandardRoofDepth(float z)
{
    return g_RoofDepthOptions.y != 0.0 ? 1.0 - z : z;
}

void RoofCoverage(float3 p, out float4 depths, out float4 covered)
{
    depths = 1.0;
    covered = 0.0;
    if (g_RoofDepthOptions.x == 0.0)
        return;
    float3 clip = mul(float4(p, 1), g_RoofViewProjection).xyz;
    float2 uv = clip.xy * float2(0.5, -0.5) + 0.5;
    if (any(uv <= 0.0) || any(uv >= 1.0) || clip.z <= 0.0 || clip.z >= 1.0)
        return;
    uint width, height;
    tRoof.GetDimensions(width, height);
    float2 texel = uv * float2(width, height) - 0.5;
    int2 base = int2(floor(texel));
    float2 f = frac(texel);
    float margin = g_RoofDepthOptions.z;
    float receiver = StandardRoofDepth(clip.z);
    [unroll] for (int k = 0; k < 4; k++)
    {
        int2 offset = int2(k & 1, k >> 1);
        float2 w = lerp(1.0 - f, f, float2(offset));
        depths[k] = StandardRoofDepth(tRoof.Load(int3(clamp(base + offset, 0, int2(width, height) - 1), 0)));
        covered[k] = w.x * w.y * smoothstep(margin, 3.0 * margin, receiver - depths[k]);
    }
}

// Blends the 8 probes of one grid around a surface point.
// - Returns the summed weight. Zero means no usable probe.
float SampleGrid(Texture2D<uint> probes, int3 grid, float3 cellSize, int3 origin, float3 p, float3 n,
                 float4 roofDepths, float4 roofCoverage, out float4 c, out float3 g)
{
    g = (p + n * 0.5 * cellSize) / cellSize - 0.5;
    int3 base = int3(floor(g));
    float3 f = g - base;
    c = 0;
    float wsum = 0;
    float blend = smoothstep(0.0, 1.0, g_ProbeUpdate.x);
    bool covered = any(roofCoverage > 0.0);
    [unroll] for (int k = 0; k < 8; k++)
    {
        int3 o = int3(k & 1, (k >> 1) & 1, k >> 2);
        int3 cell = base + o;
        if (!InGrid(cell, origin, grid))
            continue;
        float3 tri = lerp(1.0 - f, f, float3(o));
        float w = tri.x * tri.y * tri.z;
        // A probe across the surface may be inside the wall or ground.
        float3 probe = (cell + 0.5) * cellSize;
        float side = dot(probe - p, n);
        w *= lerp(0.02, 1.0, smoothstep(-0.5, 0.5, side));
        if (covered)
        {
            // An open probe above the roof should contribute little to a surface underneath.
            float probeDepth = StandardRoofDepth(mul(float4(probe, 1), g_RoofViewProjection).z);
            float margin = g_RoofDepthOptions.z;
            float acrossRoof = dot(roofCoverage, smoothstep(-margin, margin, roofDepths - probeDepth));
            w *= lerp(1.0, 0.001, saturate(acrossRoof));
        }
        float4 published = Unpack(probes.Load(int3(Atlas(cell, PUBLISHED, grid), 0)),
                                  probes.Load(int3(Atlas(cell, PUBLISHED + 1, grid), 0)));
        if (blend < 1.0)
        {
            float4 previous = Unpack(probes.Load(int3(Atlas(cell, PREVIOUS, grid), 0)),
                                     probes.Load(int3(Atlas(cell, PREVIOUS + 1, grid), 0)));
            published = lerp(previous, published, blend);
        }
        c += w * published;
        wsum += w;
    }
    return wsum;
}

// Use the camera position for a smooth fade as the probe grid scrolls.
float SkyVisibility(float3 p, float3 n)
{
    float3 distance = abs(p - g_Camera.xyz);
    // Fade over the outer third of the volume. The atlas extends beyond that fade.
    float reach = max(max(distance.x, distance.z) / 168.0, distance.y / 96.0);
    if (reach >= 1.0)
        return 1.0;

    float4 roofDepths, roofCoverage;
    RoofCoverage(p, roofDepths, roofCoverage);
    float4 c;
    float3 g;
    float wsum = SampleGrid(tProbes, GRID, CELL, g_Origin.xyz, p, n, roofDepths, roofCoverage, c, g);
    if (wsum < 1e-4)
        return 1.0;
    c /= wsum;
    float3 edge = min(g - g_Origin.xyz, g_Origin.xyz + GRID - 1 - g) * CELL;
    float fade = 1.0 - smoothstep(2.0 / 3.0, 1.0, reach);
    float boundary = min(min(edge.x, edge.z) / 56.0, edge.y / 32.0);
    fade = min(fade, smoothstep(0.0, 1.0, boundary));

    // Near the player, use the finer grid instead.
    // - It fades into the far grid before its own edge, so there is no visible seam.
    // - Its outer 18 yalms are skipped. When the grid moves, probes there are new and stay empty until the next
    //   batch of captures finishes. Using them would flash a bright band ahead of the player.
    float4 nearC;
    float3 nearG;
    float nearSum = SampleGrid(tNearProbes, NEAR_GRID, NEAR_CELL, g_NearOrigin.xyz, p, n,
                               roofDepths, roofCoverage, nearC, nearG);
    if (nearSum >= 1e-4)
    {
        float3 nearEdge = min(nearG - g_NearOrigin.xyz, g_NearOrigin.xyz + NEAR_GRID - 1 - nearG) * NEAR_CELL;
        float nearBlend = smoothstep(NEAR_SKIP, NEAR_SKIP + 24.0, min(nearEdge.x, nearEdge.z))
                        * smoothstep(NEAR_SKIP, NEAR_SKIP + 8.0, nearEdge.y);
        c = lerp(c, nearC / nearSum, nearBlend);
    }
    return lerp(1.0, Visibility(c, n), fade);
}

float AmbientMultiplier(float2 aoPosition)
{
    int2 pixel = min(int2(aoPosition * g_OcclusionPixelScale.xy), int2(g_Size.xy) - 1);
    float3 v = tViewPosition.Load(int3(pixel, 0)).xyz;
    float4 g0 = tG0.Load(int3(pixel, 0));
    if (!IsSurface(v) || !IsBg(g0.a))
        return 1.0;
    if (g_DebugOptions.x == 3)
        return 0.0;
    float visibility = SkyVisibility(ToWorld(v), normalize(g0.xyz * 2.0 - 1.0));
    return lerp(SKYLIGHT_MIN_VISIBILITY, 1.0, visibility);
}

#if SKY_PASS == PASS_APPLY

float4 PSApply(float4 position : SV_Position) : SV_Target
{
    float multiplier = AmbientMultiplier(position.xy);
    if (multiplier >= 1.0)
        discard;
    // The composite squares the AO channel before applying it to ambient light.
    return float4(sqrt(multiplier), 1, 1, 1);
}

#elif SKY_PASS == PASS_DEBUG

float4 PSDebug(float4 position : SV_Position) : SV_Target
{
    if (g_DebugOptions.x == 1)
    {
        float2 scale = g_OcclusionPixelScale.xy;
        if (any(scale <= 0))
            return 1.0;
        // Inspect the same AO pixel that the lighting pass writes.
        float2 aoPosition = floor(position.xy / scale) + 0.5;
        return float4(AmbientMultiplier(aoPosition).xxx, 1);
    }

    int2 pixel = int2(position.xy);
    float3 v = tViewPosition.Load(int3(pixel, 0)).xyz;
    if (!IsSurface(v))
        return float4(0.2, 0.3, 0.6, 1);
    float4 g0 = tG0.Load(int3(pixel, 0));
    if (!IsBg(g0.a))
        return float4(0.5, 0, 0.5, 1);
    float3 n = normalize(g0.xyz * 2.0 - 1.0);
    float3 p = ToWorld(v);
    if (g_DebugOptions.x == 4)
    {
        uint bw, bh;
        tBed.GetDimensions(bw, bh);
        float bed = tBed.Load(int3(int2((p.xz * g_Bed.xy + g_Bed.zw) * bw), 0));
        if (bw < 2 || bed < -9000.0)
            return float4(0.3 * DEBUG_SCALE.xxx, 1);
        float dy = p.y - bed;
        return float4(DEBUG_SCALE * (abs(dy) < 0.75 ? float3(0, 1, 0) : dy < 0 ? float3(1, 0, 0) : float3(0, 0, 1)), 1);
    }
    else if (g_DebugOptions.x == 2)
    {
        uint width, height;
        tCapture.GetDimensions(width, height);
        if (width == 0)
            return float4(0, 0, DEBUG_SCALE, 1);
        float seen = CaptureVisible(tCapture, p + n * 0.3);
        if (seen < 0)
            return float4(0, 0, DEBUG_SCALE, 1);
        return float4(DEBUG_SCALE * (0.1 + 0.9 * seen).xxx, 1);
    }
    return 1.0;
}

#endif
#endif
