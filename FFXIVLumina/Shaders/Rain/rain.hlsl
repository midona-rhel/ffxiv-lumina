// FFXIV Lumina, Rain feature (Features/Rain/RainFeature.cs): falling rain around the camera, splashes where it lands,
// and the rain's haze further out, drawn over the stage-C image (RTM+0x4D0) in one callback at C/C/0x110: after
// Lumina's motion blur (C/C/0x101), before the VFX screen blur, bloom and tone map. The image is sqrt(linear) * k
// (k the game's scene-colour scale); light is added here in linear * k^2 (the image squared) and written back encoded.
//
// Order in the callback: CSQuarter / CSSixteenth (the image at 1/4 and 1/16 size: what a drop refracts), CSSkyMean (the
// mean ground radiance of the image, the drops' mean colour, whether a sun disc shows), CSSplash (new splash hits into
// the ring buffer), CSArgs + CSDrops (every drop's place, shape and colour, the visible ones listed), then PSHaze (the
// far drops as a sheet, and the haze), the drops (one instanced quad each, from the list), the splashes.
//
// Sources (read, not quoted from memory):
//   [G04] Garg & Nayar, "Photometric model of a rain drop", CAVE tech. report 2004: a drop's radiance is
//         (1-F)^2 Le(refracted) + F Le(reflected) + internal reflections (eq. 19); the refracted ray's deviation at a
//         disc point (eq. 8); a drop sees an inverted ~165 degree field of view (§4), so its mean brightness hardly
//         depends on what is right behind it.
//   [G06] Garg & Nayar, "Photorealistic rendering of rain streaks", SIGGRAPH 2006: a streak is the drop moving over the
//         exposure, its opacity the share of the exposure the drop covers a pixel (§5); drops oscillate, mostly in the
//         (2,0) mode with the (3,1) mode at about twice its rate, which shows as brightness bands and smeared highlights
//         along the streak, strongest in direct light, smooth in ambient light (§2-3, §6).
//   [IJCV07] Garg & Nayar, "Vision and rain": out-of-focus drops spread the same light over the blur circle (§6);
//         beyond a few metres drops are not seen one by one and read as a sheet and then fog (§7).
//   [T06] Tatarchuk, "Artist-directable real-time rain rendering in city environments", SIGGRAPH 2006 course §3.7: far
//         rain as streak layers at depths behind each other, drawn per pixel in one pass.
//   [N07] Tariq, NVIDIA "Rain" SDK sample whitepaper 2007: GPU particles around the camera, lit by point and directional
//         lights through a response indexed by the light and view angles.
//   [L12] Lagarde, "Water drop 2a - Dynamic rain and its effects", 2012: a top-down depth map for rain occlusion,
//         splashes spawned on it, density from the rain rate (Marshall-Palmer).
//   The game's own rain (weather.shpk vs0, GameRainGeometry.cs): the direction it falls and how far its drops spread.
//
// Drops: two nested boxes around the camera (LayerHalf: near and mid), each wrapped in world space so the rain stays
// put in the world while the camera moves, each drawing the drops of the Marshall-Palmer size distribution
// N(D) = N0 exp(-Lambda D) above a size cutoff (LayerDmin) set so each box draws a fixed number: the near box draws
// drops down to 0.5 mm, the mid box only the larger ones. Boxes overlap at their boundary and cross-fade there.
// Each drop: diameter from the distribution above the cutoff, terminal speed from Atlas, Srivastava & Sekhon 1973
// (v = 9.65 - 10.3 exp(-0.6 D[mm]) m/s), falling along the game's own rain direction with its spread. The streak is the
// drop's own fall over the exposure (RAIN_SHUTTER) [G06]; the camera's motion plays no part. Its shape: the drop's
// disc (with the lens's defocus blur and a pixel's footprint, a Gaussian) swept along its path, the coverage of each
// pixel integrated in closed form (erf), so a drop thinner than a pixel covers its share of it and the ends are soft.
// A drop's colour [G04]: what its inverted wide view sees, refracted through the sphere: 9 directions over the disc
// (centre, and two rings at deviations of 20 and 48 degrees, D = 2 (t - asin(sin t / 1.333)), t = asin(radius share)),
// each looked up in the 1/16 image where that direction lands on screen, else the sky map above the horizon and the
// mean ground below; weighted by the disc area they stand for and (1-F)^2; plus the Fresnel reflection on the outer
// ring. So a drop shows the sky above and the ground below it whichever way the camera looks: brighter than a dark
// background, close to a bright one. Then the light of nearby lights (and of the sun, only while the sky map shows a
// sun disc) that goes through it toward the camera [G06, N07]: irradiance E times the drop's phase function p times
// pi (a white Lambert surface shows E in the game's units). p comes from [G04]'s transfer functions by geometric
// optics (reflection, refraction, internal reflections 1 and 2, Fresnel, n = 1.333). And each light's glint off its
// surface, E F / 4 averaged over the disc. Along the streak: the oscillation's bands at the drop's own rate (Rayleigh:
// f = sqrt(8 sigma / (rho a^3)) / 2 pi) with a random phase, faint on the refracted light, strong on the glints [G06].
// Far drops (Sheet): beyond the mid box, drops on two cylinders around the camera (at Sheet.xy metres), one per
// cell of a lattice that falls with them, drawn per pixel in PSHaze with the same streak shape and the drops' mean
// colour [T06, IJCV07].
// Lights: the game's own light list (RainLights.cs), attenuation as the game's light shaders apply it
// (their window texture approximated). Sun: shadowed by marching the TopDownCapture bed
// map toward it as a height field [L12's top-down map, used as a shadow map as Skylighting does].
// Roof: drops below the top surface in the bed map are not drawn; splashes there are not made [L12].
// Splashes: CSSplash looks at random pixels within SPLASH_RANGE, keeps upward-facing exposed surfaces, weighted so
// splashes are spread evenly over the ground rather than over the screen, and appends the hits to the ring buffer
// tHits/uOut (RAIN_HITS × 1, RGBA32F: xyz world position, w time in seconds of Camera.w; w = 0 empty), which other
// features read too.
// Haze: beyond the sheet, the same rain's extinction (Marshall-Palmer: sigma = 2 · integral N(D) pi D^2 / 4 =
// pi N0 / Lambda^3) scatters the light out of the view, and the sky's light in (the sky map at the horizon). Sky pixels
// get no haze.

// ## Rain
#define RAIN_AMOUNT 1.0 // [0, 3] Rain amount | Changes how hard it rains.
#define RAIN_VISIBILITY 1.0 // [0.25, 4] Streak visibility | Makes the falling rain stronger or fainter.
#define RAIN_SHUTTER 3.0 // [0.5, 20] Shutter time (ms) | Lengthens falling rain streaks.
#define RAIN_APERTURE 5.0 // [0, 20] Near blur | Blurs the drops close to you more, like a wider lens opening.
#define RAIN_FREEZE 0 // [0, 1] Freeze rain | Stops the rain in mid-air.
#define RAIN_DEBUG 0 // [0, 3] Debug view | 0 Off; 1 Drop coverage; 2 Refraction; 3 Drop colour

#define ATMO_FOG_PASS 1   // only the atmosphere's functions and cbuffer FogFrame (no ApplyAtmosphere)
#include "../Fog/atmosphere.hlsli"

static const uint RAIN_HITS = 4096;
static const float SPLASH_LIFE = 0.35;   // seconds
static const float SPLASH_RANGE = 30.0;  // metres
static const float PI = 3.14159265;
static const uint MAX_LIGHTS = 8;
static const uint MAX_DROPS = 49152;     // RainFeature.MaxDrops: the drop list's capacity
static const uint DROP_BYTES = 80;       // one drop in the list: 5 float4 (VSDrop)

cbuffer RainFrame : register(b0)
{
    float4x4 ViewProj;       // (world - camera) -> clip, this frame (jittered, as the image)
    float4x4 InvViewProj;    // clip -> (world - camera)
    float4 Camera;           // xyz camera world position, w time (s, wraps)
    float4 Fall;             // xyz the direction the rain falls (world, unit; the game's own rain), w speed scale
    float4 FallSpread1;      // xyz the first axis the drops' directions spread along, times the spread; w exposure T (s)
    float4 FallSpread2;      // xyz the second axis, times the spread
    float4 Screen;           // render width, height, 1/width, 1/height
    float4 BedMap;           // bed uv = world.xz * xy + zw
    float4 State;            // x intensity, y frame, z bed valid, w pixels per unit at w = 1 (the focal length)
    float4 Haze;             // x extinction (1/m), y start distance (m), z FogFrame bound, w splash candidates
    float4 Drops;            // x Lambda (1/mm), y drops (fractional), z k (the image's scale), w RAIN_APERTURE (mm)
    float4 LayerHalf;        // xy half size of the near and mid box (m)
    float4 LayerDmin;        // xy smallest drawn diameter in each (mm)
    float4 LayerEnd;         // x drop index where the near box ends
    float4 CameraMod[2];     // per box: camera position modulo the box's size
    float4 CamRight;         // xyz camera right (world)
    float4 CamUp;            // xyz camera up (world)
    float4 SunDir;           // xyz direction the sunlight travels (world), w 1 = sun on
    float4 SunColour;        // rgb sun irradiance in image units (linear * k^2)
    float4 Sheet;            // xy distance of the far drops' two cylinders (m), zw their lattice cell (m)
    float4 SheetDrop;        // x smallest diameter drawn there (mm), y their fall speed (m/s)
    float4 LightPos[8];      // xyz relative to the camera, w range (m)
    float4 LightColour[8];   // rgb colour * intensity in image units, w falloff exponent n (1..3)
    float4 LightSpot[8];     // xyz the spot's axis, w cos of its outer half angle (-2: point light)
    float4 LightExtra[8];    // x 1 / falloff factor, y cos of the spot's inner half angle
    float4 Counts;           // x lights
};

Texture2D<float> tDepth : register(t0);        // RTM+0x88, reverse-Z (0 = sky)
Texture2D<float> tBed : register(t1);          // TopDownCapture bed: world height of the top surface, < -9000 none
Texture2D<float4> tQuarter : register(t2);
Texture2D<float4> tSixteenth : register(t3);
Texture2D<float4> tHits : register(t4);
Texture2D<float4> tImage : register(t5);
Texture2D<uint> tMean : register(t6);         // CSSkyMean's result, floats as uint: sky, ground, the drops' colour + sun disc
ByteAddressBuffer tDrops : register(t7);       // CSDrops' list of visible drops (DROP_BYTES each)
SamplerState sLinear : register(s0);
RWTexture2D<float4> uOut : register(u0);
RWTexture2D<uint> uCounter : register(u1);
RWTexture2D<uint> uMean : register(u2);
RWByteAddressBuffer uArgs : register(u3);      // DrawInstancedIndirect arguments: 6 vertices, the drops listed
RWByteAddressBuffer uDrops : register(u4);

// The Sky feature's map of the game's sky (Sky/sky.hlsli), bound at SLOT_SKY_MAP while that feature hands it over
// (SkyMapFeature.SkyMapSrvForRecord, with a reference held for the frame). It is in the image's encoding, and so is
// everything that uses it here, so Decode is the identity. Unbound (or not built yet): the weather fog's colour; with
// neither, no sky (SkyOrFog returns a negative value).
float3 Decode(float3 stored) { return stored; }
float3 SkyMissing(float3 dir, float lod) { return float3(-1.0, -1.0, -1.0); }
#define SKY_SAMPLER sLinear
#define SKY_FALLBACK SkyMissing
#include "../Sky/sky.hlsli"

// the sky along dir (encoded), or the weather fog's colour, or negative when neither is there. Never read from the
// screen: an image row has the scene's own objects in it, and a bright one at the top edge would draw bright columns.
float3 SkyOrFog(float3 dir, float lod)
{
    float3 sky = float3(-1.0, -1.0, -1.0);
#ifdef SKY_MAP
    sky = SkyRadiance(float3(dir.x, max(dir.y, 0.0), dir.z), lod);
#endif
    if (sky.x < 0.0 && Haze.z > 0.0 && FogValid.x > 0.0)
        sky = ATMO_FOG(0).xyz;
    return sky;
}

uint Hash(uint x)
{
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

float U01(uint x) { return (Hash(x) >> 8) * (1.0 / 16777216.0); }

// position relative to the camera of the scene at pixel px (sky: far along the ray)
float3 SceneRel(int2 px, out bool sky)
{
    float z = tDepth.Load(int3(px, 0));
    sky = z <= 0.0;
    float2 ndc = float2((px.x + 0.5) * Screen.z * 2.0 - 1.0, 1.0 - (px.y + 0.5) * Screen.w * 2.0);
    float4 p = mul(InvViewProj, float4(ndc, max(z, 1e-7), 1.0));
    return p.xyz / p.w;
}

float SceneDistance(int2 px)
{
    bool sky;
    float3 rel = SceneRel(px, sky);
    return sky ? 1e9 : length(rel);
}

float BedTop(float3 world)
{
    uint w, h;
    tBed.GetDimensions(w, h);
    float2 uv = world.xz * BedMap.xy + BedMap.zw;
    if (any(uv < 0.0) || any(uv >= 1.0))
        return -1e4;
    return tBed.Load(int3(uv * float2(w, h), 0));
}

// under a roof: below the top surface of the bed map there (with a margin for its 2-yalm cells)
bool Covered(float3 world)
{
    if (State.z == 0.0)
        return false;
    float top = BedTop(world);
    return top > -9000.0 && world.y < top - 0.3;
}

// sunlight reaching world: 0 when the bed map has something above the ray toward the sun within 24 m
float SunVisible(float3 world)
{
    if (State.z == 0.0)
        return 1.0;
    [unroll] for (int i = 1; i <= 6; i++)
    {
        float3 p = world - SunDir.xyz * (i * 4.0);
        float top = BedTop(p);
        if (top > -9000.0 && p.y < top - 0.3)
            return 0.0;
    }
    return 1.0;
}

float2 NdcToPx(float2 ndc) { return float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * Screen.xy; }

float4 PxToClip(float2 px) { return float4(px.x * Screen.z * 2.0 - 1.0, 1.0 - px.y * Screen.w * 2.0, 0.5, 1.0); }

static const float2 Corner[6] = { float2(-1, 0), float2(1, 0), float2(-1, 1), float2(1, 0), float2(1, 1), float2(-1, 1) };

// ---- light on a drop ----

// The phase function of the light that passes through a water drop (1/sr, over the sphere; times REFRACTED, the
// share of the light that goes through rather than off its surface), in 5 degree bins of the scattering angle (0 =
// straight on, the light behind the drop): geometric optics on [G04]'s transfer functions (refraction, internal
// reflection N = 1, 2; Fresnel; n = 1.333), computed offline (impact parameter sampled 2e5 times). The reflection off
// the surface is each light's glint instead (GlintLight).
static const float REFRACTED = 0.931;
static const float Phase[36] = {
    1.285, 1.177, 0.9976, 0.7948, 0.6053, 0.4468, 0.3225, 0.2285, 0.1586, 0.1071, 0.06956, 0.04248,
    0.02358, 0.01113, 0.003896, 0.000714, 5.02e-05, 4.225e-05, 4.909e-05, 5.916e-05, 7.478e-05, 0.0001008,
    0.0001727, 0.0008891, 0.003055, 0.008502, 0.0, 0.04404, 0.04065, 0.02631, 0.01779, 0.01124, 0.007542, 0.00682,
    0.006726, 0.006685 };

float DropPhase(float cosTheta)
{
    float b = acos(clamp(cosTheta, -1.0, 1.0)) * (36.0 / PI) - 0.5;
    int i = (int)floor(b);
    float f = b - i;
    return lerp(Phase[clamp(i, 0, 35)], Phase[clamp(i + 1, 0, 35)], f);
}

// Irradiance (image units) of light i at rel (relative to the camera), and the direction its light travels there. The
// game's light shaders: saturate(window(d^2 / R^2) / (falloff factor d^n)); the window
// is a texture (-attenuation.tex), approximated here by (1 - d^2 / R^2)^2.
float3 LightIrradiance(uint i, float3 rel, out float3 travel)
{
    float3 L = LightPos[i].xyz - rel;
    float d2 = dot(L, L);
    float R = LightPos[i].w;
    travel = float3(0.0, -1.0, 0.0);
    if (d2 >= R * R)
        return 0.0;
    float d = sqrt(max(d2, 1e-4));
    travel = -L / d;
    float win = saturate(1.0 - d2 / (R * R));
    float att = saturate(win * win * LightExtra[i].x / pow(d, LightColour[i].w));
    if (LightSpot[i].w > -1.5)
    {
        float c = dot(travel, LightSpot[i].xyz);
        att *= saturate((c - LightSpot[i].w) / max(LightExtra[i].y - LightSpot[i].w, 1e-4));
    }
    return LightColour[i].rgb * att;
}

// The light of the scene's lights and of the sun (sunE: its irradiance where the drop is, 0 without a sun disc or in
// its shadow) that goes through a drop at rel toward the camera, image units: pi E p REFRACTED [G06, N07]
float3 DropLight(float3 rel, float3 sunE)
{
    float3 toCam = -normalize(rel);
    float3 sum = 0.0;
    uint n = (uint)Counts.x;
    for (uint i = 0; i < n; i++)
    {
        float3 travel;
        float3 E = LightIrradiance(i, rel, travel);
        sum += E * (PI * REFRACTED * DropPhase(dot(travel, toCam)));
    }
    sum += sunE * (PI * REFRACTED * DropPhase(dot(SunDir.xyz, toCam)));
    return sum;
}

float Fresnel(float cosI) { return 0.02 + 0.98 * pow(saturate(1.0 - cosI), 5.0); }

// The glints of the lights and the sun off a drop's surface, averaged over its disc: a mirror sphere of radius r
// reflects E F r^2 / 4 toward the camera [G04 eq. 14]; over the disc's area pi r^2, in image units (pi times the
// physical radiance), that is E F / 4. F at the angle of the point whose normal halves the light and view directions.
float3 GlintLight(float3 rel, float3 sunE)
{
    float3 toCam = -normalize(rel);
    float3 sum = 0.0;
    uint n = (uint)Counts.x;
    for (uint i = 0; i < n; i++)
    {
        float3 travel;
        float3 E = LightIrradiance(i, rel, travel);
        float3 h = normalize(toCam - travel);
        sum += E * (0.25 * Fresnel(dot(h, toCam)));
    }
    float3 hs = normalize(toCam - SunDir.xyz);
    sum += sunE * (0.25 * Fresnel(dot(hs, toCam)));
    return sum;
}

// ---- the scene a drop sees ----

float3 Linear(float3 encoded) { return encoded * encoded; }   // the image squared: linear * k^2

float Luminance(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

float4 MeanTexel(uint i)
{
    return float4(asfloat(tMean.Load(int3(i * 4u, 0, 0))), asfloat(tMean.Load(int3(i * 4u + 1u, 0, 0))),
                  asfloat(tMean.Load(int3(i * 4u + 2u, 0, 0))), asfloat(tMean.Load(int3(i * 4u + 3u, 0, 0))));
}

// radiance (image units) from off screen along dir: the sky map (or fog colour) above the horizon, the mean of the
// image's non-sky pixels below it (the ground around); 0 where neither is known
float3 OffscreenRadiance(float3 dir)
{
    float3 skyEnc = SkyOrFog(dir, 1.0);
    float3 sky = skyEnc.x < 0.0 ? 0.0 : skyEnc * skyEnc;
    float4 ground = MeanTexel(1);
    if (ground.w == 0.0)
        ground.rgb = sky;
    return lerp(ground.rgb, sky, smoothstep(-0.15, 0.15, dir.y));
}

// radiance (image units) arriving along world direction dir: the 1/16 image where that direction lands on screen (the
// far scene; a near one is off by its parallax, which a drop's blurred wide view hides), else the sky or the ground
float3 Radiance(float3 dir)
{
    float4 c = mul(ViewProj, float4(dir, 0.0));   // a direction: its vanishing point
    float2 uv = c.w > 1e-3 ? float2(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5) : float2(-1.0, -1.0);
    [branch] if (all(uv > 0.002) && all(uv < 0.998))
        return Linear(tSixteenth.SampleLevel(sLinear, uv, 0).rgb);
    else
        return OffscreenRadiance(dir);
}

// What a drop seen along V refracts (and reflects) toward the camera, image units [G04]: the mean over its disc, and
// half the difference between the two sides across its streak (+across minus -across), so a drop wider than a pixel
// shows the scene on its far side on each edge. Disc points at radius share 0, 0.6 and 0.93 stand for the disc's
// centre 20%, middle 36% and rim 44%; the rim's Fresnel reflection is added. Deviations: 0, 20.3 and 48.4 degrees.
void DropView(float3 V, float3 alongW, float3 acrossW, out float3 mean, out float3 side)
{
    static const float C1 = 0.93819, S1 = 0.34622;   // cos, sin of 20.26 degrees
    static const float C2 = 0.66436, S2 = 0.74741;   // cos, sin of 48.37 degrees
    static const float T0 = 0.9604, T1 = 0.9598, T2 = 0.7762, F2 = 0.1190, RHO2 = 0.93, COS2 = 0.36756;
    float3 o[4] = { alongW, -alongW, acrossW, -acrossW };
    float3 ring1[4], ring2[4];
    [unroll] for (uint k = 0; k < 4; k++)
    {
        // a disc point offset by o sees the direction turned away from o (the drop's image is inverted)
        ring1[k] = T1 * Radiance(normalize(V * C1 - o[k] * S1));
        float3 n = o[k] * RHO2 - V * COS2;   // the outward normal there (toward the camera)
        ring2[k] = T2 * Radiance(normalize(V * C2 - o[k] * S2)) + F2 * Radiance(reflect(V, n));
    }
    float3 centre = T0 * Radiance(V);
    mean = 0.2 * centre + 0.09 * (ring1[0] + ring1[1] + ring1[2] + ring1[3])
         + 0.11 * (ring2[0] + ring2[1] + ring2[2] + ring2[3]);
    float3 plus = 0.4 * ring1[2] + 0.6 * ring2[2];
    float3 minus = 0.4 * ring1[3] + 0.6 * ring2[3];
    side = 0.5 * (plus - minus);
}

// ---- a streak's coverage of a pixel [G06]: the drop's disc (half width r) blurred by a Gaussian (a = sqrt(2) sigma)
// across, and swept over the exposure along (L px): the share of the exposure the pixel is covered ----

float Erf(float x)
{
    // Winitzki's approximation (max error about 1e-4)
    float x2 = x * x;
    float t = x2 * (1.2732395 + 0.147 * x2) / (1.0 + 0.147 * x2);
    return sign(x) * sqrt(1.0 - exp(-t));
}

// across: the blurred disc's share of the pixel at distance x from the path
float StreakAcross(float x, float r, float a) { return 0.5 * (Erf((x + r) / a) - Erf((x - r) / a)); }

// the antiderivative of the blurred disc's profile: Phi(u) = u erf(u / a) + a / sqrt(pi) exp(-u^2 / a^2)
float StreakPhi(float u, float a) { return u * Erf(u / a) + a * 0.5641896 * exp(-(u * u) / (a * a)); }

// along: the share of the exposure that the pixel at s (from the tail toward the head) is under the drop
float StreakAlong(float s, float L, float r, float a)
{
    if (L < 0.05)
        return StreakAcross(s, r, a);
    float head = 0.5 * (StreakPhi(s + r, a) - StreakPhi(s - r, a));
    float tail = 0.5 * (StreakPhi(s - L + r, a) - StreakPhi(s - L - r, a));
    return saturate((head - tail) / L);
}

// ---- downsampling (what the drops refract) ----

[numthreads(8, 8, 1)]
void CSQuarter(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    uOut.GetDimensions(w, h);
    if (id.x >= w || id.y >= h)
        return;
    int2 last = int2(Screen.xy) - 1;
    float3 s = 0;
    [unroll] for (int y = 0; y < 4; y++)
        [unroll] for (int x = 0; x < 4; x++)
            s += tImage.Load(int3(min(int2(id.xy) * 4 + int2(x, y), last), 0)).rgb;
    s *= 1.0 / 16.0;
    uOut[id.xy] = float4(all(s == s) ? max(s, 0.0) : float3(0.0, 0.0, 0.0), 1.0);   // NaN-free
}

[numthreads(8, 8, 1)]
void CSSixteenth(uint3 id : SV_DispatchThreadID)
{
    uint w, h, qw, qh;
    uOut.GetDimensions(w, h);
    tQuarter.GetDimensions(qw, qh);
    if (id.x >= w || id.y >= h)
        return;
    int2 last = int2(qw, qh) - 1;
    float3 s = 0;
    [unroll] for (int y = 0; y < 4; y++)
        [unroll] for (int x = 0; x < 4; x++)
            s += tQuarter.Load(int3(min(int2(id.xy) * 4 + int2(x, y), last), 0)).rgb;
    uOut[id.xy] = float4(s * (1.0 / 16.0), 1.0);
}

// thread 2 of CSSkyMean: texel 2, the colour of a drop that sees the sky above and the ground below (the far drops'
// colour, CSDrops' fallback), from this frame's ground sum and the sky map around at 35 degrees; w whether a sun disc
// shows (the sky map toward the sun against the opposite azimuth at the same height: 1.5 times brighter starts it,
// 4 times is a full disc). Without a disc the "sun" is the overcast sky's light, already in the sky map and the scene.
void DropMean(float4 groundSum)
{
    float4 prev = float4(asfloat(uMean[uint2(8u, 0)]), asfloat(uMean[uint2(9u, 0)]),
                         asfloat(uMean[uint2(10u, 0)]), asfloat(uMean[uint2(11u, 0)]));
    float3 sky = 0.0;
    float n = 0.0;
    [unroll] for (uint k = 0; k < 8; k++)
    {
        float az = k * (PI / 4.0);
        float3 s = SkyOrFog(float3(cos(az) * 0.81915, 0.57358, sin(az) * 0.81915), 2.0);
        if (s.x >= 0.0)
        {
            sky += Linear(s);
            n += 1.0;
        }
    }
    float3 ground = groundSum.w >= 4.0 ? groundSum.rgb / groundSum.w : sky / max(n, 1.0);
    sky = n > 0.0 ? sky / n : ground;
    float3 mean = 0.93 * 0.5 * (sky + ground);
    float disc = 0.0;
    float3 to = -SunDir.xyz;
    if (SunDir.w > 0.0 && to.y > 0.02)
    {
        float3 s = SkyOrFog(to, 1.0), r = SkyOrFog(float3(-to.x, to.y, -to.z), 1.0);
        if (s.x >= 0.0 && r.x >= 0.0)
            disc = saturate((Luminance(Linear(s)) / max(Luminance(Linear(r)), 1e-6) - 1.5) / 2.5);
    }
    bool valid = Luminance(prev.rgb) > 0.0 && all(prev.rgb == prev.rgb);
    float3 next = valid ? lerp(prev.rgb, mean, 0.1) : mean;
    next = all(next == next) ? max(next, 0.0) : float3(0.0, 0.0, 0.0);
    uMean[uint2(8u, 0)] = asuint(next.x);
    uMean[uint2(9u, 0)] = asuint(next.y);
    uMean[uint2(10u, 0)] = asuint(next.z);
    uMean[uint2(11u, 0)] = asuint(disc);
}

// The mean radiance (image units) of the sky pixels and of the other pixels of the 1/16 image (texels 0 and 1), each blended into the
// previous frames' (a time constant of about 10 frames); kept when none is in view. One value each, never a screen
// row or column. Only the ground mean is used (off-screen directions below the horizon); the sky comes from the sky map.
groupshared float4 gSky[256];
groupshared float4 gGround[256];

[numthreads(16, 16, 1)]
void CSSkyMean(uint3 gtid : SV_GroupThreadID)
{
    uint t = gtid.y * 16u + gtid.x;
    uint w, h;
    tSixteenth.GetDimensions(w, h);
    float4 sky = 0.0, ground = 0.0;
    int2 last = int2(Screen.xy) - 1;
    for (uint i = t; i < w * h; i += 256u)
    {
        int2 p = int2(i % w, i / w);
        float3 c = Linear(tSixteenth.Load(int3(p, 0)).rgb);
        if (tDepth.Load(int3(min(p * 16 + 8, last), 0)) <= 0.0)
            sky += float4(c, 1.0);
        else
            ground += float4(c, 1.0);
    }
    gSky[t] = sky;
    gGround[t] = ground;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1)
    {
        if (t < s)
        {
            gSky[t] += gSky[t + s];
            gGround[t] += gGround[t + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (t == 2u)
        DropMean(gGround[0]);
    if (t >= 2u)
        return;
    float4 sum = t == 0u ? gSky[0] : gGround[0];
    float4 prev = float4(asfloat(uMean[uint2(t * 4u, 0)]), asfloat(uMean[uint2(t * 4u + 1u, 0)]),
                         asfloat(uMean[uint2(t * 4u + 2u, 0)]), asfloat(uMean[uint2(t * 4u + 3u, 0)]));
    float4 next = prev;
    if (sum.w >= 4.0)
    {
        float3 mean = sum.rgb / sum.w;
        next = float4(prev.w > 0.0 && all(prev.rgb == prev.rgb) ? lerp(prev.rgb, mean, 0.1) : mean, 1.0);
    }
    uMean[uint2(t * 4u, 0)] = asuint(next.x);
    uMean[uint2(t * 4u + 1u, 0)] = asuint(next.y);
    uMean[uint2(t * 4u + 2u, 0)] = asuint(next.z);
    uMean[uint2(t * 4u + 3u, 0)] = asuint(next.w);
}

// ---- splash hits ----

[numthreads(64, 1, 1)]
void CSSplash(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= (uint)Haze.w)
        return;
    uint seed = id.x * 4u + (uint)State.y * 7919u * 4u;
    int2 px = int2(U01(seed) * (Screen.x - 2.0), U01(seed + 1u) * (Screen.y - 2.0));
    bool sky, s1, s2;
    float3 p = SceneRel(px, sky);
    if (sky)
        return;
    float d = length(p);
    if (d > SPLASH_RANGE || d < 0.7)
        return;
    float3 n = cross(SceneRel(px + int2(0, 1), s2) - p, SceneRel(px + int2(1, 0), s1) - p);
    if (s1 || s2 || dot(n, n) < 1e-12)
        return;
    n = normalize(n);
    if (dot(n, p) > 0.0)
        n = -n;   // facing the camera
    if (n.y < 0.6)
        return;
    // a pixel covers d^2 / cos(view angle) of the surface: accept in proportion, so hits are even per square metre
    float cosView = max(dot(n, -p / d), 0.2);
    float accept = d * d / (SPLASH_RANGE * SPLASH_RANGE) * (0.2 / cosView);
    if (U01(seed + 2u) > accept)
        return;
    float3 world = Camera.xyz + p;
    if (Covered(world + float3(0.0, 0.1, 0.0)))
        return;
    uint slot;
    InterlockedAdd(uCounter[uint2(0, 0)], 1u, slot);
    uOut[uint2(slot % RAIN_HITS, 0)] = float4(world, max(Camera.w, 1e-3));
}

// ---- haze and the far drops ----

float4 VSFull(uint vid : SV_VertexID) : SV_Position
{
    float2 uv = float2((vid << 1) & 2, vid & 2);
    return float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.5, 1.0);
}

// The share of the pixel (view direction dir, scene at sceneDist) covered by the far drops on the cylinder of radius d
// around the camera: one drop per lattice cell (cell metres), the lattice falling with the drops along the game's
// direction, at the sheet's one speed (one frame for the whole lattice, so it does not shear over time). In the
// lattice's frame a pixel moves back along the fall over the exposure, from S0 (now) to S1; the drops near that path
// are the ones that crossed the pixel. A pixel's metres on the cylinder are about f hl / d pixels.
float SheetSlice(float3 dir, float sceneDist, float d, float cell, float focus, uint salt)
{
    float hl = length(dir.xz);
    float fade = saturate((hl - 0.3) / 0.3);   // looking steeply up or down: the cylinder's scale breaks down
    float R = d / max(hl, 1e-3);
    float vis = saturate((sceneDist - R) / (0.1 * R)) * fade;
    if (vis <= 0.0 || cell <= 0.0)
        return 0.0;
    if (Covered(Camera.xyz + dir * R))   // the cylinder under a roof (in the bed map): no rain there
        return 0.0;
    float theta = atan2(dir.x, dir.z);
    float2 tangent = float2(cos(theta), -sin(theta));   // xz of the cylinder's direction of increasing theta
    float2 F2 = float2(dot(Fall.xz, tangent), Fall.y) * SheetDrop.y;   // the fall on the cylinder (m/s)
    float T = FallSpread1.w;
    float2 S0 = float2(theta * d, d * dir.y / max(hl, 1e-3) + Camera.y) - F2 * Camera.w;
    float2 S1 = S0 + F2 * T;
    float pxPerM = State.w * hl / d;
    float Lm = length(F2) * T;
    float2 e = Lm > 1e-6 ? F2 * (T / Lm) : float2(0.0, -1.0);
    float L = Lm * pxPerM;
    float blur = 0.5 * Drops.w * 1e-3 * State.w * abs(hl / d - 1.0 / focus);
    float a = 1.41421 * sqrt(0.25 + 0.25 * blur * blur);
    float2 c0 = floor(S0 / cell), c1 = floor(S1 / cell);
    float clear = 1.0;
    [unroll] for (uint k = 0; k < 2; k++)
    {
        float2 c = k == 0 ? c0 : c1;
        if (k == 1 && all(c1 == c0))
            break;
        int2 ci = int2(c);
        uint h = Hash(asuint(ci.x) * 73856093u ^ asuint(ci.y) * 19349663u ^ salt);
        float2 q = (c + float2(U01(h), U01(h + 1u))) * cell;
        float dmm = min(SheetDrop.x - log(max(1.0 - U01(h + 2u), 1e-6)) / Drops.x, 6.0);
        float r = 0.5 * dmm * 1e-3 * pxPerM;
        float2 off = (S0 - q) * pxPerM;   // the pixel from the drop now, in pixels
        float s = dot(off, e) + L;        // from the tail of its streak toward the head
        float x = off.x * e.y - off.y * e.x;
        float cover = StreakAcross(x, r, a) * StreakAlong(s, L, r, a);
        clear *= 1.0 - saturate(cover);
    }
    return (1.0 - clear) * vis;
}

float4 PSHaze(float4 pos : SV_Position) : SV_Target
{
    if (RAIN_DEBUG == 2)
    {
        return float4(tSixteenth.SampleLevel(sLinear, pos.xy * Screen.zw, 0).rgb, 1.0);
    }
    bool sky;
    float3 rel = SceneRel(int2(pos.xy), sky);
    float len = length(rel);
    float3 dir = rel / max(len, 1e-6);
    float sceneDist = sky ? 1e9 : len;

    // the far drops: two cylinders, their coverage combined, in the drops' mean colour
    float focus = max(SceneDistance(int2(Screen.xy * 0.5)), 0.5);
    float sheet = 0.0;
    if (State.x > 0.0)
    {
        float a0 = SheetSlice(dir, sceneDist, Sheet.x, Sheet.z, focus, 0x51u);
        float a1 = SheetSlice(dir, sceneDist, Sheet.y, Sheet.w, focus, 0xA7u);
        sheet = saturate((1.0 - (1.0 - a0) * (1.0 - a1)) * RAIN_VISIBILITY);
    }

    // the haze (not on sky pixels: the game's sky in rain already is what the rain in front of it looks like; not on
    // pixels under a roof in the bed map): the rain is lit by the sky above it, so a thick enough layer of it looks
    // like the sky at the horizon in this azimuth, through the fog's colour model when the Fog feature runs (its sun
    // lobe); no sky known: no haze
    float haze = 0.0;
    float3 hazeColour = 0.0;
    if (!sky && !Covered(Camera.xyz + rel))
    {
        float d = min(len, 1500.0);
        haze = 1.0 - exp(-Haze.x * max(d - Haze.y, 0.0));
        hazeColour = SkyOrFog(float3(dir.x, 0.0, dir.z), 1.0);
        if (hazeColour.x < 0.0)
            haze = 0.0;
        else if (Haze.z > 0.0 && FogValid.x > 0.0)
            hazeColour = AtmosphereColour(hazeColour, dir);
    }
    if (haze < 1e-3 && sheet < 1e-4)
        discard;
    // the sheet over the image in linear light, then the haze over that in the encoding (as the game's fog is); the
    // image is estimated from its 1/4 copy (B), and the output chosen so that the hardware blend gives that result
    float3 B = tQuarter.SampleLevel(sLinear, pos.xy * Screen.zw, 0).rgb;
    float3 S = sqrt(max((1.0 - sheet) * B * B + sheet * MeanTexel(2).rgb, 0.0));
    float3 result = lerp(S, hazeColour, haze);
    float A = 1.0 - (1.0 - haze) * (1.0 - sheet);
    if (A < 1e-4)
        discard;
    return float4(clamp((result - (1.0 - A) * B) / A, 0.0, 64.0), A);
}

// ---- drops ----

// the drop list's DrawInstancedIndirect arguments: 6 vertices a drop, no drops yet
[numthreads(1, 1, 1)]
void CSArgs()
{
    uArgs.Store4(0, uint4(6u, 0u, 0u, 0u));
}

// Every drop of the two boxes: where it is, its streak on screen, how it is lit; the visible ones are listed in uDrops
// (5 float4: head xy and tail xy in pixels; radius, blur radius (px), opacity, distance (m); mean colour and the
// oscillation's cycles over the exposure; side difference and its phase; glint colour).
[numthreads(64, 1, 1)]
void CSDrops(uint3 tid : SV_DispatchThreadID)
{
    uint id = tid.x;
    if (id >= (uint)ceil(Drops.y))
        return;
    uint layer = id < (uint)LayerEnd.x ? 0u : 1u;
    float H = LayerHalf[layer];
    float Hin = layer > 0u ? LayerHalf[0] : 0.0;
    float4 h = float4(U01(id * 8u), U01(id * 8u + 1u), U01(id * 8u + 2u), U01(id * 8u + 3u));
    float4 g = float4(U01(id * 8u + 4u), U01(id * 8u + 5u), U01(id * 8u + 6u), U01(id * 8u + 7u));
    // diameter: the Marshall-Palmer tail above this box's cutoff, at most 6 mm (larger drops break up)
    float dmm = min(LayerDmin[layer] - log(max(1.0 - h.w, 1e-6)) / Drops.x, 6.0);
    float speed = (9.65 - 10.3 * exp(-0.6 * dmm)) * Fall.w;
    float3 dirF = normalize(Fall.xyz + (2.0 * g.x - 1.0) * FallSpread1.xyz + (2.0 * g.y - 1.0) * FallSpread2.xyz);
    float3 vel = dirF * speed;
    float size = 2.0 * H;
    float3 p = h.xyz * size + vel * Camera.w;
    float3 rel = -H + frac((p - CameraMod[layer].xyz + H) / size) * size;
    float rr = max(abs(rel.x), max(abs(rel.y), abs(rel.z)));
    // the inner box's drops reach out to 0.8 Hin..Hin, where they fade out and this box's fade in
    if (rr < 0.8 * Hin)
        return;
    float weight = saturate(Drops.y - id) * saturate((H - rr) / (0.2 * H));
    if (layer > 0u)
        weight *= saturate((rr - 0.8 * Hin) / (0.2 * Hin));
    if (weight <= 0.0)
        return;
    float3 world = Camera.xyz + rel;
    if (Covered(world))
        return;

    // head now, tail where the drop was one exposure earlier: its own fall only
    float T = FallSpread1.w;
    float4 ch = mul(ViewProj, float4(rel, 1.0));
    float4 ct = mul(ViewProj, float4(rel - vel * T, 1.0));
    const float nearW = 0.25;
    if (ch.w < nearW || ct.w < nearW)
        return;
    float2 a = NdcToPx(ch.xy / ch.w);
    float2 b = NdcToPx(ct.xy / ct.w);
    float radius = 0.5 * dmm * 1e-3 * State.w / ch.w;   // pixels
    // defocus: a lens of RAIN_APERTURE focused on the scene at the screen's centre blurs the drop over a disc of
    // radius A f |1/w - 1/focus| / 2 [IJCV07 §6]
    float focus = max(SceneDistance(int2(Screen.xy * 0.5)), 0.5);
    float blur = 0.5 * Drops.w * 1e-3 * State.w * abs(1.0 / ch.w - 1.0 / focus);
    float sigma = sqrt(0.25 + 0.25 * blur * blur);
    float ext = radius + 3.0 * sigma + 0.5;
    float2 lo = min(a, b) - ext, hi = max(a, b) + ext;
    if (any(hi < 0.0) || any(lo > Screen.xy))
        return;
    float L = length(a - b);
    float opacity = weight * RAIN_VISIBILITY;
    // the most of a pixel it can cover: too little to see is not drawn
    float peak = min(1.0, 2.0 * radius / (2.5066 * sigma)) * min(1.0, 2.0 * (radius + sigma) / max(L, 1e-3));
    if (opacity * peak < 0.002)
        return;

    // what it refracts, along and across its streak on screen
    float2 dir2 = L > 1e-3 ? (a - b) / L : float2(0.0, 1.0);
    float2 side2 = float2(-dir2.y, dir2.x);
    float3 alongW = normalize(CamRight.xyz * dir2.x - CamUp.xyz * dir2.y);
    float3 acrossW = normalize(CamRight.xyz * side2.x - CamUp.xyz * side2.y);
    float3 V = normalize(rel);
    float3 mean, side;
    DropView(V, alongW, acrossW, mean, side);
    // the light of the lights and of the sun (only while a sun disc shows) through it, and their glints
    float disc = MeanTexel(2).w;
    float3 sunE = (SunDir.w > 0.0 && disc > 0.0) ? SunColour.rgb * (disc * SunVisible(world)) : 0.0;
    mean += DropLight(rel, sunE);
    float3 glint = GlintLight(rel, sunE);
    // its oscillation over the exposure: the (2,0) mode's rate for its radius a (Rayleigh; water: sigma 0.0728 N/m,
    // rho 1000 kg/m^3)
    float am = 0.5 * dmm * 1e-3;
    float cycles = 0.15915494 * sqrt(8.0 * 0.0728 / (1000.0 * am * am * am)) * T;

    uint slot;
    uArgs.InterlockedAdd(4, 1u, slot);
    if (slot >= MAX_DROPS)
        return;
    uint at = slot * DROP_BYTES;
    uDrops.Store4(at, asuint(float4(a, b)));
    uDrops.Store4(at + 16u, asuint(float4(radius, blur, opacity, length(rel))));
    uDrops.Store4(at + 32u, asuint(float4(mean, cycles)));
    uDrops.Store4(at + 48u, asuint(float4(side, 6.2831853 * g.z)));
    uDrops.Store4(at + 64u, asuint(float4(glint, 0.0)));
}

struct DropVaryings
{
    float4 pos : SV_Position;
    float2 path : TEXCOORD0;                    // x along the path from the tail (px), y across (px)
    nointerpolation float4 shape : TEXCOORD1;   // x path length L (px), y radius (px), z blur Gaussian a (px), w opacity
    nointerpolation float4 mean : TEXCOORD2;    // rgb mean colour (image units), w oscillation cycles over the exposure
    nointerpolation float4 side : TEXCOORD3;    // rgb side difference, w the oscillation's phase
    nointerpolation float4 glint : TEXCOORD4;   // rgb the glints, w distance (m)
};

// one instance a listed drop: a quad around its streak, wide enough for its blur
DropVaryings VSDrop(uint vid : SV_VertexID, uint inst : SV_InstanceID)
{
    DropVaryings o = (DropVaryings)0;
    uint at = inst * DROP_BYTES;
    float4 d0 = asfloat(tDrops.Load4(at));
    float4 d1 = asfloat(tDrops.Load4(at + 16u));
    float2 a = d0.xy, b = d0.zw;
    float radius = d1.x;
    float sigma = sqrt(0.25 + 0.25 * d1.y * d1.y);
    float2 ab = a - b;
    float len = length(ab);
    float2 dir = len > 1e-3 ? ab / len : float2(0.0, 1.0);
    float ext = radius + 3.0 * sigma + 0.5;
    float2 q = Corner[vid];
    float along = lerp(-ext, len + ext, q.y);
    float across = q.x * ext;
    o.pos = PxToClip(b + dir * along + float2(-dir.y, dir.x) * across);
    o.path = float2(along, across);
    o.shape = float4(len, radius, 1.41421 * sigma, d1.z);
    o.mean = asfloat(tDrops.Load4(at + 32u));
    o.side = asfloat(tDrops.Load4(at + 48u));
    o.glint = float4(asfloat(tDrops.Load4(at + 64u)).rgb, d1.w);
    return o;
}

float4 PSDrop(DropVaryings i) : SV_Target
{
    float s = i.path.x, x = i.path.y, L = i.shape.x, r = i.shape.y, a = i.shape.z;
    float cover = saturate(StreakAcross(x, r, a) * StreakAlong(s, L, r, a));
    float dist = i.glint.w;
    float scene = SceneDistance(int2(i.pos.xy));
    float vis = saturate((scene - dist) / max(0.05 * dist, 0.1));
    float alpha = saturate(cover * vis * i.shape.w);
    if (alpha < 1e-4)
        discard;
    if (RAIN_DEBUG == 1)
    {
        return float4(1.0, 0.0, 0.0, 0.9);
    }
    // along the streak (tau: 0 the oldest, 1 now) the drop's oscillation: faint bands in what it refracts, the glints
    // gathered into beads at the transverse mode's rate, about twice the (2,0) mode's [G06]
    float tau = L > 0.05 ? saturate(s / L) : 0.5;
    float cycles = i.mean.w, phase = i.side.w;
    float osc = cos(6.2831853 * cycles * tau + phase);
    float bead = pow(0.5 + 0.5 * cos(6.2831853 * 1.94 * cycles * tau + 2.7 * phase), 4.0) * (1.0 / 0.2734);
    // across: a drop wider than a pixel shows the far side of the scene on each edge
    float t = clamp(x / max(r, 0.5), -1.0, 1.0) * saturate(r);
    float3 C = max((i.mean.rgb + i.side.rgb * t) * (1.0 + 0.12 * osc) + i.glint.rgb * lerp(1.0, bead, 0.7), 0.0);
    if (RAIN_DEBUG == 3)
    {
        return float4(sqrt(C), cover > 0.01 ? 1.0 : 0.0);   // the drop's colour, opaque wherever it covers 1%
    }
    // blend in linear light: the hardware blends the encoded image (out a + image (1 - a)); with the image estimated
    // from the 1/4 copy here (B), choose the output so the result is sqrt((1 - alpha) B^2 + alpha C)
    float3 B = tQuarter.SampleLevel(sLinear, i.pos.xy * Screen.zw, 0).rgb;
    float3 target = sqrt(max((1.0 - alpha) * B * B + alpha * C, 0.0));
    return float4(clamp((target - (1.0 - alpha) * B) / alpha, 0.0, 64.0), alpha);
}

// ---- splashes ----

struct SplashVaryings
{
    float4 pos : SV_Position;
    float4 colour : COLOR0;
    float4 coord : TEXCOORD0;   // xy billboard (-1..1 across, 0..1 up), z age (0..1), w distance (m)
    nointerpolation uint seed : TEXCOORD1;
};

SplashVaryings VSSplash(uint vid : SV_VertexID)
{
    SplashVaryings o = (SplashVaryings)0;
    o.pos = float4(0.0, 0.0, -1.0, 1.0);
    uint id = vid / 6u;
    float4 hit = tHits.Load(int3(id, 0, 0));
    float age = Camera.w - hit.w;
    if (hit.w <= 0.0 || age < 0.0 || age > SPLASH_LIFE)
        return o;
    float3 rel = hit.xyz - Camera.xyz;
    float dist = length(rel);
    if (dist > SPLASH_RANGE + 2.0 || dist < 0.3)
        return o;
    float t = age / SPLASH_LIFE;
    uint seed = Hash(asuint(hit.x) ^ Hash(asuint(hit.z)));
    float radius = (0.06 + 0.06 * U01(seed)) * (0.6 + 0.4 * sqrt(t));   // metres
    float4 cc = mul(ViewProj, float4(rel, 1.0));
    if (cc.w < 0.2 || radius * State.w / cc.w < 1.5)
        return o;
    float3 fwd = rel / dist;
    float3 right = normalize(cross(float3(0.0, 1.0, 0.0), fwd));
    float2 q = Corner[vid % 6u];
    float3 corner = rel + right * (q.x * radius) + float3(0.0, q.y * radius * 1.2 - 0.01, 0.0);
    o.pos = mul(ViewProj, float4(corner, 1.0));
    // splash water: drops too, lit by the mean sky and ground [G04 §5: little dependence on the background] and by the
    // lights and the sun as the falling drops are
    float3 lin = 0.5 * (OffscreenRadiance(float3(0.0, 1.0, 0.0)) + OffscreenRadiance(float3(0.0, -1.0, 0.0)))
               + DropLight(rel + float3(0.0, 0.05, 0.0), SunDir.w > 0.0
                     ? SunColour.rgb * (MeanTexel(2).w * SunVisible(hit.xyz + float3(0.0, 0.05, 0.0))) : 0.0);
    o.colour = float4(sqrt(max(lin, 0.0)), 0.8 * saturate(State.x * 2.0));
    o.coord = float4(q.x, q.y, t, dist);
    o.seed = seed;
    return o;
}

float4 PSSplash(SplashVaryings i) : SV_Target
{
    float t = i.coord.z;
    float2 uv = i.coord.xy;
    // the crown: a thin ring spreading at the base in the first part of the splash
    float a = (1.0 - t) * (1.0 - t) * exp(-pow(uv.y * 9.0, 2.0)) * exp(-pow((abs(uv.x) - 0.25 - 0.75 * t) * 7.0, 2.0)) * 0.6;
    // the droplets it throws: ballistic arcs out and up, back down by the end
    [unroll] for (uint k = 0; k < 6; k++)
    {
        float r1 = U01(i.seed + k * 3u), r2 = U01(i.seed + k * 3u + 1u);
        float x = (k & 1 ? 1.0 : -1.0) * (0.25 + 0.7 * r1) * sqrt(t);
        float y = (0.4 + 0.5 * r2) * 4.0 * t * (1.0 - t);
        float2 dd = (uv - float2(x, y)) * float2(1.0, 1.2);
        a += exp(-dot(dd, dd) * 600.0) * (1.0 - 0.5 * t);
    }
    float scene = SceneDistance(int2(i.pos.xy));
    a *= i.colour.a * saturate((scene - i.coord.w + 0.3) / 0.3);
    if (a < 1e-3)
        discard;
    if (RAIN_DEBUG == 1)
    {
        return float4(0.0, 1.0, 0.0, saturate(a * 4.0));
    }
    return float4(i.colour.rgb, saturate(a));
}

// what the game's own rain draws with while ours is on (GameRainSwitch)
float4 PSNone() : SV_Target
{
    discard;
    return 0;
}
