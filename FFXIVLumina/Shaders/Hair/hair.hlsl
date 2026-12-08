// Lumina Hair: sunlight through thin hair. Backlit strands and the soft edges of a hairstyle glow; thick hair, and hair
// with the head behind it, stays dark.
//
// Why the game shows none of it: hair is CHARA shader type 3 (G0.a = 35/255, LightingType HAIR).
// Its lighting (directionallighting ps1/ps2) has Karis' 2016 R/TT/TRT lobes, but evaluates them only where the normal
// map's N·L > 0 and multiplies them by N·L, so the transmitted lobe (TT), which peaks with the light behind the hair,
// is zeroed exactly there; its only other backlight term is Jimenez' skin transmittance with a constant thickness
// (4 × mask.b = 0.8) times the binary sun shadow, about 0.1 and grey, and gone in the hair's own shadow.
//
// The technique (published; written here from the publications):
// - Thickness from a shadow map (Jimenez et al. 2010, "Real-Time Realistic Skin Translucency"): the distance along
//   the light between the first thing the light hits and this pixel.
//   Light left after d metres of hair: exp(−d / reach) (Beer–Lambert). Hair in front of the head reads the whole head
//   as thickness and gets nothing. Averaged over 3 × 3 texels (Karis 2016: shadow maps filtered with an exponential
//   falloff, not a hard comparison). The map is the game's own per-character sun shadow (RTM+0x138, D16, standard Z;
//   a copy made right after the sun's pass, its viewport the top-left g_SpecialInfo.x share of the map; about 2 mm
//   per texel): the sun cascades (RTM+0x128) do not hold the player. Hair outside that map's box gets nothing.
// - Scenery: the cascades (which hold everything but the player) say whether the sun reaches the hair at all.
// - Direction: Marschner's TT lobe as Karis approximates it, peak-normalised: longitudinally a Gaussian in
//   sinθi + sinθr (the light leaves on the cone mirrored about the strand's normal plane), azimuthally strongest
//   with light and view on opposite sides of the strand. Strand tangent from the hair G-buffer (G4, view space).
// - Colour: light that crossed more hair takes on more of the hair's colour (Karis' scatter tint); the composite
//   multiplies by the albedo once more, as for all diffuse light.
// Added into the game's LightDiffuse (untinted irradiance, same units as its sun: LUMINA_SUN) by HairFeature: the
// opaque hair at C/3/0x5F0 (after the lights, the SSS blur and Lumina's SSGI/skylighting), the soft-edge layer
// (PASS_G_SEMITRANSPARENCY, lit into RTM+0xD0 at stage 5) at the end of stage 5. Sun and moon only.

// ## Hair
// HAIR_STRENGTH: against the sun's light on a white surface facing it
#define HAIR_STRENGTH 1.0 // [0, 4] Changes the brightness of light shining through hair.
// HAIR_REACH: centimetres of hair after which 37 % of the light is left
#define HAIR_REACH 2.0 // [0.2, 6] Changes how deep light gets into hair.
// HAIR_SPREAD: 0: only light from straight behind the strands; 1: light from the side gets through too
#define HAIR_SPREAD 0.3 // [0, 1] Changes how much light from the side shines through hair.
// ## Debug
// HAIR_DEBUG: 1 thickness the sun crosses to the opaque hair: green under 3 mm (lit side), yellow = reach, red = 3 × reach, dark red beyond, blue no map (nothing added), grey scenery blocks the sun; 2 the same for the soft-edge layer; 3 the light added to the opaque hair, tinted as the composite will; 4 map check, every opaque pixel in the character map's box: its depth behind the first thing the sun hits there, dark blue 3 mm .. cyan 5 cm .. magenta 1 m in front, green within 3 mm, yellow 1 cm .. red 1 m behind
#define HAIR_DEBUG 0 // [0, 4] 0 Off; 1 Hair thickness: Green is thin hair, red is thick.; 2 Edge thickness: The same for the soft hair edges.; 3 Light added: Shows the light added to hair.; 4 Shadow check: Checks the sun's shadow map against the hair.

// HAIR_PASS is defined by HairFeature per compiled entry point.
#define PASS_APPLY 1
#define PASS_DEBUG 2

static const uint HAIR_ID = 35;          // 32 + CHARA row 3 (chara_shader_param.spm: LightingType HAIR)
static const float SELF_BIAS = 0.003;    // metres of depth the hair's own surface may read in its own map
static const float SCENERY_BIAS = 0.05;  // metres behind a scenery caster still counted as lit (cascade texels, caster bias)

cbuffer HairFrame : register(b0)
{
    float4 g_ViewRow0;   // rows of the main view's rotation: camera-relative world.j = dot(view, row j);
    float4 g_ViewRow1;   // a world direction in view space = w.x·row0 + w.y·row1 + w.z·row2
    float4 g_ViewRow2;
    float4 g_SunView;    // xyz the directional light in view space (toward it); w 1 when there is one
    row_major float4x4 g_Shadow[5];   // camera-relative world → cascade i's clip (z 0 near .. 1 far, standard Z)
    float4 g_Range0;     // metres per unit of cascade depth, cascades 0..3
    float4 g_Range1;     // x cascade 4; y cascades in the atlas; z the atlas tile size (texels); w layer (0 opaque, 1 soft edges)
    float4 g_Size;       // xy this layer's G-buffer size in use, zw the target's size in pixels
    row_major float4x4 g_Special;   // camera-relative world → the character map's clip (z 0 near .. 1 far)
    float4 g_SpecialInfo;           // x the map's viewport share, y metres per unit of its depth, z map width, w 1 valid
};

Texture2D<float4> tG0 : register(t0);
Texture2D<float4> tG1 : register(t1);
Texture2D<float4> tG2 : register(t2);
Texture2D<float4> tG4 : register(t3);
Texture2D<float4> tViewPosition : register(t4);
Texture2D<float> tAtlas : register(t5);   // the sun cascades (scenery)
Texture2D<float> tMap : register(t6);     // the copy of the character's sun shadow map

void VSFull(uint vertex : SV_VertexID, out float4 position : SV_Position)
{
    float2 uv = float2((vertex << 1) & 2, vertex & 2);
    position = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}

float Range(uint i)
{
    return i < 4 ? g_Range0[i] : g_Range1.x;
}

// A hair pixel of this layer: opaque ID in G0.a; the soft-edge layer keeps the ID in G1.r and coverage in G0.a
bool IsHair(float4 g0, float4 g1)
{
    if (g_Range1.w > 0.5)
        return g0.a > 0.0 && (uint)(g1.r * 255.0 + 0.5) == HAIR_ID;
    return (uint)(g0.a * 255.0 + 0.5) == HAIR_ID;
}

struct Crossing
{
    float transmit;   // share of the light left, 3 × 3 average
    float metres;     // mean thickness of the taps that let light through (for the colour), centre tap's if none
    float centre;     // the centre tap's thickness; −1 outside the character map's box (nothing added)
};

// rel (camera-relative world) in the character map: texel and depth; false outside its box
bool InMap(float3 rel, out int2 texel, out float depth, out int size)
{
    float4 c = mul(float4(rel, 1.0), g_Special);
    float3 p = c.xyz / c.w;
    float2 uv = p.xy * float2(0.5, -0.5) + 0.5;
    size = int(g_SpecialInfo.x * g_SpecialInfo.z);
    texel = int2(uv * (g_SpecialInfo.x * g_SpecialInfo.z));
    depth = p.z;
    return g_SpecialInfo.w > 0.0 && all(uv > 0.001) && all(uv < 0.999) && p.z > 0.0 && p.z < 1.0;
}

// The hair the sun crosses to reach rel, from the character map
Crossing Cross(float3 rel)
{
    Crossing r;
    r.transmit = 0;
    r.metres = 0;
    r.centre = -1;
    int2 t;
    float z;
    int size;
    if (!InMap(rel, t, z, size))
        return r;
    float reach = HAIR_REACH * 0.01;
    float sum = 0, weighted = 0;
    [unroll] for (int y = -1; y <= 1; y++)
    [unroll] for (int x = -1; x <= 1; x++)
    {
        int2 s = clamp(t + int2(x, y), 0, size - 1);
        float d = max((z - tMap.Load(int3(s, 0))) * g_SpecialInfo.y - SELF_BIAS, 0.0);
        float k = exp(-d / reach);
        sum += k;
        weighted += k * d;
        if (x == 0 && y == 0)
            r.centre = d;
    }
    r.transmit = sum / 9.0;
    r.metres = sum > 1e-4 ? weighted / sum : r.centre;
    return r;
}

// Whether scenery lets the sun reach rel: the first cascade that holds it, one tap; 1 outside them
float SceneryLit(float3 rel)
{
    uint n = (uint)g_Range1.y;
    float tile = g_Range1.z;
    [loop]
    for (uint i = 0; i < n; i++)
    {
        float4 c = mul(float4(rel, 1.0), g_Shadow[i]);
        float3 p = c.xyz / c.w;
        float2 uv = p.xy * float2(0.5, -0.5) + 0.5;
        if (!(all(uv > 0.002) && all(uv < 0.998) && p.z > 0.0 && p.z < 1.0))
            continue;
        int2 s = int2(uv * tile);
        float behind = (p.z - tAtlas.Load(int3(s.x, s.y + int(i * tile), 0))) * Range(i);
        return behind < SCENERY_BIAS ? 1.0 : 0.0;
    }
    return 1.0;
}

// Marschner's TT lobe (Karis 2016), peak 1 with the light straight behind the strand
float Phase(float3 T, bool hasTangent, float3 V, float3 L)
{
    float spread = HAIR_SPREAD;
    float mp = 1.0, c;
    if (hasTangent)
    {
        float tl = dot(T, L), tv = dot(T, V);
        float b = lerp(0.25, 0.8, spread);
        mp = exp(-0.5 * (tl + tv) * (tl + tv) / (b * b));
        float3 lp = L - tl * T, vp = V - tv * T;
        c = dot(lp, vp) * rsqrt(max(dot(lp, lp) * dot(vp, vp), 1e-8));
    }
    else
        c = dot(L, V);
    return mp * exp(lerp(4.0, 0.6, spread) * (-c - 1.0));
}

// The light to add at a layer texel (untinted irradiance; the composite multiplies by the albedo), and the crossing
float3 Glow(int2 texel, out bool hair, out Crossing x)
{
    x.transmit = 0;
    x.metres = 0;
    x.centre = -1;
    hair = false;
    float4 g0 = tG0.Load(int3(texel, 0));
    float4 g1 = tG1.Load(int3(texel, 0));
    if (!IsHair(g0, g1))
        return 0;
    float3 v = tViewPosition.Load(int3(texel, 0)).xyz;
    if (!(v.z < -0.01 && v.z > -4000.0))
        return 0;
    hair = true;
    float3 rel = float3(dot(v, g_ViewRow0.xyz), dot(v, g_ViewRow1.xyz), dot(v, g_ViewRow2.xyz));
    x = Cross(rel);
    if (g_SunView.w <= 0.0 || x.centre < 0.0)
        return 0;
    if (SceneryLit(rel) <= 0.0)
    {
        x.centre = -2;   // the sun is blocked before it reaches the character
        return 0;
    }
    float3 L = g_SunView.xyz;
    float3 V = normalize(-v);
    float3 t = tG4.Load(int3(texel, 0)).xyz * 2.0 - 1.0;
    bool hasTangent = dot(t, t) > 0.25;
    float phase = Phase(hasTangent ? normalize(t) : 0, hasTangent, V, L);
    float3 albedo = tG2.Load(int3(texel, 0)).rgb;
    albedo *= albedo;
    float3 tint = pow(max(albedo, 1e-3), saturate(x.metres / (HAIR_REACH * 0.01)));
    return LUMINA_SUN.rgb * (HAIR_STRENGTH * x.transmit * phase) * tint;
}

#if HAIR_PASS == PASS_APPLY
float4 PSApply(float4 position : SV_Position) : SV_Target
{
    bool hair;
    Crossing x;
    float3 glow = Glow(int2(position.xy), hair, x);
    if (!hair || all(glow <= 0.0))
        discard;
    return float4(glow, 0);
}
#endif

#if HAIR_PASS == PASS_DEBUG
// Writes the scene colour (√-encoded HDR; white is about 1 in daylight), after the composites; other pixels kept
float4 PSDebug(float4 position : SV_Position) : SV_Target
{
    int2 texel = int2(position.xy * g_Size.xy / g_Size.zw);
    if (HAIR_DEBUG == 4)
    {
        float3 pv = tViewPosition.Load(int3(texel, 0)).xyz;
        if (!(pv.z < -0.01 && pv.z > -4000.0))
            discard;
        int2 t;
        float z;
        int size;
        if (!InMap(float3(dot(pv, g_ViewRow0.xyz), dot(pv, g_ViewRow1.xyz), dot(pv, g_ViewRow2.xyz)), t, z, size))
            discard;
        float sd = (z - tMap.Load(int3(t, 0))) * g_SpecialInfo.y;
        if (sd < -0.003)
        {
            float m = saturate(log10(-sd / 0.003) / log10(333.0));   // 0 at 3 mm, 0.5 at 5.5 cm, 1 at 1 m in front
            return float4(m < 0.5 ? lerp(float3(0.1, 0.1, 0.5), float3(0.1, 0.9, 0.9), m * 2.0)
                                  : lerp(float3(0.1, 0.9, 0.9), float3(0.9, 0.2, 0.9), m * 2.0 - 1.0), 1);
        }
        if (sd < 0.003)
            return float4(0.1, 0.8, 0.1, 1);
        float k = saturate(log10(sd / 0.01) / 2.0);   // 0 at 1 cm, 1 at 1 m
        return float4(lerp(float3(0.9, 0.9, 0.1), float3(0.9, 0.1, 0.1), k), 1);
    }
    else
    {
        bool hair;
        Crossing x;
        float3 glow = Glow(texel, hair, x);
        if (!hair)
            discard;
    if (HAIR_DEBUG == 3)
    {
        float3 a = tG2.Load(int3(texel, 0)).rgb;
        return float4(sqrt(glow * a * a), 1);
    }
    else
    {
        if (x.centre == -2)
            return float4(0.35, 0.35, 0.35, 1);
        if (x.centre < 0.0)
            return float4(0.1, 0.2, 0.9, 1);
        float r = x.centre / (HAIR_REACH * 0.01);
        if (x.centre < 0.003)
            return float4(0.1, 0.8, 0.1, 1);
        if (r < 1.0)
            return float4(lerp(float3(0.1, 0.8, 0.1), float3(0.9, 0.9, 0.1), r), 1);
        if (r < 3.0)
            return float4(lerp(float3(0.9, 0.9, 0.1), float3(0.9, 0.1, 0.1), (r - 1.0) * 0.5), 1);
        return float4(0.3, 0.02, 0.02, 1);
    }
    }
}
#endif
