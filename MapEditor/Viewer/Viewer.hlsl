// The map viewer's passes: G-buffer, ambient + sun, placed lights, tone map. World space, row vectors, Y up.

cbuffer Frame : register(b0)
{
    row_major float4x4 ViewProj;
    row_major float4x4 InvViewProj;
    float3 CameraPos;   float Exposure;
    float3 SunDir;      float SunIntensity;   // SunDir: the direction the light travels
    float3 Ambient;     float Pad0;
    float2 ScreenSize;  float2 FramePad1;
};

cbuffer Draw : register(b1)
{
    float AlphaThreshold;   // the material's g_AlphaThreshold; 0: opaque
    float3 DrawPad;
};

Texture2D Albedo : register(t0);
SamplerState Linear : register(s0);

struct MeshIn
{
    float3 Position : POSITION;
    float3 Normal : NORMAL;
    float2 Uv : TEXCOORD0;
    float3 Row0 : WORLD0;   // instance: rows of the world matrix (row vectors), the last is the translation
    float3 Row1 : WORLD1;
    float3 Row2 : WORLD2;
    float3 Row3 : WORLD3;
};

struct MeshOut
{
    float4 Position : SV_Position;
    float3 Normal : NORMAL;
    float2 Uv : TEXCOORD0;
    float3 World : TEXCOORD1;
};

MeshOut MeshVS(MeshIn i)
{
    MeshOut o;
    float3 world = i.Position.x * i.Row0 + i.Position.y * i.Row1 + i.Position.z * i.Row2 + i.Row3;
    o.Position = mul(float4(world, 1.0), ViewProj);
    o.Normal = i.Normal.x * i.Row0 + i.Normal.y * i.Row1 + i.Normal.z * i.Row2;
    o.Uv = i.Uv;
    o.World = world;
    return o;
}

// Depth seen from a light, without the light's own lamp. The leak check also needs the farthest surface the light reaches.

cbuffer Probe : register(b2)
{
    float4 BoxMin[16];
    float4 BoxMax[16];
    uint BoxCount;      uint ProbeMode;     // 0: nearest surface; 1: only surfaces the light reaches (range, clip box, facing it)
    float2 ProbePad;
    float4 LightPosRange;
    float4 LightRight;
    float4 LightUp;
    float4 LightForward;
    float4 LightClipMin;    // w: 1 when the light has a clipping box
    float4 LightClipMax;
};

void ProbePS(MeshOut i)
{
    float4 albedo = Albedo.Sample(Linear, i.Uv);
    if (AlphaThreshold > 0.0)
        clip(albedo.a - AlphaThreshold);
    for (uint b = 0; b < BoxCount; b++)
        if (all(i.World >= BoxMin[b].xyz) && all(i.World <= BoxMax[b].xyz))
            discard;
    if (ProbeMode == 1)
    {
        float3 d = i.World - LightPosRange.xyz;
        if (length(d) > LightPosRange.w || dot(i.Normal, -d) <= 0.0)
            discard;
        float3 local = float3(dot(d, LightRight.xyz), dot(d, LightUp.xyz), dot(d, LightForward.xyz));
        if (LightClipMin.w > 0.5 && (any(local < LightClipMin.xyz) || any(local > LightClipMax.xyz)))
            discard;
    }
}

struct GBufferOut
{
    float4 Albedo : SV_Target0;
    float4 Normal : SV_Target1;
};

GBufferOut MeshPS(MeshOut i)
{
    float4 albedo = Albedo.Sample(Linear, i.Uv);
    if (AlphaThreshold > 0.0)
        clip(albedo.a - AlphaThreshold);
    float3 n = normalize(i.Normal);
    GBufferOut o;
    o.Albedo = float4(albedo.rgb, 1.0);
    o.Normal = float4(n * 0.5 + 0.5, 1.0);
    return o;
}

Texture2D GAlbedo : register(t1);
Texture2D GNormal : register(t2);
Texture2D<float> GDepth : register(t3);
Texture2D Hdr : register(t4);
Texture2D<float> Attenuation : register(t5);   // the game's common/graphics/texture/-attenuation.tex

float4 FullScreenVS(uint id : SV_VertexID) : SV_Position
{
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}

float3 WorldPosition(float2 pixel, float depth)
{
    float2 ndc = pixel / ScreenSize * float2(2, -2) + float2(-1, 1);
    float4 p = mul(float4(ndc, depth, 1.0), InvViewProj);
    return p.xyz / p.w;
}

float4 AmbientPS(float4 pos : SV_Position) : SV_Target
{
    int3 px = int3(pos.xy, 0);
    float depth = GDepth.Load(px);
    if (depth <= 0.0)
        return float4(0.02, 0.025, 0.035, 1);   // sky
    float3 albedo = GAlbedo.Load(px).rgb;
    float3 n = normalize(GNormal.Load(px).xyz * 2 - 1);
    float3 light = Ambient + SunIntensity * saturate(dot(n, -SunDir));
    return float4(albedo * light, 1);
}

// ---- placed lights: one screen rectangle each, added on top ----

// Shapes as in the light data: 2 point, 3 spot, 4 flat (one-sided rectangle), 5 line.
struct Light
{
    float4 PositionRange;   // light origin (world), range
    float4 ColourExponent;  // render colour, falloff exponent 1..3
    float4 Axis;            // spot: axis, cos outer; line: segment vector; flat: light direction (world, toward the lit side)
    float4 Params;          // 1 / falloff factor, spot cos inner, shape, line: 1 / |segment|²
    float4 Right;           // light-local axes in world space (unit, no scale); .w: flat edge sharpness x
    float4 Up;              //   .w: flat edge sharpness y
    float4 Forward;         //   .w: flat reach along its projection direction
    float4 Projection;      // flat: projection direction (light-local), w unused
    float4 RectScale;       // flat: 1 / rectangle extent x, y; .z 1 when ClipMin/ClipMax apply
    float4 ClipMin;         // clipping box, light-local metres
    float4 ClipMax;
    float4 Rect;            // NDC min x, min y, max x, max y
};
StructuredBuffer<Light> Lights : register(t6);

struct LightOut
{
    float4 Position : SV_Position;
    nointerpolation uint Index : INDEX;
};

LightOut LightVS(uint vertex : SV_VertexID, uint instance : SV_InstanceID)
{
    Light l = Lights[instance];
    float2 corner = float2(vertex & 1, vertex >> 1);
    LightOut o;
    o.Position = float4(lerp(l.Rect.xy, l.Rect.zw, corner), 0, 1);
    o.Index = instance;
    return o;
}

float Window(float d2, float range)
{
    float x = d2 / (range * range);
    if (x > 1.0)
        discard;
    return Attenuation.SampleLevel(Linear, float2(x, 0.5), 0);
}

float4 LightPS(LightOut i) : SV_Target
{
    int3 px = int3(i.Position.xy, 0);
    float depth = GDepth.Load(px);
    if (depth <= 0.0)
        discard;
    Light l = Lights[i.Index];
    float3 p = WorldPosition(i.Position.xy, depth);
    float3 rel = p - l.PositionRange.xyz;
    float3 local = float3(dot(rel, l.Right.xyz), dot(rel, l.Up.xyz), dot(rel, l.Forward.xyz));
    if (l.RectScale.z > 0.0 && (any(local < l.ClipMin.xyz) || any(local > l.ClipMax.xyz)))
        discard;
    float3 n = normalize(GNormal.Load(px).xyz * 2 - 1);
    float range = l.PositionRange.w;
    float exponent = l.ColourExponent.w;
    uint shape = (uint)l.Params.z;
    float shade;
    if (shape == 4)
    {
        // Flat: project the point along the projection direction onto the light's plane.
        if (local.z < 0.0)
            discard;
        float t = -local.z / l.Projection.z;
        float dist = length(t * l.Projection.xyz);
        if (dist > l.Forward.w)
            discard;
        float win = Window(dist * dist, range);
        float2 uv = (local.xy + l.Projection.xy * t) * l.RectScale.xy;
        float2 edge = saturate(min(uv + 0.5, 0.5 - uv) * float2(l.Right.w, l.Up.w));
        float e = min(edge.x, edge.y);
        float att = saturate(win * l.Params.x / pow(max(dist, 1e-4), exponent));
        shade = att * e * e * saturate(dot(n, -l.Axis.xyz));
    }
    else
    {
        float3 at = l.PositionRange.xyz;
        if (shape == 5)
        {
            float3 start = at - 0.5 * l.Axis.xyz;
            at = start + saturate(dot(l.Axis.xyz, p - start) * l.Params.w) * l.Axis.xyz;
        }
        float3 delta = at - p;
        float d2 = dot(delta, delta);
        float win = Window(d2, range);
        float3 toLight = delta * rsqrt(max(d2, 1e-8));
        float att = saturate(win * l.Params.x / pow(max(sqrt(d2), 1e-4), exponent));
        if (shape == 3)
        {
            float cone = dot(-toLight, l.Axis.xyz);
            if (cone < l.Axis.w)
                discard;
            att *= saturate((cone - l.Axis.w) / max(l.Params.y - l.Axis.w, 1e-4));
        }
        shade = att * saturate(dot(n, toLight));
    }
    float3 albedo = GAlbedo.Load(px).rgb;
    return float4(albedo * l.ColourExponent.rgb * shade, 0);
}

float4 TonemapPS(float4 pos : SV_Position) : SV_Target
{
    float3 c = Hdr.Load(int3(pos.xy, 0)).rgb * Exposure;
    return float4(1.0 - exp(-c), 1.0);
}
