// FFXIV Lumina, Water feature, caustics: sunlight focused by the waves onto what lies under the water (the bed and the
// submerged parts of anything), for the water surface pixel shader (../Water/water_surface.hlsl), include file.
// Needs from the including shader: ToWorldPos, ToWorldDir, Water[] (g_WaterParameter: [3].zw 1 / the targets' size),
// the tunable CAUSTICS (the Water tab) and WATER_VIEW; ../Waves/waves.hlsli included before it (sOcean).
//
//   float3 LuminaCaustics(float2 ruv, float3 back, float depth, float3 L)
//     ruv: the target uv the bed is read at (after refraction), back: its view-space position, depth: the water's
//     vertical depth over it (units; ≥ 1e3 = no bed), L: toward the sun (view space).
//     Returns linear light to add to the bed's colour before the water's transmittance multiplies it.
//
// The model. The game lights the bed with its directional light as if there were no water: albedo × LightDiffuse
// (its deferred direct light, E·N·L, already in the sun's shadow and the clouds'). Waves redistribute that light: the
// bed gets E·N·L × I(x), I the caustic pattern, mean 1 (no light made or lost). So the added light is
//     albedo × LightDiffuse × (I − 1) × strength × the sun's share of the directional light
// which is 0 in shadow, follows the game's own light, and averages to nothing over the bed. The share
// (LUMINA_SUN.w, Core/GameEnvironment.cs ReadSunLight) is 1 by day and about 0 at night, when the game's directional
// light is the moon, as bright as half the sun's: no caustics by moonlight (they would be, but too faint to see).
// × (1 − the game's rain, EnvState's raindrops as the game blends them): raindrops ripple the surface and break up the
// coherent focus, while the game does not dim its sun in rain.
//   - I(x): a tiling caustic pattern read at the point where the light reaching the bed entered the surface: the bed's
//     position moved toward the sun by depth × tan(the refracted sun's angle).
//     The pattern is an animation of traced light (Features/Water/Caustics/CausticMap.cs): a moving ripple surface
//     (deep water's ω = √(g k), most ripples running along the wind) traced at 64 moments of a seamless loop, a slice
//     per frame; the two frames around the moment are blended. Its lines change shape as the ripples run, and the
//     whole runs downwind (the map's +x is turned to the weather's wind, as the waves': EnvManager).
//     Two layers: the animation, and the same read at 1/1.7 the size, turned 34° off the wind, running √1.7 as fast
//     (its ripples are shorter) from another point of its loop. They are averaged (0.6, 0.4), not multiplied: the
//     product of two independent patterns is bright only where their lines cross (dots and flecks).
//   - Depth: the ripples need depth to focus the light (in over a quarter of the pattern's size); the deeper, the
//     more the sun's disc and the water's forward scattering blur the pattern (0.01 rad), and the contrast falls off
//     over CAUSTIC_DEPTH.
//
// Inputs bound by Features/Water/Caustics/CausticsPart.cs around the water surface draws (0xC90403F1..0xC9FFFFFF):
// t SLOT_CAUSTICS_MAP the animation (Texture2DArray R16F, a slice per frame, mips), t SLOT_CAUSTICS_ALBEDO G-buffer 2
// (RTM+0x30, √albedo), t SLOT_CAUSTICS_LIGHT LightDiffuse (RTM+0x58), b SLOT_CAUSTICS_FRAME cbuffer CausticsFrame.
// The animation is read with the game's wave-map sampler (every coordinate is wrapped here: never trust a sampler's
// address mode).

#ifndef LUMINA_CAUSTICS
#define LUMINA_CAUSTICS

// ---------------------------------------------------------------------------------------------------------------
// Constants. The strength is the Water tab's CAUSTICS; the pattern's
// size (4 yalms a repeat) is CausticsPart.cs's Size, passed as gCausticInfo.y.

#define CAUSTIC_DEPTH         8.0     // yalms of water over which their contrast falls to a third

cbuffer CausticsFrame : register(SLOT_CAUSTICS_FRAME)
{
    float4 gCausticFrame;  // x layer A's frame (0..frames), y layer B's, zw the wind's direction (world xz, unit)
    float4 gCausticInfo;   // x 1 when bound (0: nothing added), y the pattern's size in units, z the frames, w layer B's scale
    float4 gCausticWeather;// x what the rain leaves of them: 1 - the game's rain (EnvState raindrops, blended)
};
Texture2DArray<float> tCausticMap : register(SLOT_CAUSTICS_MAP);
Texture2D<float4> tCausticAlbedo  : register(SLOT_CAUSTICS_ALBEDO);
Texture2D<float4> tCausticLight   : register(SLOT_CAUSTICS_LIGHT);
// the game's wave-map sampler: bound for every water draw, filters mips (the waves read their mipped field with it;
// ocean.hlsli declares it, as sOcean: one name per register)
#define sCausticMap sOcean

#define CAUSTIC_BLUR          0.01    // rad: the sun's disc in water and the forward scattering, how fast depth blurs them
#define CAUSTIC_B_TURN        0.6     // rad: layer B turned off the wind
#define CAUSTIC_B_WEIGHT      0.4     // layer B's share of the average

// one layer at its frame (0..frames): the two frames around it blended; u in tiles, the map's +x along `along`
float CausticLayer(float2 u, float2 gx, float2 gy, float2 along, float frame)
{
    float2x2 r = float2x2(along.x, along.y, -along.y, along.x);   // world → the map's (x downwind)
    float2 v = mul(r, u);
    float2 vx = mul(r, gx), vy = mul(r, gy);
    float frames = max(gCausticInfo.z, 1.0);
    float f0 = floor(frame);
    float f1 = f0 + 1.0 >= frames ? 0.0 : f0 + 1.0;
    float a = tCausticMap.SampleGrad(sCausticMap, float3(frac(v), f0), vx, vy);
    float b = tCausticMap.SampleGrad(sCausticMap, float3(frac(v), f1), vx, vy);
    return lerp(a, b, frame - f0);
}

float3 LuminaCaustics(float2 ruv, float3 back, float depth, float3 L)
{
    float size = max(gCausticInfo.y, 0.1);
    float3 B = ToWorldPos(back);
    float3 Lw = ToWorldDir(L);
    // the sun's ray refracted into the water (n 1.333): how far sideways it ran from the surface to the bed
    float sinI = length(Lw.xz);
    float sinT = min(sinI / 1.333, 0.95);
    float2 toSun = sinI > 1e-4 ? Lw.xz / sinI : 0;
    float d = min(depth, 1e3);
    float2 u = (B.xz + toSun * (sinT * rsqrt(1.0 - sinT * sinT) * d)) / size;
    // footprint (before any branch): the pixel's, widened to the blur at this depth
    float2 gx = ddx(u), gy = ddy(u);
    float blur = d * CAUSTIC_BLUR / size;
    gx *= max(1.0, blur * rsqrt(max(dot(gx, gx), 1e-12)));
    gy *= max(1.0, blur * rsqrt(max(dot(gy, gy), 1e-12)));
    float2 wind = dot(gCausticFrame.zw, gCausticFrame.zw) > 0.5 ? gCausticFrame.zw : float2(1, 0);
    float sb, cb;
    sincos(CAUSTIC_B_TURN, sb, cb);
    float2 windB = float2(wind.x * cb - wind.y * sb, wind.x * sb + wind.y * cb);
    float scaleB = max(gCausticInfo.w, 1.0);
    float I = lerp(CausticLayer(u, gx, gy, wind, gCausticFrame.x),
                   CausticLayer(u * scaleB, gx * scaleB, gy * scaleB, windB, gCausticFrame.y), CAUSTIC_B_WEIGHT);
    float fade = smoothstep(0.0, 0.25 * size, d) * exp(-d / CAUSTIC_DEPTH);
#ifdef LUMINA_SUN
    fade *= saturate(LUMINA_SUN.w);   // the sun's share of the game's directional light (0 when it is the moon)
#endif
    fade *= saturate(gCausticWeather.x);   // rain on the surface breaks up the focus
    if (gCausticInfo.x < 0.5 || depth >= 1e3 || fade <= 1e-3)
        return 0;
    int2 px = int2(ruv / Water[3].zw);
    float3 light = tCausticLight.Load(int3(px, 0)).rgb;
    float3 albedo = tCausticAlbedo.Load(int3(px, 0)).rgb;
    float3 added = albedo * albedo * light * ((I - 1.0) * (CAUSTICS * fade));
    if (WATER_VIEW == 5 || WATER_VIEW == 6)
    {
        // Debug views on the left half of the screen.
        // - View 5 shows the added light times 10.
        // - View 6 shows the bed's direct light times I, without albedo.
        if (ruv.x < 0.5 * Water[18].x)
            return WATER_VIEW == 6 ? light * I : added * 10.0;
    }
    return added;
}

#endif
