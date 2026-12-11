// FFXIV Lumina, Fog feature: the atmosphere, shared by the fog pass (fog.hlsl, which replaces Fog_GU.shcd at
// 0xCA200000) and the water's reflections (the reflected segment water → reflected object, which the fog pass
// cannot see: the water draws at stage 9, before it). Include file, functions only.
//
// Constants: the game fog's own (cFogParam[0..5], cExpHeightFogParam[0..2]). fog.hlsl defines ATMO_FOG(i) /
// ATMO_EXP(i) on the game's cbuffers before including this; anywhere else this declares cbuffer FogFrame
// (SLOT_FOG_FRAME), a copy of them from the last frame's fog draw that Features/Fog/FogFeature.cs binds around the water
// surface draws (0xC90403EE..0xC9FFFFFF); FogValid.x = 0 when there is nothing to apply (fog off, indoors).
// Tunables FOG_VISIBILITY, FOG_HEIGHT, VOL_STRENGTH, VOL_ANISO, VOL_LOCAL (runtime, LuminaParams; the VOL_ ones are the
// volumetric light's, volume.hlsl).
//
// Colours are in the scene colour's encoding (sqrt(linear) * k), like the game's fog, which alpha-blends there.
//
// For the water: include after Water/Reflections/reflection.hlsli (so sky.hlsli's SkyRadiance is there when the Sky feature
// is on) and the water's Encode/Decode, then
//   float3 ApplyAtmosphere(float3 colorLinear, float3 startWorld, float3 dirWorld, float distance)
// returns colorLinear seen through `distance` metres of atmosphere from startWorld along dirWorld (normalised), linear.

// ## Atmosphere
// FOG_VISIBILITY: metres: distance at which terrain at the haze's base height has faded 98% into the sky
#define FOG_VISIBILITY 8000.0 // [300, 20000] Visibility (yalms) | Changes how far you can see through the haze.
// FOG_HEIGHT: metres the haze needs to thin to a third going up: low = it hugs the ground and valleys
#define FOG_HEIGHT 300.0 // [30, 3000] Haze height (yalms) | Changes how high the haze reaches above the ground.

// ## Volumetric light
// VOL_STRENGTH: light the air scatters toward the camera, × the haze and the weather's fog
#define VOL_STRENGTH 1.0 // [0, 10] Shaft strength | Changes the strength of light shafts and lamp glow in the air.
// VOL_ANISO: forward scattering g: high = shafts bright looking toward the light, faint looking away
#define VOL_ANISO 0.6 // [0, 0.95] Forward scattering | Changes how much brighter the shafts look when you face the light.
// VOL_LOCAL: local lights' in-scattering against the sun's shafts
#define VOL_LOCAL 1.0 // [0, 10] Lamp glow | Changes the brightness of the glow around lamps.
// VOL_DEBUG: debug views: 1 sun shafts only, 2 sun visibility (red ours, green the game's mask), 3 local lights only
#define VOL_DEBUG 0 // [0, 3] Debug view | 0 Off; 1 Sun shafts: Shows only the sunlight in the air.; 2 Sun shadow check: Red is Lumina's, green is the game's.; 3 Lamp glow: Shows only the lamps' light in the air.

#ifndef ATMO_FOG
cbuffer FogFrame : register(SLOT_FOG_FRAME)
{
    float4 FogParam[6];    // cFogParam[0..5] of the game's last fog draw
    float4 FogHeight[3];   // cExpHeightFogParam[0..2]
    float4 FogValid;       // x: 1 = apply
};
#define ATMO_FOG(i) FogParam[i]
#define ATMO_EXP(i) FogHeight[i]
#endif

// The share of the fog's sun lobes that is lit: the volumetric light's mean sun visibility along the ray (fog.hlsl sets
// it; 1 elsewhere, e.g. the water's reflections).
static float AtmoSunVisibility = 1.0;

// The game's height fog (Fog_GU.shcd's formula): two exponential layers evaluated at the end point's height yEnd, over
// `path` metres; colour and alpha as the game blends them. lut = the game's distance-fog LUT (alpha, sky weight), 0
// where it is not available.
void GameHeightFog(float3 dir, float path, float yEnd, float2 lut, float3 sky, out float3 colour, out float alpha)
{
    float3 base = lerp(ATMO_FOG(0).xyz, sky, lut.y);
    float d1 = exp(-max(ATMO_EXP(0).y, 1e-4) * (yEnd - ATMO_EXP(0).w) * 0.545968);
    float d2 = exp(-max(ATMO_EXP(1).y, 1e-4) * (yEnd - ATMO_EXP(1).w) * 0.545968) * ATMO_EXP(1).z;
    float density = d1 * ATMO_EXP(0).z + d2;
    float amount = 1.0 - max(min(exp(-path * density), 1.0), ATMO_EXP(1).x);
    float sunT = min(exp(-max(path - ATMO_EXP(2).w, 0.0) * density), 1.0);

    float3 L = ATMO_FOG(2).xyz;
    float3 sun = pow(saturate(dot(dir, L)), max(ATMO_EXP(2).z, 1.0)) * ATMO_FOG(1).w * ATMO_EXP(2).y * ATMO_FOG(1).xyz
               * AtmoSunVisibility;
    float mu = dir.y * 1.075 - 0.075;
    float a = mu * 12740000.0;
    float rayT = exp(-(sqrt(a * a + 407936008192.0) - a) * 1e-5);
    float cosv = dot(-dir, L);
    float3 inscatter = sun * (1.0 - sunT) + (1.0 - rayT) * (1.0 + cosv * cosv) * 0.059683 + ATMO_FOG(0).xyz;

    float h = amount * ATMO_EXP(2).x;
    colour = lerp(max(base, 0.0), max(inscatter, 0.0), saturate(h));
    alpha = max(lut.x, h);
}

// Lumina's aerial perspective: sigma(y) = sigma0 exp(-(y - base) / H), integrated in closed form from start along dir
// over dist (base = the weather's lower fog layer's base height; at most sigma0 at the start). Returns 1 - transmittance.
float AtmosphereAlpha(float3 start, float3 dir, float dist)
{
    float invH = 1.0 / max(FOG_HEIGHT, 1.0);
    float x = dist * dir.y * invH;   // height gained along the ray, in scale heights
    float f = abs(x) > 1e-3 ? (1.0 - exp(-x)) / x : 1.0 - 0.5 * x;
    float sigma = 3.912 / max(FOG_VISIBILITY, 1.0) * exp(-max(start.y - ATMO_EXP(0).w, 0.0) * invH);
    return 1.0 - exp(-sigma * dist * f);
}

// In-scatter colour from the sky at the horizon-clamped view direction (horizonSky, encoded): forward scattering
// brightens the haze up to 2.6x (linear) toward the sun in the sky's own colour (dark at night, warm at sunset), plus
// the weather's own sun lobe.
float3 AtmosphereColour(float3 horizonSky, float3 dir)
{
    float VdotL = saturate(dot(dir, ATMO_FOG(2).xyz));
    float3 sunLobe = pow(VdotL, max(ATMO_EXP(2).z, 1.0)) * ATMO_FOG(1).w * ATMO_EXP(2).y * ATMO_FOG(1).xyz;
    return horizonSky * (1.0 + 0.6 * pow(VdotL, 8.0) * AtmoSunVisibility) + sunLobe * AtmoSunVisibility;
}

// The atmosphere first (it lies behind), then the game's fog over it at full strength, as one straight-alpha (colour,
// alpha): the weather's fog is never weakened, and far away the result tends to the game's fogged sky, so it meets the
// sky pixels (which get the game's fog only) without a line.
float4 CombineFog(float3 gameColour, float gameAlpha, float3 atmoColour, float atmoAlpha)
{
    float alpha = 1.0 - (1.0 - gameAlpha) * (1.0 - atmoAlpha);
    float3 colour = (atmoColour * atmoAlpha * (1.0 - gameAlpha) + gameColour * gameAlpha) / max(alpha, 1e-5);
    return float4(max(colour, 0.0), saturate(alpha));
}

#ifndef ATMO_FOG_PASS
// The reflected segment: no distance LUT, no light shafts (the pass's own inputs); the sky from the Sky feature's map.
float3 ApplyAtmosphere(float3 colorLinear, float3 startWorld, float3 dirWorld, float distance)
{
    // the Fog feature's switch (runtime, LUMINA_SWITCHES.x: switching it recompiles nothing): while it is off, the
    // cbuffer slot of FogFrame holds no fog of ours
#ifdef LUMINA_SWITCHES
    [branch] if (LUMINA_SWITCHES.x < 0.5)
        return colorLinear;
#endif
    if (FogValid.x == 0.0 || !(distance > 0.0))
        return colorLinear;
    float3 end = startWorld + dirWorld * distance;
#if defined(SKY_MAP)
    float3 skyEnc = SKY_MAP_ON ? Encode(SkyRadiance(float3(dirWorld.x, max(dirWorld.y, 0.0), dirWorld.z), 0.0))
                               : ATMO_FOG(0).xyz;
#else
    float3 skyEnc = ATMO_FOG(0).xyz;
#endif
    float3 gc;
    float ga;
    GameHeightFog(dirWorld, distance, end.y, 0.0, skyEnc, gc, ga);
    float aa = AtmosphereAlpha(startWorld, dirWorld, distance);
    float4 fog = CombineFog(gc, ga, AtmosphereColour(skyEnc, dirWorld), aa);
    return Decode(lerp(Encode(colorLinear), fog.rgb, fog.a));
}
#endif
