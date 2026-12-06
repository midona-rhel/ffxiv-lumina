// FFXIV Lumina, Sky feature: the lookup of the sky map (sky_map.hlsl; Features/Sky/SkyMapFeature.cs).
// Include file, functions only, after the includer's Decode (stored map value → its colour space) and a sampler: define
// SKY_SAMPLER first (the water has no sampler slot left; Water/Reflections/reflection.hlsli passes its environment
// sampler). Defines SKY_MAP when the map is in.
//
// SkyRadiance(dirWorld, lod) is the one function everything that wants the sky calls (the water's reflection and sky
// light, fog, rain). A different sky model would replace only the map's writer (sky_map.hlsl); the layout below stays.

#if defined(SKY_SAMPLER)
#define SKY_MAP 1
// Is the map there this frame? A shader whose slot may hold another draw's texture while the Sky feature is off defines
// SKY_SWITCHED and asks the feature's switch (LuminaParams, bound around its draws); elsewhere an unbound slot reads as
// no map (alpha 0, below). A runtime switch, so switching the Sky feature recompiles no other feature's shader.
#ifdef SKY_SWITCHED
#define SKY_MAP_ON (LUMINA_SWITCHES.y > 0.5)
#else
#define SKY_MAP_ON true
#endif
#define SKY_MAP_WIDTH   128.0
#define SKY_MAP_HEIGHT  64.0
#define SKY_MAP_MIPS    6.0

Texture2D<float4> tSkyMap : register(SLOT_SKY_MAP);   // upper hemisphere: x azimuth atan2(z, x) / 2π, y 90° (top) … 0° (bottom)

// The game's sky seen along world direction dir (below the horizon: the horizon), linear; lod: mip (0 sharp … 5 the
// whole hemisphere's average)
float3 SkyRadiance(float3 dir, float lod)
{
#ifdef SKY_FALLBACK
    [branch] if (!SKY_MAP_ON)
        return SKY_FALLBACK(dir, lod);   // the Sky feature is off
#endif
    dir = normalize(dir);
    float el = asin(saturate(dir.y));
    float2 uv = float2(frac(atan2(dir.z, dir.x) * (0.5 / 3.14159265)), 1.0 - el / (0.5 * 3.14159265));
    // keep the elevation inside the texel centres of the mip read: zenith and horizon rows must not meet through the
    // sampler's address mode (the azimuth seam is one texel wide, the sky has no detail there)
    lod = clamp(lod, 0.0, SKY_MAP_MIPS - 1.0);
    float h = max(SKY_MAP_HEIGHT * exp2(-ceil(lod)), 1.0);
    uv.y = clamp(uv.y, 0.5 / h, 1.0 - 0.5 / h);
    float4 m = tSkyMap.SampleLevel(SKY_SAMPLER, uv, lod);
#ifdef SKY_FALLBACK
    if (m.a < 0.5)
        return SKY_FALLBACK(dir, lod);   // no map bound (the game has drawn no sky yet)
#endif
    return Decode(m.rgb);
}
#endif
