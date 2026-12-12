// FFXIV Lumina, Parallax feature: settings for the game's own parallax occlusion in bg.shpk (walls, paving, props)
// and terrain.shpk (zone terrain: cliffs, rocks), which Features/Parallax/ParallaxPatch.cs rewrites in the compiled
// shaders. Nothing here is compiled.

// ## Parallax
#define PARALLAX_ON              1    // [0, 1] Parallax | 0 removes the game's parallax (flat textures, cheapest). 1 keeps it with the settings below.
#define PARALLAX_STEPS           12   // [1, 64] Steps facing the surface | Height samples per pixel looking straight at a surface. The game uses 8.
#define PARALLAX_GRAZING_STEPS   36   // [0, 128] Extra steps at grazing angles | Added as the view flattens. The game uses 42.
#define PARALLAX_FALLOFF         2    // [1, 8] Steps kept at distance | Higher keeps more steps on farther, smaller texels. The game uses 1.
#define PARALLAX_CLAMP           1    // [0, 1] Limit the grazing shift | 1 caps the shift at 45 degrees. The game's grows without limit, which smears.

// ## Terrain tessellation
#define TESS_ON          1    // [0, 1] Terrain tessellation | 1 gives zone terrain real geometry near the camera instead of its parallax, so outlines change too.
#define TESS_TARGET_PX   8    // [2, 32] Triangle size (pixels) | Edge length the terrain is split to, on screen. Smaller is finer and slower.
#define TESS_MAX_FACTOR  16   // [1, 64] Most splits per edge | Caps how finely one original triangle is split.
#define TESS_FADE_START  15   // [1, 200] Fade start (yalms) | Full height up to this distance.
#define TESS_FADE_END    40   // [2, 400] Fade end (yalms) | Flat, and no splitting, beyond this distance.
#define TESS_TILE_YALMS  8    // [0.5, 32] Texture tile size (yalms) | World size of one texture repeat: scales the material's height depth into yalms.
#define TESS_DEPTH       1    // [0, 4] Height | Multiplies the material's own height depth.
#define TESS_CENTER      0.5  // [0, 1] Rest height | The height map value that stays in place. 0.5 is the game's; 0 only raises.
