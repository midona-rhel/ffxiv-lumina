# FFXIV Lumina

Lumina is a [Dalamud](https://github.com/goatcorp/Dalamud) plugin that replaces and extends Final Fantasy XIV's rendering: water, weather, sky, lighting and post-processing.

## What Lumina is

Lumina modifies Final Fantasy XIV's in-game shaders, replacing or substituting them with versions that look or perform better, to augment the game's visual style.

Because it is an in-game shader replacement, the player should never be surprised by what it does. Its changes should read as improvements to the game they already know.

Anything submitted should:
- look consistent across all of the game's scenes;
- be cheap to run;
- not cause unexpected behaviour.

Something that breaks in one scene is not acceptable.

## Features

Everything is work in progress. Each feature is switched on and tuned on its own in the Lumina window (`/lumina`).

| Feature | Intent |
|---|---|
| [Water](docs/features/water.md) | Replace the water shader: sky reflections, sun glint, wind-driven waves, foam near shores and on wave crests, caustics. |
| [Rain](docs/features/weather.md#rain) | Drops that refract their surroundings and fall in the game's rain direction; no rain under roofs. |
| [Wetness](docs/features/weather.md#wetness) | Add drops and puddles on top of the game's wet look, following the game's wetness. |
| [Atmosphere](docs/features/weather.md#fog) | Distance haze coloured by the sky, sun shafts and lamp glow. |
| Clustered Lighting | Group point and spot lights for opaque shading. Inspect cluster boundaries and light counts with the grid view. |
| Sky map | A map of the live sky for water, haze and rain to reflect. |
| [Sky reflections](docs/features/sky-reflections.md) | Glossy surfaces reflect the live sky instead of a flat ambient colour. |
| [SSGI](docs/features/gi.md#ssgi) | Light bounced off nearby surfaces, on top of the game's ambient occlusion. |
| [Skylighting](docs/features/gi.md#skylighting) | Less sky light under roofs, trees and overhangs. |
| [Hair light](docs/features/hair.md) | Sunlight through thin hair edges. |
| Bloom | Glow around bright lights. |
| Depth of field | Replace the game's depth of field. |
| Motion blur | Motion blur for camera motion, object motion or both. |
| Tone map | Highlights roll off instead of clipping to white. |
| Upscaling | Lock the game's own upscaler (FSR or DLSS) to a fixed quality mode. |

Apart from the rendering features, under "Core engine":

| Feature | Intent |
|---|---|
| [Engine speed-ups](docs/features/engine.md) | Run some of the game's own per-frame CPU work faster, with the same results. |

## Installing

Lumina is not on a plugin repository yet. Build it from source (see [CONTRIBUTING.md](CONTRIBUTING.md)) and add the built `FFXIVLumina.dll` as a dev plugin in Dalamud's settings.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for building, the code layout and how to test changes in game.

## Licence

[GNU Affero General Public License v3.0](LICENSE).

## Acknowledgements

- The motion blur's design follows the Community Shaders motion blur port of Jimenez's 2014 reconstruction filter.
- Techniques from published papers are cited in the shaders where they are used.
- The engine speed-ups build on ideas from [XIVPerf](https://github.com/Baysul/cuddly-train), which speeds up slow CPU paths in the game client. None of its code is used.
