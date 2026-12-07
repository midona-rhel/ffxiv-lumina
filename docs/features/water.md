# Water

Work in progress.

## Intent

- One surface model: body colour, sun glint, reflections, foam and caustics all use the same wave field and the same lights.
- Water should act as a near-mirror at grazing angles and be clear when looked down into.
- Water colour should come from absorption and scattering in the water body.
- Waves should be driven by the game's wind:
  - taller on open ocean;
  - calm on lakes and rivers;
  - shorter and steeper near shores, breaking against them.
- Foam should appear near shores and at the crests of waves.
- Foam and shore data should come from the static map, not from the screen.
- Caustics should light the bed under shallow water.

## Sun glint

- The sun should reflect as a mirror image, not a blurred highlight.
- GLINT_SIZE sets the angular size of the reflected sun.
- Total glint brightness is energy-conserving: a larger size spreads the light instead of adding to it.
- A fine ripple field, used only by the sun term, breaks the glint into small pieces near the camera.

## Reflections

- reflects only the sky: the sky map (Sky map feature) above the horizon, else the game's baked environment.

## Zone bake

At territory load, a background thread reads the game's files and stores:
- water bodies, classified as ocean, lake or river;
- seabed depth;
- waterline;
- shore distance;
- shore steepness;
- fetch.

The bake is cached on disk.

## Not built yet

- Scenery reflections.
- Shore waves.
- Whitecaps and shore foam.
- Rock contact foam.
- Swash.
- Spray.
