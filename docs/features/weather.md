# Weather: rain, wetness and fog

Work in progress.

## Intent

- Rain, wetness, fog and wind should follow the game's own weather state and transitions, read once per frame.
- No timers or smoothing of Lumina's own.

## Rain

- Drops should refract and reflect their surroundings, so rain is visible from every direction.
- Fall direction should match the game's own rain.
- Streaks should come only from the drop's fall during the exposure, never from camera motion.
- No rain under roofs.
- Where the roof map isn't ready yet, the game's own rain is shown.

## Wetness

- The game's own wet look stays.
- Lumina adds drops, puddles and running water on top.
- Wetness should follow the game's background wetness, including drying.
- Characters keep the game's wetness.

## Fog

- Haze colour should come from the shared sky map.
- If the sky map is off, the game's fog colour is used.
