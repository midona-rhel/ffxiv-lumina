# Light

Work in progress.

## Intent

- Fix the game's own placed lights, so the game's lighting and every Lumina effect see the fixed lights.
- The fixes come from the map editor's light review (`MapEditor/LightReview/lights.json`): a light moves onto its lamp,
  lights on one lamp merge into one, and a light between lamps splits into one per lamp.
- A light keeps the clipping box the level gave it, so a fix never lets light through a wall it did not reach before.
- A light with no lamp, flame or window of its own stays, because it lights the room, but the fog leaves it out.
- The game keeps driving the lights: time-of-day colour and night lights switching on still apply to the fixed lights.
- Switching the feature off puts every light back as the level placed it.
