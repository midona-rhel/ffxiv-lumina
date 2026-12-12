# Engine speed-ups

Work in progress.

## Intent

- Make the game's own per-frame CPU work cheaper, with the same results: the same picture and the same game state.
- Kept apart from the rendering features, under its own switch, and off by default.
- Starts only on a game version it was checked against; each change also checks the game's code before applying.
- Each change has its own switch and is undone when switched off. Resource upkeep and scratch memory have a verify
  mode that also runs the game's code where they skip it and counts differences.
- Code that game threads run is native (NativeHelper), never managed.
- Builds on ideas from [XIVPerf](https://github.com/Baysul/cuddly-train); none of its code is used.
- Resource upkeep: the per-frame visit of every texture and buffer skips calls that would return at once.
- Scratch memory: game threads reuse their own freed blocks and take or return the rest in batches.
- Frame pacing, for G-SYNC and FreeSync displays: with V-Sync on, frames are presented on an even schedule inside the
  display's range. It changes when frames show, not what they hold, and is off by default.
