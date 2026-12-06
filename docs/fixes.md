# Known fixes

Turn each line into an issue once the repo is on GitHub.

## Crash
- `Features/EnvProbe/StaticFilter.cs:249-266`: Dispose frees the thunk page even when Restore's swap failed. If another plugin hooked the slot after us, it crashes on unload. Free the page only when the swap succeeded.

## Bugs
- `Features/Water/Shore/ZoneMap.cs:111`: an empty map returns before `File.Move`, so waterless zones re-bake on every visit.
- `Features/EnvProbe/EnvProbeService.cs:548-601`: if the capture views fail to start, it recompiles every 120 frames, forever.
- `Features/Upscaling/UpscalingFeature.cs:329`: the `mode` setting isn't validated, so an out-of-range value throws every frame.
- `Features/Skylighting/TopDownCapture.cs:395,613`: possible stale bed readback written to the disk cache.
- `Features/Wetness/WetnessFeature.cs:580`: the probe gets stuck after a failed push.
- `Features/Fog/FogFeature.cs:342`: `haveParams` reflects only the last read.
- `Shaders/ShaderReplacer.cs:149`: one modded variant makes every recompile rebuild all variants.
- `Shaders/ShaderReplacer.cs:432`: a variant is never retried when the device was null.
- `Features/Water/Caustics/CausticMap.cs:38`: permanently lowers a thread-pool thread's priority.
- `Features/Water/WaterPart.cs:59`: WaterGuard only logs. Route it through NativeGuard so a faulting water part is switched off.
- Stale status text: `MotionBlurFeature.cs:416`, `SsgiFeature.cs:403`.
- `DepthOfFieldFeature.cs:805`: a failed RTV is never retried.

## Main-thread stalls
- `Features/Sky/SkyMapFeature.cs:116,613`: compiles on the main thread. Use PipelineBuild.
- `Features/Water/Waves/WavesPart.cs:511`: the first BuildRms runs synchronously.
- EnvProbe enable: about 0.3 s of synchronous signature scans (ScanAllText).

## Per-frame allocations
- Water: `WaterFeature.cs:196,414`, `WavesPart.cs:541-554`.
- EnvProbe: `EnvProbeService.cs:310,621,903`.
- SkyReflect: `SkyReflectFeature.cs:305,314,381,471`; SkyMap: `SkyMapFeature.cs:177`.
- Rain: `RainFeature.cs:541,575,651,734`, `GameRainGeometry.cs:110,147`, `GameRainSwitch.cs:74`.
- Fog: `FogVolume.cs:415`; Skylighting: `SkylightingFeature.cs:435`, `TopDownCapture.cs:312`.

## Structure
- PushWrapped, Device3D, Check and the matrix helpers are copied in Rain, Wetness and Skylighting. Move them to Core.
- The RendererUtility scan runs twice (`RainFeature`, `FogVolume`). Use one Core accessor.
- TopDownCapture is shared by four features but disposed by Skylighting. Plugin or FeatureManager should own it.

## UI text
- The Rain, SkyReflect and Wetness summaries, and the Water, SSGI and Wetness slider tooltips, need to be one short sentence each.

## Docs
- Feature descriptions are still to be written from the owner's description, one feature at a time. Next: skylighting.
