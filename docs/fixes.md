# Known fixes

Turn each line into an issue once the repo is on GitHub.

## Crash
- `Features/EnvProbe/StaticFilter.cs:249-266`: Dispose frees the thunk page even when Restore's swap failed. If another plugin hooked the slot after us, it crashes on unload. Free the page only when the swap succeeded.

## Crash (core review)
- `Core/DrawConstants.cs:124-158`: after a failed guarded read the entry is cached anyway, and the next frame reads `ps` unguarded.
- `Native/ShcdShaders.cs:293`: the cache is checked only by count, territory and flag, so it can hand out freed shader pointers that callers then write to.
- `Core/RenderHook.cs:124`: the unload wait is a fixed 500 ms, not a render-thread fence.

## Bugs
- `Core/FeatureManager.cs:390`: a faulted feature can be switched back on, and further faults are then ignored.
- `Core/FeatureManager.cs:197,220`: a NaN or Inf tunable makes every later config save fail.
- `Shaders/ShaderReplacer.cs:444,479`: one foreign slot change makes it forget every variant.
- `Shaders/ShaderReplacer.cs:409`: a fast off/on starts a duplicate compile.
- `Core/FeatureManager.cs:561`: an OnDisable that throws skips Dispose.
- `Core/GpuProfiler.cs:244`: a partial CreateQuery failure leaks queries every frame.
- `Bridge/DebugBridge.cs:83`: no Host or Origin check (browser requests), and requests still run after Dispose.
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
- Core: `RenderHook.cs:97` (GetInvocationList), `FeatureManager.cs:464` (Find LINQ), `ShaderReplacer.cs:273` (FileName.ToString), `UI/LuminaWindow.cs:94,195,202`.
- Water: `WaterFeature.cs:196,414`, `WavesPart.cs:541-554`.
- EnvProbe: `EnvProbeService.cs:310,621,903`.
- SkyReflect: `SkyReflectFeature.cs:305,314,381,471`; SkyMap: `SkyMapFeature.cs:177`.
- Rain: `RainFeature.cs:541,575,651,734`, `GameRainGeometry.cs:110,147`, `GameRainSwitch.cs:74`.
- Fog: `FogVolume.cs:415`; Skylighting: `SkylightingFeature.cs:435`, `TopDownCapture.cs:312`.

## Structure
- Unload blocks the main thread for about 2 s: every feature sleeps on its own. Use one wait in FeatureManager.
- `Plugin.cs:55`: 12 separate `features.Add` calls re-read every shader file each time. Add them all in one call.
- FeatureManager and ShaderReplacer say "main thread only", but OnEnable runs on Dalamud's load worker.
- PushWrapped, Device3D, Check and the matrix helpers are copied in Rain, Wetness and Skylighting. Move them to Core.
- The RendererUtility scan runs twice (`RainFeature`, `FogVolume`). Use one Core accessor.
- TopDownCapture is shared by four features but disposed by Skylighting. Plugin or FeatureManager should own it.

## UI text
- The Rain, SkyReflect and Wetness summaries, and the Water, SSGI and Wetness slider tooltips, need to be one short sentence each.

## Docs
- Feature descriptions are still to be written from the owner's description, one feature at a time. Next: skylighting.
