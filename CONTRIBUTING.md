# Contributing to Lumina

Thanks for helping. This page covers building, how the code is laid out, how a feature works, and how to test a change in game.

## Building

You need:
- Windows, FFXIV and [XIVLauncher](https://goatcorp.github.io/) with Dalamud;
- the [.NET 10 SDK](https://dotnet.microsoft.com/download);
- for the engine speed-ups, Visual Studio's C++ build tools (MSVC), found through `vswhere`. Without them the plugin still builds, and the engine section reports its helper missing.

The project uses `Dalamud.NET.SDK`, which finds Dalamud's assemblies in `%AppData%\XIVLauncher\addon\Hooks\dev`, or wherever `DALAMUD_HOME` points.

```powershell
cd FFXIVLumina
dotnet build -c Debug
```

Then add `FFXIVLumina\bin\Debug\FFXIVLumina.dll` under Dalamud Settings → Experimental → Dev Plugin Locations, and enable it in the plugin installer. Rebuilding reloads the plugin automatically.

Shaders are plain HLSL files copied next to the DLL and compiled at runtime. A change to a shader alone does not change the DLL, so the plugin does not reload by itself: press "Reload shader files" in the window (or `/lumina reload`) to re-read and recompile it.

## Code layout

```
FFXIVLumina/
  Plugin.cs             entry point, /lumina command
  Core/                 feature framework, render hook, game state readers, profiler
  Native/               D3D11 and game-memory interop (command lists, shader packages, offsets)
  NativeHelper/         C code for the engine speed-ups, built into lumina_native.dll
  Shaders/              runtime shader compilation and replacement (*.cs) and the HLSL, one folder per feature
  Features/<Feature>/   one folder per feature
  UI/                   the Lumina window
  Bridge/               debug bridge (Debug builds only)
  Diagnostics/          developer commands (frame dump, background-object listing)
tools/lumina.py         client for the debug bridge
docs/features/          what each feature is meant to do, and its status
```

## How a feature works

- A feature derives from `Core/Feature`:
  - an `Id` (the command word and config key);
  - a `Title`;
  - a one-sentence `Summary`;
  - `OnEnable` / `OnDisable`;
  - optional `Update` (main thread, every frame) and `Record` (inside the main view's recording).
- **Adding render work.** Lumina doesn't hook D3D11 calls. It inserts its work into the game's own render command lists as callbacks at chosen sort keys (`RenderHook.PushCallback`). The render thread then runs them in order with the game's draws.
- **Replacing a game shader.** The pixel shader object inside the game's shader package is swapped (`Shaders/ShaderReplacer`), so the game's draws, targets and states stay untouched.
- **Frame data & render targets.** During main-view recording, read camera transforms from `Host.PerspectiveCamera`, render/display dimensions and velocity scaling from `Host.Geometry`, and shared game render targets from `Host.Targets`. Camera uploads and auxiliary views run at different points and use their own transforms.
- **GPU helpers & retirement.** Use `AddPixelShader` / `AddShaders` to let Core own shaders, `Core/Gpu` (`Texture2D`, `StructuredBuffer`, `RawBuffer`, `IndirectArgsBuffer`) and `Core/CachedRtv` for D3D resources, `D3D11State.BindCompute` / `DispatchCompute` for compute passes, and `Host.Retirement` (or `Feature.Retire`) rather than private release lists or `Thread.Sleep` in `Dispose`.
- **Tunables.** They live in the shader source as `#define NAME value // [min, max] Display label | Help text` lines. `// ## Section` starts a group. Use a short sentence-case label and a tooltip describing what changes on screen. Put units in the label. The define name stays the configuration key and the source value is the default.
- **Shader builds.** Shaders build on a background thread (`Core/PipelineBuild`). A feature draws nothing, or leaves the game's own version in place, until its shaders are ready.
- **Reading game state.** Use `Core/GameEnvironment` (weather, wind, transitions, lights). Don't read game memory in each feature.

## What a change must meet

- It looks consistent across the game's scenes, and nothing breaks in any of them.
- It is cheap to run. Measure GPU and main-thread time before and after (see below).
- It causes no unexpected behaviour.

Technically, that means:
- no managed allocations every frame;
- no blocking the main thread on shader compiles or file reads;
- game memory reads are validated before use (see `Native/ModuleInfo.TryRead`), and render callbacks report faults through `Core/NativeGuard`;
- a callback reaches a game texture only through a `HeldTexture*` (from `Host.Targets`, or `Core/GameTextures.Hold` for one found in game memory), never a `Kernel::Texture*` or a D3D pointer read from one. For the swap chain, acquire buffer 0 with `BackBuffer.Open` inside the callback and dispose it there. Caching a view prevents resize;
- every hook and patch is undone on unload.

Slider tooltips and feature summaries are one short sentence about what visibly changes. Code comments explain why the code is the way it is.

## Writing the code

- Write as little code as the change needs. Remove what a measurement shows makes no difference, and debug tools that served a single investigation.
- Use the existing helpers in `Core` and `Native` instead of writing another copy. When two places repeat the same logic, share it.
- Code should read clearly without its comments: plain names, short functions, no clever tricks.
- Make the next case easy to add: one table entry or one class, not a branch added in several places.
- Leave no dead code, unused settings or commented-out code behind.
- Speed changes need a before-and-after measurement in game, with the game window in front: a hidden game window sleeps every frame and makes timings meaningless.

## Testing in game

- `/lumina` opens the window. Each feature has a tab with its switch, sliders, status and debug views.
- **Debug views** show a feature's intermediate data (wave normals, rain coverage, fog volume and so on) on screen.
- **Slow-call log.** Any feature update, record or recompile that takes longer than 50 ms is written to the Dalamud log as `slow update/record/recompile`.
- **GPU timing.** The window's "GPU time" checkbox turns timing on. It has a cost of its own, so turn it off again when you're done measuring.
  - Each feature's number is the GPU time of its own passes. Hovering it lists each pass, with its render-thread and main-thread time.
  - A switched-off feature shows no number.
  - Some features also change the game's own drawing, such as the water or tone map shaders. That part isn't in their number; their tooltip says so.
  - The details window also lists the game's own stages.
- **Debug bridge.**
  - Debug builds open a local HTTP port (127.0.0.1:47998) for scripting tests: switching features, setting tunables, taking screenshots, reading GPU cost.
  - `python tools/lumina.py help` lists the commands.
  - Release builds don't contain the bridge.

## Pull requests

- Use a branch prefix that matches the change, such as `bug/`, `feature/`, or `chore/`.
- Open a pull request against `main` and link the relevant issue.
- Keep one change per pull request, and describe what it changes visually and what it costs.
- Include before/after screenshots from the same camera position for any visual change.
- Make sure `dotnet build -c Release` passes with no warnings.
- Get one approving review and resolve all review conversations before merging. New commits dismiss earlier approvals.
- Squash merge after review.
