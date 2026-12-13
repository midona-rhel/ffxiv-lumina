using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Dalamud.Plugin.Services;
using FFXIVLumina.Shaders;

namespace FFXIVLumina.Core;

/// <summary>
/// Owns the features: their order, on/off, their tunables (read from their shader files, changed values kept in the
/// configuration per feature), the defines every replacement shader is compiled with, and the per-frame calls.
/// Main thread only.
/// </summary>
internal sealed class FeatureManager : IDisposable
{
    private readonly Configuration config;
    private readonly Action save;
    private readonly IPluginLog log;
    private readonly List<Feature> features = new();
    private readonly Dictionary<Feature, List<ShaderTunables.Tunable>> tunables = new();
    private readonly Dictionary<Feature, string> loadErrors = new();
    private Dictionary<string, float> values = new();
    private readonly Dictionary<string, int> paramLayout = new();
    // Debug view choices by tunable name, for this session only.
    // Kept out of the config so they all reset on restart.
    private readonly Dictionary<string, float> debugValues = new();

    public FeatureManager(Configuration config, Action save, string shaderDirectory, IPluginLog log)
    {
        this.config = config;
        this.save = save;
        this.log = log;
        Profiler.Warn = message => log.Warning(message);
        Profiler.Add(HdrPostPipeline.ProfilerOwner, "Lumina HDR pipeline (decode, tone map)", 0xC0000000, 0xCFFFFFFF);
        ShaderDirectory = shaderDirectory;
        GameTextures.Start(Retirement);
        HdrPost = new HdrPostPipeline(this, log);
        Plugin.GameConfig.SystemChanged += OnSystemConfigChanged;
        Plugin.ClientState.TerritoryChanged += OnTerritoryChanged;
        Plugin.ClientState.Login += OnLogin;
        Plugin.ClientState.Logout += OnLogout;
    }

    private void OnLogin() => ApplyRunning();

    private void OnLogout(int type, int code) => ApplyRunning();

    private static void OnTerritoryChanged(uint territory) => Native.ShcdShaders.Invalidate();

    // graphics settings can unload and reload the game's .shcd shaders: their cached lookup walks the graph again
    private static void OnSystemConfigChanged(object? sender, Dalamud.Game.Config.ConfigChangeEvent e) => Native.ShcdShaders.Invalidate();

    /// <summary>The plugin's Shaders folder (output directory): what is compiled, re-read on reload.</summary>
    public string ShaderDirectory { get; }

    public IReadOnlyList<Feature> Features => features;

    /// <summary>The compile-time tunables (whole numbers: toggles, counts) changed from their defaults, for compiling.</summary>
    public IReadOnlyDictionary<string, float> Values => values;

    /// <summary>The runtime tunables (floats): name → index in cbuffer LuminaParams. Changing one never recompiles.</summary>
    public IReadOnlyDictionary<string, int> ParamLayout => paramLayout;

    /// <summary>The runtime tunables' values; a feature binds it around its draws.</summary>
    public ParamBuffer Params { get; } = new();

    /// <summary>The D3D objects features no longer use. They are freed once the render thread is done with them.</summary>
    public GpuRetirement Retirement { get; } = new();

    /// <summary>The number of frames since the plugin loaded.</summary>
    public long Frame { get; private set; }

    private readonly FrameCamera camera = new();
    private bool? hasCamera;
    internal FrameCamera? PerspectiveCamera => (hasCamera ??= camera.Capture()) ? camera : null;

    private FrameGeometry? recordGeometry;

    /// <summary>Render dimensions and velocity scaling for this main-view recording.</summary>
    public FrameGeometry Geometry => recordGeometry ??= FrameGeometry.Read();

    /// <summary>Typed accessors for the game's shared render targets.</summary>
    public FrameTargets Targets => FrameTargets.Current;

    /// <summary>Unified display-resolution linear HDR post-processing pipeline (#67 + #70).</summary>
    public HdrPostPipeline HdrPost { get; }

    /// <summary>GPU time per stage and per feature range (debug bridge /perf, the window).</summary>
    public GpuProfiler Profiler { get; } = new();

    /// <summary>The master switch (saved): off, every feature is off and the game renders as vanilla.</summary>
    public bool LuminaOn => config.LuminaOn;

    /// <summary>Features run: the master switch is on and a character is logged in. The title screen and character
    /// select are drawn through the same main view, and get the game's own rendering.</summary>
    public bool Running => config.LuminaOn && Plugin.ClientState.IsLoggedIn;

    public string? SelectedFeature
    {
        get => config.SelectedFeature;
        set
        {
            if (config.SelectedFeature == value)
                return;
            config.SelectedFeature = value;
            save();
        }
    }

    public string SetLuminaOn(bool on)
    {
        if (on == config.LuminaOn)
            return $"Lumina already {(on ? "on" : "off")}";
        config.LuminaOn = on;
        save();
        ApplyRunning();
        if (!on)
            return "Lumina off: the game's own rendering";
        return Running ? "Lumina on: " + string.Join(", ", features.Where(f => f.Enabled).Select(f => f.Id))
                       : "Lumina on: starts when a character is logged in";
    }

    /// <summary>Switches the wanted features on, or every feature off, to match <see cref="Running"/>.</summary>
    private void ApplyRunning()
    {
        var on = Running;
        var changed = false;
        foreach (var f in features)
        {
            var t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            if (on && Wanted(f) && !f.Enabled && !faulted.Contains(f))
            {
                changed |= f.SetEnabled(true) != null && f.Enabled;
                LogSlow(f, "on", Ms(t0));
            }
            else if (!on && f.Enabled)
            {
                f.SetEnabled(false);
                LogSlow(f, "off", Ms(t0));
                changed = true;
            }
        }
        if (changed)
            ShadersChanged();
    }

    /// <summary>FEATURE_&lt;ID&gt; 1/0 for every feature, and the texture slots.</summary>
    public IReadOnlyList<(string Name, string Value)> Defines =>
        features.Select(f => ($"FEATURE_{f.Id.ToUpperInvariant()}", f.Enabled ? "1" : "0"))
                .Concat(TextureSlots.Defines).ToList();

    public string ShaderPath(string relative) => Path.Combine(ShaderDirectory, relative);

    /// <summary>Adds the features in display order, reads their tunables, then switches on those on by default.</summary>
    public void Add(params Feature[] added)
    {
        features.AddRange(added);
        foreach (var f in added)
            f.Attach(this, log);
        LoadTunables();
        var dropped = false;
        foreach (var f in added)
            if (config.Settings.TryGetValue(f.Id, out var saved))
                foreach (var (name, value) in saved.ToList())
                {
                    if (f.IsDebugSetting(name))
                    {
                        log.Information($"{f.Id}: saved debug setting {name}={value} dropped (debug settings are not kept)");
                        dropped |= saved.Remove(name);
                    }
                    else if (f.SetSetting(name, value) is { } error)
                    {
                        // kept in the config, unused: the feature may know it again after a change (as tunables)
                        log.Warning($"{f.Id}: saved setting {name}={value} kept, not applied: {error}");
                    }
                }
        if (dropped)
            save();
        foreach (var f in added)
            if (Running && Wanted(f))
                TryEnable(f);
    }

    /// <summary>On as the player left it (saved), else the feature's default.</summary>
    private bool Wanted(Feature f) => config.Enabled.TryGetValue(f.Id, out var on) ? on : f.DefaultOn;

    // a wanted feature that could not start yet (its package not resident, …) is retried every RetryFrames
    private const int RetryFrames = 120;
    private int retryFrame;

    // switched off by a render-thread fault (NativeGuard) for this session only: not retried, not saved
    private readonly HashSet<Feature> faulted = new();
    private readonly HashSet<string> faultsLogged = new();

    // a wanted feature whose start failed on a shader compile: the newest write time of the shader files then. It is
    // retried only once a shader file is newer (or after /lumina reload), not every RetryFrames
    private readonly Dictionary<Feature, DateTime> shaderFailed = new();

    private void TryEnable(Feature f)
    {
        var was = f.Enabled;
        var compileFailures = Native.D3DCompiler.FailedCompiles;
        var t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        var result = f.SetEnabled(true);
        LogSlow(f, "on", Ms(t0));
        if (f.Enabled != was)
        {
            shaderFailed.Remove(f);
            log.Information(result);
            ShadersChanged($"{f.Id} started");
        }
        else if (!f.Enabled && Native.D3DCompiler.FailedCompiles != compileFailures)
        {
            shaderFailed[f] = ShaderFilesStamp();
            log.Error($"{result}\n(not retried until a shader file changes)");
        }
    }

    /// <summary>The newest write time of the files in the Shaders folder (main thread, only while a feature waits on it).</summary>
    private DateTime ShaderFilesStamp()
    {
        try
        {
            var newest = DateTime.MinValue;
            foreach (var file in new DirectoryInfo(ShaderDirectory).EnumerateFiles("*", SearchOption.AllDirectories))
                if (file.LastWriteTimeUtc > newest)
                    newest = file.LastWriteTimeUtc;
            return newest;
        }
        catch (Exception)
        {
            return DateTime.MinValue;
        }
    }

    public Feature? Find(string id) => features.FirstOrDefault(f => f.Id == id);

    // ---- tunables ----

    public IReadOnlyList<ShaderTunables.Tunable> Tunables(Feature f) =>
        tunables.TryGetValue(f, out var list) ? list : [];

    public string? LoadError(Feature f) => loadErrors.GetValueOrDefault(f);

    public float Value(Feature f, ShaderTunables.Tunable t)
    {
        if (t.DebugOnly)
            return debugValues.TryGetValue(t.Name, out var view) ? view : t.Default;
        return config.Tunables.TryGetValue(f.Id, out var set) && set.TryGetValue(t.Name, out var value) ? value : t.Default;
    }

    /// <summary>The current value of a whole-number tunable, such as a debug view. Returns <paramref name="fallback"/>
    /// if the feature's shader files do not define it.</summary>
    public int DebugMode(Feature owner, string name, int fallback = 0)
    {
        var option = tunables.GetValueOrDefault(owner)?.Find(t => t.Name == name);
        return option == null ? fallback : (int)MathF.Round(Value(owner, option));
    }

    /// <summary>
    /// Sets one value (the default removes it). A runtime one takes effect on the next frame; <paramref name="commit"/>
    /// saves, and recompiles if it is a compile-time one.
    /// </summary>
    public void Set(Feature f, ShaderTunables.Tunable t, float value, bool commit, string source = "window")
    {
        if (t.DebugOnly)
            value = Math.Clamp(MathF.Round(value), t.Min, t.Max);
        var before = Value(f, t);
        if (before != value)
            pendingChanges.TryAdd((f, t.Name), (before, source));   // logged by the next Commit (a drag: once)
        if (t.DebugOnly)
        {
            if (value == t.Default)
                debugValues.Remove(t.Name);
            else
                debugValues[t.Name] = value;
        }
        else
        {
            if (!config.Tunables.TryGetValue(f.Id, out var set))
                config.Tunables[f.Id] = set = new Dictionary<string, float>();
            if (value == t.Default)
                set.Remove(t.Name);
            else
                set[t.Name] = value;
        }
        if (paramLayout.TryGetValue(t.Name, out var index))
            Params.Set(index, value);
        if (commit)
            Commit(recompile: !paramLayout.ContainsKey(t.Name));
    }

    /// <summary>Sets tunables of any feature by name (clamped to their range) and recompiles once; returns unknown names.</summary>
    public List<string> SetValues(IEnumerable<(string Name, float Value)> changes, string source = "bridge set")
    {
        var unknown = new List<string>();
        var recompile = false;
        foreach (var (name, value) in changes)
        {
            var owner = tunables.SelectMany(p => p.Value.Select(t => (Feature: p.Key, Tunable: t)))
                                .FirstOrDefault(p => p.Tunable.Name == name);
            if (owner.Tunable == null)
                unknown.Add(name);
            else
            {
                Set(owner.Feature, owner.Tunable, Math.Clamp(value, owner.Tunable.Min, owner.Tunable.Max), commit: false, source);
                recompile |= !paramLayout.ContainsKey(name);
            }
        }
        Commit(recompile);
        return unknown;
    }

    /// <summary>All of one feature's tunables (or every feature's) back to their defaults; the values dropped are logged.</summary>
    public void Reset(Feature? f = null, string source = "window")
    {
        foreach (var (id, set) in config.Tunables)
            if ((f == null || id == f.Id) && set.Count > 0)
                log.Information($"tunables of {id} reset to defaults ({source}); dropped: " +
                                string.Join(", ", set.Select(p => $"{p.Key}={Format(p.Value)}")));
        foreach (var key in pendingChanges.Keys.Where(k => f == null || k.Feature == f).ToList())
            pendingChanges.Remove(key);   // the reset line above covers them
        if (f == null)
            config.Tunables.Clear();
        else
            config.Tunables.Remove(f.Id);
        foreach (var t in features.Where(x => f == null || x == f).SelectMany(Tunables).Where(t => t.DebugOnly))
            debugValues.Remove(t.Name);
        foreach (var target in features.Where(x => f == null || x == f))
        {
            target.OnReset();
            if (target.Settings is { } current)
                config.Settings[target.Id] = current.Where(p => !target.IsDebugSetting(p.Key))
                                                    .ToDictionary(p => p.Key, p => p.Value);
        }
        Commit();
    }

    // explicit changes of tunable values since the last Commit: the value before and who changed it
    private readonly Dictionary<(Feature Feature, string Name), (float From, string Source)> pendingChanges = new();

    /// <summary>Saves; with <paramref name="recompile"/> also recompiles everything with the current values.</summary>
    public void Commit(bool recompile = true)
    {
        foreach (var ((feature, name), (from, source)) in pendingChanges)
        {
            var t = tunables.GetValueOrDefault(feature)?.Find(x => x.Name == name);
            var to = t == null ? from : Value(feature, t);
            if (t != null && to != from)
                log.Information($"tunable {feature.Id}.{name}: {Format(from)} -> {Format(to)}" +
                                (to == t.Default ? " (the default: saved value removed)" : "") + $" ({source})");
        }
        pendingChanges.Clear();
        save();
        RebuildValues();
        if (recompile)
            ShadersChanged();
    }

    /// <summary>
    /// Reads every feature's tunables from its files. Saved values are never dropped here: one whose tunable the files
    /// do not list right now (a file that could not be read, a define being reworked) is kept, unused, until it is back.
    /// Only an explicit change (window, bridge set/reset) removes a saved value, and each one is logged.
    /// </summary>
    public void LoadTunables()
    {
        foreach (var f in features)
        {
            var list = new List<ShaderTunables.Tunable>();
            loadErrors.Remove(f);
            foreach (var file in f.TunableFiles)
            {
                try
                {
                    list.AddRange(ShaderTunables.Parse(ReadShaderFile(ShaderPath(file))).Items);
                }
                catch (Exception e)
                {
                    loadErrors[f] = $"{file}: {e.Message}";
                    log.Error($"{f.Id}: cannot read the tunables in {file}: {e.Message} (saved values kept)");
                }
            }
            tunables[f] = list;
            if (!config.Tunables.TryGetValue(f.Id, out var set))
                continue;
            foreach (var (name, value) in set)
            {
                var key = f.Id + "." + name;
                if (list.Exists(i => i.Name == name))
                    keptWarned.Remove(key);
                else if (keptWarned.Add(key))   // once until the tunable is back
                    log.Warning($"{f.Id}: saved {name}={Format(value)} kept, but its shader files have no such tunable now");
            }
        }
        // Give float tunables and debug views a slot in the runtime parameter buffer, debug views first, until full.
        // - A name that survives a reload keeps its slot, because the old shaders still run until the new ones compile.
        // - Slots of names that are gone are freed for new ones.
        var runtime = features.SelectMany(f => tunables[f]).Where(t => !t.Whole || t.DebugOnly)
                              .OrderByDescending(t => t.DebugOnly).ToList();
        var wanted = runtime.Select(t => t.Name).ToHashSet();
        foreach (var name in paramLayout.Keys.Where(n => !wanted.Contains(n)).ToList())
            paramLayout.Remove(name);
        var used = paramLayout.Values.ToHashSet();
        var next = 0;
        foreach (var t in runtime)
        {
            if (paramLayout.ContainsKey(t.Name))
                continue;
            while (used.Contains(next))
                next++;
            if (next >= ParamBuffer.SwitchIndex)
            {
                log.Warning($"LuminaParams full: {t.Name} stays a compile-time tunable");
                continue;
            }
            paramLayout[t.Name] = next;
            used.Add(next);
        }
        RebuildValues();
    }

    private readonly HashSet<string> keptWarned = new();   // "feature.NAME" saved without a tunable, already logged

    /// <summary>A shader file's text; one that cannot be opened right now (a build or a sync tool writing it) is tried
    /// again for about 100 ms.</summary>
    private static string ReadShaderFile(string path)
    {
        for (var attempt = 0; ; attempt++)
        {
            try
            {
                return File.ReadAllText(path);
            }
            catch (IOException e) when (attempt < 4 && e is not FileNotFoundException and not DirectoryNotFoundException)
            {
                System.Threading.Thread.Sleep(25);
            }
        }
    }

    private static string Format(float value) => value.ToString("0.####", System.Globalization.CultureInfo.InvariantCulture);

    /// <summary>The compile-time values, and every runtime parameter's current value into the buffer.</summary>
    private void RebuildValues()
    {
        values = new Dictionary<string, float>();
        foreach (var f in features)
        {
            foreach (var t in tunables.GetValueOrDefault(f) ?? [])
            {
                var value = Value(f, t);
                if (paramLayout.TryGetValue(t.Name, out var index))
                    Params.Set(index, value);
                else if (value != t.Default)   // compile-time, or a debug view that got no slot
                    values[t.Name] = value;
            }
        }
    }

    private void ShadersChanged([System.Runtime.CompilerServices.CallerMemberName] string reason = "")
    {
        log.Information($"shaders changed ({reason}): recompiling what differs");
        foreach (var f in features)
        {
            var t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            try
            {
                f.RunShadersChanged();
            }
            catch (Exception e)
            {
                log.Error(e, $"{f.Id}: recompile failed");
            }
            LogSlow(f, $"recompile ({reason})", Ms(t0));
        }
    }

    /// <summary>Applies a non-shader setting and saves it (a debug one is applied only); null when done, else why not.</summary>
    public string? ApplySetting(Feature f, string name, string value)
    {
        var error = f.SetSetting(name, value);
        if (error != null)
            return error;
        if (f.IsDebugSetting(name))
            return null;
        if (!config.Settings.TryGetValue(f.Id, out var set))
            config.Settings[f.Id] = set = new Dictionary<string, string>();
        set[name] = value;
        save();
        return null;
    }

    // ---- switching, commands ----

    /// <summary>Switches a feature; the others recompile, since FEATURE_&lt;ID&gt; changed.</summary>
    public string SetEnabled(Feature f, bool on)
    {
        config.Enabled[f.Id] = on;
        save();
        if (!Running)
            return $"{f.Id} will be {(on ? "on" : "off")} when Lumina is on and a character is logged in";
        var was = f.Enabled;
        var t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        var result = f.SetEnabled(on);
        LogSlow(f, on ? "on" : "off", Ms(t0));
        if (f.Enabled != was)
            ShadersChanged($"{f.Id} {(on ? "on" : "off")}");
        return result;
    }

    /// <summary>Re-reads every shader file (tunables and source) and recompiles.</summary>
    public string Reload()
    {
        shaderFailed.Clear();   // the next retry tries them again
        LoadTunables();
        HdrPost.ReloadShaders();
        ShadersChanged();
        var errors = features.Where(f => loadErrors.ContainsKey(f)).Select(f => loadErrors[f]).ToList();
        return errors.Count == 0 ? "shader files re-read; recompiling" : "re-read with errors:\n" + string.Join("\n", errors);
    }

    public string StatusText() => string.Join("\n", features.Select(f => $"{f.Id}: {f.Status}"));

    /// <summary>"&lt;id&gt; on|off|status", "reload", "status"; null if the words are not a feature command.</summary>
    public string? Execute(string[] words)
    {
        if (words.Length == 0)
            return null;
        if (words is ["reload"])
            return Reload();
        if (words is ["status"])
            return StatusText();
        var f = Find(words[0]);
        if (f == null)
            return null;
        return words.ElementAtOrDefault(1) switch
        {
            "on" => SetEnabled(f, true),
            "off" => SetEnabled(f, false),
            _ => $"{f.Id}: {f.Status}\n/lumina {f.Id} on | off | status",
        };
    }

    public string Usage => $"/lumina <{string.Join("|", features.Select(f => f.Id))}> on|off|status | reload | status";

    public void Update()
    {
        Retirement.Collect(++Frame);
        GameTextures.NextFrame(Frame);
        DrainFaults();
        CheckDeviceLost();
        if (Running && ++retryFrame >= RetryFrames)
        {
            retryFrame = 0;
            DateTime? stamp = null;
            foreach (var f in features)
            {
                if (f.Enabled || !Wanted(f) || faulted.Contains(f))
                    continue;
                if (shaderFailed.TryGetValue(f, out var failedAt) && (stamp ??= ShaderFilesStamp()) <= failedAt)
                    continue;
                TryEnable(f);
            }
        }
        // the game's directional light, for every shader (ParamBuffer.SunIndex: LUMINA_SUN)
        var sun = GameEnvironment.ReadSunLight();
        for (var i = 0; i < 4; i++)
            Params.Set(ParamBuffer.SunIndex + i, sun[i]);
        var sunDir = GameEnvironment.ReadSunDirection();
        Params.Set(ParamBuffer.SunDirIndex, sunDir.X);
        Params.Set(ParamBuffer.SunDirIndex + 1, sunDir.Y);
        Params.Set(ParamBuffer.SunDirIndex + 2, sunDir.Z);
        // the switches other features' shaders read at runtime (ParamBuffer.SwitchIndex: LUMINA_SWITCHES)
        Params.Set(ParamBuffer.SwitchIndex, Find("fog")?.Enabled == true ? 1 : 0);
        Params.Set(ParamBuffer.SwitchIndex + 1, Find("sky")?.Enabled == true ? 1 : 0);
        var timing = Profiler.Enabled;   // CPU ms per feature, listed with the GPU ranges (/perf, the window)
        HdrPostPipeline.SetProfiling(timing);
        if (timing)
        {
            Profiler.CpuFrame();
            Profiler.CpuAdd("CPU RT hdrpost decode", HdrPost.TakeRtDecodeMs());
            Profiler.CpuAdd("CPU RT DLSS NGX eval", HdrPost.TakeRtDlssNgxMs());
            Profiler.CpuAdd("CPU RT hdrpost final", HdrPost.TakeRtFinalMs());
        }
        var tHdrUpd = System.Diagnostics.Stopwatch.GetTimestamp();
        HdrPost.Update();
        if (timing)
            Profiler.CpuAdd("CPU update hdrpost", Ms(tHdrUpd));
        foreach (var f in features)
        {
            var t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            try
            {
                f.RunUpdate();
            }
            catch (Exception e)
            {
                log.Error(e, $"{f.Id}: update failed");
            }
            var ms = Ms(t0);
            if (timing)
                Profiler.CpuAdd(TimingNames(f).Update, ms);
            LogSlow(f, "update", ms);
        }
    }

    /// <summary>Faults reported by render-thread callbacks and detours (NativeGuard): each owner/site logged once;
    /// the owning feature is switched off for this session only (its saved on/off stays the player's).</summary>
    private void DrainFaults()
    {
        while (NativeGuard.TryTake(out var fault))
        {
            if (faultsLogged.Add(fault.Owner + "/" + fault.Site))
                log.Error(fault.Error, $"{fault.Owner}: {fault.Site} failed on the render thread; off for this session");
            if (Find(fault.Owner) is not { } f || !faulted.Add(f) || !f.Enabled)
                continue;
            try
            {
                f.SetEnabled(false);
            }
            catch (Exception e)
            {
                log.Error(e, $"{f.Id}: switching off failed");
            }
            ShadersChanged();
        }
    }

    private const int GetDeviceRemovedReasonIndex = 39;   // ID3D11Device::GetDeviceRemovedReason
    private bool deviceLostReported;

    /// <summary>
    /// Once the D3D11 device is lost (a GPU hang or fault the driver reset), logs why and what Lumina had on, once. The
    /// game crashes soon after, on the first resource it fails to create, so the line is also written straight to
    /// device-lost.log in the plugin config folder: the Dalamud log may not be flushed, and is rotated on the next launch.
    /// </summary>
    private unsafe void CheckDeviceLost()
    {
        // ponytail: main thread, once a frame; a crash in the same frame as the loss is not caught. Check from a render
        // callback too if that turns out to happen.
        if (deviceLostReported)
            return;
        var device = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Device.Instance();
        var d3d = device == null ? 0 : (nint)device->D3D11Forwarder;
        if (d3d == 0)
            return;
        var hr = ((delegate* unmanaged<nint, int>)(*(void***)d3d)[GetDeviceRemovedReasonIndex])(d3d);
        if (hr == 0)
            return;
        deviceLostReported = true;
        var reason = (uint)hr switch
        {
            0x887A0005 => "DXGI_ERROR_DEVICE_REMOVED",
            0x887A0006 => "DXGI_ERROR_DEVICE_HUNG (a GPU command took too long)",
            0x887A0007 => "DXGI_ERROR_DEVICE_RESET (bad commands sent to the GPU)",
            0x887A0020 => "DXGI_ERROR_DRIVER_INTERNAL_ERROR",
            0x887A0001 => "DXGI_ERROR_INVALID_CALL",
            0x8007000E => "E_OUTOFMEMORY",
            _ => "unknown",
        };
        var line = $"{DateTime.Now:yyyy-MM-dd HH:mm:ss} GPU device lost: {reason} (0x{hr:X8}); territory "
                   + $"{Plugin.ClientState.TerritoryType}; on: "
                   + string.Join(" | ", features.Where(f => f.Enabled).Select(f => $"{f.Id}: {f.Status}"));
        log.Fatal(line);
        try
        {
            File.AppendAllText(Path.Combine(Plugin.PluginInterface.GetPluginConfigDirectory(), "device-lost.log"),
                line + Environment.NewLine);
        }
        catch (Exception e)
        {
            log.Error(e, "device-lost.log not written");
        }
    }

    // the profiler's names per feature, made once: a name built every frame would be garbage every frame
    private readonly Dictionary<Feature, (string Update, string Record)> timingNames = new();

    private (string Update, string Record) TimingNames(Feature f)
    {
        if (!timingNames.TryGetValue(f, out var n))
            timingNames[f] = n = ("CPU update " + f.Id, "CPU record " + f.Id);
        return n;
    }

    private static double Ms(long start) =>
        (System.Diagnostics.Stopwatch.GetTimestamp() - start) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;

    // any single feature call (update, record, on/off, recompile) over this is logged, always, not only with /perf on
    private const double SlowCallMs = 50;

    private void LogSlow(Feature f, string call, double ms)
    {
        if (ms > SlowCallMs)
            log.Warning($"slow {call}: {f.Id} took {ms:0} ms");
    }

    /// <summary>RenderHook.MainViewRecorders. A feature whose recording throws is switched off for this session
    /// (by the next Update's <see cref="DrainFaults"/>).</summary>
    public void Record(nint context)
    {
        recordGeometry = null;
        hasCamera = null;
        Native.ModuleInfo.BeginReadScope();
        try
        {
            var tPrep = System.Diagnostics.Stopwatch.GetTimestamp();
            GpuProfiler.SetOwner(HdrPostPipeline.ProfilerOwner);
            HdrPost.Prepare(context);
            if (Profiler.Enabled)
                Profiler.CpuAdd("CPU record hdrpost.prepare", Ms(tPrep));
            foreach (var f in features)
            {
                if (!f.Enabled)
                    continue;
                var t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                GpuProfiler.SetOwner(f.Id);
                try
                {
                    f.Record(context);
                    var ms = Ms(t0);
                    if (Profiler.Enabled)
                        Profiler.CpuAdd(TimingNames(f).Record, ms);
                    LogSlow(f, "record", ms);
                }
                catch (Exception e)
                {
                    NativeGuard.Fault(f.Id, nameof(Record), e);
                }
            }
            var tFin = System.Diagnostics.Stopwatch.GetTimestamp();
            GpuProfiler.SetOwner(HdrPostPipeline.ProfilerOwner);
            HdrPost.Finish(context);
            if (Profiler.Enabled)
                Profiler.CpuAdd("CPU record hdrpost.finish", Ms(tFin));
        }
        finally
        {
            GpuProfiler.SetOwner(null);
            Native.ModuleInfo.EndReadScope();
            recordGeometry = null;
            hasCamera = null;
        }
    }

    /// <summary>Switches everything off (the game's shaders back) and disposes, last added first.</summary>
    public void Dispose()
    {
        Plugin.GameConfig.SystemChanged -= OnSystemConfigChanged;
        Plugin.ClientState.TerritoryChanged -= OnTerritoryChanged;
        Plugin.ClientState.Login -= OnLogin;
        Plugin.ClientState.Logout -= OnLogout;
        for (var i = features.Count - 1; i >= 0; i--)
        {
            try
            {
                features[i].SetEnabled(false);
                features[i].RunDispose();
            }
            catch (Exception e)
            {
                log.Error(e, $"{features[i].Id}: dispose failed");
            }
        }
        HdrPost.Dispose();
        GameTextures.Stop();
        Retirement.Drain();   // one wait for all features, then everything they retired is released
        // Params is released by the plugin after the render hook has waited out recorded commands
    }
}
