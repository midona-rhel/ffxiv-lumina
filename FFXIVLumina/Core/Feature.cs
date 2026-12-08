using System;
using System.Collections.Generic;
using System.Linq;
using Dalamud.Plugin.Services;

namespace FFXIVLumina.Core;

/// <summary>
/// One part of Lumina that can be switched on and off on its own (Water, Fog, …). A feature owns the tunables of its
/// shader files (a tab in the window, <c>/lumina &lt;id&gt; on|off|status</c>), and every replacement shader is compiled
/// with FEATURE_&lt;ID&gt; = 1 or 0 for every feature, so a shader of one feature can use another's code when it is on.
/// Everything here runs on the main thread; <see cref="Record"/> runs inside the main view's recording.
/// <para>Lifecycle, in order: <see cref="Setup"/> once when added (register shaders here), <see cref="OnEnable"/> /
/// <see cref="OnDisable"/>, <see cref="OnReady"/> when a shader build is adopted, <see cref="Update"/> and
/// <see cref="Record"/> every frame, <see cref="ShadersChanged"/>, <see cref="Dispose"/>. What a feature registers
/// through the base (<see cref="AddShaders{T}"/>, <see cref="Retire{T}"/>, <see cref="RetireObject"/>) is built,
/// rebuilt, dropped and freed for it, only after the render thread is done with it.</para>
/// </summary>
internal abstract unsafe class Feature : IDisposable
{
    private readonly List<IShaderProgram> programs = new();

    /// <summary>The feature manager this feature was added to; set before <see cref="Setup"/>.</summary>
    public FeatureManager Host { get; private set; } = null!;

    public IPluginLog Log { get; private set; } = null!;

    internal void Attach(FeatureManager manager, IPluginLog log)
    {
        Host = manager;
        Log = log;
        Setup();
    }

    /// <summary>Once, when the feature is added: register shaders (<see cref="AddShaders{T}"/>), profiler ranges, ….</summary>
    protected virtual void Setup() { }

    /// <summary>
    /// A shader program built from <paramref name="file"/> into a block <typeparamref name="T"/> of COM pointers by
    /// <paramref name="build"/> (on a worker). With <paramref name="autoBuild"/> it is built when the feature is switched
    /// on and after every shader change, and dropped when it is switched off; otherwise the feature calls Request.
    /// <paramref name="variantDefines"/> adds defines per variant (Request(variant)). Its file's tunables are the feature's.
    /// </summary>
    protected ShaderProgram<T> AddShaders<T>(string file, ShaderProgram<T>.Builder build, bool autoBuild = true,
                                             Func<int, IEnumerable<(string Name, string Value)>>? variantDefines = null)
        where T : unmanaged
    {
        var program = new ShaderProgram<T>(this, file, build, autoBuild, variantDefines);
        programs.Add(program);
        return program;
    }

    /// <summary>Frees a block of COM pointers (from <paramref name="offset"/> on) once the render thread is done with it,
    /// and nulls the field.</summary>
    protected void Retire<T>(ref T* block, int offset = 0) where T : unmanaged
    {
        RetireBlock((nint)block, GpuRetirement.Objects<T>(offset), offset);
        block = null;
    }

    internal void RetireBlock(nint block, int count, int offset) =>
        Host.Retirement.Add(block, count, Host.Frame, offset);

    /// <summary>Releases one COM reference once the render thread is done with it.</summary>
    protected void RetireObject(nint com) => Host.Retirement.AddObject(com, Host.Frame);

    /// <summary>Command word and config key, lower case ("water"); FEATURE_WATER in the shaders.</summary>
    public abstract string Id { get; }

    public abstract string Title { get; }

    /// <summary>One or two sentences for the window: what it does, what it needs.</summary>
    public abstract string Summary { get; }

    /// <summary>The shader files (relative to the plugin's Shaders folder) whose tunables this feature owns.</summary>
    public virtual IReadOnlyList<string> TunableFiles => programs.Select(p => p.File).Distinct().ToList();

    /// <summary>On when the plugin loads.</summary>
    public virtual bool DefaultOn => false;

    public bool Enabled { get; private set; }

    /// <summary>Switches the feature; returns what to print. A feature that cannot start stays off.</summary>
    public string SetEnabled(bool on)
    {
        if (on == Enabled)
            return $"{Id} already {(on ? "on" : "off")}";
        if (on)
        {
            var error = OnEnable();
            foreach (var p in programs)
                if (error == null && p.AutoBuild && p.Rebuild() == BuildState.Failed)
                    error = p.Error ?? "shaders failed";
            if (error != null)
            {
                OnDisable();
                foreach (var p in programs.Where(p => p.AutoBuild))
                    p.Drop();
                return $"{Id}: {error}";
            }
            Enabled = true;
            return $"{Id} on. {Status}";
        }
        Enabled = false;
        OnDisable();
        foreach (var p in programs.Where(p => p.AutoBuild))
            p.Drop();
        return $"{Id} off. {Status}";
    }

    /// <summary>Null when started, else why not.</summary>
    protected abstract string? OnEnable();

    protected abstract void OnDisable();

    /// <summary>One line on its current state.</summary>
    public virtual string Status => Enabled ? "on" : "off";

    /// <summary>
    /// Settings that are not shader tunables (modes, choices) by name, as text; null if the feature has none. Saved per
    /// feature by the manager, restored on load through <see cref="SetSetting"/>, settable from the bridge (/setting).
    /// </summary>
    public virtual IReadOnlyDictionary<string, string>? Settings => null;

    /// <summary>Applies one setting from text; null when done, else why not (unknown name, bad value).</summary>
    public virtual string? SetSetting(string name, string value) => $"{Id} has no setting {name}";

    /// <summary>A diagnostic setting (debug view, probe, isolate): applied for this session only, never saved, and a
    /// saved value of it is dropped on load.</summary>
    public virtual bool IsDebugSetting(string name) => false;

    /// <summary>
    /// The window's controls for <see cref="Settings"/>, drawn under the summary. Change a value only through
    /// <paramref name="set"/>(name, value), which applies it with <see cref="SetSetting"/> and saves it.
    /// </summary>
    public virtual void DrawSettings(Action<string, string> set) { }

    /// <summary>True when <see cref="DrawDebug"/> draws anything, so the window shows the Debug section.</summary>
    public virtual bool HasDebugControls => false;

    /// <summary>
    /// Debug controls that are not shader debug views (maps, probes), drawn inside the feature's Debug section after its
    /// debug views. Change a value only through <paramref name="set"/>, as in <see cref="DrawSettings"/>.
    /// </summary>
    public virtual void DrawDebug(Action<string, string> set) { }

    /// <summary>What the debug bridge shows for this feature (/feature?id=…): anything JSON-serialisable, or null.</summary>
    public virtual object? DebugState => null;

    /// <summary>A shader program adopted a new build (main thread, before <see cref="Update"/>).</summary>
    protected virtual void OnReady() { }

    /// <summary>Every frame (Framework.Update).</summary>
    public virtual void Update() { }

    /// <summary>Every frame while on, after the main view is recorded (kernel Context*, main view selected).</summary>
    public virtual void Record(nint context) { }

    /// <summary>Tunable values, shader files or another feature's on/off changed: recompile what is replaced.</summary>
    public virtual void ShadersChanged() { }

    public virtual void Dispose() { }

    // ---- called by the manager: the base's own work around each hook ----

    internal void RunUpdate()
    {
        var ready = false;
        foreach (var p in programs)
            ready |= p.Take();
        if (ready)
            OnReady();
        Update();
    }

    internal void RunShadersChanged()
    {
        if (Enabled)
            foreach (var p in programs.Where(p => p.AutoBuild))
                p.Rebuild();
        ShadersChanged();
    }

    internal void RunDispose()
    {
        try
        {
            Dispose();
        }
        finally
        {
            foreach (var p in programs)
                p.Dispose();
        }
    }
}
