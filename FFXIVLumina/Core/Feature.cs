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
/// <para>Lifecycle hooks, in the order they run:</para>
/// <list type="bullet">
/// <item><see cref="Setup"/>: once, when the feature is added. Register shaders here.</item>
/// <item><see cref="OnEnable"/> and <see cref="OnDisable"/>: when the feature is switched on or off.</item>
/// <item><see cref="OnReady"/>: when a new shader build is ready to use.</item>
/// <item><see cref="Update"/> and <see cref="Record"/>: every frame.</item>
/// <item><see cref="ShadersChanged"/>: after tunables or shader files change.</item>
/// <item><see cref="Dispose"/>: when the plugin unloads.</item>
/// </list>
/// <para>The base class builds, rebuilds and frees whatever a feature registers through it. Freeing waits until the
/// render thread is done with the objects.</para>
/// </summary>
internal abstract class Feature : IDisposable
{
    private readonly List<IShaderProgram> programs = new();
    private readonly List<GameShaderSwap> swaps = new();

    /// <summary>The feature manager this feature belongs to. Set before <see cref="Setup"/> runs.</summary>
    public FeatureManager Host { get; private set; } = null!;

    public IPluginLog Log { get; private set; } = null!;

    internal void Attach(FeatureManager manager, IPluginLog log)
    {
        Host = manager;
        Log = log;
        Setup();
    }

    /// <summary>Runs once, when the feature is added. Register shaders, game shader swaps and profiler ranges here.</summary>
    protected virtual void Setup() { }

    protected unsafe ShaderProgram<nint> AddPixelShader(string file, bool autoBuild = true,
        Func<int, IEnumerable<(string Name, string Value)>>? variantDefines = null) =>
        AddShaders<nint>(file, (builder, shader) => *shader = builder.Pixel("main"), autoBuild, variantDefines);

    /// <summary>Registers the shaders this feature builds from one file.</summary>
    /// <param name="file">The shader file. Its tunables become this feature's tunables.</param>
    /// <param name="build">Makes the D3D objects. It runs on a worker thread.</param>
    /// <param name="autoBuild">True: built when the feature is switched on and after every shader change, and freed
    /// when it is switched off. False: the feature calls Request itself.</param>
    /// <param name="variantDefines">Extra defines for each variant, if one file is built in several ways.</param>
    /// <param name="offset">Where the object pointers start in <typeparamref name="T"/>, in bytes. Put plain data, such
    /// as sizes, before it.</param>
    protected internal ShaderProgram<T> AddShaders<T>(string file, ShaderProgram<T>.Builder build, bool autoBuild = true,
                                             Func<int, IEnumerable<(string Name, string Value)>>? variantDefines = null,
                                             int offset = 0)
        where T : unmanaged
    {
        var program = new ShaderProgram<T>(this, file, build, autoBuild, variantDefines, offset);
        programs.Add(program);
        return program;
    }

    /// <summary>Frees a block of D3D objects once the render thread is done with it, and sets the field to null.</summary>
    /// <param name="offset">Where the object pointers start in the block, in bytes. Anything before it is plain data.</param>
    protected internal unsafe void Retire<T>(ref T* block, int offset = 0) where T : unmanaged
    {
        RetireBlock((nint)block, GpuRetirement.Objects<T>(offset), offset);
        block = null;
    }

    internal void RetireBlock(nint block, int count, int offset) =>
        Host.Retirement.Add(block, count, Host.Frame, offset);

    /// <summary>Releases one D3D object once the render thread is done with it.</summary>
    internal void RetireObject(nint com) => Host.Retirement.AddObject(com, Host.Frame);

    /// <summary>Lets this feature swap the game's .shcd shaders for its own. They are put back when it is disposed.</summary>
    /// <param name="shcd">The game's shader files, by file name.</param>
    /// <param name="dxbcSize">If set, only a game shader of this size is swapped. Another size means a different
    /// game build or a mod.</param>
    internal GameShaderSwap SwapGameShaders(string[] shcd, uint dxbcSize = 0)
    {
        var swap = new GameShaderSwap(this, shcd, null, dxbcSize);
        swaps.Add(swap);
        return swap;
    }

    /// <summary>Lets this feature swap game shaders that it finds itself. They are put back when it is disposed.</summary>
    /// <param name="loaded">Lists the game shaders that are loaded right now.</param>
    internal GameShaderSwap SwapGameShaders(Func<HashSet<nint>> loaded)
    {
        var swap = new GameShaderSwap(this, [], loaded, 0);
        swaps.Add(swap);
        return swap;
    }

    /// <summary>Command word and config key, lower case ("water"); FEATURE_WATER in the shaders.</summary>
    public abstract string Id { get; }

    public abstract string Title { get; }

    /// <summary>One or two sentences for the window: what it does, what it needs.</summary>
    public abstract string Summary { get; }

    /// <summary>The shader files (relative to the plugin's Shaders folder) whose tunables this feature owns.</summary>
    public virtual IReadOnlyList<string> TunableFiles => programs.Select(p => p.File).Distinct().ToList();

    /// <summary>On when the plugin loads.</summary>
    public virtual bool DefaultOn => false;

    /// <summary>True when the feature swaps or removes the game's own shaders or passes: the timings measure only its
    /// own passes, so the window says that the change to the game's work is not in its number.</summary>
    public virtual bool ChangesGameDraws => false;

    /// <summary>Changes how the game engine itself runs rather than what it draws; listed apart in the window.</summary>
    public virtual bool ChangesEngine => false;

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

    /// <summary>Runs when the feature is switched on. Returns null if it started, or why it could not.</summary>
    protected virtual string? OnEnable() => null;

    /// <summary>Runs when the feature is switched off.</summary>
    protected virtual void OnDisable() { }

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

    /// <summary>True when the window's non-debug tunable controls can be edited (false while locked by a preset).</summary>
    public virtual bool TunablesEditable => true;

    /// <summary>Called when the user clicks Reset to defaults for this feature, so non-tunable settings (like presets) reset too.</summary>
    public virtual void OnReset() { }

    /// <summary>True when <see cref="DrawDebug"/> draws anything, so the window shows the Debug section.</summary>
    public virtual bool HasDebugControls => false;

    /// <summary>
    /// Debug controls that are not shader debug views (maps, probes), drawn inside the feature's Debug section after its
    /// debug views. Change a value only through <paramref name="set"/>, as in <see cref="DrawSettings"/>.
    /// </summary>
    public virtual void DrawDebug(Action<string, string> set) { }

    /// <summary>What the debug bridge shows for this feature (/feature?id=…): anything JSON-serialisable, or null.</summary>
    public virtual object? DebugState => null;

    /// <summary>A new shader build is ready to use. Runs on the main thread, before <see cref="Update"/>.</summary>
    protected virtual void OnReady() { }

    /// <summary>Every frame (Framework.Update).</summary>
    public virtual void Update() { }

    /// <summary>Every frame while on, after the main view is recorded (kernel Context*, main view selected).</summary>
    public virtual void Record(nint context) { }

    /// <summary>Tunable values, shader files or another feature's on/off changed: recompile what is replaced.</summary>
    public virtual void ShadersChanged() { }

    public virtual void Dispose() { }

    // ---- called by the feature manager: the base class's own work, then the feature's hook ----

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
            foreach (var swap in swaps)
                swap.Restore();
            foreach (var p in programs)
                p.Dispose();
        }
    }
}
