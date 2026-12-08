using System;
using System.Collections.Generic;

namespace FFXIVLumina.Core;

/// <summary>
/// One part of Lumina that can be switched on and off on its own (Water, Fog, …). A feature owns the tunables of its
/// shader files (a tab in the window, <c>/lumina &lt;id&gt; on|off|status</c>), and every replacement shader is compiled
/// with FEATURE_&lt;ID&gt; = 1 or 0 for every feature, so a shader of one feature can use another's code when it is on.
/// Everything here runs on the main thread; <see cref="Record"/> runs inside the main view's recording.
/// </summary>
internal abstract class Feature : IDisposable
{
    /// <summary>Command word and config key, lower case ("water"); FEATURE_WATER in the shaders.</summary>
    public abstract string Id { get; }

    public abstract string Title { get; }

    /// <summary>One or two sentences for the window: what it does, what it needs.</summary>
    public abstract string Summary { get; }

    /// <summary>The shader files (relative to the plugin's Shaders folder) whose tunables this feature owns.</summary>
    public virtual IReadOnlyList<string> TunableFiles => [];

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
            if (error != null)
                return $"{Id}: {error}";
            Enabled = true;
            return $"{Id} on. {Status}";
        }
        Enabled = false;
        OnDisable();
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

    /// <summary>Every frame (Framework.Update).</summary>
    public virtual void Update() { }

    /// <summary>Every frame while on, after the main view is recorded (kernel Context*, main view selected).</summary>
    public virtual void Record(nint context) { }

    /// <summary>Tunable values, shader files or another feature's on/off changed: recompile what is replaced.</summary>
    public virtual void ShadersChanged() { }

    public virtual void Dispose() { }
}
