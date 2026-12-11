using System;
using System.Collections.Concurrent;

namespace FFXIVLumina.Features.Water;

/// <summary>
/// One piece of the Water feature (waves, reflections, the env cube, caustics), switched with it. The same life cycle
/// as a <see cref="Core.Feature"/>, without an id, tunables or settings of its own: <see cref="WaterFeature"/> starts
/// them with the surface, retries one that could not start, and calls them in a fixed order.
/// </summary>
internal abstract class WaterPart(Core.Feature owner) : IDisposable
{
    /// <summary>The Water feature. Parts register their shaders and retire their GPU objects through it.</summary>
    protected Core.Feature Owner => owner;

    public abstract string Name { get; }

    public bool Enabled { get; private set; }

    /// <summary>Null when started (or already on), else why not.</summary>
    public string? Start()
    {
        if (Enabled)
            return null;
        var error = OnEnable();
        if (error == null)
            Enabled = true;
        return error;
    }

    public void Stop()
    {
        if (!Enabled)
            return;
        Enabled = false;
        OnDisable();
    }

    protected abstract string? OnEnable();

    protected abstract void OnDisable();

    public virtual string Status => Enabled ? "on" : "off";

    public virtual object? DebugState => null;

    /// <summary>Every frame on the main thread, on or off.</summary>
    public virtual void Update() { }

    /// <summary>While on, as the main view is recorded.</summary>
    public virtual void Record(nint context) { }

    public virtual void ShadersChanged() { }

    public virtual void Dispose() { }
}

/// <summary>
/// What a render-thread callback does with an exception: nothing may unwind into the game's render thread, so each
/// callback catches and reports here, once per site (a fault repeats every frame).
/// </summary>
internal static class WaterGuard
{
    private static readonly ConcurrentDictionary<string, byte> Reported = new();

    public static void Fault(string site, Exception e)
    {
        try
        {
            if (Reported.TryAdd(site, 0))
                Plugin.Log.Error(e, $"{site}: render callback threw (reported once)");
        }
        catch
        {
            // never throw from here
        }
    }
}
