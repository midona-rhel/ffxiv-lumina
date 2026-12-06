using System;
using System.Collections.Concurrent;
using System.Threading;
using Dalamud.Hooking;

namespace FFXIVLumina.Core;

/// <summary>
/// The one rule for code the game calls (render-thread callbacks, hook detours): nothing may unwind into the engine.
/// A callback catches and reports here, from any thread; the feature manager drains the reports on the main thread,
/// logs each owner/site once and switches the owner off for this session (never saved). Catches managed exceptions
/// only: an access violation on a freed pointer still ends the process (the retire-and-wait rule covers that).
/// Callback: rename the body to XBody, unchanged, and wrap it: try { XBody(a); } catch (Exception e) { Fault(...); }.
/// Detour: call Original exactly once, outside the try (never again in a catch).
/// </summary>
internal static class NativeGuard
{
    private static readonly ConcurrentQueue<(string Owner, string Site, Exception Error)> Faults = new();
    // owner/site pairs already queued this load: a callback that throws every frame is reported once, so it neither
    // fills memory nor crowds out another owner's first fault
    private static readonly ConcurrentDictionary<(string Owner, string Site), byte> Reported = new();

    /// <summary>Any thread. <paramref name="owner"/>: a feature id, or a core part ("render hook", "params", …).
    /// The first fault of each owner/site is queued; later ones are dropped.</summary>
    public static void Fault(string owner, string site, Exception e)
    {
        if (Reported.TryAdd((owner, site), 0))
            Faults.Enqueue((owner, site, e));
    }

    /// <summary>Main thread (the feature manager): the next reported fault, oldest first.</summary>
    public static bool TryTake(out (string Owner, string Site, Exception Error) fault) => Faults.TryDequeue(out fault);

    /// <summary>
    /// The hook a detour runs under. Dalamud enables a hook before HookFromAddress returns, so the detour can run on
    /// another thread before the field is assigned: spin until it is (the constructor assigns it right after).
    /// </summary>
    public static Hook<T> Await<T>(ref Hook<T>? hook) where T : Delegate
    {
        var h = Volatile.Read(ref hook);
        if (h != null)
            return h;
        var spin = new SpinWait();
        while ((h = Volatile.Read(ref hook)) == null)
            spin.SpinOnce(-1);
        return h;
    }
}
