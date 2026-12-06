using System;
using System.Threading.Tasks;

namespace FFXIVLumina.Core;

/// <summary>
/// Builds a feature's GPU objects (shader compiles and the D3D11 objects made from them) on a thread-pool worker, so
/// switching a feature on or editing its shaders does not stall the main thread (compiling and creating a feature's
/// shaders takes 0.1 to 1.5 s). The feature draws nothing until the first build is ready, and keeps drawing with its
/// current objects while a rebuild runs.
/// Use, all on the main thread: <see cref="Start"/> with a build function that touches only what it is given (a
/// snapshot of the source and defines, the device), never the feature's or the manager's state; <see cref="TryTake"/>
/// once per frame (Update) to adopt a finished build; <see cref="Cancel"/> when the feature is switched off;
/// <see cref="Dispose"/> with the feature. A build that was superseded (a newer Start), cancelled or disposed is
/// released by the release function on the worker as it finishes, never handed out.
/// The D3D11 device is free-threaded unless it was created D3D11_CREATE_DEVICE_SINGLETHREADED (checked once; then the
/// build runs inline in Start).
/// </summary>
internal sealed unsafe class PipelineBuild : IDisposable
{
    private const int CreationFlagsIndex = 38;   // ID3D11Device::GetCreationFlags
    private const uint SingleThreaded = 0x1;     // D3D11_CREATE_DEVICE_SINGLETHREADED
    private static int freeThreaded = -1;        // -1 not checked yet

    private readonly object gate = new();
    private int generation;
    private bool disposed;
    private nint ready;
    private string? readyError;
    private bool hasResult;
    private Action<nint>? readyRelease;

    /// <summary>A build is running (started and not yet taken, cancelled or superseded).</summary>
    public bool Pending { get; private set; }

    /// <summary>Main thread: starts a build of what <paramref name="build"/> makes (a block of objects, or throws with
    /// the reason); an earlier one still running is superseded. <paramref name="release"/> frees a block nobody takes.
    /// </summary>
    public void Start(nint device, Func<nint> build, Action<nint> release)
    {
        int gen;
        lock (gate)
        {
            if (disposed)
                return;
            DropReady();
            gen = ++generation;
            Pending = true;
        }
        if (!FreeThreaded(device))
        {
            Finish(gen, build, release);
            return;
        }
        Task.Run(() => Finish(gen, build, release));
    }

    private void Finish(int gen, Func<nint> build, Action<nint> release)
    {
        nint result = 0;
        string? error = null;
        try
        {
            result = build();
        }
        catch (Exception e)
        {
            error = e.Message;
        }
        lock (gate)
        {
            if (!disposed && gen == generation)
            {
                ready = result;
                readyError = error;
                readyRelease = release;
                hasResult = true;
                return;
            }
        }
        if (result != 0)
            release(result);   // superseded, cancelled or disposed while building
    }

    /// <summary>Main thread: the finished build (its block, or 0 and why it failed), once; false while none is.</summary>
    public bool TryTake(out nint block, out string? error)
    {
        lock (gate)
        {
            block = ready;
            error = readyError;
            if (!hasResult)
                return false;
            hasResult = false;
            ready = 0;
            readyError = null;
            readyRelease = null;
            Pending = false;
            return true;
        }
    }

    /// <summary>Main thread: forget the running build and any finished one not taken (released).</summary>
    public void Cancel()
    {
        lock (gate)
        {
            generation++;
            DropReady();
            Pending = false;
        }
    }

    public void Dispose()
    {
        lock (gate)
        {
            disposed = true;
            generation++;
            DropReady();
            Pending = false;
        }
    }

    // under gate
    private void DropReady()
    {
        if (hasResult && ready != 0)
            readyRelease?.Invoke(ready);
        hasResult = false;
        ready = 0;
        readyError = null;
        readyRelease = null;
    }

    private static bool FreeThreaded(nint device)
    {
        if (freeThreaded < 0 && device != 0)
        {
            var flags = ((delegate* unmanaged<nint, uint>)(*(void***)device)[CreationFlagsIndex])(device);
            freeThreaded = (flags & SingleThreaded) == 0 ? 1 : 0;
        }
        return freeThreaded == 1;
    }
}
