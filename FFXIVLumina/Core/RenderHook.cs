using System;
using System.Reflection;
using System.Threading;
using Dalamud.Hooking;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVClientStructs.Interop;
using FFXIVLumina.Native;

namespace FFXIVLumina.Core;

/// <summary>
/// Lumina's way into the game's frame: after Render::Manager::RenderView records the main view, every recorder gets the
/// kernel Context (main view selected) and pushes its own commands, usually type-0xE callbacks at a chosen sort key
/// (<see cref="PushCallback{T}"/>), which the render thread runs in key order with everything the engine recorded.
/// Recorders run on the main thread; their callbacks on the render thread.
/// </summary>
internal sealed unsafe class RenderHook : IDisposable
{
    private delegate void RenderViewDelegate(Manager* manager, byte enabled, uint view);

    private readonly Hook<RenderViewDelegate> renderViewHook;
    private readonly IPluginLog log;
    private long lastRecordTick;
    private volatile bool disposed;

    public RenderHook(IGameInteropProvider interop, IPluginLog log)
    {
        this.log = log;
        renderViewHook = interop.HookFromAddress<RenderViewDelegate>(
            (nint)Manager.MemberFunctionPointers.RenderView, RenderViewDetour);
        renderViewHook.Enable();
    }

    /// <summary>Called every frame with the kernel Context* (as nint). A recorder that throws is removed and logged.</summary>
    public event Action<nint>? MainViewRecorders;

    /// <summary>Pushes a type-0xE callback at sort key <paramref name="key"/>; arg is copied into the command memory.</summary>
    /// <remarks>A game texture in <paramref name="arg"/> is a <see cref="HeldTexture"/>* (from <see cref="FrameTargets"/>
    /// or <see cref="GameTextures.Hold"/>), never a Kernel::Texture*: the game may free that before the callback runs.
    /// An argument type with a Kernel::Texture* field throws here.</remarks>
    public static bool PushCallback<T>(nint context, uint key, delegate* unmanaged<void*, void> fn, in T arg, bool resetState = false)
        where T : unmanaged
    {
        ArgumentCheck<T>.ThrowIfUnsafe();
        var ctx = (Context*)context;
        ctx->SortKey = key;
        var a = (T*)ctx->AllocateCommand((ulong)sizeof(T));
        var cmd = (RenderCommandCallback*)ctx->AllocateCommand((ulong)sizeof(RenderCommandCallback));
        if (a == null || cmd == null)
            return false;
        *a = arg;
        Push(ctx, key, cmd, fn, a, resetState);
        return true;
    }

    /// <summary>Pushes a callback whose command and argument memory the caller allocated (and filled) itself.</summary>
    public static void PushCallback<T>(Context* ctx, uint key, RenderCommandCallback* cmd, delegate* unmanaged<void*, void> fn,
                                       T* arg, bool resetState)
        where T : unmanaged
    {
        ArgumentCheck<T>.ThrowIfUnsafe();
        Push(ctx, key, cmd, fn, arg, resetState);
    }

    private static void Push(Context* ctx, uint key, RenderCommandCallback* cmd, delegate* unmanaged<void*, void> fn,
                             void* arg, bool resetState)
    {
        ctx->SortKey = key;
        GpuProfiler.Wrap(ctx, key, ref fn, ref arg);   // while timing is on: timed as the recording feature's pass
        cmd->Type = RenderCommandType.Callback;
        cmd->Function = fn;
        cmd->Argument = arg;
        cmd->Flags = resetState ? (byte)1 : (byte)0;
        ctx->PushBackCommand(cmd);
    }

    /// <summary>Checks each callback argument type once for Kernel::Texture* fields (nested structs included).</summary>
    private static class ArgumentCheck<T> where T : unmanaged
    {
        private static readonly string? Field = FindKernelTexture(typeof(T), 0);

        public static void ThrowIfUnsafe()
        {
            if (Field != null)
                throw new InvalidOperationException(
                    $"callback argument {Field} is a Kernel::Texture*, which the game can free before the callback runs; " +
                    "pass a HeldTexture* (FrameTargets, GameTextures.Hold) instead");
        }
    }

    private static string? FindKernelTexture(Type type, int depth)
    {
        foreach (var field in type.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic))
        {
            var t = field.FieldType;
            if (t.IsPointer)
            {
                while (t.IsPointer)
                    t = t.GetElementType()!;
                if (t == typeof(Texture))
                    return $"{type.Name}.{field.Name}";
            }
            else if (t.IsValueType && !t.IsPrimitive && !t.IsEnum && t != type && depth < 4
                     && FindKernelTexture(t, depth + 1) is { } nested)
            {
                return nested;
            }
        }
        return null;
    }

    /// <summary>The D3D11 immediate context the render thread draws with (for use inside callbacks).</summary>
    public static nint D3DContext()
    {
        var device = Device.Instance();
        var ic = device == null ? null : device->ImmediateContext;
        return ic == null ? 0 : (nint)ic->D3D11DeviceContext_2;
    }

    private void RenderViewDetour(Manager* manager, byte enabled, uint view)
    {
        renderViewHook.OriginalDisposeSafe(manager, enabled, view);
        if (disposed)
            return;
        try
        {
            RecordMainView(view);
        }
        catch (Exception e)
        {
            NativeGuard.Fault("render hook", nameof(RenderViewDetour), e);
        }
    }

    private void RecordMainView(uint view)
    {
        if (view != KernelOffsets.MainView || MainViewRecorders == null)
            return;
        var tls = ThreadLocals.ThreadLocalInstance();
        if (tls == null || !tls->IsInitialized || tls->GraphicsKernelContext == null)
            return;
        var ctx = tls->GraphicsKernelContext;
        if (*((byte*)ctx + KernelOffsets.ContextSubViewLock) != 0)
            return;
        lastRecordTick = Environment.TickCount64;
        var oldView = ctx->ViewIndex;
        var oldKey = ctx->SortKey;
        try
        {
            ctx->ViewIndex = KernelOffsets.MainView;
            foreach (var recorder in Delegate.EnumerateInvocationList(MainViewRecorders))
            {
                try
                {
                    recorder((nint)ctx);
                }
                catch (Exception e)
                {
                    MainViewRecorders -= recorder;
                    log.Error(e, $"render recorder {recorder.Method.DeclaringType?.Name}.{recorder.Method.Name} failed; removed");
                }
            }
        }
        finally
        {
            ctx->ViewIndex = oldView;
            ctx->SortKey = oldKey;
        }
    }

    public void Dispose()
    {
        disposed = true;
        MainViewRecorders = null;
        renderViewHook.Dispose();
        // Commands already recorded point at callbacks in this assembly. They run at most two frames later (recorded in
        // N, executed by the render thread during N+1), so wait that out before the assembly unloads.
        var since = Environment.TickCount64 - lastRecordTick;
        if (lastRecordTick != 0 && since < 500)
            Thread.Sleep((int)(500 - since));
    }
}
