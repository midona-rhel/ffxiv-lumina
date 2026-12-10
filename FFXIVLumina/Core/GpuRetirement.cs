using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading;
using FFXIVLumina.Native;

namespace FFXIVLumina.Core;

/// <summary>Frees D3D objects only after the render thread can no longer use them.</summary>
/// <remarks>
/// <list type="bullet">
/// <item>Render work recorded in one frame runs during the next, so an object a feature drops may still be in use.</item>
/// <item>Objects wait here for a few frames and at least half a second, then are released.</item>
/// <item>A block is native memory holding object pointers. The memory is freed with the objects.</item>
/// <item>The feature manager keeps one of these for all features (Feature.Retire).</item>
/// </list>
/// </remarks>
internal sealed unsafe class GpuRetirement
{
    private const int GraceFrames = 4;
    private const long GraceMilliseconds = 500;
    private readonly record struct Block(nint Address, int Count, int Offset, long Frame, long Tick, Action<nint>? Free = null);
    private readonly List<Block> blocks = new();

    public int Count => blocks.Count;

    public void Add<T>(ref T* address, int count, long frame) where T : unmanaged
    {
        Add((nint)address, count, frame);
        address = null;
    }

    public void Add(nint address, int count, long frame, int offset = 0)
    {
        if (address != 0)
            blocks.Add(new(address, count, offset, frame, Environment.TickCount64));
    }

    /// <summary>Adds native memory that <paramref name="free"/> releases once its wait is over, for objects that need more
    /// than COM releases (a fence to wait on, a non-COM context to destroy).</summary>
    public void Add(nint address, Action<nint> free, long frame)
    {
        if (address != 0)
            blocks.Add(new(address, 0, 0, frame, Environment.TickCount64, free));
    }

    /// <summary>Adds a single object. It is released once its wait is over.</summary>
    public void AddObject(nint com, long frame)
    {
        if (com != 0)
            blocks.Add(new(com, -1, 0, frame, Environment.TickCount64));
    }

    public void Collect(long frame)
    {
        var now = Environment.TickCount64;
        for (int i = blocks.Count - 1; i >= 0; i--)
        {
            var block = blocks[i];
            if (frame - block.Frame < GraceFrames || now - block.Tick < GraceMilliseconds)
                continue;
            Release(block);
            blocks.RemoveAt(i);
        }
    }

    public void Drain(long lastRecordTick)
    {
        long remaining = GraceMilliseconds - (Environment.TickCount64 - lastRecordTick);
        if (lastRecordTick != 0 && remaining > 0)
            Thread.Sleep((int)remaining);
        foreach (var block in blocks)
            Release(block);
        blocks.Clear();
    }

    /// <summary>At unload: waits once for the newest object's wait to end, then releases everything.</summary>
    public void Drain()
    {
        long newest = 0;
        foreach (var block in blocks)
            newest = Math.Max(newest, block.Tick);
        Drain(newest);
    }

    private static void Release(Block block)
    {
        if (block.Free != null)
            block.Free(block.Address);
        else if (block.Count < 0)
            D3DCompiler.Release(block.Address);
        else
            ReleaseBlock(block.Address, block.Count, block.Offset);
    }

    public static void ReleaseBlock(nint address, int count, int offset = 0)
    {
        var objects = (nint*)(address + offset);
        for (int i = 0; i < count; i++)
            D3DCompiler.Release(objects[i]);
        NativeMemory.Free((void*)address);
    }

    /// <summary>How many object pointers a block of type <typeparamref name="T"/> holds after <paramref name="offset"/> bytes.</summary>
    public static int Objects<T>(int offset = 0) where T : unmanaged => (sizeof(T) - offset) / sizeof(nint);
}
