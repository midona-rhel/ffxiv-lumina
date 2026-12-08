using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading;
using FFXIVLumina.Native;

namespace FFXIVLumina.Core;

/// <summary>
/// Holds D3D objects until the render callbacks recorded before they were retired have run, then releases them. A
/// block is native memory holding COM pointers (from <paramref name="offset"/> on) and is freed with them; a single
/// object is just released. The feature manager keeps one for every feature (Feature.Retire).
/// </summary>
internal sealed unsafe class GpuRetirement
{
    private const int GraceFrames = 4;
    private const long GraceMilliseconds = 500;
    private readonly record struct Block(nint Address, int Count, int Offset, long Frame, long Tick);
    private readonly List<Block> blocks = new();

    public int Count => blocks.Count;

    public void Add(nint address, int count, long frame, int offset = 0)
    {
        if (address != 0)
            blocks.Add(new(address, count, offset, frame, Environment.TickCount64));
    }

    /// <summary>One COM reference, released once the grace period is over.</summary>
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

    /// <summary>At unload: waits once until the newest retired object is past its grace period, then releases all.</summary>
    public void Drain()
    {
        long newest = 0;
        foreach (var block in blocks)
            newest = Math.Max(newest, block.Tick);
        Drain(newest);
    }

    private static void Release(Block block)
    {
        if (block.Count < 0)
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

    /// <summary>Count of the COM pointers in a block struct <typeparamref name="T"/> from <paramref name="offset"/> on.</summary>
    public static int Objects<T>(int offset = 0) where T : unmanaged => (sizeof(T) - offset) / sizeof(nint);
}
