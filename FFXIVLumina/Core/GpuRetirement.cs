using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading;
using FFXIVLumina.Native;

namespace FFXIVLumina.Core;

/// <summary>Holds native resource blocks while queued render callbacks can still reference them.</summary>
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

    public void Collect(long frame)
    {
        var now = Environment.TickCount64;
        for (int i = blocks.Count - 1; i >= 0; i--)
        {
            var block = blocks[i];
            if (frame - block.Frame < GraceFrames || now - block.Tick < GraceMilliseconds)
                continue;
            ReleaseBlock(block.Address, block.Count, block.Offset);
            blocks.RemoveAt(i);
        }
    }

    public void Drain(long lastRecordTick)
    {
        long remaining = GraceMilliseconds - (Environment.TickCount64 - lastRecordTick);
        if (lastRecordTick != 0 && remaining > 0)
            Thread.Sleep((int)remaining);
        foreach (var block in blocks)
            ReleaseBlock(block.Address, block.Count, block.Offset);
        blocks.Clear();
    }

    public static void ReleaseBlock(nint address, int count, int offset = 0)
    {
        var objects = (nint*)(address + offset);
        for (int i = 0; i < count; i++)
            D3DCompiler.Release(objects[i]);
        NativeMemory.Free((void*)address);
    }
}
