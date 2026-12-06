using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;

namespace FFXIVLumina.Features.Water;

/// <summary>
/// Lumina's depth pyramid for the reflection march (Water/Reflections/hiz.hlsl): R32F, k = 1/w of the opaque scene, mip L
/// holding the closest k of 2^(L+1) pixels (mip 0 = half resolution; the march reads full resolution from the position
/// buffer itself), 8 mips. Built by one type-0xE callback at stage 9 order
/// 0x40300 (after the game's scene-colour copy and its own reflections at 0x40000..0x40004; the water reflection chain
/// it may skip is 0x40005..0x403E8), bound to the water PS at t<see cref="TextureSlots.SsrHiZ"/> from 0x403ED to the
/// end of stage 9.
/// Measured cost: the perf range "C/9 Lumina Hi-Z build".
/// </summary>
internal sealed unsafe class HiZPass : IDisposable
{
    public const int Levels = 8;   // mip 0 = half resolution (march levels 1..8; level 0 is the position buffer)
    public const uint BuildKey = 0xC9040300;
    private const uint BindKey = 0xC90403ED;     // after the Water feature's binds (0x403EC), before the surface (0x4070A)
    private const uint UnbindKey = 0xC9FFFFFF;

    private const string ShaderFile = "Water/Reflections/hiz.hlsl";
    private const int RtmViewPosition = 0x110, RtmRenderSize = 0x428, TextureSrv = 0x70;
    private const long RetireMilliseconds = 500;

    [StructLayout(LayoutKind.Sequential)]
    private struct Pipeline
    {
        public nint Level0, Down, Constants;
    }

    /// <summary>The pyramid: texture, SRV of all mips, SRV and UAV per mip.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Targets
    {
        public uint Width, Height;
        public nint Texture, Srv;
        public fixed long LevelSrv[Levels];
        public fixed long LevelUav[Levels];
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct LevelConstants
    {
        public uint DstW, DstH, SrcW, SrcH;
        public Vector4 ClipW;
        public uint RenderW, RenderH, Pad0, Pad1;
    }

    private struct BuildArg
    {
        public Pipeline* Pipeline;
        public Targets* Targets;
        public KernelTexture* Position;
        public Vector4 ClipW;
        public uint RenderW, RenderH, FullW, FullH;
    }

    private struct BindArg
    {
        public Targets* Targets;   // null: unbind
    }

    private readonly FeatureManager manager;
    private readonly List<(nint Block, bool IsTargets, long Tick)> retired = new();
    private readonly PipelineBuild build = new();   // compiles and creates on a worker (Core/PipelineBuild.cs)
    private Pipeline* pipeline;
    private Targets* targets;
    private long lastRecordTick;

    public HiZPass(FeatureManager manager) => this.manager = manager;

    public string State { get; private set; } = "not built";

    private static nint Srv(Targets* t) => t == null ? 0 : t->Srv;

    /// <summary>Starts the build on a worker; nothing is drawn until Update takes it.</summary>
    public string? Start()
    {
        if (pipeline != null || build.Pending)
            return null;
        try
        {
            var path = manager.ShaderPath(ShaderFile);
            var source = ShaderSource.Load(path, manager.Values);
            var defines = new List<(string Name, string Value)>(manager.Defines);
            var device = Device3D();
            build.Start(device, () => (nint)Build(device, source, path, defines), b => Release(b, false));
            State = "compiling the shaders";
            return null;
        }
        catch (Exception e)
        {
            State = $"could not build: {e.Message}";
            return State;
        }
    }

    public void Stop()
    {
        build.Cancel();
        RetirePipeline();
        RetireTargets();
        State = "off";
    }

    /// <summary>Every frame (main thread): releases what recorded callbacks can no longer use.</summary>
    public void Update()
    {
        if (build.TryTake(out var built, out var error))
        {
            if (error != null)
                State = $"could not build: {error}";
            else
            {
                RetirePipeline();
                pipeline = (Pipeline*)built;
                State = "waiting for the first frame";
            }
        }
        var now = Environment.TickCount64;
        for (var i = retired.Count - 1; i >= 0; i--)
        {
            if (now - retired[i].Tick < RetireMilliseconds)
                continue;
            Release(retired[i].Block, retired[i].IsTargets);
            retired.RemoveAt(i);
        }
    }

    public void Record(nint context)
    {
        if (pipeline == null)
            return;
        var rtm = (byte*)RenderTargetManager.Instance();
        var position = rtm == null ? null : *(KernelTexture**)(rtm + RtmViewPosition);
        if (position == null || *(nint*)((byte*)position + TextureSrv) == 0)
        {
            State = "waiting for the view-position target";
            return;
        }
        var camera = Manager.Instance() == null ? null : Manager.Instance()->MainCamera;
        if (camera == null)
            return;
        uint w = position->AllocatedWidth, h = position->AllocatedHeight;
        if (w == 0 || h == 0)
            return;
        uint hw = (w + 1) / 2, hh = (h + 1) / 2;
        if (targets == null || targets->Width != hw || targets->Height != hh)
        {
            RetireTargets();
            try
            {
                targets = CreateTargets(hw, hh);
                State = $"{hw}×{hh} pyramid (from {w}×{h}), {Levels} mips";
            }
            catch (Exception e)
            {
                State = $"could not create the pyramid: {e.Message}";
                return;
            }
        }
        // render size under a render scale < 1; the targets are allocated at display size
        uint rw = *(uint*)(rtm + RtmRenderSize), rh = *(uint*)(rtm + RtmRenderSize + 4);
        if (rw == 0 || rh == 0 || rw > w || rh > h)
            (rw, rh) = (w, h);
        // clip w row of the projection (row-vector matrix: column 3); the same row as g_CameraParameter[21]
        var proj = (float*)&camera->ProjectionMatrix2;
        var arg = new BuildArg
        {
            Pipeline = pipeline, Targets = targets, Position = position,
            ClipW = new Vector4(proj[3], proj[7], proj[11], proj[15]),
            RenderW = rw, RenderH = rh, FullW = w, FullH = h,
        };
        if (!RenderHook.PushCallback(context, BuildKey, &OnBuild, arg))
            return;
        RenderHook.PushCallback(context, BindKey, &OnBind, new BindArg { Targets = targets });
        RenderHook.PushCallback(context, UnbindKey, &OnBind, new BindArg());
        lastRecordTick = Environment.TickCount64;
    }

    // ---- render thread ----

    [UnmanagedCallersOnly]
    private static void OnBuild(void* argument)
    {
        try
        {
            OnBuildBody(argument);
        }
        catch (Exception e)
        {
            WaterGuard.Fault("hiz OnBuild", e);
        }
    }

    private static void OnBuildBody(void* argument)
    {
        var a = (BuildArg*)argument;
        var ctx = RenderHook.D3DContext();
        var position = *(nint*)((byte*)a->Position + TextureSrv);
        if (ctx == 0 || position == 0)
            return;
        var t = a->Targets;
        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            D3D11State.SetRenderTarget(ctx, 0);   // the scene colour is bound as a target at this point
            D3D11State.CsSetConstantBuffer(ctx, a->Pipeline->Constants);
            uint srcW = a->FullW, srcH = a->FullH;
            for (var level = 0; level < Levels; level++)
            {
                uint dstW = Math.Max(1u, t->Width >> level), dstH = Math.Max(1u, t->Height >> level);
                var c = new LevelConstants
                {
                    DstW = dstW, DstH = dstH, SrcW = srcW, SrcH = srcH, ClipW = a->ClipW,
                    RenderW = a->RenderW, RenderH = a->RenderH,
                };
                D3D11.UpdateSubresource(ctx, a->Pipeline->Constants, &c);
                D3D11Views.CsSetShaderResource(ctx, 0, 0);
                D3D11Views.CsSetShaderResource(ctx, 1, 0);
                D3D11Views.CsSetUnorderedAccessView(ctx, 0, (nint)t->LevelUav[level]);
                if (level == 0)
                    D3D11Views.CsSetShaderResource(ctx, 0, position);
                else
                    D3D11Views.CsSetShaderResource(ctx, 1, (nint)t->LevelSrv[level - 1]);
                D3D11State.CsSetShader(ctx, level == 0 ? a->Pipeline->Level0 : a->Pipeline->Down);
                D3D11.Dispatch(ctx, (dstW + 7) / 8, (dstH + 7) / 8, 1);
                srcW = dstW;
                srcH = dstH;
            }
            D3D11Views.CsSetUnorderedAccessView(ctx, 0, 0);
            D3D11Views.CsSetShaderResource(ctx, 1, 0);
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);
        }
    }

    [UnmanagedCallersOnly]
    private static void OnBind(void* argument)
    {
        try
        {
            OnBindBody(argument);
        }
        catch (Exception e)
        {
            WaterGuard.Fault("hiz OnBind", e);
        }
    }

    private static void OnBindBody(void* argument)
    {
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        D3D11Views.PsSetShaderResource(ctx, TextureSlots.SsrHiZ, Srv(((BindArg*)argument)->Targets));
    }

    // ---- main thread: creating and releasing ----

    private static nint Device3D()
    {
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            throw new InvalidOperationException("no D3D11 device");
        return (nint)device->D3D11Forwarder;
    }

    // worker thread (PipelineBuild): touches no pass or manager state
    private static Pipeline* Build(nint device, string source, string path, List<(string Name, string Value)> defines)
    {
        var p = (Pipeline*)NativeMemory.AllocZeroed((nuint)sizeof(Pipeline));
        try
        {
            p->Level0 = Shader(device, source, path, defines, "CSLevel0");
            p->Down = Shader(device, source, path, defines, "CSDown");
            p->Constants = D3D11.CreateConstantBuffer(device, (uint)sizeof(LevelConstants), out var hr);
            if (p->Constants == 0)
                throw new InvalidOperationException($"CreateBuffer hr 0x{hr:X8}");
            return p;
        }
        catch
        {
            Release((nint)p, false);
            throw;
        }
    }

    private static nint Shader(nint device, string source, string path, List<(string Name, string Value)> defines,
                               string entry)
    {
        var code = D3DCompiler.Compile(source, path, entry, "cs_5_0", defines, out var messages)
                   ?? throw new InvalidOperationException($"{entry}: {messages}");
        var shader = D3D11.CreateShader(device, D3D11.CreateComputeShaderIndex, code, out var hr);
        return shader != 0 ? shader : throw new InvalidOperationException($"create {entry}: hr 0x{hr:X8}");
    }

    private static Targets* CreateTargets(uint width, uint height)
    {
        var device = Device3D();
        var t = (Targets*)NativeMemory.AllocZeroed((nuint)sizeof(Targets));
        t->Width = width;
        t->Height = height;
        try
        {
            t->Texture = D3D11Views.CreateTexture(device, width, height, Levels, 1, D3D11Views.FormatR32Float,
                                                  D3D11.BindShaderResource | D3D11.BindUnorderedAccess, 0, out var hr);
            if (t->Texture == 0)
                throw new InvalidOperationException($"CreateTexture2D {width}×{height}: hr 0x{hr:X8}");
            t->Srv = D3D11Views.CreateSrv(device, t->Texture, D3D11Views.FormatR32Float, D3D11Views.SrvTexture2D, 0, Levels);
            for (uint l = 0; l < Levels; l++)
            {
                t->LevelSrv[l] = D3D11Views.CreateSrv(device, t->Texture, D3D11Views.FormatR32Float, D3D11Views.SrvTexture2D, l, 1);
                t->LevelUav[l] = D3D11Views.CreateUav(device, t->Texture, D3D11Views.FormatR32Float, D3D11Views.UavTexture2D, l);
                if (t->LevelSrv[l] == 0 || t->LevelUav[l] == 0)
                    throw new InvalidOperationException($"views of level {l}");
            }
            if (t->Srv == 0)
                throw new InvalidOperationException("pyramid SRV");
            return t;
        }
        catch
        {
            Release((nint)t, true);
            throw;
        }
    }

    private void RetirePipeline()
    {
        if (pipeline != null)
            retired.Add(((nint)pipeline, false, Environment.TickCount64));
        pipeline = null;
    }

    private void RetireTargets()
    {
        if (targets != null)
            retired.Add(((nint)targets, true, Environment.TickCount64));
        targets = null;
    }

    private static void Release(nint block, bool isTargets)
    {
        if (block == 0)
            return;
        if (isTargets)
        {
            var t = (Targets*)block;
            for (var l = 0; l < Levels; l++)
            {
                D3DCompiler.Release((nint)t->LevelSrv[l]);
                D3DCompiler.Release((nint)t->LevelUav[l]);
            }
            D3DCompiler.Release(t->Srv);
            D3DCompiler.Release(t->Texture);
        }
        else
        {
            var p = (Pipeline*)block;
            D3DCompiler.Release(p->Level0);
            D3DCompiler.Release(p->Down);
            D3DCompiler.Release(p->Constants);
        }
        NativeMemory.Free((void*)block);
    }

    /// <summary>After Stop: waits until the callbacks recorded last have run, then releases everything.</summary>
    public void Dispose()
    {
        Stop();
        build.Dispose();
        var since = Environment.TickCount64 - lastRecordTick;
        if (lastRecordTick != 0 && since < RetireMilliseconds)
            Thread.Sleep((int)(RetireMilliseconds - since));
        foreach (var r in retired)
            Release(r.Block, r.IsTargets);
        retired.Clear();
    }
}
