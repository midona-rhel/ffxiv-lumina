using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;

namespace FFXIVLumina.Features.SSGI;

/// <summary>
/// Lumina's screen-space global illumination (SSGI/ssgi.hlsl): one bounce of this frame's direct diffuse light from
/// what is on screen, traced at half resolution with a visibility-bitmask horizon search, blurred, upsampled and added
/// into the game's LightDiffuse just before C/3/0x5D0, so the stage-6 composites multiply it by albedo like the game's own
/// light (the reasoning and citations are at the top of the shader). It adds indirect light only: the game's own ambient
/// occlusion (its option, its pass, RTM+0x5F0) is left exactly as the game has it.
/// Four type-0xE callbacks on the render thread, one per pass so the GPU profiler can time each: compute prep, trace,
/// blur H + V, then a full-screen PS with additive blend into LightDiffuse's RTV. They are pushed in that order and stop
/// at the first that cannot be pushed, so the apply never reads a texture this frame did not write. Its D3D objects are
/// Lumina's own; they are re-created when the targets' allocated size changes, and anything a recorded callback may still
/// use is released only after those callbacks have run.
/// </summary>
internal sealed unsafe class SsgiFeature : Feature
{
    private const string ShaderFile = "SSGI/ssgi.hlsl";

    // C/3/0x5C0..0x5D4: after the last local light (plane, order 0x442) and before the SSS blur (0x5DC); free in this
    // build. One key per pass, two apart, so each pass has its own profiler range
    // (key − 1 .. key + 1; GpuProfiler's "C/3 Lumina SSGI pass" spans them all).
    private const uint PrepKey = 0xC30005C4, TraceKey = 0xC30005C8, BlurKey = 0xC30005CC, ApplyKey = 0xC30005D0;
    // cbuffer LuminaParams (the float tunables, Core/ParamBuffer.cs) bound for CS and PS around all four.
    private const uint ParamsBindKey = 0xC30005C0, ParamsUnbindKey = 0xC30005D4;
    private const int PassPrep = 0, PassTrace = 1, PassBlur = 2, PassApply = 3;

    // RenderTargetManager. Opaque LightDiffuse is +0x58;
    // +0xD0 is the semitransparent pass-1 LightDiffuse (T size), not what the composites of stage 6 read.
    // RTM+0x88: the opaque depth copy made at C/2/0xFFFFFF, reverse-Z, SRV R24_UNORM_X8.

    // Kernel::Texture: engine format at +0x58, SRV +0x70, RTV array +0x80 (8-byte stride).

    // Recorded in frame N, executed by the render thread during N+1 (RenderHook.Dispose): released objects wait longer.

    /// <summary>Shaders and states, in native memory: the render thread reads it through <see cref="Arg"/>.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Pipeline
    {
        public nint Prep, Trace, BlurH, BlurV, Vs, Ps, BlendAdd, BlendReplace, DepthOff, Rasterizer, Constants;
    }

    /// <summary>The half-resolution textures (texture, SRV, UAV each), sized from the allocated full size:
    /// radiance R11G11B10F, view depth R32F, view normal RGBA8, GI + visibility and blur scratch RGBA16F.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Targets
    {
        public uint Width, Height;
        public nint Radiance, RadianceSrv, RadianceUav;
        public nint Depth, DepthSrv, DepthUav;
        public nint Normal, NormalSrv, NormalUav;
        public nint Gi, GiSrv, GiUav;
        public nint Scratch, ScratchSrv, ScratchUav;
    }

    /// <summary>cbuffer SsgiFrame (112 bytes).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Constants
    {
        public Vector4 View0, View1, View2, Proj, Unproj;
        public uint Width, Height, HalfWidth, HalfHeight;
        public Vector4 DepthTerms;
    }

    /// <summary>The callback's user data: everything is captured while recording (the main thread is a frame ahead of
    /// the render thread). Kernel::Texture pointers are stable; their D3D views are read in the callback, because a
    /// resize re-creates them inside the same Texture. One per pass (Pass).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Arg
    {
        public Pipeline* Pipeline;
        public Targets* Targets;
        public KernelTexture* G0, G1, G2, G4, LightDiffuse, DepthCopy;
        public int Pass;
        public int Replace;
        public Constants Constants;
    }


    private ShaderProgram<Pipeline> program = null!;
    private Targets* targets;
    private string state = "";
    private (uint, uint, int) stateShown;
    private int debugMode;

    protected override void Setup()
    {
        program = AddShaders<Pipeline>(ShaderFile, Build);
        // Everything the game runs at C/3/0 (velocity, depth-history copy, its AO pass, DownScaleDepthNormalZ) sits
        // between the end of stage 2 and order 1; the profiler's own C/3/0 timestamps sort after it.
        Host.Profiler.Add(null, "C/3/0 velocity + game AO", 0xC2FFFFFF, 0xC3000001);
        Host.Profiler.Add("ssgi", "C/3 Lumina SSGI prep", PrepKey - 1, PrepKey + 1);
        Host.Profiler.Add("ssgi", "C/3 Lumina SSGI trace", TraceKey - 1, TraceKey + 1);
        Host.Profiler.Add("ssgi", "C/3 Lumina SSGI blur", BlurKey - 1, BlurKey + 1);
        Host.Profiler.Add("ssgi", "C/3 Lumina SSGI apply", ApplyKey - 1, ApplyKey + 1);
    }

    public override string Id => "ssgi";
    public override string Title => "SSGI";
    public override string Summary => "Adds light bounced off nearby surfaces.";

    public override string Status
    {
        get
        {
            if (!Enabled)
                return "off";
            if (program.Current == null && program.Error != null)
                return $"on; shaders failed: {program.Error}";
            var text = $"on; {(program.Current == null ? "compiling the shaders" : state)}";
            return program.Error == null ? text : $"{text}; last recompile failed (old shaders kept): {program.Error}";
        }
    }

    public override object? DebugState => new
    {
        state,
        compileError = program.Error,
        debugMode,
        pipeline = program.Current != null,
        halfTargets = targets == null ? null : $"{targets->Width}×{targets->Height}",
        keys = $"0x{PrepKey:X8}..0x{ApplyKey:X8}",
    };

    protected override string? OnEnable()
    {
        state = "waiting for the first frame";
        stateShown = default;
        ReadDebugMode();
        return null;
    }

    protected override void OnDisable() => Retire(ref targets, offset: 8);

    public override void ShadersChanged() => ReadDebugMode();

    public override void Record(nint context)
    {
        var pipeline = program.Current;
        if (pipeline == null)
            return;
        var rtm = (byte*)RenderTargetManager.Instance();
        if (rtm == null)
        {
            state = "waiting for the render targets";
            return;
        }
        var g0 = *(KernelTexture**)(rtm + KernelOffsets.RenderTargets.G0);
        var g1 = *(KernelTexture**)(rtm + KernelOffsets.RenderTargets.G1);
        var g2 = *(KernelTexture**)(rtm + KernelOffsets.RenderTargets.G2);
        var g4 = *(KernelTexture**)(rtm + KernelOffsets.RenderTargets.G4);
        var diffuse = *(KernelTexture**)(rtm + KernelOffsets.RenderTargets.Diffuse);
        var depth = *(KernelTexture**)(rtm + KernelOffsets.RenderTargets.DepthCopy);
        if (!Ready(g0) || !Ready(g1) || !Ready(g2) || !Ready(g4) || !Ready(diffuse) || !Ready(depth)
            || *(nint*)((byte*)diffuse + KernelOffsets.Texture.Rtvs) == 0)
        {
            state = "waiting for the render targets";
            return;
        }
        // The layout the notes describe; anything else means this build differs, and nothing is drawn.
        var diffuseFormat = *(uint*)((byte*)diffuse + KernelOffsets.Texture.Format);
        var depthFormat = *(uint*)((byte*)depth + KernelOffsets.Texture.Format);
        if (diffuseFormat != KernelOffsets.Texture.R11G11B10Float || depthFormat != KernelOffsets.Texture.D24S8)
        {
            state = $"RTM+0x58 format 0x{diffuseFormat:X} / +0x88 format 0x{depthFormat:X}, expected " +
                    $"0x{KernelOffsets.Texture.R11G11B10Float:X} / 0x{KernelOffsets.Texture.D24S8:X}: not drawing";
            return;
        }
        uint allocW = diffuse->AllocatedWidth, allocH = diffuse->AllocatedHeight;
        if (allocW == 0 || allocH == 0 || depth->AllocatedWidth != allocW || depth->AllocatedHeight != allocH
            || g0->AllocatedWidth != allocW || g0->AllocatedHeight != allocH)
        {
            state = "targets of different sizes (resizing?)";
            return;
        }
        // Render size under dynamic resolution; targets are allocated at display size.
        uint w = *(uint*)(rtm + KernelOffsets.RenderTargets.RenderSize), h = *(uint*)(rtm + KernelOffsets.RenderTargets.RenderSize + 4);
        if (w == 0 || h == 0 || w > allocW || h > allocH)
            (w, h) = (Math.Min(diffuse->ActualWidth, allocW), Math.Min(diffuse->ActualHeight, allocH));
        if (w == 0 || h == 0)
            return;

        var manager3d = Manager.Instance();
        var camera = manager3d == null ? null : manager3d->MainCamera;
        if (camera == null || camera->IsOrtho)
        {
            state = "no perspective main camera";
            return;
        }

        uint halfAllocW = (allocW + 1) / 2, halfAllocH = (allocH + 1) / 2;
        if (targets == null || targets->Width != halfAllocW || targets->Height != halfAllocH)
        {
            Retire(ref targets, offset: 8);
            try
            {
                targets = CreateTargets(halfAllocW, halfAllocH);
            }
            catch (Exception e)
            {
                state = $"could not create the half-resolution targets: {e.Message}";
                return;
            }
        }

        // Engine matrices are row-vector (v' = v·M): HLSL row i of world→view is column i.
        var view = (float*)&camera->ViewMatrix;
        var proj = (float*)&camera->ProjectionMatrix2; // +0x50: this frame's (jittered) projection
        float m11 = proj[0], m22 = proj[5], m31 = proj[8], m32 = proj[9];
        // view x = (ndc.x + M31)·d / M11 (clip.w = d); half-res texel h is full-res pixel centre 2h + 0.5, so
        // ndc.x = h·4/W + 1/W − 1 and ndc.y = 1 − 1/H − h·4/H (ssgi.hlsl HalfViewPosition).
        var unproj = new Vector4(4f / (w * m11), -4f / (h * m22), (1f / w - 1f + m31) / m11, (1f - 1f / h + m32) / m22);
        // M33, M34, M43, M44: the view depth from the reverse-Z depth copy (ssgi.hlsl ViewDepth)
        var depthTerms = new Vector4(proj[10], proj[11], proj[14], proj[15]);
        if (proj[11] == 0 || !float.IsFinite(depthTerms.X + depthTerms.Y + depthTerms.Z + depthTerms.W))
        {
            state = "projection without a perspective divide";
            return;
        }
        var arg = new Arg
        {
            Pipeline = pipeline,
            Targets = targets,
            G0 = g0, G1 = g1, G2 = g2, G4 = g4, LightDiffuse = diffuse, DepthCopy = depth,
            Replace = debugMode != 0 ? 1 : 0,
            Constants = new Constants
            {
                View0 = new Vector4(view[0], view[4], view[8], 0),
                View1 = new Vector4(view[1], view[5], view[9], 0),
                View2 = new Vector4(view[2], view[6], view[10], 0),
                Proj = new Vector4(m11, m22, m31, m32),
                Unproj = unproj,
                Width = w, Height = h, HalfWidth = (w + 1) / 2, HalfHeight = (h + 1) / 2,
                DepthTerms = depthTerms,
            },
        };
        var bound = Host.Params.PushBind(context, ParamsBindKey) & Host.Params.PushBindCompute(context, ParamsBindKey);
        // in pass order, stopping at the first that fails: a later pass never runs on inputs this frame did not write
        var pushed = bound;
        arg.Pass = PassPrep;
        pushed = pushed && RenderHook.PushCallback(context, PrepKey, &Run, arg);
        arg.Pass = PassTrace;
        pushed = pushed && RenderHook.PushCallback(context, TraceKey, &Run, arg);
        arg.Pass = PassBlur;
        pushed = pushed && RenderHook.PushCallback(context, BlurKey, &Run, arg);
        arg.Pass = PassApply;
        pushed = pushed && RenderHook.PushCallback(context, ApplyKey, &Run, arg);
        Host.Params.PushUnbind(context, ParamsUnbindKey);
        Host.Params.PushUnbindCompute(context, ParamsUnbindKey);
        if (!bound)
        {
            state = "could not bind the tunables buffer (LuminaParams)";
            return;
        }
        if (!pushed)
        {
            state = "command memory full";
            return;
        }
        var shown = (w, h, debugMode);
        if (shown != stateShown) // no string per frame
        {
            stateShown = shown;
            state = $"{w}×{h}, traced at {arg.Constants.HalfWidth}×{arg.Constants.HalfHeight}" +
                    (debugMode != 0 ? $", debug view {debugMode}" : "");
        }
    }

    private static bool Ready(KernelTexture* t) => t != null && *(nint*)((byte*)t + KernelOffsets.Texture.Srv) != 0;

    // ---- render thread ----

    [UnmanagedCallersOnly]
    private static void Run(void* argument)
    {
        try
        {
            RunBody(argument);
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("ssgi", nameof(Run), e);
        }
    }

    private static void RunBody(void* argument)
    {
        var a = (Arg*)argument;
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        var p = a->Pipeline;
        var t = a->Targets;
        nint g0 = Srv(a->G0), g1 = Srv(a->G1), g2 = Srv(a->G2), g4 = Srv(a->G4);
        nint diffuse = Srv(a->LightDiffuse), depth = Srv(a->DepthCopy);
        var rtvs = *(nint**)((byte*)a->LightDiffuse + KernelOffsets.Texture.Rtvs);
        var diffuseRtv = rtvs == null ? 0 : rtvs[0];
        if (g0 == 0 || g1 == 0 || g2 == 0 || g4 == 0 || diffuse == 0 || depth == 0 || diffuseRtv == 0)
            return;

        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            uint gx = (a->Constants.HalfWidth + 7) / 8, gy = (a->Constants.HalfHeight + 7) / 8;
            var srv = stackalloc nint[6];
            var uav = stackalloc nint[3];
            if (a->Pass != PassApply)
            {
                // The last light leaves LightDiffuse bound as a render target; D3D would null it as a CS input.
                D3D11State.SetRenderTarget(ctx, 0);
                D3D11State.CsSetConstantBuffer(ctx, p->Constants);
            }
            switch (a->Pass)
            {
                case PassPrep:
                    // the constants are the same for all four passes of a frame: uploaded once, here
                    D3D11.UpdateSubresource(ctx, p->Constants, &a->Constants);
                    srv[0] = g0; srv[1] = g1; srv[2] = g2; srv[3] = g4; srv[4] = diffuse; srv[5] = depth;
                    uav[0] = t->RadianceUav; uav[1] = t->DepthUav; uav[2] = t->NormalUav;
                    Dispatch(ctx, p->Prep, srv, uav, gx, gy);
                    break;
                case PassTrace:
                    srv[0] = t->RadianceSrv; srv[1] = t->DepthSrv; srv[2] = t->NormalSrv;
                    uav[0] = t->GiUav;
                    Dispatch(ctx, p->Trace, srv, uav, gx, gy);
                    break;
                case PassBlur:
                    srv[0] = t->GiSrv; srv[1] = t->DepthSrv; srv[2] = t->NormalSrv;
                    uav[0] = t->ScratchUav;
                    Dispatch(ctx, p->BlurH, srv, uav, gx, gy);
                    srv[0] = t->ScratchSrv;
                    uav[0] = t->GiUav;
                    Dispatch(ctx, p->BlurV, srv, uav, gx, gy);
                    break;
                default:
                    D3D11State.SetRenderTarget(ctx, diffuseRtv);
                    D3D11State.SetGraphicsShaders(ctx, p->Vs, p->Ps);
                    D3D11State.PsSetConstantBuffer(ctx, p->Constants);
                    srv[0] = t->GiSrv; srv[1] = t->DepthSrv; srv[2] = t->NormalSrv; srv[3] = depth; srv[4] = g0;
                    D3D11State.PsSetShaderResources(ctx, 5, srv);
                    var viewport = new D3D11.Viewport
                    {
                        Width = a->Constants.Width, Height = a->Constants.Height, MaxDepth = 1,
                    };
                    D3D11State.SetDrawState(ctx, p->Rasterizer, a->Replace != 0 ? p->BlendReplace : p->BlendAdd,
                                            p->DepthOff, viewport);
                    D3D11.Draw(ctx, 3, 0);
                    break;
            }
            if (a->Pass != PassApply)
            {
                // our UAVs off before anything reads those textures (Restore puts the game's CS bindings back too)
                var none = stackalloc nint[6];
                D3D11State.CsSetShaderResources(ctx, 6, none);
                D3D11State.CsSetUnorderedAccessViews(ctx, 3, none);
            }
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);
        }
    }

    private static nint Srv(KernelTexture* t) => t == null ? 0 : *(nint*)((byte*)t + KernelOffsets.Texture.Srv);

    /// <summary>Inputs off first (a texture written in the previous dispatch is an input now), then outputs, inputs,
    /// shader, dispatch.</summary>
    private static void Dispatch(nint ctx, nint shader, nint* srv, nint* uav, uint gx, uint gy)
    {
        var none = stackalloc nint[6];
        D3D11State.CsSetShaderResources(ctx, 6, none);
        D3D11State.CsSetUnorderedAccessViews(ctx, 3, uav);
        D3D11State.CsSetShaderResources(ctx, 6, srv);
        D3D11State.CsSetShader(ctx, shader);
        D3D11.Dispatch(ctx, gx, gy, 1);
    }

    // ---- creating ----

    // worker thread (ShaderProgram): touches no feature or manager state
    private static void Build(ShaderBuilder s, Pipeline* p)
    {
        p->Prep = s.Compute("CSPrep", ("SSGI_PASS", "1"));
        p->Trace = s.Compute("CSTrace", ("SSGI_PASS", "2"));
        p->BlurH = s.Compute("CSBlur", ("SSGI_PASS", "3"));
        p->BlurV = s.Compute("CSBlur", ("SSGI_PASS", "4"));
        p->Vs = s.Vertex("VSApply", ("SSGI_PASS", "5"));
        p->Ps = s.Pixel("PSApply", ("SSGI_PASS", "5"));
        var blend = new D3D11.BlendDesc
        {
            Rt0 = new D3D11.RenderTargetBlendDesc
            {
                BlendEnable = 1, SrcBlend = D3D11.BlendOne, DestBlend = D3D11.BlendOne, BlendOp = D3D11.BlendOpAdd,
                SrcBlendAlpha = D3D11.BlendOne, DestBlendAlpha = D3D11.BlendOne, BlendOpAlpha = D3D11.BlendOpAdd,
                WriteMask = 0xF,
            },
        };
        p->BlendAdd = s.Blend(blend);
        blend.Rt0.BlendEnable = 0;
        blend.Rt0.DestBlend = blend.Rt0.DestBlendAlpha = D3D11.BlendZero;
        p->BlendReplace = s.Blend(blend);
        p->DepthOff = s.DepthStencil(new D3D11.DepthStencilDesc
        {
            DepthFunc = 8, StencilReadMask = 0xFF, StencilWriteMask = 0xFF, // ALWAYS; stencil off
            FrontFail = 1, FrontDepthFail = 1, FrontPass = 1, FrontFunc = 8, // KEEP, ALWAYS
            BackFail = 1, BackDepthFail = 1, BackPass = 1, BackFunc = 8,
        });
        p->Rasterizer = s.Rasterizer(new D3D11.RasterizerDesc { FillMode = 3, CullMode = 1, DepthClipEnable = 1 }); // SOLID, NONE
        p->Constants = s.ConstantBuffer((uint)sizeof(Constants));
    }

    private static Targets* CreateTargets(uint width, uint height)
    {
        var t = (Targets*)NativeMemory.AllocZeroed((nuint)sizeof(Targets));
        t->Width = width;
        t->Height = height;
        try
        {
            (t->Radiance, t->RadianceSrv, t->RadianceUav) = Gpu.Texture(width, height, D3D11.FormatR11G11B10Float);
            (t->Depth, t->DepthSrv, t->DepthUav) = Gpu.Texture(width, height, D3D11.FormatR32Float);
            (t->Normal, t->NormalSrv, t->NormalUav) = Gpu.Texture(width, height, D3D11.FormatR8G8B8A8Unorm);
            (t->Gi, t->GiSrv, t->GiUav) = Gpu.Texture(width, height, D3D11.FormatR16G16B16A16Float);
            (t->Scratch, t->ScratchSrv, t->ScratchUav) = Gpu.Texture(width, height, D3D11.FormatR16G16B16A16Float);
            return t;
        }
        catch
        {
            GpuRetirement.ReleaseBlock((nint)t, GpuRetirement.Objects<Targets>(8), offset: 8);
            throw;
        }
    }

    private void ReadDebugMode()
    {
        var t = Host.Tunables(this).FirstOrDefault(x => x.Name == "SSGI_DEBUG");
        debugMode = t == null ? 0 : (int)MathF.Round(Host.Value(this, t));
    }
}
