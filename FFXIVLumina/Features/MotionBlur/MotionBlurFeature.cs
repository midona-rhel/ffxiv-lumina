using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using Dalamud.Bindings.ImGui;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.PostEffect;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Native;

namespace FFXIVLumina.Features.MotionBlur;

/// <summary>
/// Tile-based motion blur (Jimenez 2014) using the game's velocity buffer and main camera matrices.
/// Prep runs at C/3/4 right after ScreenSpaceVelocity (reading velocity RTM+0x650, depth RTM+0x88, and G3 RTM+0x38)
/// to build display-resolution tile lists and packed data; the blur and copy-back run in stage E (0xCE000000) on
/// UiComposite (RTM+0x4E0) after tone mapping and upscaling (FSR / DLSS) and before UI draws.
/// </summary>
internal sealed unsafe class MotionBlurFeature : Feature
{
    private const string ShaderFile = "MotionBlur/motionblur.hlsl";
    private const uint Tile = 40; // TILE in the shader

    private const uint PrepParamsBindKey = 0xC3000003, PrepKey = 0xC3000004, PrepParamsUnbindKey = 0xC3000005;
    // Stage E slot after the game's stage E binder (0xCE000000, recorded first) and before the UI draws (0xCE000002);
    // equal keys run in push order.
    // In HDR mode the blur is queued through HdrPostPipeline, which pushes it before bloom and the final pass.
    private const uint BlurKey = HdrPostPipeline.StageEKey;

    private const uint DxgiR16G16Float = 34;

    // Render::Camera: View, jittered projection, previous View / Projection as used by this
    // frame's g_CameraParameter. (+0x1A0 is the unjittered projection: its M31 = M32 = 0.)


    public enum BlurMode { Both, Camera, Objects }

    [StructLayout(LayoutKind.Sequential)]
    private struct Pipeline
    {
        public nint Reset, TileMax, Neighbor, Args, Pack, Blur, CopyVs, CopyPs, Constants, Sampler;
    }


    private const int TargetsHeader = 24;

    /// <summary>Display-size targets: packed (blur vector + linear depth) and output RGBA16F at display size,
    /// tile max and neighbour max RG16F per tile, indirect arguments, tile lists, and an optional copy of
    /// UiComposite when it has no shader resource view.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Targets
    {
        public uint Width, Height, TilesX, TilesY;
        public uint CopyFormat, Pad;
        public nint Packed, PackedSrv, PackedUav;
        public nint TileMax, TileMaxSrv, TileMaxUav;
        public nint NeighborMax, NeighborMaxSrv, NeighborMaxUav;
        public nint Output, OutputSrv, OutputUav;
        public nint Args, ArgsUav;
        public nint Lists, ListsSrv, ListsUav;
        public nint ColorCopy, ColorCopySrv;

        public readonly uint Capacity => TilesX * TilesY;
    }

    // offsets into the arguments buffer (motionblur.hlsl ARG_*)
    private const uint ArgPack = 0, ArgBlur = 12, ArgDraw = 24;

    /// <summary>cbuffer MotionBlurFrame (176 bytes).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Constants
    {
        public Vector4 ClipToPrev0, ClipToPrev1, ClipToPrev2, ClipToPrev3, InvProjZ, InvProjW, Jitter;
        public uint Width, Height, Mode, HdrInput;
        public uint TilesX, TilesY, Capacity, Pad2;
        public uint RenderWidth, RenderHeight, Pad3, Pad4;
        public Vector4 VelocityUnscale;
    }

    /// <summary>Owned HDR views, referenced off-screen inputs or a callback-local back buffer.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Arg
    {
        public Pipeline* Pipeline;
        public Targets* Targets;
        public HeldTexture* A, B, C; // prep: velocity, depth copy, G3; blur: A = UiComposite (RTM+0x4E0)
        public nint ImageSrv;          // blur: non-zero when reading/writing Core HdrPostPipeline's linear HDR target
        public nint ImageRtv;          // blur: RTV of HdrPostPipeline (HDR mode) or UiComposite (SDR fallback)
        public nint ImageTexture;      // recorded identity only for the swap chain
        public BackBuffer Display;
        public Constants Constants;
    }

    private ShaderProgram<Pipeline> program = null!;
    private Targets* targets;
    private string state = "";
    private (uint, uint, uint, uint, BlurMode) stateShown;
    private uint displayFormat;
    private bool displayHasSrv;
    private CachedRtv imageRtv;
    private BackBuffer backBuffer;
    private double cameraDelta;
    private Vector2 jitter, prevJitter, velocityUnscale;
    private CameraMatrix[]? lastMatrices; // formatted only when the bridge asks
    private bool gameMotionBlur;
    private Arg hdrBlur;
    private Action<nint> pushHdrBlur = null!;

    protected override void Setup()
    {
        program = AddShaders<Pipeline>(ShaderFile, Build);
        pushHdrBlur = context => PushBlur(context, hdrBlur);
        Host.Profiler.Add("motionblur", "C/3 Lumina motion blur prep", PrepKey - 2, PrepKey + 2);
        Host.Profiler.Add("motionblur", "C/E Lumina motion blur", BlurKey - 1, BlurKey);
    }

    public BlurMode Mode { get; private set; } = BlurMode.Both;

    public override string Id => "motionblur";
    public override string Title => "Motion blur";
    // Tile-based motion blur from the game's velocity buffer, applied at display resolution after upscaling and before UI.
    public override string Summary => "Blurs moving things and camera motion.";

    public override string Status
    {
        get
        {
            if (!Enabled)
                return "off";
            if (program.Current == null)
                return program.Error == null ? $"on, {Mode}; compiling the shaders" : $"on, {Mode}; shaders failed: {program.Error}";
            var text = $"on, {Mode}; {state}";
            return program.Error == null ? text : $"{text}; last recompile failed (old shaders kept): {program.Error}";
        }
    }

    public override object? DebugState => new
    {
        state,
        mode = Mode.ToString(),
        compileError = program.Error,
        pipeline = program.Current != null,
        targets = targets == null ? null : $"{targets->Width}×{targets->Height}, tiles {targets->TilesX}×{targets->TilesY}",
        image = $"RTM+0x4E0 (UiComposite, DXGI {displayFormat}, {(displayHasSrv ? "direct SRV" : "copy")})",
        // largest |ClipToPrevClip − I| entry: about the jitter shift (~1e-3) while the camera stands still
        cameraDelta = Math.Round(cameraDelta, 6),
        jitter = $"{jitter.X:0.######}, {jitter.Y:0.######}",
        prevJitter = $"{prevJitter.X:0.######}, {prevJitter.Y:0.######}",
        velocityUnscale = $"{velocityUnscale.X:0.####}, {velocityUnscale.Y:0.####}",
        gameCameraMotionBlur = gameMotionBlur,
        keys = $"0x{PrepKey:X8}, 0x{BlurKey:X8}",
        matrices = lastMatrices == null ? null : new
        {
            view = Text(lastMatrices[0]), prevView = Text(lastMatrices[1]), proj = Text(lastMatrices[2]),
            prevProj = Text(lastMatrices[3]), clipToPrev = Text(lastMatrices[4]),
        },
    };

    private static string Text(CameraMatrix m) =>
        string.Join(" | ", Enumerable.Range(0, 4).Select(r =>
            string.Join(" ", Enumerable.Range(0, 4).Select(c => m[r * 4 + c].ToString("G5", System.Globalization.CultureInfo.InvariantCulture)))));

    // ---- settings ----

    private const string ModeSetting = "mode";

    public override IReadOnlyDictionary<string, string>? Settings => new Dictionary<string, string>
    {
        [ModeSetting] = Mode.ToString(),
    };

    public override string? SetSetting(string name, string value)
    {
        if (name != ModeSetting)
            return $"{Id} has no setting {name}";
        if (!Enum.TryParse<BlurMode>(value, true, out var mode) || !Enum.IsDefined(mode))
            return $"mode: {string.Join(", ", Enum.GetNames<BlurMode>())}";
        Mode = mode;
        return null;
    }

    public override void DrawSettings(Action<string, string> set)
    {
        ImGui.SetNextItemWidth(220);
        if (ImGui.BeginCombo("Mode", Mode.ToString()))
        {
            foreach (var v in Enum.GetValues<BlurMode>())
                if (ImGui.Selectable(v.ToString(), v == Mode))
                    set(ModeSetting, v.ToString());
            ImGui.EndCombo();
        }
        if (ImGui.IsItemHovered())
            ImGui.SetTooltip("Picks what gets motion blur.");
        // Camera: the blur from moving or turning the camera (a character the camera follows stays sharp); Objects:
        // only characters, mounts and moving props, by how they move on screen; Both: everything
    }

    // ---- lifecycle ----

    protected override string? OnEnable()
    {
        state = "waiting for the first frame";
        stateShown = default;
        return null;
    }

    protected override void OnDisable()
    {
        Retire(ref targets, offset: TargetsHeader);
        imageRtv.Retire(this);
    }

    // ---- main thread: recording ----

    public override void Record(nint context)
    {
        var pipeline = program.Current;
        if (pipeline == null)
            return;
        var rt = Host.Targets;
        if (!rt.Ready)
        {
            Fail("waiting for the render targets");
            return;
        }
        var velocity = rt.Velocity;
        var depth = rt.DepthCopy;
        var g3 = rt.G3;
        var display = rt.UiComposite;
        if (!Gpu.HasShaderView(velocity) || !Gpu.HasShaderView(depth) || !Gpu.HasShaderView(g3) || display == null || display->D3D11Texture2D == null)
        {
            Fail("waiting for the render targets");
            return;
        }
        TextureFormat vf = velocity->TextureFormat, df = depth->TextureFormat, gf = g3->TextureFormat;
        if (vf != TextureFormat.R16G16_FLOAT || df != TextureFormat.D24_UNORM_S8_UINT_3 || gf != TextureFormat.R16G16B16A16_FLOAT)
        {
            Fail($"formats velocity 0x{(uint)vf:X} / depth 0x{(uint)df:X} / G3 0x{(uint)gf:X}, expected 0x{(uint)TextureFormat.R16G16_FLOAT:X} / " +
                 $"0x{(uint)TextureFormat.D24_UNORM_S8_UINT_3:X} / 0x{(uint)TextureFormat.R16G16B16A16_FLOAT:X}: not drawing");
            return;
        }
        uint renderAllocW = velocity->AllocatedWidth, renderAllocH = velocity->AllocatedHeight;
        if (renderAllocW == 0 || renderAllocH == 0
            || depth->AllocatedWidth != renderAllocW || depth->AllocatedHeight != renderAllocH
            || g3->AllocatedWidth != renderAllocW || g3->AllocatedHeight != renderAllocH)
        {
            Fail("targets of different sizes (resizing?)");
            return;
        }
        var (renderW, renderH) = Host.Geometry.RenderSizeFor(velocity);
        if (renderW == 0 || renderH == 0)
            return;

        var (displayW, displayH) = Host.Geometry.DisplaySize;
        var hdrPost = Host.HdrPost;
        var hdrMode = hdrPost.Active && hdrPost.HdrSrv != 0 && hdrPost.HdrRtv != 0
                      && hdrPost.Width == displayW && hdrPost.Height == displayH;
        var useBackBuffer = !hdrMode && !display->Referenced;
        var displayTex = !hdrMode && display->Referenced ? (nint)display->D3D11Texture2D : 0;
        var displayDesc = displayTex != 0 ? D3D11.GetDesc(displayTex) : default;
        var ready = hdrMode || (useBackBuffer
            ? backBuffer.Prepare(Host, display, displayW, displayH)
            : displayDesc.Width >= displayW && displayDesc.Height >= displayH && displayDesc.SampleCount == 1);
        if (displayW == 0 || displayH == 0 || !ready)
        {
            Fail("display target unavailable or resizing");
            return;
        }
        displayFormat = hdrMode ? D3D11.FormatR16G16B16A16Float : useBackBuffer ? backBuffer.Format : displayDesc.Format;
        displayHasSrv = hdrMode || (!useBackBuffer && display->D3D11ShaderResourceView != null);
        uint copyFormat = displayHasSrv ? 0u : displayFormat;

        var camera = Host.PerspectiveCamera;
        if (camera == null)
        {
            Fail("no perspective main camera");
            return;
        }

        if (targets == null || targets->Width != displayW || targets->Height != displayH || targets->CopyFormat != copyFormat)
        {
            Retire(ref targets, offset: TargetsHeader);
            try
            {
                targets = CreateTargets(displayW, displayH, copyFormat);
            }
            catch (Exception e)
            {
                Fail($"could not create the targets: {e.Message}");
                return;
            }
        }

        velocityUnscale = Host.Geometry.VelocityUnscale;

        var constants = BuildConstants(camera, displayW, displayH, renderW, renderH, velocityUnscale);
        constants.Capacity = targets->Capacity;
        constants.HdrInput = hdrMode ? 1u : 0u;
        var pem = PostEffectManager.Instance();
        gameMotionBlur = pem != null && pem->Flags.HasFlag(PostEffectFlags.CameraMotionBlur);

        nint targetRtv;
        if (hdrMode)
        {
            targetRtv = hdrPost.HdrRtv;
        }
        else if (useBackBuffer)
            targetRtv = 0;
        else
        {
            if (!imageRtv.Ensure(this, displayTex, displayDesc.Format))
            {
                Fail("could not create a render target view of the display image: not drawing");
                return;
            }
            targetRtv = imageRtv.View;
        }
        var prep = new Arg { Pipeline = pipeline, Targets = targets, A = velocity, B = depth, C = g3, Constants = constants };
        var blur = new Arg
        {
            Pipeline = pipeline, Targets = targets, A = display,
            ImageSrv = hdrMode ? hdrPost.HdrSrv : 0, ImageRtv = targetRtv, ImageTexture = (nint)display->D3D11Texture2D,
            Display = useBackBuffer ? backBuffer : default,
            Constants = constants,
        };
        var ok = Host.Params.PushBindCompute(context, PrepParamsBindKey)
                 && RenderHook.PushCallback(context, PrepKey, &RunPrep, prep);
        Host.Params.PushUnbindCompute(context, PrepParamsUnbindKey);
        if (!ok)
        {
            Fail("could not record (tunables buffer or command memory)");
            return;
        }
        if (hdrMode)
        {
            hdrBlur = blur;
            hdrPost.QueueStageE(HdrPostPipeline.StageEPass.MotionBlur, pushHdrBlur);
        }
        else if (!PushBlur(context, blur))
            return;
        var shown = (displayW, displayH, renderW, renderH, Mode);
        if (shown != stateShown)
        {
            stateShown = shown;
            var sizeText = renderW == displayW && renderH == displayH
                ? $"{displayW}×{displayH}"
                : $"{displayW}×{displayH} (from {renderW}×{renderH})";
            state = $"{sizeText}, {constants.TilesX}×{constants.TilesY} tiles of {Tile} px";
        }
    }

    /// <summary>Pushes the blur pass at <see cref="BlurKey"/>. In HDR mode HdrPostPipeline.Finish calls this.</summary>
    private bool PushBlur(nint context, in Arg blur)
    {
        var ok = Host.Params.PushBindCompute(context, BlurKey)
                 && Host.Params.PushBind(context, BlurKey)
                 && RenderHook.PushCallback(context, BlurKey, &RunBlur, blur);
        Host.Params.PushUnbind(context, BlurKey);
        Host.Params.PushUnbindCompute(context, BlurKey);
        if (!ok)
            Fail("could not record (tunables buffer or command memory)");
        return ok;
    }

    /// <summary>Shows a problem in the status and forgets the last good status, so the good one is shown again later.</summary>
    private void Fail(string text)
    {
        state = text;
        stateShown = default;
    }

    /// <summary>
    /// prevClip = float4(ndc, depth, 1) · inverse(View · Proj) · (PrevView · PrevProj), engine row-vector matrices, both
    /// pairs jittered as the depth was rendered; the jitter delta in UV then removes the jitter from the difference,
    /// which is what un-jittered matrices give (g_CameraParameter 0x300 and 0x3A0 hold the same two things).
    /// In memory the View blocks are 3×4 (their fourth column is left-over memory, M44 = 0), so it is set to
    /// (0, 0, 0, 1); the jitter is read from the projections (Proj × Translate(j) puts j·M34 into M31/M32, the frustum
    /// is symmetric otherwise), because Camera+0x280/+0x288 do not hold it at record time.
    /// </summary>
    private Constants BuildConstants(FrameCamera camera, uint displayW, uint displayH, uint renderW, uint renderH, Vector2 unscale)
    {
        var view = camera.View;
        var proj = camera.Projection;
        var prevView = camera.PreviousView;
        var prevProj = camera.PreviousProjection;
        jitter = Jitter(proj);
        prevJitter = Jitter(prevProj);
        var invProj = camera.InverseProjection;
        // inverse(View·Proj)·PrevView·PrevProj, with the view pair multiplied first: world coordinates are large, so
        // ViewToPrevView = inverse(View)·PrevView is formed in double before the projections.
        var m = CameraMatrix.Multiply(CameraMatrix.Multiply(invProj, CameraMatrix.Multiply(CameraMatrix.InverseOrIdentity(view), prevView)), prevProj);

        // camera movement for the debug state: largest entry of M − I
        var delta = 0.0;
        for (var r = 0; r < 4; r++)
            for (var c = 0; c < 4; c++)
                delta = Math.Max(delta, Math.Abs(m[r * 4 + c] - (r == c ? 1 : 0)));
        cameraDelta = delta;
        lastMatrices ??= new CameraMatrix[5];
        lastMatrices[0] = view;
        lastMatrices[1] = prevView;
        lastMatrices[2] = proj;
        lastMatrices[3] = prevProj;
        lastMatrices[4] = m;

        Vector4 Column(in CameraMatrix a, int c) =>
            new((float)a[c], (float)a[4 + c], (float)a[8 + c], (float)a[12 + c]);
        uint tilesX = (displayW + Tile - 1) / Tile, tilesY = (displayH + Tile - 1) / Tile;
        return new Constants
        {
            ClipToPrev0 = Column(m, 0), ClipToPrev1 = Column(m, 1), ClipToPrev2 = Column(m, 2), ClipToPrev3 = Column(m, 3),
            InvProjZ = Column(invProj, 2), InvProjW = Column(invProj, 3),
            Jitter = new Vector4((jitter.X - prevJitter.X) * 0.5f, (jitter.Y - prevJitter.Y) * -0.5f,
                jitter.X * 0.5f, jitter.Y * -0.5f),
            Width = displayW, Height = displayH, Mode = (uint)Mode,
            TilesX = tilesX, TilesY = tilesY,
            RenderWidth = renderW, RenderHeight = renderH,
            VelocityUnscale = new Vector4(unscale.X, unscale.Y, 0, 0),
        };
    }

    /// <summary>NDC jitter of a jittered perspective projection: (M31, M32) / M34.</summary>
    private static Vector2 Jitter(in CameraMatrix p) =>
        p[11] == 0 ? Vector2.Zero : new Vector2((float)(p[8] / p[11]), (float)(p[9] / p[11]));


    // ---- render thread ----

    private static nint Srv(HeldTexture* t) => t == null ? 0 : (nint)t->D3D11ShaderResourceView;

    [UnmanagedCallersOnly]
    private static void RunPrep(void* argument)
    {
        try
        {
            RunPrepBody(argument);
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("motionblur", nameof(RunPrep), e);
        }
    }

    private static void RunPrepBody(void* argument)
    {
        var a = (Arg*)argument;
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        nint velocity = Srv(a->A), depth = Srv(a->B), g3 = Srv(a->C);
        if (velocity == 0 || depth == 0 || g3 == 0)
            return;
        var p = a->Pipeline;
        var t = a->Targets;
        var c = &a->Constants;
        D3D11State saved;
        D3D11State.CaptureCompute(&saved, ctx);
        try
        {
            D3D11.UpdateSubresource(ctx, p->Constants, c);
            D3D11State.SetRenderTarget(ctx, 0);
            D3D11State.CsSetConstantBuffer(ctx, p->Constants);
            var srv = stackalloc nint[4];
            var uav = stackalloc nint[3];
            uav[0] = t->ArgsUav;
            D3D11State.DispatchCompute(ctx, p->Reset, srv, 0, uav, 1, 1, 1);
            srv[0] = velocity; srv[1] = depth; srv[2] = g3;
            uav[0] = t->TileMaxUav; uav[1] = t->PackedUav;   // moving tiles pack their own pixels
            D3D11State.DispatchCompute(ctx, p->TileMax, srv, 3, uav, 2, c->TilesX, c->TilesY);
            srv[0] = t->TileMaxSrv;
            uav[0] = t->NeighborMaxUav; uav[1] = t->ArgsUav; uav[2] = t->ListsUav;
            D3D11State.DispatchCompute(ctx, p->Neighbor, srv, 1, uav, 3, (c->TilesX + 7) / 8, (c->TilesY + 7) / 8);
            uav[0] = t->ArgsUav;
            D3D11State.DispatchCompute(ctx, p->Args, srv, 0, uav, 1, 1, 1);
            // the arguments buffer is read as such only when no longer bound as a UAV (BindCompute replaces every UAV)
            srv[0] = velocity; srv[1] = depth; srv[2] = g3; srv[3] = t->ListsSrv;
            uav[0] = t->PackedUav;
            D3D11State.BindCompute(ctx, p->Pack, srv, 4, uav, 1);
            D3D11.DispatchIndirect(ctx, t->Args, ArgPack);
        }
        finally
        {
            D3D11State.RestoreCompute(&saved, ctx);
        }
    }

    [UnmanagedCallersOnly]
    private static void RunBlur(void* argument)
    {
        try
        {
            RunBlurBody(argument);
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("motionblur", nameof(RunBlur), e);
        }
    }

    private static void RunBlurBody(void* argument)
    {
        var a = (Arg*)argument;
        var ctx = RenderHook.D3DContext();
        if (ctx == 0 || (a->ImageSrv == 0 && (a->A == null || (nint)a->A->D3D11Texture2D != a->ImageTexture)))
            return;
        var p = a->Pipeline;
        var t = a->Targets;
        var c = &a->Constants;
        using var display = a->Display.Open();
        var back = a->ImageSrv == 0 && !a->A->Referenced;
        var colorRtv = back ? display.Rtv : a->ImageRtv;
        if (colorRtv == 0)
            return;
        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            D3D11.UpdateSubresource(ctx, p->Constants, c);
            // Unbind any current output before reading or copying the display texture.
            D3D11State.SetRenderTarget(ctx, 0);
            nint color = a->ImageSrv != 0 ? a->ImageSrv : back ? 0 : Srv(a->A);
            if (color == 0)
            {
                var source = back ? display.Texture : (nint)a->A->D3D11Texture2D;
                if (t->ColorCopy == 0 || t->ColorCopySrv == 0 || !D3D11.CopyTopLeft(ctx, t->ColorCopy, source, c->Width, c->Height))
                    return;
                color = t->ColorCopySrv;
            }
            D3D11State.CsSetConstantBuffer(ctx, p->Constants);
            var srv = stackalloc nint[4];
            var uav = stackalloc nint[1];
            srv[0] = color; srv[1] = t->PackedSrv; srv[2] = t->NeighborMaxSrv; srv[3] = t->ListsSrv;
            uav[0] = t->OutputUav;
            D3D11Views.CsSetSampler(ctx, 0, p->Sampler); // restored with the rest of the CS state
            D3D11State.BindCompute(ctx, p->Blur, srv, 4, uav, 1);
            D3D11.DispatchIndirect(ctx, t->Args, ArgBlur);
            D3D11State.BindCompute(ctx, 0, srv, 0, uav, 0);

            // Copy the blurred tiles back over UiComposite; unblurred tiles are discarded by PSCopy
            D3D11State.SetRenderTarget(ctx, colorRtv);
            D3D11State.SetDrawState(ctx, 0, 0, 0, new D3D11.Viewport { Width = c->Width, Height = c->Height, MaxDepth = 1 });
            D3D11State.SetGraphicsShaders(ctx, p->CopyVs, p->CopyPs);
            srv[0] = t->OutputSrv; srv[1] = t->NeighborMaxSrv;
            D3D11State.PsSetShaderResources(ctx, 2, srv);
            D3D11.DrawInstancedIndirect(ctx, t->Args, ArgDraw);
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);
        }
    }

    // ---- main thread: creating and releasing ----

    /// <summary>Builds the pipeline. Runs on a worker thread, so it must not touch the feature's fields.</summary>
    private static void Build(ShaderBuilder s, Pipeline* p)
    {
        p->Reset = s.Compute("CSReset", ("MB_PASS", "1"));
        p->TileMax = s.Compute("CSTileMax", ("MB_PASS", "2"));
        p->Neighbor = s.Compute("CSNeighbor", ("MB_PASS", "3"));
        p->Args = s.Compute("CSArgs", ("MB_PASS", "4"));
        p->Pack = s.Compute("CSPack", ("MB_PASS", "5"));
        p->Blur = s.Compute("CSBlur", ("MB_PASS", "6"));
        p->CopyVs = s.Vertex("VSCopy", ("MB_PASS", "7"));
        p->CopyPs = s.Pixel("PSCopy", ("MB_PASS", "7"));
        p->Constants = s.ConstantBuffer((uint)sizeof(Constants));
        p->Sampler = s.LinearClampSampler();
    }

    private static Targets* CreateTargets(uint width, uint height, uint copyFormat)
    {
        var device = Gpu.Device();
        var t = (Targets*)NativeMemory.AllocZeroed((nuint)sizeof(Targets));
        t->Width = width;
        t->Height = height;
        t->TilesX = (width + Tile - 1) / Tile;
        t->TilesY = (height + Tile - 1) / Tile;
        t->CopyFormat = copyFormat;
        try
        {
            (t->Packed, t->PackedSrv, t->PackedUav) = Gpu.Texture(width, height, D3D11.FormatR16G16B16A16Float);
            (t->TileMax, t->TileMaxSrv, t->TileMaxUav) = Gpu.Texture(t->TilesX, t->TilesY, DxgiR16G16Float);
            (t->NeighborMax, t->NeighborMaxSrv, t->NeighborMaxUav) = Gpu.Texture(t->TilesX, t->TilesY, DxgiR16G16Float);
            (t->Output, t->OutputSrv, t->OutputUav) = Gpu.Texture(width, height, D3D11.FormatR16G16B16A16Float);
            (t->Args, t->ArgsUav) = Gpu.IndirectArgsBuffer(16);
            (t->Lists, t->ListsSrv, t->ListsUav) = Gpu.RawBuffer(2 * t->Capacity);
            if (copyFormat != 0)
            {
                t->ColorCopy = Gpu.Check(D3D11.CreateTexture2D(device, width, height, copyFormat, D3D11.BindShaderResource, out var hr), hr, "color copy");
                t->ColorCopySrv = Gpu.Check(D3D11.CreateShaderResourceView(device, t->ColorCopy, out hr), hr, "color copy SRV");
            }
            return t;
        }
        catch
        {
            GpuRetirement.ReleaseBlock((nint)t, GpuRetirement.Objects<Targets>(TargetsHeader), TargetsHeader);
            throw;
        }
    }
}
