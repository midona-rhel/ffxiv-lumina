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
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;
using RenderCamera = FFXIVClientStructs.FFXIV.Client.Graphics.Render.Camera;

namespace FFXIVLumina.Features.MotionBlur;

/// <summary>
/// Tile-based motion blur (Jimenez 2014) using the game's velocity buffer and main camera matrices.
/// Prep runs at C/3/4 right after ScreenSpaceVelocity (reading velocity RTM+0x650, depth RTM+0x88, and G3 RTM+0x38)
/// to build display-resolution tile lists and packed data; the blur and copy-back run in stage E (0xCE000001) on
/// UiComposite (RTM+0x4E0) after tone mapping and upscaling (FSR / DLSS) and before UI draws.
/// </summary>
internal sealed unsafe class MotionBlurFeature : Feature
{
    private const string ShaderFile = "MotionBlur/motionblur.hlsl";
    private const uint Tile = 40; // TILE in the shader

    private const uint PrepParamsBindKey = 0xC3000003, PrepKey = 0xC3000004, PrepParamsUnbindKey = 0xC3000005;
    // Stage E slot between SetTarget (0xCE000000) and UI draws (0xCE000002); equal keys run in push order.
    private const uint BlurKey = 0xCE000001;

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
        public uint Width, Height, Mode, Pad0;
        public uint TilesX, TilesY, Capacity, Pad2;
        public uint RenderWidth, RenderHeight, Pad3, Pad4;
        public Vector4 VelocityUnscale;
    }

    /// <summary>The callbacks' user data. Kernel::Texture pointers only: their D3D views are read in the callback,
    /// since a graphics-setting change re-creates them inside the same Texture.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Arg
    {
        public Pipeline* Pipeline;
        public Targets* Targets;
        public KernelTexture* A, B, C; // prep: velocity, depth copy, G3; blur: A = UiComposite (RTM+0x4E0)
        public nint ImageRtv;          // blur: Lumina's own RTV of UiComposite's D3D texture (EnsureImageRtv)
        public nint ImageTexture;      // blur: expected ID3D11Texture2D for ImageRtv (guards mid-flight resize)
        public Constants Constants;
    }

    private ShaderProgram<Pipeline> program = null!;
    private Targets* targets;
    private string state = "";
    private (uint, uint, uint, uint, BlurMode) stateShown;
    private uint displayFormat;
    private bool displayHasSrv;
    private nint imageRtv, imageRtvTexture;
    private uint imageRtvFormat;
    private double cameraDelta;
    private Vector2 jitter, prevJitter, velocityUnscale;
    private double[][]? lastMatrices; // formatted only when the bridge asks
    private bool gameMotionBlur;

    protected override void Setup()
    {
        program = AddShaders<Pipeline>(ShaderFile, Build);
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

    private static string Text(double[] m) =>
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
        RetireImageRtv();
    }

    // ---- main thread: recording ----

    public override void Record(nint context)
    {
        var pipeline = program.Current;
        if (pipeline == null)
            return;
        var rtm = RenderTargetManager.Instance();
        var device = Device.Instance();
        if (rtm == null || device == null)
        {
            state = "waiting for the render targets";
            return;
        }
        var velocity = rtm->Velocity;
        var depth = *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.DepthCopy);
        var g3 = *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.G3);
        var display = *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.UiComposite);
        if (!Ready(velocity) || !Ready(depth) || !Ready(g3) || display == null || display->D3D11Texture2D == null)
        {
            state = "waiting for the render targets";
            return;
        }
        TextureFormat vf = velocity->TextureFormat, df = depth->TextureFormat, gf = g3->TextureFormat;
        if (vf != TextureFormat.R16G16_FLOAT || df != TextureFormat.D24_UNORM_S8_UINT_3 || gf != TextureFormat.R16G16B16A16_FLOAT)
        {
            state = $"formats velocity 0x{(uint)vf:X} / depth 0x{(uint)df:X} / G3 0x{(uint)gf:X}, expected 0x{(uint)TextureFormat.R16G16_FLOAT:X} / " +
                    $"0x{(uint)TextureFormat.D24_UNORM_S8_UINT_3:X} / 0x{(uint)TextureFormat.R16G16B16A16_FLOAT:X}: not drawing";
            return;
        }
        uint renderAllocW = velocity->AllocatedWidth, renderAllocH = velocity->AllocatedHeight;
        if (renderAllocW == 0 || renderAllocH == 0
            || depth->AllocatedWidth != renderAllocW || depth->AllocatedHeight != renderAllocH
            || g3->AllocatedWidth != renderAllocW || g3->AllocatedHeight != renderAllocH)
        {
            state = "targets of different sizes (resizing?)";
            return;
        }
        uint renderW = rtm->Resolution_Width, renderH = rtm->Resolution_Height;
        if (renderW == 0 || renderH == 0 || renderW > renderAllocW || renderH > renderAllocH)
            (renderW, renderH) = (Math.Min(velocity->ActualWidth, renderAllocW), Math.Min(velocity->ActualHeight, renderAllocH));
        if (renderW == 0 || renderH == 0)
            return;

        uint displayW = device->Width, displayH = device->Height;
        var displayTex = (nint)display->D3D11Texture2D;
        var displayDesc = D3D11.GetDesc(displayTex);
        if (displayW == 0 || displayH == 0 || displayDesc.Width < displayW || displayDesc.Height < displayH || displayDesc.SampleCount != 1)
        {
            state = "display target resizing or multisampled";
            return;
        }
        displayFormat = displayDesc.Format;
        displayHasSrv = display->D3D11ShaderResourceView != null;
        uint copyFormat = displayHasSrv ? 0u : displayDesc.Format;

        var manager3d = Manager.Instance();
        var camera = manager3d == null ? null : manager3d->MainCamera;
        if (camera == null || camera->IsOrtho)
        {
            state = "no perspective main camera";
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
                state = $"could not create the targets: {e.Message}";
                return;
            }
        }

        var vsx = *(float*)((byte*)rtm + KernelOffsets.RenderTargets.VelocityScalePrev);
        var vsy = *(float*)((byte*)rtm + KernelOffsets.RenderTargets.VelocityScalePrev + 4);
        velocityUnscale = new Vector2(vsx > 1e-4f ? 1f / vsx : 1f, vsy > 1e-4f ? 1f / vsy : 1f);

        var constants = BuildConstants(camera, displayW, displayH, renderW, renderH, velocityUnscale);
        constants.Capacity = targets->Capacity;
        var pem = PostEffectManager.Instance();
        gameMotionBlur = pem != null && pem->Flags.HasFlag(PostEffectFlags.CameraMotionBlur);

        if (!EnsureImageRtv(displayTex, displayDesc.Format))
        {
            state = "could not create a render target view of the display image: not drawing";
            return;
        }
        var prep = new Arg { Pipeline = pipeline, Targets = targets, A = velocity, B = depth, C = g3, Constants = constants };
        var blur = new Arg { Pipeline = pipeline, Targets = targets, A = display, ImageRtv = imageRtv, ImageTexture = displayTex, Constants = constants };
        var ok = Host.Params.PushBindCompute(context, PrepParamsBindKey)
                 && RenderHook.PushCallback(context, PrepKey, &RunPrep, prep);
        Host.Params.PushUnbindCompute(context, PrepParamsUnbindKey);
        ok = ok && Host.Params.PushBindCompute(context, BlurKey)
                && Host.Params.PushBind(context, BlurKey)
                && RenderHook.PushCallback(context, BlurKey, &RunBlur, blur);
        Host.Params.PushUnbind(context, BlurKey);
        Host.Params.PushUnbindCompute(context, BlurKey);
        if (!ok)
        {
            state = "could not record (tunables buffer or command memory)";
            return;
        }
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

    /// <summary>
    /// prevClip = float4(ndc, depth, 1) · inverse(View · Proj) · (PrevView · PrevProj), engine row-vector matrices, both
    /// pairs jittered as the depth was rendered; the jitter delta in UV then removes the jitter from the difference,
    /// which is what un-jittered matrices give (g_CameraParameter 0x300 and 0x3A0 hold the same two things).
    /// In memory the View blocks are 3×4 (their fourth column is left-over memory, M44 = 0), so it is set to
    /// (0, 0, 0, 1); the jitter is read from the projections (Proj × Translate(j) puts j·M34 into M31/M32, the frustum
    /// is symmetric otherwise), because Camera+0x280/+0x288 do not hold it at record time.
    /// </summary>
    private Constants BuildConstants(RenderCamera* camera, uint displayW, uint displayH, uint renderW, uint renderH, Vector2 unscale)
    {
        var view = Affine(Load((byte*)&camera->ViewMatrix));
        var proj = Load((byte*)&camera->ProjectionMatrix2);
        var cam = (byte*)camera;
        var prevView = Affine(Load(cam + KernelOffsets.Camera.PreviousView));
        var prevProj = Load(cam + KernelOffsets.Camera.PreviousProjection);
        jitter = Jitter(proj);
        prevJitter = Jitter(prevProj);
        var invProj = Invert(proj);
        // inverse(View·Proj)·PrevView·PrevProj, with the view pair multiplied first: world coordinates are large, so
        // ViewToPrevView = inverse(View)·PrevView is formed in double before the projections.
        var m = Mul(Mul(invProj, Mul(Invert(view), prevView)), prevProj);

        // camera movement for the debug state: largest entry of M − I
        var delta = 0.0;
        for (var r = 0; r < 4; r++)
            for (var c = 0; c < 4; c++)
                delta = Math.Max(delta, Math.Abs(m[r * 4 + c] - (r == c ? 1 : 0)));
        cameraDelta = delta;
        lastMatrices = [view, prevView, proj, prevProj, m];

        Vector4 Column(double[] a, int c) =>
            new((float)a[c], (float)a[4 + c], (float)a[8 + c], (float)a[12 + c]);
        uint tilesX = (displayW + Tile - 1) / Tile, tilesY = (displayH + Tile - 1) / Tile;
        return new Constants
        {
            ClipToPrev0 = Column(m, 0), ClipToPrev1 = Column(m, 1), ClipToPrev2 = Column(m, 2), ClipToPrev3 = Column(m, 3),
            InvProjZ = Column(invProj, 2), InvProjW = Column(invProj, 3),
            Jitter = new Vector4((jitter.X - prevJitter.X) * 0.5f, (jitter.Y - prevJitter.Y) * -0.5f, 0, 0),
            Width = displayW, Height = displayH, Mode = (uint)Mode,
            TilesX = tilesX, TilesY = tilesY,
            RenderWidth = renderW, RenderHeight = renderH,
            VelocityUnscale = new Vector4(unscale.X, unscale.Y, 0, 0),
        };
    }

    private static double[] Affine(double[] m)
    {
        m[3] = m[7] = m[11] = 0;
        m[15] = 1;
        return m;
    }

    /// <summary>NDC jitter of a jittered perspective projection: (M31, M32) / M34.</summary>
    private static Vector2 Jitter(double[] p) =>
        p[11] == 0 ? Vector2.Zero : new Vector2((float)(p[8] / p[11]), (float)(p[9] / p[11]));

    private static double[] Load(byte* p)
    {
        var f = (float*)p;
        var m = new double[16];
        for (var i = 0; i < 16; i++)
            m[i] = f[i];
        return m;
    }

    private static double[] Mul(double[] a, double[] b)
    {
        var m = new double[16];
        for (var r = 0; r < 4; r++)
            for (var c = 0; c < 4; c++)
            {
                double s = 0;
                for (var k = 0; k < 4; k++)
                    s += a[r * 4 + k] * b[k * 4 + c];
                m[r * 4 + c] = s;
            }
        return m;
    }

    /// <summary>Gauss-Jordan with partial pivoting; the identity if singular (no blur rather than garbage).</summary>
    private static double[] Invert(double[] a)
    {
        var m = (double[])a.Clone();
        var inv = new double[16];
        for (var i = 0; i < 4; i++)
            inv[i * 4 + i] = 1;
        for (var c = 0; c < 4; c++)
        {
            var pivot = c;
            for (var r = c + 1; r < 4; r++)
                if (Math.Abs(m[r * 4 + c]) > Math.Abs(m[pivot * 4 + c]))
                    pivot = r;
            if (Math.Abs(m[pivot * 4 + c]) < 1e-12)
            {
                var id = new double[16];
                for (var i = 0; i < 4; i++)
                    id[i * 4 + i] = 1;
                return id;
            }
            if (pivot != c)
                for (var k = 0; k < 4; k++)
                {
                    (m[c * 4 + k], m[pivot * 4 + k]) = (m[pivot * 4 + k], m[c * 4 + k]);
                    (inv[c * 4 + k], inv[pivot * 4 + k]) = (inv[pivot * 4 + k], inv[c * 4 + k]);
                }
            var d = m[c * 4 + c];
            for (var k = 0; k < 4; k++)
            {
                m[c * 4 + k] /= d;
                inv[c * 4 + k] /= d;
            }
            for (var r = 0; r < 4; r++)
            {
                if (r == c)
                    continue;
                var f = m[r * 4 + c];
                if (f == 0)
                    continue;
                for (var k = 0; k < 4; k++)
                {
                    m[r * 4 + k] -= f * m[c * 4 + k];
                    inv[r * 4 + k] -= f * inv[c * 4 + k];
                }
            }
        }
        return inv;
    }

    private static bool Ready(KernelTexture* t) => t != null && t->D3D11ShaderResourceView != null;

    // ---- render thread ----

    private static nint Srv(KernelTexture* t) => t == null ? 0 : (nint)t->D3D11ShaderResourceView;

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
        D3D11State.Capture(&saved, ctx);
        try
        {
            D3D11.UpdateSubresource(ctx, p->Constants, c);
            D3D11State.SetRenderTarget(ctx, 0);
            D3D11State.CsSetConstantBuffer(ctx, p->Constants);
            var srv = stackalloc nint[4];
            var uav = stackalloc nint[3];
            uav[0] = t->ArgsUav;
            Dispatch(ctx, p->Reset, srv, 0, uav, 1, 1, 1);
            srv[0] = velocity; srv[1] = depth; srv[2] = g3;
            uav[0] = t->TileMaxUav; uav[1] = t->PackedUav;   // moving tiles pack their own pixels
            Dispatch(ctx, p->TileMax, srv, 3, uav, 2, c->TilesX, c->TilesY);
            srv[0] = t->TileMaxSrv;
            uav[0] = t->NeighborMaxUav; uav[1] = t->ArgsUav; uav[2] = t->ListsUav;
            Dispatch(ctx, p->Neighbor, srv, 1, uav, 3, (c->TilesX + 7) / 8, (c->TilesY + 7) / 8);
            uav[0] = t->ArgsUav;
            Dispatch(ctx, p->Args, srv, 0, uav, 1, 1, 1);
            // the arguments buffer is read as such only when no longer bound as a UAV (Bind replaces every UAV)
            srv[0] = velocity; srv[1] = depth; srv[2] = g3; srv[3] = t->ListsSrv;
            uav[0] = t->PackedUav;
            Bind(ctx, p->Pack, srv, 4, uav, 1);
            DispatchIndirect(ctx, t->Args, ArgPack);
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);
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
        if (ctx == 0 || a->A == null || (nint)a->A->D3D11Texture2D != a->ImageTexture || a->ImageRtv == 0)
            return;
        var p = a->Pipeline;
        var t = a->Targets;
        var c = &a->Constants;
        nint colorRtv = a->ImageRtv;
        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            D3D11.UpdateSubresource(ctx, p->Constants, c);
            // Stage E leaves UiComposite bound as the render target; unbind it before reading or copying it
            D3D11State.SetRenderTarget(ctx, 0);
            nint color = Srv(a->A);
            if (color == 0)
            {
                if (t->ColorCopy == 0 || t->ColorCopySrv == 0)
                    return;
                D3D11.CopyTopLeft(ctx, t->ColorCopy, a->ImageTexture, c->Width, c->Height);
                color = t->ColorCopySrv;
            }
            D3D11State.CsSetConstantBuffer(ctx, p->Constants);
            var srv = stackalloc nint[4];
            var uav = stackalloc nint[1];
            srv[0] = color; srv[1] = t->PackedSrv; srv[2] = t->NeighborMaxSrv; srv[3] = t->ListsSrv;
            uav[0] = t->OutputUav;
            D3D11Views.CsSetSampler(ctx, 0, p->Sampler); // restored with the rest of the CS state
            Bind(ctx, p->Blur, srv, 4, uav, 1);
            DispatchIndirect(ctx, t->Args, ArgBlur);
            Bind(ctx, 0, srv, 0, uav, 0);

            // Copy the blurred tiles back over UiComposite; unblurred tiles are discarded by PSCopy
            D3D11State.SetRenderTarget(ctx, colorRtv);
            D3D11State.SetDrawState(ctx, 0, 0, 0, new D3D11.Viewport { Width = c->Width, Height = c->Height, MaxDepth = 1 });
            D3D11State.SetGraphicsShaders(ctx, p->CopyVs, p->CopyPs);
            srv[0] = t->OutputSrv; srv[1] = t->NeighborMaxSrv;
            D3D11State.PsSetShaderResources(ctx, 2, srv);
            DrawInstancedIndirect(ctx, t->Args, ArgDraw);
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);
        }
    }

    private static void DispatchIndirect(nint ctx, nint args, uint offset) =>
        ((delegate* unmanaged<nint, nint, uint, void>)(*(void***)ctx)[42])(ctx, args, offset);

    private static void DrawInstancedIndirect(nint ctx, nint args, uint offset) =>
        ((delegate* unmanaged<nint, nint, uint, void>)(*(void***)ctx)[40])(ctx, args, offset);

    /// <summary>All CS inputs and outputs off first (the game may leave its velocity UAV bound; an SRV of a resource
    /// bound as a UAV is dropped by D3D), then outputs, inputs, shader, dispatch.</summary>
    private static void Dispatch(nint ctx, nint shader, nint* srv, int srvCount, nint* uav, int uavCount, uint gx, uint gy)
    {
        Bind(ctx, shader, srv, srvCount, uav, uavCount);
        D3D11.Dispatch(ctx, gx, gy, 1);
    }

    private static void Bind(nint ctx, nint shader, nint* srv, int srvCount, nint* uav, int uavCount)
    {
        var s = stackalloc nint[D3D11State.Slots];
        var u = stackalloc nint[D3D11State.Slots];
        D3D11State.CsSetShaderResources(ctx, D3D11State.Slots, s);
        for (var i = 0; i < uavCount; i++)
            u[i] = uav[i];
        D3D11State.CsSetUnorderedAccessViews(ctx, D3D11State.Slots, u);
        for (var i = 0; i < srvCount; i++)
            s[i] = srv[i];
        D3D11State.CsSetShaderResources(ctx, D3D11State.Slots, s);
        D3D11State.CsSetShader(ctx, shader);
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
            t->Args = RawBuffer(device, 16 * 4, D3D11.BindUnorderedAccess, MiscDrawIndirectArgs | MiscBufferAllowRawViews);
            t->ArgsUav = Gpu.Check(D3D11Views.CreateUav(device, t->Args, FormatR32Typeless, UavBuffer, 0, 16, BufferRaw), -1, "args UAV");
            var listWords = 2 * t->Capacity;
            t->Lists = RawBuffer(device, listWords * 4, D3D11.BindShaderResource | D3D11.BindUnorderedAccess, MiscBufferAllowRawViews);
            t->ListsSrv = Gpu.Check(D3D11Views.CreateSrv(device, t->Lists, FormatR32Typeless, SrvBufferEx, 0, listWords, BufferRaw), -1, "lists SRV");
            t->ListsUav = Gpu.Check(D3D11Views.CreateUav(device, t->Lists, FormatR32Typeless, UavBuffer, 0, listWords, BufferRaw), -1, "lists UAV");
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

    // D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS, _BUFFER_ALLOW_RAW_VIEWS; DXGI_FORMAT_R32_TYPELESS; D3D11_UAV_DIMENSION_BUFFER,
    // D3D11_SRV_DIMENSION_BUFFEREX, their RAW flag
    private const uint MiscDrawIndirectArgs = 0x10, MiscBufferAllowRawViews = 0x20, FormatR32Typeless = 39;
    private const uint UavBuffer = 1, SrvBufferEx = 11, BufferRaw = 1;

    [StructLayout(LayoutKind.Sequential)]
    private struct BufferDesc
    {
        public uint ByteWidth, Usage, BindFlags, CpuAccessFlags, MiscFlags, StructureByteStride;
    }

    /// <summary>A DEFAULT-usage buffer (ID3D11Device::CreateBuffer, vtable 3).</summary>
    private static nint RawBuffer(nint device, uint bytes, uint bindFlags, uint miscFlags)
    {
        var desc = new BufferDesc { ByteWidth = bytes, BindFlags = bindFlags, MiscFlags = miscFlags };
        nint buffer = 0;
        var hr = ((delegate* unmanaged<nint, BufferDesc*, void*, nint*, int>)(*(void***)device)[3])(device, &desc, null, &buffer);
        return Gpu.Check(hr < 0 ? 0 : buffer, hr, $"CreateBuffer ({bytes} bytes)");
    }

    /// <summary>Main thread: Lumina's own RTV (mip 0) of UiComposite's D3D texture, re-created whenever the game
    /// re-creates the texture or changes its format.</summary>
    private bool EnsureImageRtv(nint texture, uint format)
    {
        if (texture == 0)
            return false;
        if (imageRtv != 0 && texture == imageRtvTexture && format == imageRtvFormat)
            return true;
        RetireImageRtv();
        var desc = stackalloc uint[5] { format, 4, 0, 0, 0 };   // D3D11_RTV_DIMENSION_TEXTURE2D, mip 0
        nint rtv = 0;
        var device = Gpu.Device();
        var hr = ((delegate* unmanaged<nint, nint, uint*, nint*, int>)(*(void***)device)[9])(device, texture, desc, &rtv);
        if (hr < 0 || rtv == 0)
            return false;
        imageRtv = rtv;
        imageRtvTexture = texture;
        imageRtvFormat = format;
        return true;
    }

    private void RetireImageRtv()
    {
        RetireObject(imageRtv);
        imageRtv = imageRtvTexture = 0;
        imageRtvFormat = 0;
    }
}
