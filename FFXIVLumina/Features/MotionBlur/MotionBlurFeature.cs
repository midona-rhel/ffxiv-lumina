using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using Dalamud.Bindings.ImGui;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.PostEffect;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;

namespace FFXIVLumina.Features.MotionBlur;

/// <summary>
/// Lumina's motion blur (MotionBlur/motionblur.hlsl): the tile max / neighbour max reconstruction filter of Jimenez
/// 2014 (SIGGRAPH Advances in Real-Time Rendering course), with a mode that picks the camera's motion, the objects'
/// motion or both. Camera motion is this pixel's depth reprojected with ClipToPrevClip = inverse(View × Proj) ×
/// (PrevView × PrevProj), built here from the main camera in double precision and un-jittered by the jitter delta as
/// the game's own velocity is. Object motion is the game's velocity (RTM+0x650, screen motion relative to the camera)
/// on the pixels of moving objects, which G3 (RTM+0x38) marks: its .r is the 65504 sentinel on static BG. The
/// per-mode rules are at the top of the shader.
/// Two callbacks: C/3/4 (tile max, neighbour max, the tile lists and the packed data of the listed tiles, right after
/// the game's velocity pass, with the opaque depth copy RTM+0x88) and C/C/0x101 (the blur of the listed tiles on the
/// image at stage C, RTM+0x4D0: after the game's DoF and camera motion blur, before the VFX screen blur, bloom, tone map,
/// AA and the upscaler; render resolution). The blur writes Lumina's own texture; a full-screen draw into the image's
/// RTV copies the listed tiles back. Pack, blur and copy take their counts from the GPU (indirect arguments), so a still
/// view costs the tile max pass only.
/// </summary>
internal sealed unsafe class MotionBlurFeature : Feature
{
    private const string ShaderFile = "MotionBlur/motionblur.hlsl";
    private const uint Tile = 40; // TILE in the shader

    private const uint PrepParamsBindKey = 0xC3000003, PrepKey = 0xC3000004, PrepParamsUnbindKey = 0xC3000005;
    private const uint BlurParamsBindKey = 0xCC000100, BlurKey = 0xCC000101, BlurParamsUnbindKey = 0xCC000102;

    // RenderTargetManager
    // Kernel::Texture: engine format, ID3D11Texture2D, SRV
    private const uint DxgiR16G16Float = 34;

    // Render::Camera: View, jittered projection, previous View / Projection as used by this
    // frame's g_CameraParameter. (+0x1A0 is the unjittered projection: its M31 = M32 = 0.)
    private const int FlagCameraMotionBlur = 1 << 8;

    private const int RetireFrames = 4;
    private const long RetireMilliseconds = 500;

    public enum BlurMode { Both, Camera, Objects }

    [StructLayout(LayoutKind.Sequential)]
    private struct Pipeline
    {
        public nint Reset, TileMax, Neighbor, Args, Pack, Blur, CopyVs, CopyPs, Constants, Sampler;
    }

    private const int PipelineObjects = 10;

    /// <summary>Allocated-size targets: packed (blur vector + linear depth) and output RGBA16F at full size,
    /// tile max and neighbour max RG16F per tile; the indirect arguments (16 uints) and the two tile lists
    /// (2 × <see cref="Capacity"/> uints), raw buffers.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Targets
    {
        public uint Width, Height, TilesX, TilesY;
        public nint Packed, PackedSrv, PackedUav;
        public nint TileMax, TileMaxSrv, TileMaxUav;
        public nint NeighborMax, NeighborMaxSrv, NeighborMaxUav;
        public nint Output, OutputSrv, OutputUav;
        public nint Args, ArgsUav;
        public nint Lists, ListsSrv, ListsUav;

        public readonly uint Capacity => TilesX * TilesY;
    }

    private const int TargetObjects = 17;
    // offsets into the arguments buffer (motionblur.hlsl ARG_*)
    private const uint ArgPack = 0, ArgBlur = 12, ArgDraw = 24;

    /// <summary>cbuffer MotionBlurFrame (160 bytes).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Constants
    {
        public Vector4 ClipToPrev0, ClipToPrev1, ClipToPrev2, ClipToPrev3, InvProjZ, InvProjW, Jitter;
        public uint Width, Height, Mode, Pad0;
        public uint TilesX, TilesY, Capacity, Pad2;
    }

    /// <summary>The callbacks' user data. Kernel::Texture pointers only: their D3D views are read in the callback,
    /// since a graphics-setting change re-creates them inside the same Texture.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Arg
    {
        public Pipeline* Pipeline;
        public Targets* Targets;
        public KernelTexture* A, B, C; // prep: velocity, depth copy, G3; blur: A = the stage-C image
        public nint ImageRtv;          // blur: Lumina's own RTV of the image's D3D texture (EnsureImageRtv)
        public Constants Constants;
    }

    private readonly record struct Retired(nint Block, int Offset, int Count, long Frame, long Tick);

    private readonly FeatureManager manager;
    private readonly IPluginLog log;
    private readonly List<Retired> retired = new();
    private Pipeline* pipeline;
    private Targets* targets;
    private readonly PipelineBuild build = new();   // the shaders compile and are created on a worker (Core/PipelineBuild.cs)
    private string? compiledSource;   // the source the current pipeline was built from, or the running build is
    private string? compileError;
    private string state = "";
    private (uint, uint, BlurMode, bool) stateShown;
    private long frame;
    private long lastRecordTick;
    private bool colorFromTable;
    private nint imageRtv, imageRtvTexture;   // our RTV of the stage-C image and the ID3D11Texture2D it views
    private double cameraDelta;
    private Vector2 jitter, prevJitter;
    private double[][]? lastMatrices; // formatted only when the bridge asks
    private bool gameMotionBlur;

    public MotionBlurFeature(FeatureManager manager, IPluginLog log)
    {
        this.manager = manager;
        this.log = log;
        manager.Profiler.Add("motionblur", "C/3 Lumina motion blur prep", PrepKey - 2, PrepKey + 2);
        manager.Profiler.Add("motionblur", "C/C Lumina motion blur", BlurKey - 2, BlurKey + 2);
    }

    public BlurMode Mode { get; private set; } = BlurMode.Both;

    public override string Id => "motionblur";
    public override string Title => "Motion blur";
    // Motion blur from the game's velocity (a tile-based reconstruction filter), on the image after the game's
    // depth of field and before bloom, tone mapping and upscaling. Mode: the camera's motion, moving objects' screen
    // motion, or both.
    public override string Summary => "Blurs moving things and camera motion.";
    public override IReadOnlyList<string> TunableFiles => [ShaderFile];

    public override string Status
    {
        get
        {
            if (!Enabled)
                return "off";
            if (pipeline == null)
                return compileError == null ? $"on, {Mode}; compiling the shaders" : $"on, {Mode}; shaders failed: {compileError}";
            var text = $"on, {Mode}; {state}";
            return compileError == null ? text : $"{text}; last recompile failed (old shaders kept): {compileError}";
        }
    }

    public override object? DebugState => new
    {
        state,
        mode = Mode.ToString(),
        compileError,
        pipeline = pipeline != null,
        targets = targets == null ? null : $"{targets->Width}×{targets->Height}, tiles {targets->TilesX}×{targets->TilesY}",
        image = colorFromTable ? "RTM+0x4D0 (stage C entry)" : "RTM+0x68 (stage C entry empty)",
        // largest |ClipToPrevClip − I| entry: about the jitter shift (~1e-3) while the camera stands still
        cameraDelta = Math.Round(cameraDelta, 6),
        jitter = $"{jitter.X:0.######}, {jitter.Y:0.######}",
        prevJitter = $"{prevJitter.X:0.######}, {prevJitter.Y:0.######}",
        gameCameraMotionBlur = gameMotionBlur,
        retired = retired.Count,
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
        compiledSource = null;
        compileError = null;
        state = "waiting for the first frame";
        stateShown = default;
        try
        {
            StartBuild();   // draws nothing until the shaders are ready (Update adopts them)
        }
        catch (Exception e)
        {
            log.Error($"motionblur: {e.Message}");
            return FirstLine(e.Message);
        }
        return null;
    }

    /// <summary>Main thread: a build of the current source on a worker, unless the pipeline is (being) built from
    /// it already. Throws when the source cannot be read.</summary>
    private void StartBuild()
    {
        var path = manager.ShaderPath(ShaderFile);
        var source = ShaderSource.Load(path, manager.Values, manager.ParamLayout);
        if (source == compiledSource)
            return;
        compiledSource = source;
        var defines = manager.Defines.ToList();
        var device = Device3D();
        build.Start(device, () => (nint)Build(device, source, path, defines), b => ReleaseBlock(b, 0, PipelineObjects));
    }

    protected override void OnDisable()
    {
        build.Cancel();
        Retire(ref pipeline);
        Retire(ref targets);
        RetireImageRtv();
        compiledSource = null;
        compileError = null;
    }

    public override void ShadersChanged()
    {
        if (!Enabled)
            return;
        try
        {
            StartBuild();   // the current pipeline keeps drawing until the new one is ready
        }
        catch (Exception e)
        {
            compileError = FirstLine(e.Message);
            log.Error($"motionblur: cannot read the shaders, keeping the previous ones: {e.Message}");
        }
    }

    /// <summary>Main thread (Update): adopts a finished build; the pipeline it replaces is retired.</summary>
    private void TakeBuild()
    {
        if (!build.TryTake(out var built, out var error))
            return;
        if (error != null)
        {
            compileError = FirstLine(error);
            log.Error(pipeline == null ? $"motionblur: shaders failed: {error}"
                                       : $"motionblur: recompile failed, keeping the previous shaders: {error}");
            return;
        }
        if (!Enabled)
        {
            ReleaseBlock(built, 0, PipelineObjects);
            return;
        }
        Retire(ref pipeline);
        pipeline = (Pipeline*)built;
        compileError = null;
    }

    public override void Update()
    {
        frame++;
        TakeBuild();
        var now = Environment.TickCount64;
        for (var i = retired.Count - 1; i >= 0; i--)
        {
            var r = retired[i];
            if (frame - r.Frame < RetireFrames || now - r.Tick < RetireMilliseconds)
                continue;
            Release(r);
            retired.RemoveAt(i);
        }
    }

    // ---- main thread: recording ----

    public override void Record(nint context)
    {
        if (pipeline == null)
            return;
        var rtm = (byte*)RenderTargetManager.Instance();
        if (rtm == null)
        {
            state = "waiting for the render targets";
            return;
        }
        var velocity = *(KernelTexture**)(rtm + KernelOffsets.RenderTargets.Velocity);
        var depth = *(KernelTexture**)(rtm + KernelOffsets.RenderTargets.DepthCopy);
        var g3 = *(KernelTexture**)(rtm + KernelOffsets.RenderTargets.G3);
        var color = *(KernelTexture**)(rtm + KernelOffsets.RenderTargets.StageC);
        colorFromTable = color != null;
        if (color == null)
            color = *(KernelTexture**)(rtm + KernelOffsets.RenderTargets.SceneColor);
        if (!Ready(velocity) || !Ready(depth) || !Ready(g3) || !Ready(color) || *(nint*)((byte*)color + KernelOffsets.Texture.Resource) == 0)
        {
            state = "waiting for the render targets";
            return;
        }
        uint vf = *(uint*)((byte*)velocity + KernelOffsets.Texture.Format), df = *(uint*)((byte*)depth + KernelOffsets.Texture.Format);
        uint cf = *(uint*)((byte*)color + KernelOffsets.Texture.Format), gf = *(uint*)((byte*)g3 + KernelOffsets.Texture.Format);
        if (vf != KernelOffsets.Texture.Rg16Float || df != KernelOffsets.Texture.D24S8 || cf != KernelOffsets.Texture.Rgba16Float || gf != KernelOffsets.Texture.Rgba16Float)
        {
            state = $"formats velocity 0x{vf:X} / depth 0x{df:X} / image 0x{cf:X} / G3 0x{gf:X}, expected 0x{KernelOffsets.Texture.Rg16Float:X} / " +
                    $"0x{KernelOffsets.Texture.D24S8:X} / 0x{KernelOffsets.Texture.Rgba16Float:X} / 0x{KernelOffsets.Texture.Rgba16Float:X}: not drawing";
            return;
        }
        uint allocW = color->AllocatedWidth, allocH = color->AllocatedHeight;
        if (allocW == 0 || allocH == 0 || velocity->AllocatedWidth != allocW || velocity->AllocatedHeight != allocH
            || depth->AllocatedWidth != allocW || depth->AllocatedHeight != allocH
            || g3->AllocatedWidth != allocW || g3->AllocatedHeight != allocH)
        {
            state = "targets of different sizes (resizing?)";
            return;
        }
        uint w = *(uint*)(rtm + KernelOffsets.RenderTargets.RenderSize), h = *(uint*)(rtm + KernelOffsets.RenderTargets.RenderSize + 4);
        if (w == 0 || h == 0 || w > allocW || h > allocH)
            (w, h) = (Math.Min(color->ActualWidth, allocW), Math.Min(color->ActualHeight, allocH));
        if (w == 0 || h == 0)
            return;

        var manager3d = Manager.Instance();
        var camera = manager3d == null ? null : manager3d->MainCamera;
        if (camera == null || camera->IsOrtho)
        {
            state = "no perspective main camera";
            return;
        }
        var cam = (byte*)camera;
        if ((byte*)&camera->ViewMatrix - cam != KernelOffsets.Camera.View || (byte*)&camera->ProjectionMatrix2 - cam != KernelOffsets.Camera.Projection)
        {
            state = "Render::Camera layout differs from the expected one: not drawing";
            return;
        }

        if (targets == null || targets->Width != allocW || targets->Height != allocH)
        {
            Retire(ref targets);
            try
            {
                targets = CreateTargets(allocW, allocH);
            }
            catch (Exception e)
            {
                state = $"could not create the targets: {e.Message}";
                return;
            }
        }

        var constants = BuildConstants(cam, w, h);
        constants.Capacity = targets->Capacity;
        var pem = PostEffectManager.Instance();
        gameMotionBlur = pem != null && (*(uint*)((byte*)pem + KernelOffsets.PostEffectFlags) & FlagCameraMotionBlur) != 0;

        var prep = new Arg { Pipeline = pipeline, Targets = targets, A = velocity, B = depth, C = g3, Constants = constants };
        if (!EnsureImageRtv(*(nint*)((byte*)color + KernelOffsets.Texture.Resource)))
        {
            state = "could not create a render target view of the image: not drawing";
            return;
        }
        var blur = new Arg { Pipeline = pipeline, Targets = targets, A = color, ImageRtv = imageRtv, Constants = constants };
        var ok = manager.Params.PushBindCompute(context, PrepParamsBindKey)
                 && RenderHook.PushCallback(context, PrepKey, &RunPrep, prep);
        manager.Params.PushUnbindCompute(context, PrepParamsUnbindKey);
        ok = ok && manager.Params.PushBindCompute(context, BlurParamsBindKey)
                && RenderHook.PushCallback(context, BlurKey, &RunBlur, blur);
        manager.Params.PushUnbindCompute(context, BlurParamsUnbindKey);
        if (!ok)
        {
            state = "could not record (tunables buffer or command memory)";
            return;
        }
        lastRecordTick = Environment.TickCount64;
        var shown = (w, h, Mode, colorFromTable);
        if (shown != stateShown)
        {
            stateShown = shown;
            state = $"{w}×{h}, {constants.TilesX}×{constants.TilesY} tiles of {Tile} px";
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
    private Constants BuildConstants(byte* cam, uint w, uint h)
    {
        var view = Affine(Load(cam + KernelOffsets.Camera.View));
        var proj = Load(cam + KernelOffsets.Camera.Projection);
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
        uint tilesX = (w + Tile - 1) / Tile, tilesY = (h + Tile - 1) / Tile;
        return new Constants
        {
            ClipToPrev0 = Column(m, 0), ClipToPrev1 = Column(m, 1), ClipToPrev2 = Column(m, 2), ClipToPrev3 = Column(m, 3),
            InvProjZ = Column(invProj, 2), InvProjW = Column(invProj, 3),
            Jitter = new Vector4((jitter.X - prevJitter.X) * 0.5f, (jitter.Y - prevJitter.Y) * -0.5f, 0, 0),
            Width = w, Height = h, Mode = (uint)Mode,
            TilesX = tilesX, TilesY = tilesY,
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

    private static bool Ready(KernelTexture* t) => t != null && *(nint*)((byte*)t + KernelOffsets.Texture.Srv) != 0;

    // ---- render thread ----

    private static nint Srv(KernelTexture* t) => t == null ? 0 : *(nint*)((byte*)t + KernelOffsets.Texture.Srv);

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
        if (ctx == 0)
            return;
        nint color = Srv(a->A), colorRtv = a->ImageRtv;
        if (color == 0 || colorRtv == 0)
            return;
        var p = a->Pipeline;
        var t = a->Targets;
        var c = &a->Constants;
        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            D3D11.UpdateSubresource(ctx, p->Constants, c);
            // stage C binds the image as the render target; D3D would null it as a CS input
            D3D11State.SetRenderTarget(ctx, 0);
            D3D11State.CsSetConstantBuffer(ctx, p->Constants);
            var srv = stackalloc nint[4];
            var uav = stackalloc nint[1];
            srv[0] = color; srv[1] = t->PackedSrv; srv[2] = t->NeighborMaxSrv; srv[3] = t->ListsSrv;
            uav[0] = t->OutputUav;
            D3D11Views.CsSetSampler(ctx, 0, p->Sampler); // restored with the rest of the CS state
            Bind(ctx, p->Blur, srv, 4, uav, 1);
            DispatchIndirect(ctx, t->Args, ArgBlur);
            Bind(ctx, 0, srv, 0, uav, 0);

            // the listed tiles back over the image: a full-screen triangle (0 or 1 instance) that discards the rest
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

    private static nint Device3D()
    {
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            throw new InvalidOperationException("no D3D11 device");
        return (nint)device->D3D11Forwarder;
    }

    /// <summary>Worker (PipelineBuild): compiles and creates the pipeline from the snapshot it is given; touches no
    /// state of the feature or the manager.</summary>
    private static Pipeline* Build(nint device, string source, string path, List<(string Name, string Value)> defines)
    {
        var p = (Pipeline*)NativeMemory.AllocZeroed((nuint)sizeof(Pipeline));
        try
        {
            p->Reset = Shader(device, source, path, defines, 1, "CSReset");
            p->TileMax = Shader(device, source, path, defines, 2, "CSTileMax");
            p->Neighbor = Shader(device, source, path, defines, 3, "CSNeighbor");
            p->Args = Shader(device, source, path, defines, 4, "CSArgs");
            p->Pack = Shader(device, source, path, defines, 5, "CSPack");
            p->Blur = Shader(device, source, path, defines, 6, "CSBlur");
            p->CopyVs = Shader(device, source, path, defines, 7, "VSCopy", "vs_5_0", D3D11.CreateVertexShaderIndex);
            p->CopyPs = Shader(device, source, path, defines, 7, "PSCopy", "ps_5_0", D3D11.CreatePixelShaderIndex);
            p->Constants = Check(D3D11.CreateConstantBuffer(device, (uint)sizeof(Constants), out var hr), hr, "CreateBuffer");
            p->Sampler = D3D11Views.CreateLinearClampSampler(device);
            if (p->Sampler == 0)
                throw new InvalidOperationException("CreateSamplerState failed");
            return p;
        }
        catch
        {
            ReleaseBlock((nint)p, 0, PipelineObjects);
            throw;
        }
    }

    private static nint Shader(nint device, string source, string path, List<(string Name, string Value)> features,
                               int pass, string entry, string target = "cs_5_0",
                               int createIndex = D3D11.CreateComputeShaderIndex)
    {
        var defines = features.Append(("MB_PASS", pass.ToString())).ToList();
        var code = D3DCompiler.Compile(source, path, entry, target, defines, out var messages)
                   ?? throw new InvalidOperationException($"{entry}: {messages}");
        return Check(D3D11.CreateShader(device, createIndex, code, out var hr), hr, $"create {entry}");
    }

    private static nint Check(nint created, int hr, string what) =>
        created != 0 ? created : throw new InvalidOperationException($"{what}: hr 0x{hr:X8}");

    private static Targets* CreateTargets(uint width, uint height)
    {
        var device = Device3D();
        var t = (Targets*)NativeMemory.AllocZeroed((nuint)sizeof(Targets));
        t->Width = width;
        t->Height = height;
        t->TilesX = (width + Tile - 1) / Tile;
        t->TilesY = (height + Tile - 1) / Tile;
        try
        {
            (t->Packed, t->PackedSrv, t->PackedUav) = Texture(device, width, height, D3D11.FormatR16G16B16A16Float);
            (t->TileMax, t->TileMaxSrv, t->TileMaxUav) = Texture(device, t->TilesX, t->TilesY, DxgiR16G16Float);
            (t->NeighborMax, t->NeighborMaxSrv, t->NeighborMaxUav) = Texture(device, t->TilesX, t->TilesY, DxgiR16G16Float);
            (t->Output, t->OutputSrv, t->OutputUav) = Texture(device, width, height, D3D11.FormatR16G16B16A16Float);
            t->Args = RawBuffer(device, 16 * 4, D3D11.BindUnorderedAccess, MiscDrawIndirectArgs | MiscBufferAllowRawViews);
            t->ArgsUav = Check(D3D11Views.CreateUav(device, t->Args, FormatR32Typeless, UavBuffer, 0, 16, BufferRaw), -1, "args UAV");
            var listWords = 2 * t->Capacity;
            t->Lists = RawBuffer(device, listWords * 4, D3D11.BindShaderResource | D3D11.BindUnorderedAccess, MiscBufferAllowRawViews);
            t->ListsSrv = Check(D3D11Views.CreateSrv(device, t->Lists, FormatR32Typeless, SrvBufferEx, 0, listWords, BufferRaw), -1, "lists SRV");
            t->ListsUav = Check(D3D11Views.CreateUav(device, t->Lists, FormatR32Typeless, UavBuffer, 0, listWords, BufferRaw), -1, "lists UAV");
            return t;
        }
        catch
        {
            ReleaseBlock((nint)t, 16, TargetObjects);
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
        return Check(hr < 0 ? 0 : buffer, hr, $"CreateBuffer ({bytes} bytes)");
    }

    private static (nint Texture, nint Srv, nint Uav) Texture(nint device, uint width, uint height, uint format)
    {
        var texture = D3D11.CreateTexture2D(device, width, height, format,
                                            D3D11.BindShaderResource | D3D11.BindUnorderedAccess, out var hr);
        if (texture == 0)
            throw new InvalidOperationException($"CreateTexture2D {width}×{height} format {format}: hr 0x{hr:X8}");
        var srv = D3D11.CreateShaderResourceView(device, texture, out hr);
        var uav = srv == 0 ? 0 : D3D11.CreateUnorderedAccessView(device, texture, out hr);
        if (srv == 0 || uav == 0)
        {
            D3DCompiler.Release(srv);
            D3DCompiler.Release(texture);
            throw new InvalidOperationException($"views of a {width}×{height} format {format} texture: hr 0x{hr:X8}");
        }
        return (texture, srv, uav);
    }

    private void Retire(ref Pipeline* p)
    {
        if (p != null)
            retired.Add(new Retired((nint)p, 0, PipelineObjects, frame, Environment.TickCount64));
        p = null;
    }

    private void Retire(ref Targets* t)
    {
        if (t != null)
            retired.Add(new Retired((nint)t, 16, TargetObjects, frame, Environment.TickCount64));
        t = null;
    }

    /// <summary>Main thread: Lumina's own RTV (RGBA16F, mip 0) of the stage-C image's D3D texture, re-created when the
    /// game re-creates that texture (a resize does so inside the same Kernel::Texture). Created here rather than read
    /// from the Kernel::Texture, so the render thread only ever binds an object we hold a reference to.</summary>
    private bool EnsureImageRtv(nint texture)
    {
        if (texture == 0)
            return false;
        if (imageRtv != 0 && texture == imageRtvTexture)
            return true;
        RetireImageRtv();
        var desc = stackalloc uint[5] { D3D11.FormatR16G16B16A16Float, 4, 0, 0, 0 };   // D3D11_RTV_DIMENSION_TEXTURE2D, mip 0
        nint rtv = 0;
        var device = Device3D();
        var hr = ((delegate* unmanaged<nint, nint, uint*, nint*, int>)(*(void***)device)[9])(device, texture, desc, &rtv);
        if (hr < 0 || rtv == 0)
            return false;
        imageRtv = rtv;
        imageRtvTexture = texture;
        return true;
    }

    private void RetireImageRtv()
    {
        if (imageRtv != 0)
        {
            var block = (nint*)NativeMemory.Alloc((nuint)sizeof(nint));
            *block = imageRtv;
            retired.Add(new Retired((nint)block, 0, 1, frame, Environment.TickCount64));
        }
        imageRtv = imageRtvTexture = 0;
    }

    private static void Release(Retired r) => ReleaseBlock(r.Block, r.Offset, r.Count);

    private static void ReleaseBlock(nint block, int offset, int count)
    {
        var objects = (nint*)(block + offset);
        for (var i = 0; i < count; i++)
            D3DCompiler.Release(objects[i]);
        NativeMemory.Free((void*)block);
    }

    private static string FirstLine(string text)
    {
        var lines = text.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        return lines.FirstOrDefault(l => l.Contains("error", StringComparison.OrdinalIgnoreCase)) ?? lines.FirstOrDefault() ?? text;
    }

    public override void Dispose()
    {
        build.Dispose();
        Retire(ref pipeline);
        Retire(ref targets);
        RetireImageRtv();
        var since = Environment.TickCount64 - lastRecordTick;
        if (lastRecordTick != 0 && since < RetireMilliseconds)
            Thread.Sleep((int)(RetireMilliseconds - since));
        foreach (var r in retired)
            Release(r);
        retired.Clear();
    }
}
