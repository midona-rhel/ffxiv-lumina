using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Game;
using FFXIVClientStructs.FFXIV.Client.Game.Control;
using FFXIVClientStructs.FFXIV.Client.Game.Object;
using FFXIVClientStructs.FFXIV.Client.Graphics.Environment;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.PostEffect;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;

namespace FFXIVLumina.Features.DepthOfField;

/// <summary>
/// Lumina's depth of field (DepthOfField/dof.hlsl): a thin-lens CoC and a half-res near/far gather, replacing the
/// game's DoF (GameDofSwitch) wherever that runs.
/// Lens: the game's focus values while its DoF runs (PostEffectManager effect bit 7; PostEffectManager+0x46E8
/// PostEffectDepthOfFieldParameters: a manual near/far band, or FocusDistance and FNumber); otherwise autofocus on the
/// GPose target (in GPose) or the local player at f/1.4. DOF_FNUMBER_SCALE multiplies the f-number.
/// Where: one switch, <see cref="Slot"/>. Transparent (default): B/0x7FFFFE, after the model transparents and before the
/// VFX layers (B/0x800000), on the stage-B image with the semitransparent depth RTM+0xE8, which holds the hair fringe
/// and fur edges +0x70 lacks (verified by the transparency probe). GameSlot: C/C/0x80, right after the game's own DoF
/// slot (C/B/FFFFFF) and before Lumina's motion blur, on the stage-C image with the opaque depth copy RTM+0x88.
/// The main depth RTM+0x70 is read too: the nearer of the two is used (and DOF_DEBUG 2 shows where they differ).
/// </summary>
internal sealed unsafe class DepthOfFieldFeature : Feature
{
    private const string ShaderFile = "DepthOfField/dof.hlsl";
    private const uint Tile = 16;            // half-res texels per tile (TILE in the shader)
    private const float MaxCocPixels = 32f;  // full-res px; ≤ 2·Tile
    private const float MaxCocShare = 0.0222f;  // of the render height (32 px at 1440)
    private const float SensorHeight = 0.024f;  // m
    private const float DefaultFNumber = 1.4f;
    private const float FocusSeconds = 0.15f;   // autofocus time constant

    public enum DofSlot { Transparent, GameSlot }

    private readonly record struct SlotInfo(uint Key, int ImageEntry, int Depth, string Text);

    private static readonly SlotInfo[] Slots =
    [
        new(0xCB7FFFFE, 0x4C8, 0xE8, "B/0x7FFFFE, stage-B image, depth +0xE8"),
        new(0xCC000080, 0x4D0, 0x88, "C/C/0x80, stage-C image, depth +0x88"),
    ];

    /// <summary>The one switch for where the pass runs and which depth it reads.</summary>
    private const DofSlot Slot = DofSlot.Transparent;

    private const uint DxgiR16G16Float = 34;
    private const int FlagDof = 1 << 7;

    private const int RetireFrames = 4;
    private const long RetireMilliseconds = 500;

    [StructLayout(LayoutKind.Sequential)]
    private struct Pipeline
    {
        public nint Prep, Neighbor, Gather, Reset, Reduce, Args, CompositeVs, CompositePs, Constants, Sampler, Blend;
        public nint ArgsBuffer, ArgsUav;
    }

    private const int PipelineObjects = 13;

    /// <summary>Views of the game's textures: a render target view of the image (the composite draws into it) and
    /// stencil views of the two depths (DOF_DEBUG 3). Re-created when the game's textures change.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Views
    {
        public nint ImageRtv, Stencil, StencilMain;
    }

    private const int ViewObjects = 3;

    [StructLayout(LayoutKind.Sequential)]
    private struct Targets
    {
        public uint Width, Height, HalfWidth, HalfHeight, TilesX, TilesY, Pad0, Pad1;
        public nint Prep, PrepSrv, PrepUav;
        public nint Tile, TileSrv, TileUav;
        public nint Neighbor, NeighborSrv, NeighborUav;
        public nint Far, FarSrv, FarUav;
        public nint Near, NearSrv, NearUav;
    }

    private const int TargetObjects = 15;
    private const int TargetHeader = 32;

    /// <summary>cbuffer DofFrame (80 bytes).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Constants
    {
        public Vector4 InvProjZ, InvProjW, Lens;
        public uint Width, Height, HalfWidth, HalfHeight;
        public uint TilesX, TilesY, Pad0, Pad1;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Arg
    {
        public Pipeline* Pipeline;
        public Targets* Targets;
        public Views* Views;
        public KernelTexture* Image, Depth, DepthMain;
        public Constants Constants;
    }

    private readonly record struct Retired(nint Block, int Offset, int Count, long Frame, long Tick);

    private readonly FeatureManager manager;
    private readonly IPluginLog log;
    private readonly GameDofSwitch gameDof = new();
    private readonly List<Retired> retired = new();
    private readonly PipelineBuild build = new();   // compiles and creates on a worker (Core/PipelineBuild.cs)
    private readonly Stopwatch clock = Stopwatch.StartNew();
    private Pipeline* pipeline;
    private Targets* targets;
    private Views* views;
    private (nint Image, nint Depth, nint Main) viewKeys;
    private string viewState = "";
    private string? compiledSource;   // the source the pipeline was built, or is being built, from
    private string? compileError;
    private string state = "";
    private long frame, lastRecordTick;
    private double lastFocusTime;

    // lens of the last frame (debug state)
    private string focusSource = "", focusTarget = "";
    private float focus, smoothFocus, fNumber, focalLength, cocScale, maxCoc;
    private bool gameDofOn;
    private byte gameDofOwner;
    private long gameDofFrames, recordedFrames;
    private bool recorded;   // the pass was recorded since the last Update
    private string gameDofParams = "";

    public DepthOfFieldFeature(FeatureManager manager, IPluginLog log)
    {
        this.manager = manager;
        this.log = log;
        var key = Slots[(int)Slot].Key;
        manager.Profiler.Add("dof", "Lumina depth of field", key - 2, key + 1);
    }

    public override string Id => "dof";
    public override string Title => "Depth of field";
    // A camera-lens depth of field (thin lens: the game's field of view sets the focal length) with round bokeh,
    // replacing the game's. Focus: the game's own focus while its DoF runs (GPose, cutscenes), else the GPose target
    // or your character.
    public override string Summary => "Blurs what is out of focus, like a camera lens.";
    public override IReadOnlyList<string> TunableFiles => [ShaderFile];

    public override string Status
    {
        get
        {
            if (!Enabled)
                return "off";
            if (pipeline == null)
                return compileError == null ? "on; compiling the shaders (the game's DoF until then)"
                                            : $"on; shaders failed (the game's DoF): {compileError}";
            var text = $"on; {state}; {gameDof.State}";
            return compileError == null ? text : $"{text}; last recompile failed (old shaders kept): {compileError}";
        }
    }

    public override object? DebugState => new
    {
        state,
        compileError,
        slot = Slots[(int)Slot].Text,
        views = viewState,
        gameDof = gameDof.State,
        gameDofBit7 = gameDofOn,
        gameDofOwner = $"0x{gameDofOwner:X2}",
        gameDofFrames,
        recordedFrames,
        gameDofParams,
        focusSource,
        focusTarget,
        focusMeters = Math.Round(focus, 3),
        smoothedFocusMeters = Math.Round(smoothFocus, 3),
        fNumber = Math.Round(fNumber, 3),
        focalLengthMm = Math.Round(focalLength * 1000, 1),
        cocScalePxM = Math.Round(cocScale, 4),
        backgroundCocPx = Math.Round(focus > 0 ? cocScale / focus : 0, 2),
        maxCocPx = maxCoc,
        retired = retired.Count,
    };

    // ---- lifecycle ----

    protected override string? OnEnable()
    {
        compiledSource = null;
        compileError = null;
        state = "waiting for the first frame";
        smoothFocus = 0;
        try
        {
            StartBuild();
        }
        catch (Exception e)
        {
            log.Error($"dof: {e.Message}");
            return FirstLine(e.Message);
        }
        return null;
    }

    protected override void OnDisable()
    {
        build.Cancel();
        gameDof.Restore("game's DoF untouched");
        Retire(ref pipeline);
        Retire(ref targets);
        RetireViews();
        compiledSource = null;
        compileError = null;
    }

    public override void ShadersChanged()
    {
        if (!Enabled)
            return;
        try
        {
            StartBuild();
        }
        catch (Exception e)
        {
            compileError = FirstLine(e.Message);
            log.Error($"dof: cannot read the shaders, keeping the previous ones: {e.Message}");
        }
    }

    // compiles on a worker (PipelineBuild); the old pipeline, or none, is used until TakeBuild swaps the new one in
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

    private void TakeBuild()
    {
        if (!build.TryTake(out var built, out var error))
            return;
        if (error != null)
        {
            compileError = FirstLine(error);
            log.Error(pipeline == null ? $"dof: shaders failed: {error}" : $"dof: recompile failed, keeping the previous shaders: {error}");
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
        // the game's DoF is taken out only while ours runs: a frame where ours returned early keeps the game's
        gameDof.Update(Enabled && recorded);
        recorded = false;
        var now = Environment.TickCount64;
        for (var i = retired.Count - 1; i >= 0; i--)
        {
            var r = retired[i];
            if (frame - r.Frame < RetireFrames || now - r.Tick < RetireMilliseconds)
                continue;
            ReleaseBlock(r.Block, r.Offset, r.Count);
            retired.RemoveAt(i);
        }
    }

    // ---- main thread: recording ----

    public override void Record(nint context)
    {
        if (pipeline == null)
            return;
        var slot = Slots[(int)Slot];
        var rtm = (byte*)RenderTargetManager.Instance();
        if (rtm == null)
        {
            state = "waiting for the render targets";
            return;
        }
        var image = *(KernelTexture**)(rtm + slot.ImageEntry);
        if (image == null)
            image = *(KernelTexture**)(rtm + KernelOffsets.RenderTargets.SceneColor);
        var depth = *(KernelTexture**)(rtm + slot.Depth);
        var depthMain = *(KernelTexture**)(rtm + KernelOffsets.RenderTargets.Depth);
        if (!Ready(image) || !Ready(depth) || !Ready(depthMain) || *(nint*)((byte*)image + KernelOffsets.Texture.Resource) == 0)
        {
            state = "waiting for the render targets";
            return;
        }
        var cf = *(uint*)((byte*)image + KernelOffsets.Texture.Format);
        if (cf != KernelOffsets.Texture.Rgba16Float)
        {
            state = $"image format 0x{cf:X}, expected 0x{KernelOffsets.Texture.Rgba16Float:X}: not drawing";
            return;
        }
        uint allocW = image->AllocatedWidth, allocH = image->AllocatedHeight;
        if (allocW == 0 || allocH == 0 || depth->AllocatedWidth != allocW || depth->AllocatedHeight != allocH
            || depthMain->AllocatedWidth != allocW || depthMain->AllocatedHeight != allocH)
        {
            state = "targets of different sizes (resizing?)";
            return;
        }
        uint w = *(uint*)(rtm + KernelOffsets.RenderTargets.RenderSize), h = *(uint*)(rtm + KernelOffsets.RenderTargets.RenderSize + 4);
        if (w == 0 || h == 0 || w > allocW || h > allocH)
            (w, h) = (Math.Min(image->ActualWidth, allocW), Math.Min(image->ActualHeight, allocH));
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

        if (!EnsureViews(image, depth, depthMain))
        {
            state = $"no render target view of the image: {viewState}";
            return;
        }

        var constants = BuildConstants(cam, w, h);
        if (constants.Lens.X <= 0)
        {
            state = "no focus: nothing to blur (the game's DoF stays)";
            return;
        }
        var arg = new Arg
        {
            Pipeline = pipeline, Targets = targets, Views = views, Image = image, Depth = depth, DepthMain = depthMain,
            Constants = constants,
        };
        // the composite is a pixel shader: the tunables go to PS b13 as well as CS b13
        var ok = manager.Params.PushBindCompute(context, slot.Key - 1)
                 && manager.Params.PushBind(context, slot.Key - 1)
                 && RenderHook.PushCallback(context, slot.Key, &Run, arg);
        manager.Params.PushUnbindCompute(context, slot.Key + 1);
        manager.Params.PushUnbind(context, slot.Key + 1);
        if (!ok)
        {
            state = "could not record (tunables buffer or command memory)";
            return;
        }
        recordedFrames++;
        recorded = true;
        lastRecordTick = Environment.TickCount64;
        state = $"{w}×{h}, half {constants.HalfWidth}×{constants.HalfHeight}, {slot.Text}";
    }

    private Constants BuildConstants(byte* cam, uint w, uint h)
    {
        var view = Load(cam + KernelOffsets.Camera.View);
        var proj = Load(cam + KernelOffsets.Camera.Projection);
        var invProj = Invert(proj);
        var p22 = Math.Abs(proj[5]);
        focalLength = (float)(SensorHeight * 0.5 * p22);

        // the game's DoF state and focus values
        var pem = PostEffectManager.Instance();
        gameDofOn = pem != null && (*(uint*)((byte*)pem + KernelOffsets.PostEffectFlags) & FlagDof) != 0;
        if (gameDofOn)
            gameDofFrames++;
        var env = EnvManager.Instance();
        gameDofOwner = env == null ? (byte)0 : *((byte*)env + KernelOffsets.Environment.DofOverrideOwner);
        float scale = 0, s = 0, n = DefaultFNumber;
        string source;
        var auto = AutoFocus(view, out focusTarget);
        if (pem != null && gameDofOn)
        {
            ref var d = ref pem->DepthOfField;
            gameDofParams = $"updated {d.UseUpdatedDepthOfField}, manual {d.UseManualDepthOfField}, override " +
                            $"{d.UseFocusDistanceOverride}, near {d.NearFocusDistance:0.###}, far {d.FarFocusDistance:0.###}, " +
                            $"farBlur {d.FarBlurDistance:0.###}, rates {d.NearBlurRate:0.###}/{d.FarBlurRate:0.###}, " +
                            $"focus {d.FocusDistance:0.###}, f/{d.FNumber:0.###}";
            float near = d.NearFocusDistance, far = d.FarFocusDistance;
            if (d.UseManualDepthOfField && near > 0 && far > near)
            {
                // the band [near, far] in focus: focus at its harmonic middle, 1 px of blur at its edges
                s = 2 * near * far / (near + far);
                scale = (float)(1.0 / Math.Abs(1.0 / s - 1.0 / near));
                source = "game: manual band";
            }
            else
            {
                s = d.FocusDistance > 0.05f ? d.FocusDistance : auto;
                n = d.FNumber is > 0.1f and < 64f ? d.FNumber : DefaultFNumber;
                source = d.FocusDistance > 0.05f ? "game: focus distance" : "game DoF on, autofocus";
            }
        }
        else
        {
            s = auto;
            source = "autofocus";
        }

        // autofocus is smoothed (log space); game values are used as they are
        var now = clock.Elapsed.TotalSeconds;
        var dt = Math.Clamp(now - lastFocusTime, 0, 1);
        lastFocusTime = now;
        if (s > 0)
        {
            if (smoothFocus <= 0 || source.StartsWith("game:"))
                smoothFocus = s;
            else
                smoothFocus = (float)Math.Exp(Math.Log(smoothFocus) + (Math.Log(s) - Math.Log(smoothFocus)) * (1 - Math.Exp(-dt / FocusSeconds)));
        }
        focus = s;
        var sf = Math.Max(smoothFocus, focalLength * 1.5f);
        if (scale <= 0 && smoothFocus > 0)
            scale = (float)(h * p22 * 0.5 * (focalLength * focalLength / n) * sf / (sf - focalLength));
        fNumber = n;
        cocScale = scale;
        focusSource = source;
        maxCoc = MathF.Min(MaxCocPixels, MathF.Round(h * MaxCocShare));

        Vector4 Column(double[] a, int c) => new((float)a[c], (float)a[4 + c], (float)a[8 + c], (float)a[12 + c]);
        uint hw = (w + 1) / 2, hh = (h + 1) / 2;
        return new Constants
        {
            InvProjZ = Column(invProj, 2), InvProjW = Column(invProj, 3),
            Lens = new Vector4(scale, smoothFocus > 0 ? 1f / sf : 0, maxCoc, frame % 64),
            Width = w, Height = h, HalfWidth = hw, HalfHeight = hh,
            TilesX = (hw + Tile - 1) / Tile, TilesY = (hh + Tile - 1) / Tile,
        };
    }

    /// <summary>
    /// View distance (m, along the camera's forward axis) of the GPose target in GPose, else of the local player: the
    /// actor position plus 0.85 of its height (about the chest; unverified against bones). 0 if there is none.
    /// </summary>
    private static float AutoFocus(double[] view, out string target)
    {
        GameObject* obj = null;
        target = "none";
        var inGPose = GameMain.IsInGPose();
        if (inGPose)
        {
            var ts = TargetSystem.Instance();
            if (ts != null && ts->GPoseTarget != null)
            {
                obj = ts->GPoseTarget;
                target = "GPose target";
            }
        }
        if (obj == null)
        {
            var player = Control.GetLocalPlayer();
            if (player != null)
            {
                obj = (GameObject*)player;
                target = inGPose ? "local player (GPose, no target)" : "local player";
            }
        }
        if (obj == null)
            return 0;
        var height = obj->Height is > 0.3f and < 6f ? obj->Height : 1.8f;
        double x = obj->Position.X, y = obj->Position.Y + 0.85 * height, z = obj->Position.Z;
        // row vectors: view z = p · column 2; the camera looks down −z
        var vz = x * view[2] + y * view[6] + z * view[10] + view[14];
        var distance = (float)-vz;
        return distance > 0.05f ? distance : 0;
    }

    private static double[] Load(byte* p)
    {
        var f = (float*)p;
        var m = new double[16];
        for (var i = 0; i < 16; i++)
            m[i] = f[i];
        return m;
    }

    /// <summary>Gauss-Jordan with partial pivoting; the identity if singular.</summary>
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
    private static void Run(void* argument)
    {
        try
        {
            RunBody(argument);
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("dof", nameof(Run), e);
        }
    }

    private static void RunBody(void* argument)
    {
        var a = (Arg*)argument;
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        nint image = Srv(a->Image), depth = Srv(a->Depth), depthMain = Srv(a->DepthMain);
        var v = a->Views;
        if (image == 0 || depth == 0 || depthMain == 0 || v == null || v->ImageRtv == 0)
            return;
        var p = a->Pipeline;
        var t = a->Targets;
        var c = &a->Constants;
        if (c->Lens.X <= 0)
            return; // no focus: nothing to blur
        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            D3D11.UpdateSubresource(ctx, p->Constants, c);
            // the image is the bound render target and the depth may be the bound depth target: unbind both
            D3D11State.SetRenderTarget(ctx, 0);
            D3D11State.CsSetConstantBuffer(ctx, p->Constants);
            D3D11Views.CsSetSampler(ctx, 0, p->Sampler);
            var srv = stackalloc nint[6];
            var uav = stackalloc nint[2];

            // early-out: the frame's depth range → largest CoC → indirect arguments (zero work when < 1 px)
            uav[0] = p->ArgsUav;
            Bind(ctx, p->Reset, srv, 0, uav, 1);
            D3D11.Dispatch(ctx, 1, 1, 1);
            srv[0] = depth; srv[1] = depthMain;
            Bind(ctx, p->Reduce, srv, 2, uav, 1);
            D3D11.Dispatch(ctx, (c->Width + 31) / 32, (c->Height + 31) / 32, 1);
            Bind(ctx, p->Args, srv, 0, uav, 1);
            D3D11.Dispatch(ctx, 1, 1, 1);
            Bind(ctx, 0, srv, 0, uav, 0); // the arguments buffer is read as such only when no longer a UAV

            srv[0] = image; srv[1] = depth; srv[2] = depthMain;
            uav[0] = t->PrepUav; uav[1] = t->TileUav;
            Bind(ctx, p->Prep, srv, 3, uav, 2);
            DispatchIndirect(ctx, p->ArgsBuffer, 0);

            srv[0] = t->TileSrv;
            uav[0] = t->NeighborUav;
            Bind(ctx, p->Neighbor, srv, 1, uav, 1);
            DispatchIndirect(ctx, p->ArgsBuffer, 12);

            srv[0] = t->PrepSrv; srv[1] = t->NeighborSrv;
            uav[0] = t->FarUav; uav[1] = t->NearUav;
            Bind(ctx, p->Gather, srv, 2, uav, 2);
            DispatchIndirect(ctx, p->ArgsBuffer, 24);
            Bind(ctx, 0, srv, 0, uav, 0);

            // composite: a full-screen triangle blended into the image (rgb only)
            var rtv = v->ImageRtv;
            Vtbl(ctx, 33, out var omSetRenderTargets);
            ((delegate* unmanaged<nint, uint, nint*, nint, void>)omSetRenderTargets)(ctx, 1, &rtv, 0);
            var viewport = stackalloc float[6] { 0, 0, c->Width, c->Height, 0, 1 };
            Vtbl(ctx, 44, out var rsSetViewports);
            ((delegate* unmanaged<nint, uint, float*, void>)rsSetViewports)(ctx, 1, viewport);
            Vtbl(ctx, 35, out var omSetBlendState);
            ((delegate* unmanaged<nint, nint, float*, uint, void>)omSetBlendState)(ctx, p->Blend, null, 0xFFFFFFFF);
            Vtbl(ctx, 36, out var omSetDepthStencilState);
            ((delegate* unmanaged<nint, nint, uint, void>)omSetDepthStencilState)(ctx, 0, 0);
            Vtbl(ctx, 43, out var rsSetState);
            ((delegate* unmanaged<nint, nint, void>)rsSetState)(ctx, 0);
            Vtbl(ctx, 17, out var iaSetInputLayout);
            ((delegate* unmanaged<nint, nint, void>)iaSetInputLayout)(ctx, 0);
            Vtbl(ctx, 24, out var iaSetTopology);
            ((delegate* unmanaged<nint, uint, void>)iaSetTopology)(ctx, 4); // triangle list
            Vtbl(ctx, 30, out var setPredication);
            ((delegate* unmanaged<nint, nint, int, void>)setPredication)(ctx, 0, 0);
            D3D11State.SetGraphicsShaders(ctx, p->CompositeVs, p->CompositePs);
            srv[0] = depth; srv[1] = depthMain; srv[2] = t->FarSrv; srv[3] = t->NearSrv;
            srv[4] = v->Stencil; srv[5] = v->StencilMain;
            D3D11State.PsSetShaderResources(ctx, 6, srv);
            D3D11State.PsSetConstantBuffer(ctx, p->Constants);
            D3D11Views.PsSetSampler(ctx, 0, p->Sampler);
            Vtbl(ctx, 40, out var drawInstancedIndirect);
            ((delegate* unmanaged<nint, nint, uint, void>)drawInstancedIndirect)(ctx, p->ArgsBuffer, 36);
            var none = stackalloc nint[6];
            D3D11State.PsSetShaderResources(ctx, 6, none);
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);
        }
    }

    private static void Vtbl(nint com, int index, out nint function) => function = (nint)(*(void***)com)[index];

    private static void DispatchIndirect(nint ctx, nint buffer, uint offset)
    {
        Vtbl(ctx, 42, out var f);
        ((delegate* unmanaged<nint, nint, uint, void>)f)(ctx, buffer, offset);
    }

    /// <summary>All CS inputs and outputs off first (an SRV of a resource bound as a UAV is dropped by D3D), then
    /// outputs, inputs, shader.</summary>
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

    // worker thread (PipelineBuild): touches no feature or manager state
    private static Pipeline* Build(nint device, string source, string path, List<(string Name, string Value)> defines)
    {
        var p = (Pipeline*)NativeMemory.AllocZeroed((nuint)sizeof(Pipeline));
        try
        {
            p->Prep = Shader(device, source, path, defines, 1, "CSPrep");
            p->Neighbor = Shader(device, source, path, defines, 2, "CSNeighbor");
            p->Gather = Shader(device, source, path, defines, 3, "CSGather");
            p->CompositeVs = Shader(device, source, path, defines, 4, "VSComposite", "vs_5_0", D3D11.CreateVertexShaderIndex);
            p->CompositePs = Shader(device, source, path, defines, 4, "PSComposite", "ps_5_0", D3D11.CreatePixelShaderIndex);
            p->Reset = Shader(device, source, path, defines, 5, "CSReset");
            p->Reduce = Shader(device, source, path, defines, 6, "CSReduce");
            p->Args = Shader(device, source, path, defines, 7, "CSArgs");
            // premultiplied over: rgb = src + dst·(1 − src.a); the image's alpha is left as it is
            var blend = new D3D11.BlendDesc
            {
                Rt0 = new D3D11.RenderTargetBlendDesc
                {
                    BlendEnable = 1, SrcBlend = D3D11.BlendOne, DestBlend = BlendInvSrcAlpha, BlendOp = D3D11.BlendOpAdd,
                    SrcBlendAlpha = D3D11.BlendZero, DestBlendAlpha = D3D11.BlendOne, BlendOpAlpha = D3D11.BlendOpAdd,
                    WriteMask = 7,
                },
            };
            p->Blend = Check(D3D11.CreateBlendState(device, blend, out var bhr), bhr, "CreateBlendState");
            (p->ArgsBuffer, p->ArgsUav) = CreateArgsBuffer(device);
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

    private static nint Shader(nint device, string source, string path, List<(string Name, string Value)> features, int pass,
                               string entry, string target = "cs_5_0", int createIndex = D3D11.CreateComputeShaderIndex)
    {
        var defines = features.Append(("DOF_PASS", pass.ToString())).ToList();
        var code = D3DCompiler.Compile(source, path, entry, target, defines, out var messages)
                   ?? throw new InvalidOperationException($"{entry}: {messages}");
        return Check(D3D11.CreateShader(device, createIndex, code, out var hr), hr, $"create {entry}");
    }

    private const int BlendInvSrcAlpha = 6;   // D3D11_BLEND_INV_SRC_ALPHA

    [StructLayout(LayoutKind.Sequential)]
    private struct BufferDesc
    {
        public uint ByteWidth, Usage, BindFlags, CpuAccessFlags, MiscFlags, StructureByteStride;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ViewDesc
    {
        public uint Format, Dimension, A, B, C;
    }

    /// <summary>16 uints of indirect arguments (DRAWINDIRECT_ARGS | ALLOW_RAW_VIEWS) and a raw UAV of them.</summary>
    private static (nint Buffer, nint Uav) CreateArgsBuffer(nint device)
    {
        var desc = new BufferDesc { ByteWidth = 64, BindFlags = D3D11.BindUnorderedAccess, MiscFlags = 0x10 | 0x20 };
        nint buffer = 0;
        Vtbl(device, 3, out var createBuffer);
        var hr = ((delegate* unmanaged<nint, BufferDesc*, void*, nint*, int>)createBuffer)(device, &desc, null, &buffer);
        if (hr < 0 || buffer == 0)
            throw new InvalidOperationException($"CreateBuffer (indirect arguments): hr 0x{hr:X8}");
        // R32_TYPELESS, D3D11_UAV_DIMENSION_BUFFER, first 0, 16 elements, D3D11_BUFFER_UAV_FLAG_RAW
        var view = new ViewDesc { Format = 39, Dimension = 1, A = 0, B = 16, C = 1 };
        nint uav = 0;
        Vtbl(device, 8, out var createUav);
        hr = ((delegate* unmanaged<nint, nint, ViewDesc*, nint*, int>)createUav)(device, buffer, &view, &uav);
        if (hr < 0 || uav == 0)
        {
            D3DCompiler.Release(buffer);
            throw new InvalidOperationException($"CreateUnorderedAccessView (indirect arguments): hr 0x{hr:X8}");
        }
        return (buffer, uav);
    }

    /// <summary>The image's RTV (RGBA16F, mip 0) and the two depths' stencil SRVs (X24_TYPELESS_G8_UINT), for these
    /// D3D textures; kept while they stay the same.</summary>
    private bool EnsureViews(KernelTexture* image, KernelTexture* depth, KernelTexture* depthMain)
    {
        var keys = (*(nint*)((byte*)image + KernelOffsets.Texture.Resource), *(nint*)((byte*)depth + KernelOffsets.Texture.Resource),
                    *(nint*)((byte*)depthMain + KernelOffsets.Texture.Resource));
        if (views != null && keys == viewKeys)
            return views->ImageRtv != 0;
        RetireViews();
        if (keys.Item1 == 0)
            return false;
        var device = Device3D();
        var v = (Views*)NativeMemory.AllocZeroed((nuint)sizeof(Views));
        var rtvDesc = new ViewDesc { Format = D3D11.FormatR16G16B16A16Float, Dimension = 4 }; // TEXTURE2D, mip 0
        nint rtv = 0;
        Vtbl(device, 9, out var createRtv);
        var hr = ((delegate* unmanaged<nint, nint, ViewDesc*, nint*, int>)createRtv)(device, keys.Item1, &rtvDesc, &rtv);
        v->ImageRtv = hr < 0 ? 0 : rtv;
        const uint X24G8Uint = 47;
        v->Stencil = keys.Item2 == 0 ? 0 : D3D11Views.CreateSrv(device, keys.Item2, X24G8Uint, D3D11Views.SrvTexture2D, 0, 1);
        v->StencilMain = keys.Item3 == 0 ? 0 : D3D11Views.CreateSrv(device, keys.Item3, X24G8Uint, D3D11Views.SrvTexture2D, 0, 1);
        views = v;
        viewKeys = keys;
        viewState = $"image RTV {(v->ImageRtv != 0 ? "ok" : $"failed hr 0x{hr:X8}")}, stencil views " +
                    $"{(v->Stencil != 0 ? "ok" : "none")}/{(v->StencilMain != 0 ? "ok" : "none")}";
        return v->ImageRtv != 0;
    }

    private void RetireViews()
    {
        if (views != null)
            retired.Add(new Retired((nint)views, 0, ViewObjects, frame, Environment.TickCount64));
        views = null;
        viewKeys = default;
    }

    private static nint Check(nint created, int hr, string what) =>
        created != 0 ? created : throw new InvalidOperationException($"{what}: hr 0x{hr:X8}");

    private static Targets* CreateTargets(uint width, uint height)
    {
        var device = Device3D();
        var t = (Targets*)NativeMemory.AllocZeroed((nuint)sizeof(Targets));
        t->Width = width;
        t->Height = height;
        t->HalfWidth = (width + 1) / 2;
        t->HalfHeight = (height + 1) / 2;
        t->TilesX = (t->HalfWidth + Tile - 1) / Tile;
        t->TilesY = (t->HalfHeight + Tile - 1) / Tile;
        try
        {
            var f16 = D3D11.FormatR16G16B16A16Float;
            (t->Prep, t->PrepSrv, t->PrepUav) = Texture(device, t->HalfWidth, t->HalfHeight, f16);
            (t->Tile, t->TileSrv, t->TileUav) = Texture(device, t->TilesX, t->TilesY, DxgiR16G16Float);
            (t->Neighbor, t->NeighborSrv, t->NeighborUav) = Texture(device, t->TilesX, t->TilesY, DxgiR16G16Float);
            (t->Far, t->FarSrv, t->FarUav) = Texture(device, t->HalfWidth, t->HalfHeight, f16);
            (t->Near, t->NearSrv, t->NearUav) = Texture(device, t->HalfWidth, t->HalfHeight, f16);
            return t;
        }
        catch
        {
            ReleaseBlock((nint)t, TargetHeader, TargetObjects);
            throw;
        }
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
            retired.Add(new Retired((nint)t, TargetHeader, TargetObjects, frame, Environment.TickCount64));
        t = null;
    }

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
        gameDof.Dispose();
        Retire(ref pipeline);
        Retire(ref targets);
        RetireViews();
        var since = Environment.TickCount64 - lastRecordTick;
        if (lastRecordTick != 0 && since < RetireMilliseconds)
            Thread.Sleep((int)(RetireMilliseconds - since));
        foreach (var r in retired)
            ReleaseBlock(r.Block, r.Offset, r.Count);
        retired.Clear();
    }
}
