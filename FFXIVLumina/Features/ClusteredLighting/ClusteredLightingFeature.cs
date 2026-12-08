using System;
using System.Collections.Generic;
using System.Globalization;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using Dalamud.Bindings.ImGui;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;

namespace FFXIVLumina.Features.ClusteredLighting;

internal sealed unsafe class ClusteredLightingFeature : Feature
{
    private const string ShaderFile = "ClusteredLighting/opaque.hlsl";
    // Opaque directionallighting writes RTM+0x58 at C/3/0x32, before spotlighting at C/3/0x46.
    private const uint CaptureKey = 0xC300003A;
    // The last punctual draw is at C/3/0x42E. Lines and planes start at 0x438 and 0x442.
    private const uint PunctualKey = 0xC3000430;
    // Opaque local lights have finished. Run before SSGI reads the diffuse target at C/3/0x5C4.
    private const uint BuildKey = 0xC30005B8, ShadeKey = 0xC30005BC;
    // The grid view is drawn over the scene colour at the end of stage 6.
    // - That is the first point after this pass where the scene colour holds the lit image.
    // - Anything drawn earlier is overwritten by the stage-6 composites.
    // - It runs after Wetness's debug view and before Skylighting's and Hair's, matching the pass order.
    private const uint GridKey = 0xC6FFFFE5;
    private const uint TileSize = 32, Slices = 24, MaxLights = 1024;
    private const int ClusteredView = 0, ReferenceView = 1, DifferenceView = 2, GridView = 3;
    private const int RetireFrames = 4, RetireMilliseconds = 500;
    private const int RtmNormal = 0x20, RtmDiffuse = 0x58, RtmDepth = 0x88, RtmRenderSize = 0x428;
    private const int RtmSceneColor = 0x68;
    private const int TextureFormat = 0x58, TextureD3D = 0x68, TextureSrv = 0x70, TextureRtvs = 0x80;
    private const uint DiffuseFormat = 0x2350, DepthFormat = 0x8250, SceneColorFormat = 0x2460;

    [StructLayout(LayoutKind.Sequential)]
    private struct Frame
    {
        public uint Width, Height, TilesX, TilesY;
        public uint SliceCount, LightCount;
        public float Near, Far;
        public Vector2 RayScale, RayOffset;
        public Vector4 DepthTerms, ViewRow0, ViewRow1, ViewRow2;
        public int DebugSlice;
        public float StockReach;
        private Vector2 padding;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct GpuLight
    {
        public Vector4 PositionRange, AxisCosOuter, ColourExponent, Falloff;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Pipeline
    {
        public nint Build, Count, Vertex, Clustered, Reference, Difference, Grid;
        public nint Blend, GridBlend, DepthOff, Rasterizer, Constants, Lights, LightsSrv;
        public int Completed;
    }

    private const int PipelineObjects = 14;

    [StructLayout(LayoutKind.Sequential)]
    private struct Image
    {
        public nint Texture, Srv;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct DiffuseCopies
    {
        public Image Directional, Punctual, Final;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Capture
    {
        public Work* Work;
        public nint Destination;
        public int Flag;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Work
    {
        public Pipeline* Pipeline;
        public KernelTexture* Normal, Depth, Target;
        public nint MaskSrv, MaskUav;
        public nint GridSrv, GridUav;
        public DiffuseCopies Copies;
        public int Mode, Ready, Captured;
        public Frame Frame;
        // The frame's GpuLight records follow this header in the game's command arena.
    }

    private readonly record struct Retired(nint Resource, bool Pipeline, int Frame, long Tick);
    private readonly List<Retired> retired = new();
    private readonly FeatureManager manager;
    private readonly IPluginLog log;
    private readonly PipelineBuild build = new();
    private static readonly Dictionary<string, float> ShaderDefaults = new();
    private Pipeline* pipeline;
    private nint maskBuffer, maskSrv, maskUav;
    private DiffuseCopies diffuseCopies;
    private uint diffuseWidth, diffuseHeight;
    private nint gridBuffer, gridSrv, gridUav;
    private uint gridElements;
    private uint maskElements;
    private int frame, mode, debugSlice = -1;
    private uint lights, width, height;
    private long lastRecord;
    private string? compiledSource, error;
    private string state = "waiting";

    public ClusteredLightingFeature(FeatureManager manager, IPluginLog log)
    {
        this.manager = manager;
        this.log = log;
        manager.Profiler.Add(Id, "C/3 clustered directional copy", CaptureKey - 1, CaptureKey + 1);
        manager.Profiler.Add(Id, "C/3 clustered punctual copy", PunctualKey - 1, PunctualKey + 1);
        manager.Profiler.Add(Id, "C/3 clustered light lists", BuildKey - 1, BuildKey + 1);
        manager.Profiler.Add(Id, "C/3 clustered opaque shading", ShadeKey - 1, ShadeKey + 1);
        manager.Profiler.Add(Id, "C/6 clustered light grid overlay", GridKey - 1, GridKey + 1);
    }

    public override string Id => "clusteredlighting";
    public override string Title => "Clustered Lighting";
    public override string Summary => "Groups local lights by depth and screen tile, with a grid for inspecting light counts.";
    public override IReadOnlyList<string> TunableFiles => [ShaderFile];
    public override string Status => !Enabled ? "off" : error ?? state;
    public override object DebugState => new
    {
        state, error, mode, debugSlice, lights, width, height, maskElements, slices = Slices,
        completed = pipeline == null ? 0 : Volatile.Read(ref pipeline->Completed),
        keys = $"0x{CaptureKey:X8}, 0x{PunctualKey:X8}, 0x{BuildKey:X8}, 0x{ShadeKey:X8}, 0x{GridKey:X8}",
    };

    public override IReadOnlyDictionary<string, string>? Settings => new Dictionary<string, string>
    {
        ["slice"] = debugSlice.ToString(CultureInfo.InvariantCulture),
    };

    public override bool IsDebugSetting(string name) => name is "slice";

    /// <summary>"slice": the depth slice the cluster grid view shows; -1 shows every slice and the contributing lights.</summary>
    public override string? SetSetting(string name, string value)
    {
        if (name != "slice")
            return $"{Id} has no setting {name}";
        if (!int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out var s) || s < -1 || s >= Slices)
            return $"slice: -1 to {Slices - 1}";
        debugSlice = s;
        return null;
    }

    public override bool HasDebugControls => true;

    public override void DrawDebug(Action<string, string> set)
    {
        if (mode != GridView)
            return;
        var slice = debugSlice;
        ImGui.SetNextItemWidth(220);
        if (ImGui.SliderInt("Grid depth slice", ref slice, -1, (int)Slices - 1, slice < 0 ? "All" : "%d"))
            set("slice", slice.ToString(CultureInfo.InvariantCulture));
        if (ImGui.IsItemHovered())
            ImGui.SetTooltip("Shows the lights listed for one depth slice. All also marks which lights actually light each tile.");
    }

    protected override string? OnEnable()
    {
        state = "compiling";
        ReloadPipeline();
        return error;
    }

    public override void ShadersChanged()
    {
        if (Enabled)
            ReloadPipeline();
    }

    private void ReloadPipeline()
    {
        try
        {
            var path = manager.ShaderPath(ShaderFile);
            var source = ShaderSource.Load(path, ShaderDefaults);
            if (source == compiledSource)
                return;
            var device = Device3D();
            build.Start(device, () => CreatePipeline(device, source, path), ReleasePipeline);
            compiledSource = source;
            error = null;
        }
        catch (Exception e)
        {
            error = e.Message;
            log.Error($"{Id}: {error}");
        }
    }

    protected override void OnDisable()
    {
        build.Cancel();
        SceneLights.StopFullCapture(SceneLights.Consumer.ClusteredLighting);
        Retire((nint)pipeline, true);
        pipeline = null;
        RetireMasks();
        RetireGrid();
        RetireDiffuse();
        compiledSource = error = null;
    }

    public override void Update()
    {
        frame++;
        if (build.TryTake(out var result, out var failure))
        {
            error = failure;
            if (result != 0)
            {
                Retire((nint)pipeline, true);
                pipeline = (Pipeline*)result;
            }
            else
            {
                compiledSource = null;
                log.Error($"{Id}: {failure}");
            }
        }
        long now = Environment.TickCount64;
        for (int i = retired.Count - 1; i >= 0; i--)
        {
            var entry = retired[i];
            if (frame - entry.Frame < RetireFrames || now - entry.Tick < RetireMilliseconds)
                continue;
            Release(entry);
            retired.RemoveAt(i);
        }
    }

    public override void Record(nint context)
    {
        mode = Math.Clamp(manager.DebugMode(this, "CLUSTERED_LIGHTS_VIEW", ClusteredView), ClusteredView, GridView);
        if (pipeline == null)
            return;
        var rtm = (byte*)RenderTargetManager.Instance();
        var renderer = Manager.Instance();
        var camera = renderer == null ? null : renderer->MainCamera;
        if (rtm == null || camera == null || camera->IsOrtho)
        {
            state = "waiting for a perspective main view";
            return;
        }

        var normal = *(KernelTexture**)(rtm + RtmNormal);
        var diffuse = *(KernelTexture**)(rtm + RtmDiffuse);
        var depth = *(KernelTexture**)(rtm + RtmDepth);
        if (Srv(normal) == 0 || Srv(depth) == 0 || Rtv(diffuse) == 0
            || *(uint*)((byte*)diffuse + TextureFormat) != DiffuseFormat
            || *(uint*)((byte*)depth + TextureFormat) != DepthFormat
            || !SameSize(normal, diffuse) || !SameSize(depth, diffuse))
        {
            state = "waiting for matching opaque targets";
            return;
        }
        uint w = *(uint*)(rtm + RtmRenderSize), h = *(uint*)(rtm + RtmRenderSize + 4);
        if (w == 0 || h == 0 || w > diffuse->AllocatedWidth || h > diffuse->AllocatedHeight)
            (w, h) = (Math.Min(diffuse->ActualWidth, diffuse->AllocatedWidth),
                      Math.Min(diffuse->ActualHeight, diffuse->AllocatedHeight));
        if (w == 0 || h == 0)
            return;
        var target = diffuse;
        if (mode == GridView)
        {
            target = *(KernelTexture**)(rtm + RtmSceneColor);
            if (!ReadyTarget(target, w, h, SceneColorFormat))
            {
                state = "waiting for the scene color target";
                return;
            }
        }

        var view = *(Matrix4x4*)&camera->ViewMatrix;
        var proj = *(Matrix4x4*)&camera->ProjectionMatrix2;
        view.M14 = view.M24 = view.M34 = 0;
        view.M44 = 1;
        float near = (proj.M43 - proj.M44) / (proj.M33 - proj.M34);
        if (!Matrix4x4.Invert(view, out var inverse) || !(near > 0) || !float.IsFinite(near)
            || !float.IsFinite(1f / proj.M11 + 1f / proj.M22 + proj.M31 + proj.M32)
            || proj.M34 != -1 || proj.M44 != 0)
        {
            state = "unsupported camera projection";
            return;
        }

        // Use the full list so each cluster can find the lights that reach it, even when they are farther from the camera.
        var source = SceneLights.GetAll(inverse.Translation, SceneLights.Consumer.ClusteredLighting);
        lights = (uint)source.Length;
        width = w;
        height = h;
        if (lights > MaxLights)
        {
            state = "light input exceeds cluster capacity";
            return;
        }

        uint tilesX = (w + TileSize - 1) / TileSize, tilesY = (h + TileSize - 1) / TileSize;
        uint cells = tilesX * tilesY * Slices;
        if (mode != ReferenceView && !EnsureMasks(cells * ((lights + 31) / 32)))
            return;
        bool grid = mode == GridView;
        if (grid && !EnsureGrid(tilesX * tilesY))
            return;
        bool mixStock = UsesStockDiffuse(mode);
        if (mixStock && !EnsureDiffuse(diffuse->AllocatedWidth, diffuse->AllocatedHeight))
            return;
        var work = (Work*)((Context*)context)->AllocateCommand((ulong)(sizeof(Work) + sizeof(GpuLight) * source.Length));
        if (work == null)
        {
            state = "command memory full";
            return;
        }
        *work = new Work
        {
            Pipeline = pipeline, Normal = normal, Depth = depth, Target = target,
            MaskSrv = maskSrv, MaskUav = maskUav, Mode = mode,
            GridSrv = grid ? gridSrv : 0, GridUav = grid ? gridUav : 0,
            Copies = mixStock ? diffuseCopies : default,
            Frame = new Frame
            {
                Width = w, Height = h, TilesX = tilesX, TilesY = tilesY,
                Near = near, SliceCount = Slices,
                RayScale = new Vector2(1f / proj.M11, -1f / proj.M22),
                RayOffset = new Vector2(proj.M31 / proj.M11, proj.M32 / proj.M22),
                DepthTerms = new Vector4(proj.M33, proj.M34, proj.M43, proj.M44),
                ViewRow0 = new Vector4(view.M11, view.M21, view.M31, 0),
                ViewRow1 = new Vector4(view.M12, view.M22, view.M32, 0),
                ViewRow2 = new Vector4(-view.M13, -view.M23, -view.M33, 0),
                DebugSlice = debugSlice,
                StockReach = SceneLights.Reach,
            },
        };
        var gpu = (GpuLight*)(work + 1);
        float far = near * 2;
        foreach (var light in source)
        {
            var position = Vector3.Transform(light.Position, view);
            position.Z = -position.Z;
            var axis = Vector3.TransformNormal(light.Axis, view);
            axis.Z = -axis.Z;
            if (!float.IsFinite(position.X + position.Y + position.Z + light.Range) || position.Z + light.Range <= near)
                continue;
            gpu[work->Frame.LightCount++] = new GpuLight
            {
                PositionRange = new Vector4(position, light.Range),
                AxisCosOuter = new Vector4(axis, light.CosOuter),
                ColourExponent = new Vector4(light.Colour, light.Exponent),
                Falloff = new Vector4(light.InvFalloff, light.CosInner, 0, 0),
            };
            far = Math.Max(far, position.Z + light.Range);
        }
        lights = work->Frame.LightCount;
        if (lights == 0 && mixStock)
        {
            state = "no local lights reach the view";
            return;
        }
        work->Frame.Far = (grid && lights == 0 ? Math.Max(far, SceneLights.Reach) : far) * 1.0001f;
        nint arg = (nint)work;
        if (mixStock)
        {
            if (!RenderHook.PushCallback(context, CaptureKey, &CaptureDiffuse,
                new Capture { Work = work, Destination = work->Copies.Directional.Texture, Flag = 1 }))
            {
                state = "could not record directional diffuse copy";
                return;
            }
            lastRecord = Environment.TickCount64;
            if (!RenderHook.PushCallback(context, PunctualKey, &CaptureDiffuse,
                new Capture { Work = work, Destination = work->Copies.Punctual.Texture, Flag = 2 }))
            {
                state = "could not record punctual diffuse copy";
                return;
            }
        }
        if (!RenderHook.PushCallback(context, BuildKey, &BuildLists, arg))
        {
            state = "could not record light list pass";
            return;
        }
        lastRecord = Environment.TickCount64;
        state = !RenderHook.PushCallback(context, grid ? GridKey : ShadeKey, &Shade, arg)
            ? "could not record clustered lighting" : grid ? "cluster grid overlay" : "clustered opaque diffuse";
    }

    private static bool SameSize(KernelTexture* a, KernelTexture* b) =>
        a->AllocatedWidth == b->AllocatedWidth && a->AllocatedHeight == b->AllocatedHeight;
    private static bool UsesStockDiffuse(int view) => view is ClusteredView or ReferenceView;
    private static bool ReadyTarget(KernelTexture* t, uint width, uint height, uint format) =>
        Rtv(t) != 0 && width <= t->AllocatedWidth && height <= t->AllocatedHeight
        && *(uint*)((byte*)t + TextureFormat) == format;
    private static nint Srv(KernelTexture* t) => t == null ? 0 : *(nint*)((byte*)t + TextureSrv);
    private static nint Rtv(KernelTexture* t)
    {
        var views = t == null ? null : *(nint**)((byte*)t + TextureRtvs);
        return views == null ? 0 : views[0];
    }

    [UnmanagedCallersOnly]
    private static void CaptureDiffuse(void* arg)
    {
        try
        {
            var capture = (Capture*)arg;
            var work = capture->Work;
            var ctx = RenderHook.D3DContext();
            uint w = work->Frame.Width, h = work->Frame.Height;
            var target = work->Target;
            if (ctx == 0 || !ReadyTarget(target, w, h, DiffuseFormat))
                return;
            nint source = *(nint*)((byte*)target + TextureD3D);
            if (source == 0)
                return;

            D3D11State saved;
            D3D11State.Capture(&saved, ctx);
            try
            {
                D3D11State.SetRenderTarget(ctx, 0);
                D3D11.CopyTopLeft(ctx, capture->Destination, source, w, h);
                work->Captured |= capture->Flag;
            }
            finally { D3D11State.Restore(&saved, ctx); }
        }
        catch (Exception e) { NativeGuard.Fault("clusteredlighting", nameof(CaptureDiffuse), e); }
    }

    [UnmanagedCallersOnly]
    private static void BuildLists(void* arg)
    {
        try
        {
            var work = *(Work**)arg;
            var ctx = RenderHook.D3DContext();
            if (ctx == 0)
                return;
            var p = work->Pipeline;
            D3D11State saved;
            D3D11State.Capture(&saved, ctx);
            try
            {
                D3D11.UpdateSubresource(ctx, p->Constants, &work->Frame);
                if (work->Frame.LightCount != 0)
                    D3D11.UpdateBufferPrefix(ctx, p->Lights, work + 1, work->Frame.LightCount * (uint)sizeof(GpuLight));
                if (work->Mode != ReferenceView && work->Frame.LightCount != 0)
                {
                    D3D11State.CsSetConstantBuffer(ctx, p->Constants);
                    D3D11State.CsSetShaderResources(ctx, 1, &p->LightsSrv);
                    D3D11State.CsSetUnorderedAccessViews(ctx, 1, &work->MaskUav);
                    D3D11State.CsSetShader(ctx, p->Build);
                    D3D11.Dispatch(ctx, work->Frame.TilesX, work->Frame.TilesY, work->Frame.SliceCount);
                    nint none = 0;
                    D3D11State.CsSetUnorderedAccessViews(ctx, 1, &none);
                }
                if (work->Mode == GridView)
                {
                    if (Srv(work->Depth) == 0 || Srv(work->Normal) == 0 || !SameSize(work->Depth, work->Normal)
                        || work->Frame.Width > work->Depth->AllocatedWidth || work->Frame.Height > work->Depth->AllocatedHeight)
                        return;
                    D3D11State.SetRenderTarget(ctx, 0);
                    D3D11State.CsSetConstantBuffer(ctx, p->Constants);
                    var reads = stackalloc nint[] { p->LightsSrv, work->MaskSrv, Srv(work->Depth), Srv(work->Normal) };
                    var writes = stackalloc nint[] { 0, work->GridUav };
                    D3D11State.CsSetShaderResources(ctx, 4, reads);
                    D3D11State.CsSetUnorderedAccessViews(ctx, 2, writes);
                    D3D11State.CsSetShader(ctx, p->Count);
                    D3D11.Dispatch(ctx, (work->Frame.TilesX + 7) / 8, (work->Frame.TilesY + 7) / 8, 1);
                    writes[1] = 0;
                    D3D11State.CsSetUnorderedAccessViews(ctx, 2, writes);
                }
                work->Ready = 1;
            }
            finally { D3D11State.Restore(&saved, ctx); }
        }
        catch (Exception e) { NativeGuard.Fault("clusteredlighting", nameof(BuildLists), e); }
    }

    [UnmanagedCallersOnly]
    private static void Shade(void* arg)
    {
        try
        {
            var work = *(Work**)arg;
            var ctx = RenderHook.D3DContext();
            bool mixStock = UsesStockDiffuse(work->Mode);
            if (ctx == 0 || work->Ready == 0 || (mixStock && work->Captured != 3))
                return;
            var p = work->Pipeline;
            bool grid = work->Mode == GridView;
            var target = work->Target;
            uint w = work->Frame.Width, h = work->Frame.Height;
            if (!ReadyTarget(target, w, h, grid ? SceneColorFormat : DiffuseFormat))
                return;
            nint normal = grid ? 0 : Srv(work->Normal), depth = grid ? 0 : Srv(work->Depth);
            if (!grid && (normal == 0 || depth == 0 || !SameSize(work->Normal, target) || !SameSize(work->Depth, target)))
                return;
            nint source = mixStock ? *(nint*)((byte*)target + TextureD3D) : 0;
            if (mixStock && source == 0)
                return;
            D3D11State saved;
            D3D11State.Capture(&saved, ctx);
            try
            {
                if (mixStock)
                {
                    D3D11State.SetRenderTarget(ctx, 0);
                    D3D11.CopyTopLeft(ctx, work->Copies.Final.Texture, source, w, h);
                }
                D3D11State.SetRenderTarget(ctx, Rtv(target));
                D3D11State.SetGraphicsShaders(ctx, p->Vertex, work->Mode switch
                {
                    ReferenceView => p->Reference, DifferenceView => p->Difference, GridView => p->Grid, _ => p->Clustered,
                });
                D3D11State.PsSetConstantBuffer(ctx, p->Constants);
                var views = stackalloc nint[]
                {
                    p->LightsSrv, work->MaskSrv, depth, normal, work->Copies.Directional.Srv,
                    work->Copies.Punctual.Srv, work->Copies.Final.Srv, work->GridSrv,
                };
                D3D11State.PsSetShaderResources(ctx, 8, views);
                var viewport = new D3D11.Viewport { Width = work->Frame.Width, Height = work->Frame.Height, MaxDepth = 1 };
                D3D11State.SetDrawState(ctx, p->Rasterizer, grid ? p->GridBlend : p->Blend, p->DepthOff, viewport);
                D3D11.Draw(ctx, 3, 0);
                Interlocked.Increment(ref p->Completed);
            }
            finally { D3D11State.Restore(&saved, ctx); }
        }
        catch (Exception e) { NativeGuard.Fault("clusteredlighting", nameof(Shade), e); }
    }

    private bool EnsureMasks(uint elements)
    {
        if (maskElements >= elements)
            return true;
        var device = Device3D();
        uint capacity = BitOperations.RoundUpToPowerOf2(elements);
        var buffer = D3D11.CreateStructuredBuffer(device, capacity, sizeof(uint),
            D3D11.BindShaderResource | D3D11.BindUnorderedAccess, out _);
        var srv = buffer == 0 ? 0 : D3D11.CreateShaderResourceView(device, buffer, out _);
        var uav = srv == 0 ? 0 : D3D11.CreateUnorderedAccessView(device, buffer, out _);
        if (uav == 0)
        {
            D3DCompiler.Release(srv);
            D3DCompiler.Release(buffer);
            state = "could not allocate cluster masks";
            return false;
        }
        RetireMasks();
        (maskBuffer, maskSrv, maskUav, maskElements) = (buffer, srv, uav, capacity);
        return true;
    }

    private bool EnsureGrid(uint elements)
    {
        if (gridElements >= elements)
            return true;
        var device = Device3D();
        uint capacity = BitOperations.RoundUpToPowerOf2(elements);
        var buffer = D3D11.CreateStructuredBuffer(device, capacity, 2 * sizeof(uint),
            D3D11.BindShaderResource | D3D11.BindUnorderedAccess, out _);
        var srv = buffer == 0 ? 0 : D3D11.CreateShaderResourceView(device, buffer, out _);
        var uav = srv == 0 ? 0 : D3D11.CreateUnorderedAccessView(device, buffer, out _);
        if (uav == 0)
        {
            D3DCompiler.Release(srv);
            D3DCompiler.Release(buffer);
            state = "could not allocate cluster counts";
            return false;
        }
        RetireGrid();
        (gridBuffer, gridSrv, gridUav, gridElements) = (buffer, srv, uav, capacity);
        return true;
    }

    private bool EnsureDiffuse(uint width, uint height)
    {
        if (diffuseCopies.Final.Texture != 0 && diffuseWidth == width && diffuseHeight == height)
            return true;
        var device = Device3D();
        Image CreateImage()
        {
            var texture = D3D11.CreateTexture2D(device, width, height, D3D11.FormatR11G11B10Float,
                D3D11.BindShaderResource, out _);
            return new Image { Texture = texture, Srv = texture == 0 ? 0 : D3D11.CreateShaderResourceView(device, texture, out _) };
        }

        var copies = new DiffuseCopies { Directional = CreateImage(), Punctual = CreateImage(), Final = CreateImage() };
        if (copies.Directional.Srv == 0 || copies.Punctual.Srv == 0 || copies.Final.Srv == 0)
        {
            foreach (var image in new ReadOnlySpan<Image>(&copies, 3))
            {
                D3DCompiler.Release(image.Srv);
                D3DCompiler.Release(image.Texture);
            }
            state = "could not allocate diffuse copies";
            return false;
        }
        RetireDiffuse();
        (diffuseCopies, diffuseWidth, diffuseHeight) = (copies, width, height);
        return true;
    }

    private static nint Device3D()
    {
        var device = Device.Instance();
        return device == null || device->D3D11Forwarder == null
            ? throw new InvalidOperationException("no D3D11 device") : (nint)device->D3D11Forwarder;
    }

    private static nint CreatePipeline(nint device, string source, string path)
    {
        nint Shader(string entry, string target, int index, int mode = 0)
        {
            var code = D3DCompiler.Compile(source, path, entry, target, [("CLUSTERED_LIGHTS_PASS", mode.ToString())], out var messages)
                ?? throw new InvalidOperationException($"{entry} ({mode}): {messages}");
            return Check(D3D11.CreateShader(device, index, code, out var hr), hr, entry);
        }

        var p = (Pipeline*)NativeMemory.AllocZeroed((nuint)sizeof(Pipeline));
        try
        {
            p->Build = Shader("Build", "cs_5_0", D3D11.CreateComputeShaderIndex);
            p->Count = Shader("CountGrid", "cs_5_0", D3D11.CreateComputeShaderIndex);
            p->Vertex = Shader("Fullscreen", "vs_5_0", D3D11.CreateVertexShaderIndex);
            p->Clustered = Shader("ShadeOpaque", "ps_5_0", D3D11.CreatePixelShaderIndex);
            p->Reference = Shader("ShadeOpaque", "ps_5_0", D3D11.CreatePixelShaderIndex, 1);
            p->Difference = Shader("ShadeOpaque", "ps_5_0", D3D11.CreatePixelShaderIndex, DifferenceView);
            p->Grid = Shader("DrawGrid", "ps_5_0", D3D11.CreatePixelShaderIndex);
            var replace = new D3D11.BlendDesc { Rt0 = new D3D11.RenderTargetBlendDesc { WriteMask = 0xF } };
            p->Blend = Check(D3D11.CreateBlendState(device, replace, out var hr), hr, "replace blend");
            var grid = new D3D11.BlendDesc
            {
                Rt0 = new D3D11.RenderTargetBlendDesc
                {
                    BlendEnable = 1, SrcBlend = D3D11.BlendSrcAlpha, DestBlend = D3D11.BlendInvSrcAlpha,
                    BlendOp = D3D11.BlendOpAdd, SrcBlendAlpha = D3D11.BlendOne, DestBlendAlpha = D3D11.BlendZero,
                    BlendOpAlpha = D3D11.BlendOpAdd, WriteMask = 0x7,
                },
            };
            p->GridBlend = Check(D3D11.CreateBlendState(device, grid, out hr), hr, "grid blend");
            var depth = new D3D11.DepthStencilDesc
            {
                DepthFunc = 8, StencilReadMask = 0xFF, StencilWriteMask = 0xFF,
                FrontFail = 1, FrontDepthFail = 1, FrontPass = 1, FrontFunc = 8,
                BackFail = 1, BackDepthFail = 1, BackPass = 1, BackFunc = 8,
            };
            p->DepthOff = Check(D3D11.CreateDepthStencilState(device, depth, out hr), hr, "depth state");
            var raster = new D3D11.RasterizerDesc { FillMode = 3, CullMode = 1, DepthClipEnable = 1 };
            p->Rasterizer = Check(D3D11.CreateRasterizerState(device, raster, out hr), hr, "rasterizer");
            p->Constants = Check(D3D11.CreateConstantBuffer(device, (uint)sizeof(Frame), out hr), hr, "frame buffer");
            p->Lights = Check(D3D11.CreateStructuredBuffer(device, MaxLights, (uint)sizeof(GpuLight),
                D3D11.BindShaderResource, out hr), hr, "light buffer");
            p->LightsSrv = Check(D3D11.CreateShaderResourceView(device, p->Lights, out hr), hr, "light SRV");
            return (nint)p;
        }
        catch
        {
            ReleasePipeline((nint)p);
            throw;
        }
    }

    private static nint Check(nint resource, int hr, string name) =>
        resource != 0 ? resource : throw new InvalidOperationException($"{name}: hr 0x{hr:X8}");

    private void RetireMasks()
    {
        Retire(maskUav);
        Retire(maskSrv);
        Retire(maskBuffer);
        maskBuffer = maskSrv = maskUav = 0;
        maskElements = 0;
    }

    private void RetireGrid()
    {
        Retire(gridUav);
        Retire(gridSrv);
        Retire(gridBuffer);
        gridBuffer = gridSrv = gridUav = 0;
        gridElements = 0;
    }

    private void RetireDiffuse()
    {
        Retire(diffuseCopies.Directional.Srv);
        Retire(diffuseCopies.Directional.Texture);
        Retire(diffuseCopies.Punctual.Srv);
        Retire(diffuseCopies.Punctual.Texture);
        Retire(diffuseCopies.Final.Srv);
        Retire(diffuseCopies.Final.Texture);
        diffuseCopies = default;
        diffuseWidth = diffuseHeight = 0;
    }

    private void Retire(nint resource, bool isPipeline = false)
    {
        if (resource != 0)
            retired.Add(new Retired(resource, isPipeline, frame, Environment.TickCount64));
    }

    private static void Release(Retired retired)
    {
        if (retired.Pipeline)
            ReleasePipeline(retired.Resource);
        else
            D3DCompiler.Release(retired.Resource);
    }

    private static void ReleasePipeline(nint address)
    {
        var objects = (nint*)address;
        for (var i = 0; i < PipelineObjects; i++)
            D3DCompiler.Release(objects[i]);
        NativeMemory.Free(objects);
    }

    public override void Dispose()
    {
        build.Dispose();
        SceneLights.StopFullCapture(SceneLights.Consumer.ClusteredLighting);
        Retire((nint)pipeline, true);
        pipeline = null;
        RetireMasks();
        RetireGrid();
        RetireDiffuse();
        long elapsed = Environment.TickCount64 - lastRecord;
        if (lastRecord != 0 && elapsed < RetireMilliseconds)
            Thread.Sleep((int)(RetireMilliseconds - elapsed));
        foreach (var entry in retired)
            Release(entry);
        retired.Clear();
    }
}
