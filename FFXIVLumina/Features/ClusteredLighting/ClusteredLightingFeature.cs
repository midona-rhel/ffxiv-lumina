using System;
using System.Collections.Generic;
using System.Globalization;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using Dalamud.Bindings.ImGui;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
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
        public int Completed, Pad;
        public nint Build, Count, Vertex, Clustered, Reference, Difference, Grid;
        public nint Blend, GridBlend, DepthOff, Rasterizer, Constants, Lights, LightsSrv;
    }

    private const int PipelineHeader = 8;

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

    private ShaderProgram<Pipeline> program = null!;
    private nint maskBuffer, maskSrv, maskUav;
    private DiffuseCopies diffuseCopies;
    private uint diffuseWidth, diffuseHeight;
    private nint gridBuffer, gridSrv, gridUav;
    private uint gridElements;
    private uint maskElements;
    private int mode, debugSlice = -1;
    private uint lights, width, height;
    private string state = "waiting";

    protected override void Setup()
    {
        program = AddShaders<Pipeline>(ShaderFile, Build, offset: PipelineHeader);
        var manager = Host;
        manager.Profiler.Add(Id, "C/3 clustered directional copy", CaptureKey - 1, CaptureKey + 1);
        manager.Profiler.Add(Id, "C/3 clustered punctual copy", PunctualKey - 1, PunctualKey + 1);
        manager.Profiler.Add(Id, "C/3 clustered light lists", BuildKey - 1, BuildKey + 1);
        manager.Profiler.Add(Id, "C/3 clustered opaque shading", ShadeKey - 1, ShadeKey + 1);
        manager.Profiler.Add(Id, "C/6 clustered light grid overlay", GridKey - 1, GridKey + 1);
    }

    public override string Id => "clusteredlighting";
    public override string Title => "Clustered Lighting";
    public override string Summary => "Groups local lights by depth and screen tile, with a grid for inspecting light counts.";
    public override string Status => !Enabled ? "off" : program.Error ?? state;
    public override object DebugState => new
    {
        state, error = program.Error, mode, debugSlice, lights, width, height, maskElements, slices = Slices,
        completed = program.Current == null ? 0 : Volatile.Read(ref program.Current->Completed),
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
        return null;
    }

    protected override void OnDisable()
    {
        SceneLights.StopFullCapture(SceneLights.Consumer.ClusteredLighting);
        RetireMasks();
        RetireGrid();
        RetireDiffuse();
    }

    public override void Record(nint context)
    {
        mode = Math.Clamp(Host.DebugMode(this, "CLUSTERED_LIGHTS_VIEW", ClusteredView), ClusteredView, GridView);
        var pipeline = program.Current;
        if (pipeline == null)
            return;
        var rtm = RenderTargetManager.Instance();
        var renderer = Manager.Instance();
        var camera = renderer == null ? null : renderer->MainCamera;
        if (rtm == null || camera == null || camera->IsOrtho)
        {
            state = "waiting for a perspective main view";
            return;
        }

        var normal = *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.G0);
        var diffuse = *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.Diffuse);
        var depth = *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.DepthCopy);
        if (Srv(normal) == 0 || Srv(depth) == 0 || Rtv(diffuse) == 0
            || diffuse->TextureFormat != TextureFormat.R11G11B10_FLOAT
            || depth->TextureFormat != TextureFormat.D24_UNORM_S8_UINT_3
            || !SameSize(normal, diffuse) || !SameSize(depth, diffuse))
        {
            state = "waiting for matching opaque targets";
            return;
        }
        uint w = rtm->Resolution_Width, h = rtm->Resolution_Height;
        if (w == 0 || h == 0 || w > diffuse->AllocatedWidth || h > diffuse->AllocatedHeight)
            (w, h) = (Math.Min(diffuse->ActualWidth, diffuse->AllocatedWidth),
                      Math.Min(diffuse->ActualHeight, diffuse->AllocatedHeight));
        if (w == 0 || h == 0)
            return;
        var target = diffuse;
        if (mode == GridView)
        {
            target = *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.StageD);
            if (target == null)
                target = *(KernelTexture**)((byte*)rtm + KernelOffsets.RenderTargets.SceneColor);
            if (!ReadyTarget(target, w, h, TextureFormat.R16G16B16A16_FLOAT))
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
        state = !RenderHook.PushCallback(context, grid ? GridKey : ShadeKey, &Shade, arg)
            ? "could not record clustered lighting" : grid ? "cluster grid overlay" : "clustered opaque diffuse";
    }

    private static bool SameSize(KernelTexture* a, KernelTexture* b) =>
        a->AllocatedWidth == b->AllocatedWidth && a->AllocatedHeight == b->AllocatedHeight;
    private static bool UsesStockDiffuse(int view) => view is ClusteredView or ReferenceView;
    private static bool ReadyTarget(KernelTexture* t, uint width, uint height, TextureFormat format) =>
        Rtv(t) != 0 && width <= t->AllocatedWidth && height <= t->AllocatedHeight
        && t->TextureFormat == format;
    private static nint Srv(KernelTexture* t) => t == null ? 0 : (nint)t->D3D11ShaderResourceView;
    private static nint Rtv(KernelTexture* t)
    {
        var views = t == null ? null : (nint*)t->MipRenderTargets;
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
            if (ctx == 0 || !ReadyTarget(target, w, h, TextureFormat.R11G11B10_FLOAT))
                return;
            nint source = (nint)target->D3D11Texture2D;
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
            if (!ReadyTarget(target, w, h, grid ? TextureFormat.R16G16B16A16_FLOAT : TextureFormat.R11G11B10_FLOAT))
                return;
            nint normal = grid ? 0 : Srv(work->Normal), depth = grid ? 0 : Srv(work->Depth);
            if (!grid && (normal == 0 || depth == 0 || !SameSize(work->Normal, target) || !SameSize(work->Depth, target)))
                return;
            nint source = mixStock ? (nint)target->D3D11Texture2D : 0;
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
        if (!MakeBuffer(elements, sizeof(uint), out var made))
        {
            state = "could not allocate cluster masks";
            return false;
        }
        RetireMasks();
        (maskBuffer, maskSrv, maskUav, maskElements) = made;
        return true;
    }

    private bool EnsureGrid(uint elements)
    {
        if (gridElements >= elements)
            return true;
        if (!MakeBuffer(elements, 2 * sizeof(uint), out var made))
        {
            state = "could not allocate cluster counts";
            return false;
        }
        RetireGrid();
        (gridBuffer, gridSrv, gridUav, gridElements) = made;
        return true;
    }

    // rounds the size up so small changes in the count reuse the buffer
    private static bool MakeBuffer(uint elements, uint stride, out (nint, nint, nint, uint) made)
    {
        var capacity = BitOperations.RoundUpToPowerOf2(elements);
        try
        {
            var (buffer, srv, uav) = Gpu.Buffer(capacity, stride);
            made = (buffer, srv, uav, capacity);
            return true;
        }
        catch (InvalidOperationException)
        {
            made = default;
            return false;
        }
    }

    private bool EnsureDiffuse(uint width, uint height)
    {
        if (diffuseCopies.Final.Texture != 0 && diffuseWidth == width && diffuseHeight == height)
            return true;
        var copies = new DiffuseCopies();
        try
        {
            foreach (ref var image in new Span<Image>(&copies, 3))
                (image.Texture, image.Srv, _) = Gpu.Texture(width, height, D3D11.FormatR11G11B10Float, uav: false);
        }
        catch (InvalidOperationException)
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

    // runs on a build worker: touches no feature or manager state
    private static void Build(ShaderBuilder s, Pipeline* p)
    {
        static (string, string) Pass(int pass) => ("CLUSTERED_LIGHTS_PASS", pass.ToString());
        p->Build = s.Compute("Build", Pass(0));
        p->Count = s.Compute("CountGrid", Pass(0));
        p->Vertex = s.Vertex("Fullscreen", Pass(0));
        p->Clustered = s.Pixel("ShadeOpaque", Pass(0));
        p->Reference = s.Pixel("ShadeOpaque", Pass(ReferenceView));
        p->Difference = s.Pixel("ShadeOpaque", Pass(DifferenceView));
        p->Grid = s.Pixel("DrawGrid", Pass(0));
        p->Blend = s.Blend(new D3D11.BlendDesc { Rt0 = new D3D11.RenderTargetBlendDesc { WriteMask = 0xF } });
        p->GridBlend = s.Blend(new D3D11.BlendDesc
        {
            Rt0 = new D3D11.RenderTargetBlendDesc
            {
                BlendEnable = 1, SrcBlend = D3D11.BlendSrcAlpha, DestBlend = D3D11.BlendInvSrcAlpha,
                BlendOp = D3D11.BlendOpAdd, SrcBlendAlpha = D3D11.BlendOne, DestBlendAlpha = D3D11.BlendZero,
                BlendOpAlpha = D3D11.BlendOpAdd, WriteMask = 0x7,
            },
        });
        p->DepthOff = s.DepthStencil(new D3D11.DepthStencilDesc
        {
            DepthFunc = 8, StencilReadMask = 0xFF, StencilWriteMask = 0xFF,
            FrontFail = 1, FrontDepthFail = 1, FrontPass = 1, FrontFunc = 8,
            BackFail = 1, BackDepthFail = 1, BackPass = 1, BackFunc = 8,
        });
        p->Rasterizer = s.Rasterizer(new D3D11.RasterizerDesc { FillMode = 3, CullMode = 1, DepthClipEnable = 1 });
        p->Constants = s.ConstantBuffer((uint)sizeof(Frame));
        p->Lights = Gpu.Check(D3D11.CreateStructuredBuffer(s.Device, MaxLights, (uint)sizeof(GpuLight),
            D3D11.BindShaderResource, out var hr), hr, "light buffer");
        p->LightsSrv = Gpu.Check(D3D11.CreateShaderResourceView(s.Device, p->Lights, out hr), hr, "light SRV");
    }

    private void RetireMasks()
    {
        RetireObject(maskUav);
        RetireObject(maskSrv);
        RetireObject(maskBuffer);
        maskBuffer = maskSrv = maskUav = 0;
        maskElements = 0;
    }

    private void RetireGrid()
    {
        RetireObject(gridUav);
        RetireObject(gridSrv);
        RetireObject(gridBuffer);
        gridBuffer = gridSrv = gridUav = 0;
        gridElements = 0;
    }

    private void RetireDiffuse()
    {
        var copies = diffuseCopies;
        foreach (var image in new ReadOnlySpan<Image>(&copies, 3))
        {
            RetireObject(image.Srv);
            RetireObject(image.Texture);
        }
        diffuseCopies = default;
        diffuseWidth = diffuseHeight = 0;
    }

    public override void Dispose()
    {
        SceneLights.StopFullCapture(SceneLights.Consumer.ClusteredLighting);
        RetireMasks();
        RetireGrid();
        RetireDiffuse();
    }
}
