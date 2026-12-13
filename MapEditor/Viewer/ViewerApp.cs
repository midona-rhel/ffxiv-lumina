using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using FFXIVLumina.Layout;
using Hexa.NET.ImGui;
using Lumina;
using Vortice.D3DCompiler;
using Vortice.Direct3D;
using Vortice.Direct3D11;
using Vortice.DXGI;
using Vortice.Mathematics;
using ImGuiImplD3D11 = Hexa.NET.ImGui.Backends.D3D11.ImGuiImplD3D11;
using ImGuiDevicePtr = Hexa.NET.ImGui.Backends.D3D11.ID3D11DevicePtr;
using ImGuiContextPtr11 = Hexa.NET.ImGui.Backends.D3D11.ID3D11DeviceContextPtr;

namespace FFXIVLumina.MapEditor.Viewer;

/// <summary>
/// The map viewer: a window showing a zone's scenery lit by its placed point, spot, flat and line lights, each clipped
/// by the level's light clipping box, with a marker per light. Everything else runs on the render thread: the MCP tools
/// queue their work through <see cref="Invoke{T}"/>. The sun and ambient are viewer controls, not the game's environment.
/// </summary>
internal sealed unsafe partial class ViewerApp : IDisposable
{
    [StructLayout(LayoutKind.Sequential)]
    private struct FrameConstants
    {
        public Matrix4x4 ViewProj, InvViewProj;
        public Vector3 CameraPos;
        public float Exposure;
        public Vector3 SunDir;
        public float SunIntensity;
        public Vector3 Ambient;
        public float Pad0;
        public Vector2 ScreenSize;
        public Vector2 Pad1;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct DrawConstants
    {
        public float AlphaThreshold;
        public Vector3 Pad;
    }

    private const float Near = 0.1f, Far = 4000f;

    private readonly GameData gd;
    private readonly Win32.WndProc wndProc;
    private readonly ConcurrentQueue<Action> commands = new();
    private nint hwnd;
    private int width = 1600, height = 900;
    private bool resized, running = true;

    private ID3D11Device device = null!;
    private ID3D11DeviceContext context = null!;
    private IDXGISwapChain1 swapChain = null!;
    private ID3D11Texture2D backTexture = null!;
    private ID3D11RenderTargetView backBufferSrgb = null!, backBuffer = null!;
    private ID3D11Texture2D? albedo, normal, depth, hdr;
    private ID3D11RenderTargetView? albedoRtv, normalRtv, hdrRtv;
    private ID3D11ShaderResourceView? albedoSrv, normalSrv, depthSrv, hdrSrv;
    private ID3D11DepthStencilView? depthDsv;
    private ID3D11VertexShader meshVs = null!, fullVs = null!, lightVs = null!;
    private ID3D11PixelShader probePs = null!;
    private ID3D11PixelShader meshPs = null!, ambientPs = null!, lightPs = null!, tonemapPs = null!;
    private ID3D11InputLayout meshLayout = null!;
    private ID3D11Buffer frameCb = null!, drawCb = null!, lightBuffer = null!;
    private ID3D11ShaderResourceView lightSrv = null!, attenuationSrv = null!;
    private ID3D11SamplerState sampler = null!;
    private ID3D11DepthStencilState depthGreater = null!, depthLess = null!, depthOff = null!;
    private ID3D11BlendState additive = null!, opaque = null!;
    private ID3D11RasterizerState noCull = null!;

    private ZoneLayout zone = null!;
    private ZoneScene scene = null!;
    private List<ViewLight> lights = new();

    private Vector3 cameraPos;
    private float yaw, pitch = -0.3f, speed = 20f;
    private Vector2 lastMouse;
    private bool looking, orbiting;
    private float exposure = 1f, sun = 0f, ambient = 0.05f;
    private bool applyClips = true;
    private bool drawLights = true, drawMarkers = true, showAttached = true, showFloating = true, showPanel = true;
    private float markerDistance = 120f;
    private int selected = -1, solo = -1;
    private List<int> stack = new();
    private Matrix4x4 viewProj;
    private int visibleLights;
    private readonly Stopwatch clock = Stopwatch.StartNew();
    private double lastTime;
    private float frameMs;
    private TaskCompletionSource<byte[]>? capture;
    private bool captureWithPanel;
    private int captureShrink = 1;

    public ViewerApp(GameData gd)
    {
        this.gd = gd;
        wndProc = WndProc;
    }

    /// <summary>Runs <paramref name="work"/> on the render thread before the next frame.</summary>
    public Task<T> Invoke<T>(Func<T> work)
    {
        var done = new TaskCompletionSource<T>(TaskCreationOptions.RunContinuationsAsynchronously);
        commands.Enqueue(() =>
        {
            try
            {
                done.SetResult(work());
            }
            catch (Exception e)
            {
                done.SetException(e);
            }
        });
        return done.Task;
    }

    public void Run(uint territory)
    {
        CreateWindow();
        CreateDevice();
        CreatePipeline();
        ImGui.CreateContext();
        ImGuiImplD3D11.SetCurrentContext(ImGui.GetCurrentContext());
        ImGuiImplD3D11.Init(new ImGuiDevicePtr((Hexa.NET.ImGui.Backends.D3D11.ID3D11Device*)device.NativePointer),
                            new ImGuiContextPtr11((Hexa.NET.ImGui.Backends.D3D11.ID3D11DeviceContext*)context.NativePointer));
        OpenZone(territory);

        while (running)
        {
            while (Win32.PeekMessage(out var msg, 0, 0, 0, 1))
            {
                Win32.TranslateMessage(msg);
                Win32.DispatchMessage(msg);
            }
            if (!running)
                break;
            if (resized)
            {
                Resize();
                resized = false;
            }
            while (commands.TryDequeue(out var command))
                command();
            var now = clock.Elapsed.TotalSeconds;
            var dt = (float)Math.Clamp(now - lastTime, 1e-4, 0.1);
            lastTime = now;
            frameMs = frameMs * 0.95f + dt * 1000f * 0.05f;
            Frame(dt);
        }
        capture?.TrySetCanceled();
        ImGuiImplD3D11.Shutdown();
        ImGui.DestroyContext();
    }

    public void Close() => running = false;

    /// <summary>Loads a zone, replacing the current one. Render thread only.</summary>
    public void OpenZone(uint territory)
    {
        Console.WriteLine($"loading territory {territory}...");
        var next = ZoneLayout.Load(gd, territory);
        var nextScene = ZoneScene.Load(device, gd, next, Console.WriteLine);
        foreach (var f in nextScene.Failed.Take(5))
            Console.WriteLine($"  failed: {f}");
        scene?.Dispose();
        zone = next;
        scene = nextScene;
        lights = BuildLights();
        BuildSources();
        BuildGlows();
        selected = solo = -1;
        stack.Clear();
        Win32.SetWindowText(hwnd, $"Lumina map editor: {zone.Name} ({zone.Territory})");
        var lit = lights.Select(l => l.Position).ToList();
        cameraPos = lit.Count > 0 ? lit.Aggregate(Vector3.Zero, (a, b) => a + b) / lit.Count + new Vector3(0, 15, 0)
                                  : (scene.Min + scene.Max) / 2 + new Vector3(0, 50, 0);
    }

    private void CreateWindow()
    {
        Win32.SetProcessDPIAware();
        var instance = Win32.GetModuleHandle(0);
        fixed (char* name = "LuminaMapViewer")
        {
            var wc = new Win32.WNDCLASSEXW
            {
                cbSize = (uint)sizeof(Win32.WNDCLASSEXW), lpfnWndProc = Marshal.GetFunctionPointerForDelegate(wndProc),
                hInstance = instance, hCursor = Win32.LoadCursor(0, 32512), lpszClassName = name,
            };
            Win32.RegisterClassEx(&wc);
        }
        hwnd = Win32.CreateWindowEx(0, "LuminaMapViewer", "Lumina map editor", Win32.WS_OVERLAPPEDWINDOW | Win32.WS_VISIBLE,
                                    Win32.CW_USEDEFAULT, Win32.CW_USEDEFAULT, width, height, 0, 0, instance, 0);
        Win32.GetClientRect(hwnd, out var r);
        width = Math.Max(1, r.Right - r.Left);
        height = Math.Max(1, r.Bottom - r.Top);
    }

    private nint WndProc(nint h, uint msg, nint w, nint l)
    {
        var hasImGui = ImGui.GetCurrentContext().Handle != null;
        var io = hasImGui ? ImGui.GetIO() : default;
        switch (msg)
        {
            case Win32.WM_DESTROY:
                running = false;
                Win32.PostQuitMessage(0);
                return 0;
            case Win32.WM_SIZE:
                if (Win32.Low(l) > 0 && Win32.High(l) > 0)
                {
                    width = Win32.Low(l);
                    height = Win32.High(l);
                    resized = true;
                }
                return 0;
            case Win32.WM_MOUSEMOVE when hasImGui:
                io.AddMousePosEvent(Win32.Low(l), Win32.High(l));
                break;
            case Win32.WM_LBUTTONDOWN or Win32.WM_LBUTTONUP when hasImGui:
                io.AddMouseButtonEvent(0, msg == Win32.WM_LBUTTONDOWN);
                if (msg == Win32.WM_LBUTTONDOWN && !io.WantCaptureMouse)
                    Pick(new Vector2(Win32.Low(l), Win32.High(l)));
                break;
            case Win32.WM_RBUTTONDOWN or Win32.WM_RBUTTONUP when hasImGui:
                io.AddMouseButtonEvent(1, msg == Win32.WM_RBUTTONDOWN);
                looking = msg == Win32.WM_RBUTTONDOWN && !io.WantCaptureMouse;
                lastMouse = new Vector2(Win32.Low(l), Win32.High(l));
                if (looking)
                    ReleaseTextInput();
                if (looking)
                    Win32.SetCapture(h);
                else
                    Win32.ReleaseCapture();
                break;
            case Win32.WM_MBUTTONDOWN or Win32.WM_MBUTTONUP when hasImGui:
                io.AddMouseButtonEvent(2, msg == Win32.WM_MBUTTONDOWN);
                orbiting = msg == Win32.WM_MBUTTONDOWN && !io.WantCaptureMouse && selected >= 0;
                lastMouse = new Vector2(Win32.Low(l), Win32.High(l));
                if (orbiting)
                    ReleaseTextInput();
                if (orbiting)
                    Win32.SetCapture(h);
                else
                    Win32.ReleaseCapture();
                break;
            case Win32.WM_MOUSEWHEEL when hasImGui:
                var delta = Win32.High(w) / 120f;
                io.AddMouseWheelEvent(0, delta);
                if (!io.WantCaptureMouse && orbiting && selected >= 0)
                {
                    var target = lights[selected].Position;
                    var d = Math.Clamp(Vector3.Distance(cameraPos, target) * MathF.Pow(0.85f, delta), 0.3f, 500f);
                    cameraPos = target - Forward() * d;
                }
                else if (!io.WantCaptureMouse)
                    speed = Math.Clamp(speed * MathF.Pow(1.25f, delta), 1f, 500f);
                break;
            case Win32.WM_CHAR when hasImGui:
                io.AddInputCharacter((uint)w);
                break;
            case Win32.WM_KEYDOWN or Win32.WM_KEYUP or Win32.WM_SYSKEYDOWN or Win32.WM_SYSKEYUP when hasImGui:
                var down = msg is Win32.WM_KEYDOWN or Win32.WM_SYSKEYDOWN;
                var key = (int)w switch
                {
                    0x08 => ImGuiKey.Backspace, 0x09 => ImGuiKey.Tab, 0x0D => ImGuiKey.Enter, 0x1B => ImGuiKey.Escape,
                    0x25 => ImGuiKey.LeftArrow, 0x26 => ImGuiKey.UpArrow, 0x27 => ImGuiKey.RightArrow, 0x28 => ImGuiKey.DownArrow,
                    0x2E => ImGuiKey.Delete, 0x24 => ImGuiKey.Home, 0x23 => ImGuiKey.End,
                    0x10 => ImGuiKey.ModShift, 0x11 => ImGuiKey.ModCtrl, 0x12 => ImGuiKey.ModAlt,
                    >= 0x41 and <= 0x5A => ImGuiKey.A + ((int)w - 0x41), _ => ImGuiKey.None,
                };
                if (key != ImGuiKey.None)
                    io.AddKeyEvent(key, down);
                break;
            case Win32.WM_KILLFOCUS:
                looking = orbiting = false;
                break;
        }
        return Win32.DefWindowProc(h, msg, w, l);
    }

    private void CreateDevice()
    {
        D3D11.D3D11CreateDevice(null, DriverType.Hardware, DeviceCreationFlags.BgraSupport, [FeatureLevel.Level_11_0],
                                out ID3D11Device d, out ID3D11DeviceContext c).CheckError();
        device = d;
        context = c;
        using var dxgiDevice = device.QueryInterface<IDXGIDevice>();
        using var adapter = dxgiDevice.GetAdapter();
        using var factory = adapter.GetParent<IDXGIFactory2>();
        swapChain = factory.CreateSwapChainForHwnd(device, hwnd, new SwapChainDescription1
        {
            Width = (uint)width, Height = (uint)height, Format = Format.R8G8B8A8_UNorm, BufferCount = 2,
            BufferUsage = Usage.RenderTargetOutput, SampleDescription = new SampleDescription(1, 0),
            SwapEffect = SwapEffect.FlipDiscard, Scaling = Scaling.Stretch,
        });
        CreateTargets();
    }

    private void CreateTargets()
    {
        backTexture = swapChain.GetBuffer<ID3D11Texture2D>(0);
        backBufferSrgb = device.CreateRenderTargetView(backTexture, new RenderTargetViewDescription(RenderTargetViewDimension.Texture2D, Format.R8G8B8A8_UNorm_SRgb));
        backBuffer = device.CreateRenderTargetView(backTexture);
        (albedo, albedoRtv, albedoSrv) = Target(Format.R8G8B8A8_UNorm_SRgb);
        (normal, normalRtv, normalSrv) = Target(Format.R16G16B16A16_Float);
        (hdr, hdrRtv, hdrSrv) = Target(Format.R16G16B16A16_Float);
        depth = device.CreateTexture2D(new Texture2DDescription(Format.R32_Typeless, (uint)width, (uint)height, 1, 1, BindFlags.DepthStencil | BindFlags.ShaderResource));
        depthDsv = device.CreateDepthStencilView(depth, new DepthStencilViewDescription(DepthStencilViewDimension.Texture2D, Format.D32_Float));
        depthSrv = device.CreateShaderResourceView(depth, new ShaderResourceViewDescription(ShaderResourceViewDimension.Texture2D, Format.R32_Float, 0, 1));
    }

    private (ID3D11Texture2D, ID3D11RenderTargetView, ID3D11ShaderResourceView) Target(Format format)
    {
        var t = device.CreateTexture2D(new Texture2DDescription(format, (uint)width, (uint)height, 1, 1, BindFlags.RenderTarget | BindFlags.ShaderResource));
        return (t, device.CreateRenderTargetView(t), device.CreateShaderResourceView(t));
    }

    private void ReleaseTargets()
    {
        context.OMSetRenderTargets((ID3D11RenderTargetView)null!, null);
        foreach (var d in new IDisposable?[] { offSrgb, off, offTexture, backBufferSrgb, backBuffer, backTexture, albedoRtv, albedoSrv, albedo, normalRtv, normalSrv, normal, hdrRtv, hdrSrv, hdr, depthDsv, depthSrv, depth })
            d?.Dispose();
        (offSrgb, off, offTexture) = (null, null, null);
    }

    private void Resize()
    {
        ReleaseTargets();
        swapChain.ResizeBuffers(2, (uint)width, (uint)height, Format.R8G8B8A8_UNorm, SwapChainFlags.None).CheckError();
        CreateTargets();
    }

    private void CreatePipeline()
    {
        var path = Path.Combine(AppContext.BaseDirectory, "Viewer", "Viewer.hlsl");
        var source = File.ReadAllText(path);
        ReadOnlyMemory<byte> Compile(string entry, string profile) =>
            Compiler.Compile(source, entry, path, profile, ShaderFlags.OptimizationLevel3);
        var meshVsCode = Compile("MeshVS", "vs_5_0");
        meshVs = device.CreateVertexShader(meshVsCode.Span);
        meshPs = device.CreatePixelShader(Compile("MeshPS", "ps_5_0").Span);
        probePs = device.CreatePixelShader(Compile("ProbePS", "ps_5_0").Span);
        fullVs = device.CreateVertexShader(Compile("FullScreenVS", "vs_5_0").Span);
        ambientPs = device.CreatePixelShader(Compile("AmbientPS", "ps_5_0").Span);
        lightVs = device.CreateVertexShader(Compile("LightVS", "vs_5_0").Span);
        lightPs = device.CreatePixelShader(Compile("LightPS", "ps_5_0").Span);
        tonemapPs = device.CreatePixelShader(Compile("TonemapPS", "ps_5_0").Span);
        meshLayout = device.CreateInputLayout(
        [
            new InputElementDescription("POSITION", 0, Format.R32G32B32_Float, 0, 0),
            new InputElementDescription("NORMAL", 0, Format.R32G32B32_Float, 12, 0),
            new InputElementDescription("TEXCOORD", 0, Format.R32G32_Float, 24, 0),
            new InputElementDescription("WORLD", 0, Format.R32G32B32_Float, 0, 1, InputClassification.PerInstanceData, 1),
            new InputElementDescription("WORLD", 1, Format.R32G32B32_Float, 12, 1, InputClassification.PerInstanceData, 1),
            new InputElementDescription("WORLD", 2, Format.R32G32B32_Float, 24, 1, InputClassification.PerInstanceData, 1),
            new InputElementDescription("WORLD", 3, Format.R32G32B32_Float, 36, 1, InputClassification.PerInstanceData, 1),
        ], meshVsCode.Span);
        frameCb = device.CreateBuffer(new BufferDescription((uint)sizeof(FrameConstants), BindFlags.ConstantBuffer));
        drawCb = device.CreateBuffer(new BufferDescription((uint)sizeof(DrawConstants), BindFlags.ConstantBuffer));
        lightBuffer = device.CreateBuffer(new BufferDescription((uint)(sizeof(GpuLight) * MaxLights), BindFlags.ShaderResource, ResourceUsage.Dynamic,
                                                                CpuAccessFlags.Write, ResourceOptionFlags.BufferStructured, (uint)sizeof(GpuLight)));
        lightSrv = device.CreateShaderResourceView(lightBuffer);
        sampler = device.CreateSamplerState(new SamplerDescription(Filter.Anisotropic, TextureAddressMode.Wrap, TextureAddressMode.Wrap, TextureAddressMode.Wrap, 0, 8));
        depthGreater = device.CreateDepthStencilState(new DepthStencilDescription(true, DepthWriteMask.All, ComparisonFunction.Greater));
        depthLess = device.CreateDepthStencilState(new DepthStencilDescription(true, DepthWriteMask.All, ComparisonFunction.Less));
        depthOff = device.CreateDepthStencilState(new DepthStencilDescription(false, DepthWriteMask.Zero));
        opaque = device.CreateBlendState(BlendDescription.Opaque);
        additive = device.CreateBlendState(new BlendDescription(Blend.One, Blend.One));
        noCull = device.CreateRasterizerState(RasterizerDescription.CullNone);

        // Lights fade with the same curve the game ships as a texture, so their reach matches the game.
        var att = gd.GetFile<Lumina.Data.Files.TexFile>("common/graphics/texture/-attenuation.tex");
        if (att != null)
        {
            var bgra = att.ImageData;
            var r8 = new byte[att.Header.Width * att.Header.Height];
            for (var i = 0; i < r8.Length; i++)
                r8[i] = bgra[i * 4 + 2];
            attenuationSrv = ZoneScene.CreateTexture(device, att.Header.Width, att.Header.Height, Format.R8_UNorm, r8, att.Header.Width);
        }
        else
            attenuationSrv = ZoneScene.CreateTexture(device, 1, 1, Format.R8_UNorm, [0xFF, 0, 0, 0], 4);
    }

    private void Frame(float dt)
    {
        var io = ImGui.GetIO();
        io.DisplaySize = new Vector2(width, height);
        io.DeltaTime = dt;
        MoveCamera(dt, io);
        RenderTo(backBufferSrgb, backBuffer, PanelDrawn);
        if (capture != null)
        {
            var done = capture;
            capture = null;
            var (rgba, w, h) = ReadBack(backTexture, captureShrink);
            done.TrySetResult(Png.Encode(rgba, w, h));
        }
        swapChain.Present(1, PresentFlags.None);
    }

    /// <summary>One view of the zone, with markers and optionally the panel, into the given targets (window-sized).</summary>
    private void RenderTo(ID3D11RenderTargetView srgbTarget, ID3D11RenderTargetView target, bool panel)
    {
        var forward = Forward();
        var view = Matrix4x4.CreateLookAt(cameraPos, cameraPos + forward, Vector3.UnitY);
        var proj = ReversedPerspective(MathF.PI / 3, (float)width / height);
        // Centre the view in the part of the window the panel leaves free.
        var shift = panel ? PanelWidth / width : 0f;
        proj.M31 += shift * proj.M34;
        proj.M41 += shift * proj.M44;
        viewProj = view * proj;
        Matrix4x4.Invert(viewProj, out var inv);
        var frame = new FrameConstants
        {
            ViewProj = viewProj, InvViewProj = inv, CameraPos = cameraPos, Exposure = exposure,
            SunDir = Vector3.Normalize(new Vector3(-0.4f, -1f, -0.3f)), SunIntensity = sun, Ambient = new Vector3(ambient),
            ScreenSize = new Vector2(width, height),
        };
        context.UpdateSubresource(in frame, frameCb);
        context.RSSetViewport(new Viewport(0, 0, width, height));
        context.RSSetState(noCull);
        context.VSSetConstantBuffers(0, [frameCb, drawCb]);
        context.PSSetConstantBuffers(0, [frameCb, drawCb]);
        context.PSSetSampler(0, sampler);

        context.ClearRenderTargetView(albedoRtv, new Color4(0, 0, 0, 0));
        context.ClearRenderTargetView(normalRtv, new Color4(0.5f, 1f, 0.5f, 0));
        context.ClearDepthStencilView(depthDsv, DepthStencilClearFlags.Depth, 0f, 0);
        context.OMSetRenderTargets([albedoRtv!, normalRtv!], depthDsv);
        context.OMSetDepthStencilState(depthGreater);
        context.OMSetBlendState(opaque);
        DrawScene(meshPs);

        context.OMSetRenderTargets(hdrRtv!, null);
        context.OMSetDepthStencilState(depthOff);
        context.IASetInputLayout(null);
        context.PSSetShaderResources(1, [albedoSrv!, normalSrv!, depthSrv!]);
        context.PSSetShaderResource(5, attenuationSrv);
        context.VSSetShader(fullVs);
        context.PSSetShader(ambientPs);
        context.Draw(3, 0);
        visibleLights = 0;
        if (drawLights)
        {
            visibleLights = UploadLights();
            if (visibleLights > 0)
            {
                context.OMSetBlendState(additive);
                context.VSSetShaderResource(6, lightSrv);
                context.PSSetShaderResource(6, lightSrv);
                context.IASetPrimitiveTopology(PrimitiveTopology.TriangleStrip);
                context.VSSetShader(lightVs);
                context.PSSetShader(lightPs);
                context.DrawInstanced(4, (uint)visibleLights, 0, 0);
            }
        }

        context.OMSetBlendState(opaque);
        context.OMSetRenderTargets(srgbTarget, null);
        context.IASetPrimitiveTopology(PrimitiveTopology.TriangleList);
        context.PSSetShaderResource(4, hdrSrv!);
        context.VSSetShader(fullVs);
        context.PSSetShader(tonemapPs);
        context.Draw(3, 0);
        context.PSSetShaderResources(1, new ID3D11ShaderResourceView[6]);

        context.OMSetRenderTargets(target, null);
        ImGuiImplD3D11.NewFrame();
        ImGui.NewFrame();
        DrawMarkers();
        DrawCaption();
        if (panel)
            DrawPanel();
        ImGui.Render();
        ImGuiImplD3D11.RenderDrawData(ImGui.GetDrawData());
    }

    /// <summary>The next frame as PNG.</summary>
    public Task<byte[]> Capture(bool withPanel, int shrink = 1) => Invoke(() =>
    {
        // A request made while another is pending waits for it; replacing it would leave the first caller waiting forever.
        if (capture != null)
            return capture.Task.ContinueWith(_ => Capture(withPanel, shrink), TaskScheduler.Default).Unwrap();
        captureWithPanel = withPanel;
        captureShrink = Math.Clamp(shrink, 1, 4);
        capture = new TaskCompletionSource<byte[]>(TaskCreationOptions.RunContinuationsAsynchronously);
        return capture.Task;
    }).Unwrap();

    /// <summary>A texture's pixels, alpha forced opaque, averaged down by <paramref name="shrink"/>.</summary>
    private (byte[] Rgba, int Width, int Height) ReadBack(ID3D11Texture2D texture, int shrink)
    {
        var desc = texture.Description;
        desc.Usage = ResourceUsage.Staging;
        desc.BindFlags = BindFlags.None;
        desc.CPUAccessFlags = CpuAccessFlags.Read;
        desc.MiscFlags = ResourceOptionFlags.None;
        int tw = (int)desc.Width, th = (int)desc.Height;
        using var staging = device.CreateTexture2D(desc);
        context.CopyResource(staging, texture);
        var map = context.Map(staging, 0, MapMode.Read);
        var rgba = new byte[tw * th * 4];
        for (var y = 0; y < th; y++)
            new ReadOnlySpan<byte>((byte*)map.DataPointer + y * map.RowPitch, tw * 4).CopyTo(rgba.AsSpan(y * tw * 4));
        context.Unmap(staging, 0);
        var n = Math.Max(1, shrink);
        int w = tw / n, h = th / n;
        var small = n == 1 ? rgba : new byte[w * h * 4];
        if (n > 1)
            for (var y = 0; y < h; y++)
                for (var x = 0; x < w; x++)
                    for (var c = 0; c < 3; c++)
                    {
                        var sum = 0;
                        for (var dy = 0; dy < n; dy++)
                            for (var dx = 0; dx < n; dx++)
                                sum += rgba[((y * n + dy) * tw + x * n + dx) * 4 + c];
                        small[(y * w + x) * 4 + c] = (byte)(sum / (n * n));
                    }
        for (var i = 3; i < small.Length; i += 4)
            small[i] = 0xFF;
        return (small, w, h);
    }

    private Vector3 Forward() => new(-MathF.Sin(yaw) * MathF.Cos(pitch), MathF.Sin(pitch), -MathF.Cos(yaw) * MathF.Cos(pitch));

    /// <summary>Clicking into the scene ends typing in the panel, so the movement keys work again.</summary>
    private static void ReleaseTextInput()
    {
        ImGuiP.ClearActiveID();
        ImGuiP.FocusWindow(null, ImGuiFocusRequestFlags.None);
    }

    private void MoveCamera(float dt, ImGuiIOPtr io)
    {
        var mouse = io.MousePos;
        if (looking || orbiting)
        {
            var d = mouse - lastMouse;
            var target = orbiting && selected >= 0 ? lights[selected].Position : cameraPos;
            var distance = Vector3.Distance(cameraPos, target);
            yaw -= d.X * 0.004f;
            pitch = Math.Clamp(pitch - d.Y * 0.004f, -1.55f, 1.55f);
            if (orbiting)
                cameraPos = target - Forward() * distance;
        }
        lastMouse = mouse;
        // The panel takes keys only while text is typed into it.
        if (io.WantTextInput || Win32.GetForegroundWindow() != hwnd)
            return;
        static bool Down(int vk) => (Win32.GetKeyState(vk) & 0x8000) != 0;
        var f = Forward();
        var right = Vector3.Normalize(Vector3.Cross(f, Vector3.UnitY));
        var move = Vector3.Zero;
        if (Down('W')) move += f;
        if (Down('S')) move -= f;
        if (Down('D')) move += right;
        if (Down('A')) move -= right;
        if (Down('E')) move += Vector3.UnitY;
        if (Down('Q')) move -= Vector3.UnitY;
        if (move != Vector3.Zero)
            cameraPos += Vector3.Normalize(move) * speed * (Down(0x10) ? 4f : 1f) * dt;
    }

    /// <summary>Right-handed perspective with depth 1 at the near plane and 0 at the far plane.</summary>
    /// <summary>Every mesh of the zone with the current frame constants and targets.</summary>
    private void DrawScene(ID3D11PixelShader ps)
    {
        context.IASetInputLayout(meshLayout);
        context.IASetPrimitiveTopology(PrimitiveTopology.TriangleList);
        context.VSSetShader(meshVs);
        context.PSSetShader(ps);
        var threshold = float.NaN;
        foreach (var g in scene.Groups)
            foreach (var part in g.Parts)
            {
                if (part.AlphaThreshold != threshold)
                {
                    threshold = part.AlphaThreshold;
                    var dc = new DrawConstants { AlphaThreshold = threshold };
                    context.UpdateSubresource(in dc, drawCb);
                }
                context.IASetVertexBuffers(0, [part.Vertices, scene.InstanceBuffer!], [(uint)sizeof(ZoneScene.Vertex), (uint)sizeof(ZoneScene.Instance)], [0u, 0u]);
                context.IASetIndexBuffer(part.Indices, Format.R16_UInt, 0);
                context.PSSetShaderResource(0, part.Texture);
                context.DrawIndexedInstanced(part.IndexCount, g.InstanceCount, 0, 0, g.FirstInstance);
            }
    }

    private static Matrix4x4 ReversedPerspective(float fovY, float aspect)
    {
        var y = 1f / MathF.Tan(fovY / 2);
        return new Matrix4x4(y / aspect, 0, 0, 0, 0, y, 0, 0, 0, 0, Near / (Far - Near), -1, 0, 0, Far * Near / (Far - Near), 0);
    }

    private bool ToScreen(Vector3 world, out Vector2 screen)
    {
        var clip = Vector4.Transform(new Vector4(world, 1), viewProj);
        screen = default;
        if (clip.W <= Near)
            return false;
        screen = new Vector2((clip.X / clip.W * 0.5f + 0.5f) * width, (0.5f - clip.Y / clip.W * 0.5f) * height);
        return screen.X >= 0 && screen.Y >= 0 && screen.X < width && screen.Y < height;
    }

    private bool MarkerShown(int i) => Shown(lights[i]) && Soloed(i)
                                       && Vector3.Distance(lights[i].Position, cameraPos) <= markerDistance;

    /// <summary>Selects the nearest marker under the cursor; every marker there goes into the stack list.</summary>
    private void Pick(Vector2 mouse)
    {
        var hits = new List<(int Index, float Depth)>();
        for (var i = 0; i < lights.Count; i++)
            if (MarkerShown(i) && ToScreen(lights[i].Position, out var s) && Vector2.Distance(s, mouse) < 10f)
                hits.Add((i, Vector3.Distance(lights[i].Position, cameraPos)));
        if (hits.Count == 0)
            return;
        stack = hits.OrderBy(h => h.Depth).Select(h => h.Index).ToList();
        selected = stack[0];
    }

    private void DrawMarkers()
    {
        var draw = ImGui.GetBackgroundDrawList();
        if (drawMarkers)
            for (var i = 0; i < lights.Count; i++)
            {
                if (!MarkerShown(i) || !ToScreen(lights[i].Position, out var s))
                    continue;
                var light = lights[i];
                var outline = light.Fixture.Floating ? new Vector4(1f, 0.55f, 0.1f, 1) : new Vector4(0.3f, 1f, 0.4f, 1);
                draw.AddCircleFilled(s, 4f, ImGui.ColorConvertFloat4ToU32(new Vector4(light.Params.Colour, 1)));
                draw.AddCircle(s, i == selected ? 8f : 5.5f, ImGui.ColorConvertFloat4ToU32(i == selected ? Vector4.One : outline), 16, i == selected ? 2.5f : 1.5f);
            }
        if (selected < 0 || selected >= lights.Count)
            return;
        var sel = lights[selected];
        DrawGlowsAndEffects(draw, sel.Position);
        var white = ImGui.ColorConvertFloat4ToU32(new Vector4(1, 1, 1, 0.85f));
        var cyan = ImGui.ColorConvertFloat4ToU32(new Vector4(0.3f, 0.9f, 1f, 0.9f));
        var yellow = ImGui.ColorConvertFloat4ToU32(new Vector4(1f, 0.9f, 0.2f, 0.9f));
        if (sel.Moved != Vector3.Zero && ToScreen(sel.Instance.Position, out var was) && ToScreen(sel.Position, out var now))
        {
            draw.AddLine(was, now, ImGui.ColorConvertFloat4ToU32(new Vector4(0.7f, 0.7f, 0.7f, 0.9f)), 1.5f);
            draw.AddCircleFilled(was, 4f, ImGui.ColorConvertFloat4ToU32(new Vector4(0.6f, 0.6f, 0.6f, 1f)));
        }
        if (ToScreen(sel.Position, out var at))
            foreach (var m in sel.Fixture.Meshes.Concat(sel.Fixture.Effects))
                if (ToScreen(zone.Instances[m].Position, out var ms))
                    draw.AddLine(at, ms, white, 1.5f);
        // Range: three great circles; line lights: the segment; clipping box: its edges.
        for (var axis = 0; axis < 3; axis++)
        {
            var prev = Vector2.Zero;
            var hasPrev = false;
            for (var k = 0; k <= 48; k++)
            {
                var a = k / 48f * MathF.Tau;
                var (c, s) = (MathF.Cos(a) * sel.Range, MathF.Sin(a) * sel.Range);
                var offset = axis switch { 0 => new Vector3(c, s, 0), 1 => new Vector3(c, 0, s), _ => new Vector3(0, c, s) };
                var ok = ToScreenUnclamped(sel.Position + offset, out var p);
                if (ok && hasPrev)
                    draw.AddLine(prev, p, cyan, 1f);
                prev = p;
                hasPrev = ok;
            }
        }
        if (sel.Params.Shape == 5 && ToScreenUnclamped(sel.Position - sel.Segment / 2, out var a0) && ToScreenUnclamped(sel.Position + sel.Segment / 2, out var a1))
            draw.AddLine(a0, a1, yellow, 3f);
        if (sel.Clip is { } box)
            for (var e = 0; e < 12; e++)
            {
                var (i0, i1) = BoxEdges[e];
                if (ToScreenUnclamped(sel.LocalToWorld(Corner(box, i0)), out var p0) && ToScreenUnclamped(sel.LocalToWorld(Corner(box, i1)), out var p1))
                    draw.AddLine(p0, p1, yellow, 2f);
            }
    }

    private void DrawWorldBox(ImDrawListPtr draw, Vector3 min, Vector3 max, uint colour)
    {
        for (var e = 0; e < BoxEdges.Length; e++)
        {
            var (i0, i1) = BoxEdges[e];
            if (ToScreenUnclamped(Corner((min, max), i0), out var p0) && ToScreenUnclamped(Corner((min, max), i1), out var p1))
                draw.AddLine(p0, p1, colour, 1.5f);
        }
    }

    private static readonly (int, int)[] BoxEdges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)];

    private static Vector3 Corner((Vector3 Min, Vector3 Max) b, int i) =>
        new((i & 1) == 0 ? b.Min.X : b.Max.X, (i & 2) == 0 ? b.Min.Y : b.Max.Y, (i & 4) == 0 ? b.Min.Z : b.Max.Z);

    private bool ToScreenUnclamped(Vector3 world, out Vector2 screen)
    {
        var clip = Vector4.Transform(new Vector4(world, 1), viewProj);
        screen = default;
        if (clip.W <= Near)
            return false;
        screen = new Vector2((clip.X / clip.W * 0.5f + 0.5f) * width, (0.5f - clip.Y / clip.W * 0.5f) * height);
        return true;
    }

    private void DrawPanel()
    {
        ImGui.SetNextWindowPos(new Vector2(0, 0));
        ImGui.SetNextWindowSize(new Vector2(PanelWidth, height));
        ImGui.Begin("Zone", ImGuiWindowFlags.NoMove | ImGuiWindowFlags.NoResize | ImGuiWindowFlags.NoCollapse | ImGuiWindowFlags.NoTitleBar);
        ImGui.Text(zone.Name);
        ImGui.SameLine();
        ImGui.TextDisabled($"territory {zone.Territory}   {frameMs:0.0} ms");
        if (!ImGui.BeginTabBar("tabs"))
        {
            ImGui.End();
            return;
        }
        if (ImGui.BeginTabItem("Review"))
        {
            DrawReview();
            ImGui.EndTabItem();
        }
        if (ImGui.BeginTabItem("View"))
        {
            DrawViewTab();
            ImGui.EndTabItem();
        }
        ImGui.EndTabBar();
        ImGui.End();
    }

    private float PanelWidth => MathF.Min(520f, width * 0.4f);

    private bool PanelDrawn => showPanel && (capture == null || captureWithPanel);

    private void DrawViewTab()
    {
        ImGui.TextDisabled($"{scene.Groups.Count} models, {scene.Triangles / 1e6:0.0} M triangles, {visibleLights} lights drawn");
        ImGui.Text($"lights: {lights.Count(l => !l.Fixture.Floating)} attached, {lights.Count(l => l.Fixture.Floating)} not in a fixture group, "
                   + $"{lights.Count(l => l.Clip != null)} clipped");
        ImGui.TextDisabled("right mouse: look   middle mouse: orbit the selected light\nWASD/QE: move   shift: fast   wheel: speed (zoom while orbiting)");
        ImGui.Separator();
        ImGui.SliderFloat("exposure", ref exposure, 0.05f, 8f, "%.2f", ImGuiSliderFlags.Logarithmic);
        ImGui.SliderFloat("sun (viewer)", ref sun, 0f, 3f);
        ImGui.SliderFloat("ambient (viewer)", ref ambient, 0f, 1f);
        ImGui.Checkbox("placed lights", ref drawLights);
        ImGui.SameLine();
        ImGui.Checkbox("markers", ref drawMarkers);
        ImGui.Checkbox("attached (green)", ref showAttached);
        ImGui.SameLine();
        ImGui.Checkbox("not in a fixture group (orange)", ref showFloating);
        ImGui.SliderFloat("marker distance", ref markerDistance, 10f, 1000f, "%.0f", ImGuiSliderFlags.Logarithmic);
        ImGui.Separator();
        if (selected >= 0 && selected < lights.Count)
        {
            ImGui.TextWrapped(Describe(selected));
            if (ImGui.Button("go to"))
                AutoView(selected);
            ImGui.SameLine();
            if (ImGui.Button(solo == selected ? "show all" : "solo"))
            {
                solo = solo == selected ? -1 : selected;
                soloGroup = null;
            }
            if (stack.Count > 1)
            {
                ImGui.Text($"{stack.Count} lights under the cursor:");
                foreach (var i in stack)
                    if (ImGui.Selectable($"{lights[i].Instance.Key} {ShapeName(lights[i].Params.Shape)} r{lights[i].Range:0.0}##stack{i}", i == selected))
                        selected = i;
            }
            ImGui.Separator();
        }
        ImGui.Text("lights");
        ImGui.BeginChild("lights", new Vector2(0, 0), ImGuiChildFlags.Borders);
        for (var i = 0; i < lights.Count; i++)
        {
            var l = lights[i];
            if (!Shown(l))
                continue;
            if (ImGui.Selectable($"{l.Instance.Key} {(l.Fixture.Floating ? "-" : "+")} {ShapeName(l.Params.Shape)} {l.Instance.LayerName} r{l.Range:0.0}##l{i}", i == selected))
            {
                selected = i;
                stack.Clear();
                AutoView(i);
            }
        }
        ImGui.EndChild();
    }

    public void Dispose()
    {
        scene?.Dispose();
        ReleaseTargets();
        foreach (var d in new IDisposable?[] { probePs, probeDepth, probeStaging, probeDsv, probeCb, meshVs, fullVs, lightVs, meshPs, ambientPs, lightPs, tonemapPs, meshLayout, frameCb, drawCb, lightBuffer,
                                                lightSrv, attenuationSrv, sampler, depthGreater, depthOff, additive, opaque, noCull, swapChain, context, device })
            d?.Dispose();
    }
}
