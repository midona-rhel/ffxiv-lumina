// Checks Native/D3D12.cs without the game: a D3D11 device and texture, the image through the D3D12 pass and back
// (inverted, then inverted again), read back and compared. D3D_DEBUG=1 turns on the D3D11 debug layer.
// dotnet run -c Release -- ../../FFXIVLumina/Shaders/D3D12Interop/invert.hlsl
// dotnet run -c Release -- fsr4    the same 0.25 image through FSR 4 (Native/Fsr4Pass.cs) at 2x: output must stay 0.25
using System;
using System.IO;
using System.Runtime.InteropServices;
using FFXIVLumina.Native;

unsafe
{
    const uint W = 64, H = 48, Rgba16F = 10;
    nint dev = 0, ctx = 0; int fl;
    Check(D3D11CreateDevice(0, 1, 0, Environment.GetEnvironmentVariable("D3D_DEBUG") == "1" ? 2u : 0u, null, 0, 7, &dev, &fl, &ctx), "D3D11CreateDevice");
    Console.WriteLine($"D3D11 device FL 0x{fl:X}");

    // source texture filled with 0.25 rgb, alpha 1
    var desc = stackalloc uint[11] { W, H, 1, 1, Rgba16F, 1, 0, 0, 0x8 | 0x20, 0, 0 };   // DEFAULT, SRV|RTV
    var pixels = new Half[W * H * 4];
    for (var i = 0; i < pixels.Length; i++) pixels[i] = (Half)((i & 3) == 3 ? 1f : 0.25f);
    nint tex = 0;
    fixed (Half* p = pixels)
    {
        var init = stackalloc nint[2] { (nint)p, (nint)(W * 8) };
        Check(((delegate* unmanaged<nint, uint*, nint*, nint*, int>)V(dev)[5])(dev, desc, init, &tex), "CreateTexture2D");
    }

    if (args[0] == "fsr4")
    {
        var pass = Fsr4Pass.Create(dev, W, H, W * 2, H * 2, Rgba16F, Fsr4.CreateDepthInverted);
        Console.WriteLine($"FSR 4 context created: {Fsr4.Version}");
        for (var f = 0; f < 30; f++)
        {
            D3D11.CopyTopLeft(ctx, pass->Color11, tex, W, H);
            var (jx, jy) = Fsr4.Jitter(f, W, W * 2);
            var d = new Fsr4.DispatchUpscale
            {
                JitterX = jx, JitterY = jy, MotionVectorScaleX = W, MotionVectorScaleY = H, RenderWidth = W, RenderHeight = H,
                UpscaleWidth = W * 2, UpscaleHeight = H * 2, FrameTimeDelta = 16.7f, PreExposure = 1, Reset = (byte)(f == 0 ? 1 : 0),
                CameraNear = 0.1f, CameraFar = 1000, CameraFovAngleVertical = 1, ViewSpaceToMetersFactor = 1,
            };
            if (!Fsr4Pass.Run(pass, ctx, &d, Fsr4.FormatRgba16F))
                throw new Exception($"frame {f}: Run failed 0x{pass->Failed:X8}");
        }
        Read(dev, ctx, pass->Output11, W * 2, H * 2, out var px, out var bad);
        Console.WriteLine($"FSR 4 output pixel(0,0) {px}, {bad} pixels off 0.25 by > 0.02; fence {pass->Value}");
        DumpMessages(dev);
        Fsr4Pass.Release(pass);
        Fsr4.Unload();
        Console.WriteLine(bad == 0 ? "released; PASS" : "FAIL");
        return;
    }

    var source = File.ReadAllText(args[0]);
    var code = D3DCompiler.Compile(source, args[0], "main", "cs_5_1", [], out var messages) ?? throw new Exception(messages);
    D3D12.Sidecar* s;
    try { s = D3D12.Create(dev, code, W, H, Rgba16F); } catch { DumpMessages(dev); throw; }
    Console.WriteLine("D3D12 sidecar created");

    Expect(D3D12.RoundTrip(s, ctx, tex), dev, ctx, tex, 0.75f, s, "first round trip");
    Expect(D3D12.RoundTrip(s, ctx, tex), dev, ctx, tex, 0.25f, s, "second round trip (list re-executed)");
    var sw = System.Diagnostics.Stopwatch.StartNew();
    for (var i = 0; i < 200; i++) D3D12.RoundTrip(s, ctx, tex);
    Expect(true, dev, ctx, tex, 0.25f, s, "200 more round trips");
    Console.WriteLine($"  {sw.Elapsed.TotalMilliseconds / 200:0.000} ms CPU per round trip submitted (not GPU cost: measure that in game)");
    DumpMessages(dev);
    D3D12.Release(s);
    Console.WriteLine("released; PASS");

    static void Expect(bool ok, nint dev, nint ctx, nint tex, float want, D3D12.Sidecar* s, string what)
    {
        if (!ok) throw new Exception($"{what}: RoundTrip failed hr 0x{s->Failed:X8}");
        var desc = stackalloc uint[11] { W, H, 1, 1, Rgba16F, 1, 0, 3, 0, 0x20000, 0 };   // STAGING, CPU read
        nint staging = 0;
        Check(((delegate* unmanaged<nint, uint*, void*, nint*, int>)V(dev)[5])(dev, desc, null, &staging), "staging");
        D3D11.CopyTopLeft(ctx, staging, tex, W, H);
        var mapped = stackalloc nint[2];
        Check(((delegate* unmanaged<nint, nint, uint, uint, uint, nint*, int>)V(ctx)[14])(ctx, staging, 0, 1, 0, mapped), "Map");
        var bad = 0; float first = 0, alpha = 0;
        for (var y = 0; y < H; y++)
        {
            var row = (Half*)(mapped[0] + y * (int)(uint)mapped[1]);
            for (var x = 0; x < W; x++)
            {
                if (x == 0 && y == 0) { first = (float)row[0]; alpha = (float)row[3]; }
                for (var c = 0; c < 3; c++) if (Math.Abs((float)row[x * 4 + c] - want) > 1e-3) bad++;
                if (Math.Abs((float)row[x * 4 + 3] - 1f) > 1e-3) bad++;
            }
        }
        ((delegate* unmanaged<nint, nint, uint, void>)V(ctx)[15])(ctx, staging, 0);
        D3DCompiler.Release(staging);
        Console.WriteLine($"{what}: pixel(0,0) rgb {first} a {alpha}, want {want}; {bad} wrong channels, fence {s->Value}");
        if (bad != 0) throw new Exception("FAIL");
    }
}

static unsafe void Read(nint dev, nint ctx, nint tex, uint w, uint h, out string first, out int bad)
{
    var desc = stackalloc uint[11] { w, h, 1, 1, 10, 1, 0, 3, 0, 0x20000, 0 };   // STAGING RGBA16F, CPU read
    nint staging = 0;
    Check(((delegate* unmanaged<nint, uint*, void*, nint*, int>)V(dev)[5])(dev, desc, null, &staging), "staging");
    D3D11.CopyTopLeft(ctx, staging, tex, w, h);
    var mapped = stackalloc nint[2];
    Check(((delegate* unmanaged<nint, nint, uint, uint, uint, nint*, int>)V(ctx)[14])(ctx, staging, 0, 1, 0, mapped), "Map");
    bad = 0;
    first = "";
    for (var y = 0; y < h; y++)
    {
        var row = (Half*)(mapped[0] + y * (int)(uint)mapped[1]);
        for (var x = 0; x < w; x++)
        {
            if (x == 0 && y == 0) first = $"{(float)row[0]} {(float)row[1]} {(float)row[2]}";
            for (var c = 0; c < 3; c++) if (Math.Abs((float)row[x * 4 + c] - 0.25f) > 0.02f) { bad++; break; }
        }
    }
    ((delegate* unmanaged<nint, nint, uint, void>)V(ctx)[15])(ctx, staging, 0);
    D3DCompiler.Release(staging);
}

static unsafe void DumpMessages(nint dev)
{
    var iid = new Guid("6543dbb6-1b48-42f5-ab82-e97ec74326f6"); nint q = 0;
    if (((delegate* unmanaged<nint, Guid*, nint*, int>)V(dev)[0])(dev, &iid, &q) < 0) return;   // no debug layer
    var n = ((delegate* unmanaged<nint, ulong>)V(q)[8])(q);
    for (ulong i = 0; i < n; i++)
    {
        nuint len = 0;
        ((delegate* unmanaged<nint, ulong, void*, nuint*, int>)V(q)[5])(q, i, null, &len);
        var buf = (byte*)Marshal.AllocHGlobal((nint)len);
        ((delegate* unmanaged<nint, ulong, void*, nuint*, int>)V(q)[5])(q, i, buf, &len);
        Console.WriteLine("D3D11: " + Marshal.PtrToStringAnsi(*(nint*)(buf + 16)));
        Marshal.FreeHGlobal((nint)buf);
    }
}
static unsafe void** V(nint com) => *(void***)com;
static void Check(int hr, string what) { if (hr < 0) throw new Exception($"{what} hr 0x{hr:X8}"); }

[DllImport("d3d11.dll")]
static extern unsafe int D3D11CreateDevice(nint adapter, int driverType, nint software, uint flags, int* levels, uint count,
    uint sdk, nint* device, int* level, nint* context);
