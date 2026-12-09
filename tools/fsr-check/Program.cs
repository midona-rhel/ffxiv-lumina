// Runs FSR without the game: a flat 0.25 image through FsrPass at 2x for 30 frames, read back; the output must stay
// 0.25. Prints the FSR version the driver gave. D3D_DEBUG=1 turns on the D3D11 debug layer.
// dotnet run -c Release
// dotnet run -c Release -- fsr3    the same check with the dll's own FSR 3.1, the fallback for GPUs without FSR 4
using System;
using System.IO;
using System.Runtime.InteropServices;
using FFXIVLumina.Native;

unsafe
{
    const uint W = 64, H = 48, Rgba16F = D3D11.FormatR16G16B16A16Float;
    nint dev = 0, ctx = 0; int fl;
    D3D12.Check(D3D11CreateDevice(0, 1, 0, Environment.GetEnvironmentVariable("D3D_DEBUG") == "1" ? 2u : 0u, null, 0, 7, &dev, &fl, &ctx), "D3D11CreateDevice");
    Console.WriteLine($"D3D11 device FL 0x{fl:X}");

    // source texture filled with 0.25 rgb, alpha 1
    var desc = stackalloc uint[11] { W, H, 1, 1, Rgba16F, 1, 0, 0, 0x8 | 0x20, 0, 0 };   // DEFAULT, SRV|RTV
    var pixels = new Half[W * H * 4];
    for (var i = 0; i < pixels.Length; i++) pixels[i] = (Half)((i & 3) == 3 ? 1f : 0.25f);
    nint tex = 0;
    fixed (Half* p = pixels)
    {
        var init = stackalloc nint[2] { (nint)p, (nint)(W * 8) };
        D3D12.Check(((delegate* unmanaged<nint, uint*, nint*, nint*, int>)D3D12.Vtbl(dev)[5])(dev, desc, init, &tex), "CreateTexture2D");
    }

    if (args.Length > 0 && args[0] == "fsr3")   // the fallback other GPUs get: 3.1.4's id in SDK v1.1.4
        FidelityFx.ForceVersion = 0xF5A5CA1E00C01004;
    var sdkDll = Path.Combine(AppContext.BaseDirectory, "amd_fidelityfx_dx12.dll");
    var pass = FsrPass.Create(dev, W, H, W * 2, H * 2, Rgba16F, FidelityFx.CreateDepthInverted, sdkDll);
    Console.WriteLine($"FSR context created: {FidelityFx.Version}");
    for (var f = 0; f < 30; f++)
    {
        D3D11.CopyTopLeft(ctx, pass->Color11, tex, W, H);
        var (jx, jy) = FidelityFx.Jitter(f, W, W * 2);
        var d = new FidelityFx.DispatchUpscale
        {
            JitterX = jx, JitterY = jy, MotionVectorScaleX = W, MotionVectorScaleY = H, RenderWidth = W, RenderHeight = H,
            UpscaleWidth = W * 2, UpscaleHeight = H * 2, FrameTimeDelta = 16.7f, PreExposure = 1, Reset = (byte)(f == 0 ? 1 : 0),
            CameraNear = 0.1f, CameraFar = 1000, CameraFovAngleVertical = 1, ViewSpaceToMetersFactor = 1,
        };
        if (!FsrPass.Run(pass, ctx, &d))
            throw new Exception($"frame {f}: Run failed 0x{pass->Failed:X8}");
    }
    Read(dev, ctx, pass->Output11, W * 2, H * 2, out var px, out var bad);
    Console.WriteLine($"FSR output pixel(0,0) {px}, {bad} pixels off 0.25 by > 0.02; fence {pass->Value}");
    DumpMessages(dev);
    FsrPass.Release(pass);
    Console.WriteLine(bad == 0 ? "released; PASS" : "FAIL");
}

static unsafe void Read(nint dev, nint ctx, nint tex, uint w, uint h, out string first, out int bad)
{
    var desc = stackalloc uint[11] { w, h, 1, 1, 10, 1, 0, 3, 0, 0x20000, 0 };   // STAGING RGBA16F, CPU read
    nint staging = 0;
    D3D12.Check(((delegate* unmanaged<nint, uint*, void*, nint*, int>)D3D12.Vtbl(dev)[5])(dev, desc, null, &staging), "staging");
    D3D11.CopyTopLeft(ctx, staging, tex, w, h);
    var mapped = stackalloc nint[2];
    D3D12.Check(((delegate* unmanaged<nint, nint, uint, uint, uint, nint*, int>)D3D12.Vtbl(ctx)[14])(ctx, staging, 0, 1, 0, mapped), "Map");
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
    ((delegate* unmanaged<nint, nint, uint, void>)D3D12.Vtbl(ctx)[15])(ctx, staging, 0);   // Unmap
    D3DCompiler.Release(staging);
}

static unsafe void DumpMessages(nint dev)
{
    var iid = new Guid("6543dbb6-1b48-42f5-ab82-e97ec74326f6"); nint q = 0;   // ID3D11InfoQueue
    if (((delegate* unmanaged<nint, Guid*, nint*, int>)D3D12.Vtbl(dev)[0])(dev, &iid, &q) < 0) return;   // no debug layer
    var n = ((delegate* unmanaged<nint, ulong>)D3D12.Vtbl(q)[8])(q);   // GetNumStoredMessages
    for (ulong i = 0; i < n; i++)
    {
        nuint len = 0;
        ((delegate* unmanaged<nint, ulong, void*, nuint*, int>)D3D12.Vtbl(q)[5])(q, i, null, &len);   // GetMessage: size
        var buf = (byte*)Marshal.AllocHGlobal((nint)len);
        ((delegate* unmanaged<nint, ulong, void*, nuint*, int>)D3D12.Vtbl(q)[5])(q, i, buf, &len);    // GetMessage: data
        Console.WriteLine("D3D11: " + Marshal.PtrToStringAnsi(*(nint*)(buf + 16)));   // pDescription
        Marshal.FreeHGlobal((nint)buf);
    }
}

[DllImport("d3d11.dll")]
static extern unsafe int D3D11CreateDevice(nint adapter, int driverType, nint software, uint flags, int* levels, uint count,
    uint sdk, nint* device, int* level, nint* context);
