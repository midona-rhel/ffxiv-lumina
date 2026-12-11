using System;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;
using FFXIVLumina.Native;

namespace FFXIVLumina.Core;

/// <summary>Helpers for making D3D11 objects. Safe on the main thread and on build workers.</summary>
internal static unsafe class Gpu
{
    public static bool HasShaderView(KernelTexture* texture) => texture != null && texture->D3D11ShaderResourceView != null;

    public static bool HasShaderView(HeldTexture* texture) => texture != null && texture->D3D11ShaderResourceView != null;

    /// <summary>The game's D3D11 device. Throws if the game has not created it yet.</summary>
    public static nint Device()
    {
        var device = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            throw new InvalidOperationException("device not ready");
        return (nint)device->D3D11Forwarder;
    }

    /// <summary>True once the game has created its D3D11 device.</summary>
    public static bool Ready
    {
        get
        {
            var device = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Device.Instance();
            return device != null && device->D3D11Forwarder != null;
        }
    }

    /// <summary>Compiles a short pixel shader from source. Its entry point is main.</summary>
    /// <remarks>Throws with the compiler's messages if it fails.</remarks>
    public static nint PixelShader(string name, string source)
    {
        var code = D3DCompiler.Compile(source, name, "main", "ps_5_0", [], out var messages)
                   ?? throw new InvalidOperationException($"{name}: {messages}");
        return Check(D3D11.CreateShader(Device(), D3D11.CreatePixelShaderIndex, code, out var hr), hr, $"create {name}");
    }

    /// <summary>Returns the created object, or throws with what failed and its error code.</summary>
    public static nint Check(nint created, int hr, string what) =>
        created != 0 ? created : throw new InvalidOperationException($"{what}: hr 0x{hr:X8}");

    /// <summary>Makes a 2D texture that shaders can read, and its views.</summary>
    /// <param name="uav">Also let compute shaders write to it.</param>
    /// <remarks>Throws on failure, and frees anything it already made.</remarks>
    public static (nint Texture, nint Srv, nint Uav) Texture(uint width, uint height, uint format, bool uav = true)
    {
        var device = Device();
        var bind = D3D11.BindShaderResource | (uav ? D3D11.BindUnorderedAccess : 0);
        var texture = Check(D3D11.CreateTexture2D(device, width, height, format, bind, out var hr), hr,
                            $"CreateTexture2D {width}×{height} format {format}");
        var srv = D3D11.CreateShaderResourceView(device, texture, out hr);
        var view = srv == 0 || !uav ? 0 : D3D11.CreateUnorderedAccessView(device, texture, out hr);
        if (srv == 0 || (uav && view == 0))
        {
            D3DCompiler.Release(srv);
            D3DCompiler.Release(texture);
            throw new InvalidOperationException($"views of a {width}×{height} format {format} texture: hr 0x{hr:X8}");
        }
        return (texture, srv, view);
    }

    /// <summary>Makes a structured buffer that shaders can read, and its views.</summary>
    /// <param name="uav">Also let compute shaders write to it.</param>
    /// <remarks>Throws on failure, and frees anything it already made.</remarks>
    public static (nint Buffer, nint Srv, nint Uav) Buffer(uint count, uint stride, bool uav = true)
    {
        var device = Device();
        var bind = D3D11.BindShaderResource | (uav ? D3D11.BindUnorderedAccess : 0);
        var buffer = Check(D3D11.CreateStructuredBuffer(device, count, stride, bind, out var hr), hr,
                           $"CreateBuffer {count}×{stride}");
        var srv = D3D11.CreateShaderResourceView(device, buffer, out hr);
        var view = srv == 0 || !uav ? 0 : D3D11.CreateUnorderedAccessView(device, buffer, out hr);
        if (srv == 0 || (uav && view == 0))
        {
            D3DCompiler.Release(srv);
            D3DCompiler.Release(buffer);
            throw new InvalidOperationException($"views of a {count}×{stride} buffer: hr 0x{hr:X8}");
        }
        return (buffer, srv, view);
    }

    private const uint UavBuffer = 1, SrvBufferEx = 11, BufferRaw = 1;

    /// <summary>Makes a raw indirect-arguments buffer of <paramref name="uintCount"/> 32-bit words and its raw UAV.</summary>
    public static (nint Buffer, nint Uav) IndirectArgsBuffer(uint uintCount)
    {
        var device = Device();
        var buffer = Check(D3D11.CreateRawBuffer(device, checked(uintCount * 4), D3D11.BindUnorderedAccess,
            D3D11.MiscDrawIndirectArgs | D3D11.MiscBufferAllowRawViews, out var hr), hr, $"indirect args ({uintCount} uints)");
        var uav = D3D11Views.CreateUav(device, buffer, D3D11.FormatR32Typeless, UavBuffer, 0, uintCount, BufferRaw);
        if (uav == 0)
        {
            D3DCompiler.Release(buffer);
            throw new InvalidOperationException($"indirect args UAV ({uintCount} uints)");
        }
        return (buffer, uav);
    }

    /// <summary>Makes a raw ByteAddressBuffer of <paramref name="uintCount"/> 32-bit words and its SRV and UAV.</summary>
    public static (nint Buffer, nint Srv, nint Uav) RawBuffer(uint uintCount)
    {
        var device = Device();
        var buffer = Check(D3D11.CreateRawBuffer(device, checked(uintCount * 4), D3D11.BindShaderResource | D3D11.BindUnorderedAccess,
            D3D11.MiscBufferAllowRawViews, out var hr), hr, $"raw buffer ({uintCount} uints)");
        var srv = D3D11Views.CreateSrv(device, buffer, D3D11.FormatR32Typeless, SrvBufferEx, 0, uintCount, BufferRaw);
        var uav = srv == 0 ? 0 : D3D11Views.CreateUav(device, buffer, D3D11.FormatR32Typeless, UavBuffer, 0, uintCount, BufferRaw);
        if (srv == 0 || uav == 0)
        {
            D3DCompiler.Release(srv);
            D3DCompiler.Release(buffer);
            throw new InvalidOperationException($"raw buffer views ({uintCount} uints)");
        }
        return (buffer, srv, uav);
    }
}
