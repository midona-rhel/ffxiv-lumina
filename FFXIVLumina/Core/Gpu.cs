using System;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVLumina.Native;

namespace FFXIVLumina.Core;

/// <summary>Small helpers every feature needs to make its own D3D11 objects. Main thread or a build worker.</summary>
internal static unsafe class Gpu
{
    /// <summary>The game's D3D11 device; throws while there is none.</summary>
    public static nint Device()
    {
        var device = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            throw new InvalidOperationException("device not ready");
        return (nint)device->D3D11Forwarder;
    }

    /// <summary><paramref name="created"/>, or throws with what failed and its HRESULT.</summary>
    public static nint Check(nint created, int hr, string what) =>
        created != 0 ? created : throw new InvalidOperationException($"{what}: hr 0x{hr:X8}");

    /// <summary>A shader-readable (and, with <paramref name="uav"/>, compute-writable) 2D texture and its views; throws
    /// and leaves nothing behind on failure.</summary>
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
}
