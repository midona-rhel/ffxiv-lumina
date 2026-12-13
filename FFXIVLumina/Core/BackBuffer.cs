using System;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVLumina.Native;

namespace FFXIVLumina.Core;

/// <summary>A frame holds the swap chain, never its back buffer. The game's SetTarget command
/// does not guarantee a particular OM binding remains live at our callback.</summary>
internal unsafe struct BackBuffer
{
    private static readonly Guid TextureId = new("6f15aaf2-d208-4e89-9ab4-489535d34f9c"); // ID3D11Texture2D
    private nint chain, expected;
    private uint width, height;
    private bool copyOnly;
    public uint Format { get; private set; }

    public bool Prepare(FeatureManager host, HeldTexture* target, uint w, uint h, bool copyOnly = false)
    {
        var device = Device.Instance();
        var swap = device == null ? null : device->SwapChain;
        if (swap == null || swap->DXGISwapChain == null || target == null || target->Referenced
            || !HeldTexture.Is(target, swap->BackBuffer))
            return false;
        // A skipped callback also releases the chain through the normal retirement queue.
        var current = (nint)swap->DXGISwapChain;
        D3DCompiler.AddRef(current);
        host.Retirement.AddObject(current, host.Frame);
        return Check(current, (nint)target->D3D11Texture2D, w, h, copyOnly);
    }

    // Test the same acquisition before redirecting the first frame of a new target.
    // These identities do not own any objects. Prepare takes a fresh chain reference every frame.
    internal bool Check(nint current, nint texture, uint w, uint h, bool copyOnly = false)
    {
        if (current == 0 || texture == 0 || w == 0 || h == 0)
            return false;
        if (Format != 0 && chain == current && expected == texture && width == w && height == h && this.copyOnly == copyOnly)
            return true;
        this = new BackBuffer { chain = current, expected = texture, width = w, height = h, copyOnly = copyOnly };
        using var probe = Open();
        Format = probe.Format;
        return probe.Texture != 0;
    }

    public readonly ref struct Lease(nint texture, nint rtv, uint format)
    {
        public readonly nint Texture = texture;
        public readonly nint Rtv = rtv;
        public readonly uint Format = format;

        public void Dispose()
        {
            D3DCompiler.Release(Rtv);
            D3DCompiler.Release(Texture);
        }
    }

    public readonly Lease Open()
    {
        if (chain == 0)
            return default;
        var iid = TextureId;
        nint texture = 0, device = 0;
        try
        {
            int hr = ((delegate* unmanaged<nint, uint, Guid*, nint*, int>)(*(void***)chain)[9])(chain, 0, &iid, &texture);
            if (hr < 0 || texture == 0 || texture != expected)
                return default;
            var desc = D3D11.GetDesc(texture);
            if (desc.Width < width || desc.Height < height || desc.SampleCount != 1
                || (Format != 0 && desc.Format != Format))
                return default;
            // FSR copies into the texture without binding it for drawing.
            if (copyOnly)
            {
                var copy = new Lease(texture, 0, desc.Format);
                texture = 0;
                return copy;
            }
            ((delegate* unmanaged<nint, nint*, void>)(*(void***)texture)[3])(texture, &device); // GetDevice
            if (device == 0)
                return default;
            var view = D3D11.CreateRenderTargetView(device, texture, desc.Format, out _);
            if (view == 0)
                return default;
            var lease = new Lease(texture, view, desc.Format);
            texture = 0;
            return lease;
        }
        finally
        {
            D3DCompiler.Release(device);
            D3DCompiler.Release(texture);
        }
    }
}
