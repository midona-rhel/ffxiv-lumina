using FFXIVLumina.Native;

namespace FFXIVLumina.Core;

/// <summary>Caches an owned 2D RTV for a game texture, retiring and recreating it if the texture or format changes.</summary>
internal struct CachedRtv
{
    private nint rtv, texture;
    private uint format;

    public nint View => rtv;

    public bool Ensure(Feature owner, nint targetTexture, uint targetFormat)
    {
        if (targetTexture == 0)
            return false;
        if (rtv != 0 && targetTexture == texture && targetFormat == format)
            return true;
        Retire(owner);
        var created = D3D11.CreateRenderTargetView(Gpu.Device(), targetTexture, targetFormat, out _);
        if (created == 0)
            return false;
        rtv = created;
        texture = targetTexture;
        format = targetFormat;
        return true;
    }

    public void Retire(Feature owner)
    {
        owner.RetireObject(rtv);
        rtv = texture = 0;
        format = 0;
    }
}
