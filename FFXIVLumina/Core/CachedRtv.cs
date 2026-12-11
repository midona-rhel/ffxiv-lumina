using FFXIVLumina.Native;

namespace FFXIVLumina.Core;

/// <summary>Caches an owned 2D RTV for a game texture, retiring and recreating it if the texture or format changes.</summary>
internal struct CachedRtv
{
    private nint rtv, texture;
    private uint format;

    public nint View => rtv;

    public bool Ensure(Feature owner, nint targetTexture, uint targetFormat) =>
        Ensure(owner.Host, targetTexture, targetFormat);

    public bool Ensure(FeatureManager host, nint targetTexture, uint targetFormat)
    {
        if (targetTexture == 0)
            return false;
        if (rtv != 0 && targetTexture == texture && targetFormat == format)
            return true;
        Retire(host);
        var created = D3D11.CreateRenderTargetView(Gpu.Device(), targetTexture, targetFormat, out _);
        if (created == 0)
            return false;
        rtv = created;
        texture = targetTexture;
        format = targetFormat;
        return true;
    }

    public void Retire(Feature owner) => Retire(owner.Host);

    public void Retire(FeatureManager host)
    {
        host.Retirement.AddObject(rtv, host.Frame);
        rtv = texture = 0;
        format = 0;
    }
}
