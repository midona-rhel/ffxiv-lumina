using System;
using System.Numerics;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Native;

namespace FFXIVLumina.Core;

internal readonly record struct FrameGeometry(
    (uint Width, uint Height) RenderSize, (uint Width, uint Height) DisplaySize, Vector2 PreviousVelocityScale)
{
    internal static unsafe FrameGeometry Read()
    {
        var targets = RenderTargetManager.Instance();
        var device = Device.Instance();
        return new(targets == null ? default : (targets->Resolution_Width, targets->Resolution_Height),
            device == null ? default : (device->Width, device->Height),
            targets == null ? default : *(Vector2*)((byte*)targets + KernelOffsets.RenderTargets.VelocityScalePrev));
    }

    public unsafe (uint Width, uint Height) RenderSizeFor(HeldTexture* texture)
    {
        var (width, height) = RenderSize;
        if (width > 0 && height > 0 && width <= texture->AllocatedWidth && height <= texture->AllocatedHeight)
            return RenderSize;
        return (Math.Min(texture->ActualWidth, texture->AllocatedWidth),
                Math.Min(texture->ActualHeight, texture->AllocatedHeight));
    }

    public Vector2 VelocityUnscale => new(
        PreviousVelocityScale.X > 1e-4f ? 1f / PreviousVelocityScale.X : 1f,
        PreviousVelocityScale.Y > 1e-4f ? 1f / PreviousVelocityScale.Y : 1f);

    public (float X, float Y) VelocityInPixels(uint textureWidth, uint textureHeight) => (
        PreviousVelocityScale.X > 0 ? RenderSize.Width / PreviousVelocityScale.X : textureWidth,
        PreviousVelocityScale.Y > 0 ? RenderSize.Height / PreviousVelocityScale.Y : textureHeight);
}
