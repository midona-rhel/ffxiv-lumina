using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Native;

namespace FFXIVLumina.Core;

/// <summary>The main camera used to record this view, including the game's previous-frame transforms.</summary>
internal sealed class FrameCamera
{
    public CameraMatrix View { get; private set; }
    public CameraMatrix Projection { get; private set; }
    public CameraMatrix PreviousView { get; private set; }
    public CameraMatrix PreviousProjection { get; private set; }
    public float AspectRatio { get; private set; }

    private CameraMatrix? inverseProjection;
    public CameraMatrix InverseProjection => inverseProjection ??= CameraMatrix.InverseOrIdentity(Projection);

    internal unsafe bool Capture()
    {
        var manager = Manager.Instance();
        var camera = manager == null ? null : manager->MainCamera;
        if (camera == null || camera->IsOrtho)
            return false;

        View = CameraMatrix.Read((byte*)&camera->ViewMatrix, affine: true);
        Projection = CameraMatrix.Read((byte*)&camera->ProjectionMatrix2);
        PreviousView = CameraMatrix.Read((byte*)camera + KernelOffsets.Camera.PreviousView, affine: true);
        PreviousProjection = CameraMatrix.Read((byte*)camera + KernelOffsets.Camera.PreviousProjection);
        AspectRatio = camera->AspectRatio;
        inverseProjection = null;
        return true;
    }
}
