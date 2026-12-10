using System.Numerics;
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
    public Matrix4x4 ViewMatrix { get; private set; }
    public Matrix4x4 ProjectionMatrix { get; private set; }
    public Vector3 Position { get; private set; }
    public float AspectRatio { get; private set; }

    private CameraMatrix? inverseProjection;
    public CameraMatrix InverseProjection => inverseProjection ??= CameraMatrix.InverseOrIdentity(Projection);

    public static unsafe bool TryReadPosition(out Vector3 position)
    {
        var manager = Manager.Instance();
        var camera = manager == null ? null : manager->MainCamera;
        if (camera == null || camera->IsOrtho)
        {
            position = default;
            return false;
        }
        position = PositionFromView(*(Matrix4x4*)&camera->ViewMatrix);
        return true;
    }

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
        var view = *(Matrix4x4*)&camera->ViewMatrix;
        view.M14 = view.M24 = view.M34 = 0;
        view.M44 = 1;
        ViewMatrix = view;
        ProjectionMatrix = *(Matrix4x4*)&camera->ProjectionMatrix2;
        Position = PositionFromView(view);
        AspectRatio = camera->AspectRatio;
        inverseProjection = null;
        return true;
    }

    private static Vector3 PositionFromView(in Matrix4x4 view)
    {
        var t = new Vector3(view.M41, view.M42, view.M43);
        return -new Vector3(Vector3.Dot(t, new Vector3(view.M11, view.M12, view.M13)),
                            Vector3.Dot(t, new Vector3(view.M21, view.M22, view.M23)),
                            Vector3.Dot(t, new Vector3(view.M31, view.M32, view.M33)));
    }
}
