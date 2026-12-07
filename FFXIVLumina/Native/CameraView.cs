using System.Numerics;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;

namespace FFXIVLumina.Native;

internal static unsafe class CameraView
{
    public static Vector3? WorldPosition()
    {
        var manager = Manager.Instance();
        var camera = manager == null ? null : manager->MainCamera;
        if (camera == null)
            return null;

        // The game stores an affine view matrix. Use its rotation and translation to recover the camera position.
        var view = *(Matrix4x4*)&camera->ViewMatrix;
        var translation = view.Translation;
        return -new Vector3(
            Vector3.Dot(translation, new Vector3(view.M11, view.M12, view.M13)),
            Vector3.Dot(translation, new Vector3(view.M21, view.M22, view.M23)),
            Vector3.Dot(translation, new Vector3(view.M31, view.M32, view.M33)));
    }
}
