using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Native;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;

namespace FFXIVLumina.Core;

/// <summary>Typed accessors for FFXIV's shared render targets, keeping raw RTM offset reads in Core.</summary>
/// <remarks>Main thread. Each target comes held for this frame (<see cref="GameTextures"/>): its pointers may go into
/// a callback argument and stay valid there even if the game remakes the target before the callback runs.</remarks>
internal readonly unsafe struct FrameTargets(RenderTargetManager* manager)
{
    public static FrameTargets Current => new(RenderTargetManager.Instance());

    public bool Ready => manager != null;

    private HeldTexture* At(int offset) => manager == null ? null : GameTextures.Hold(*(KernelTexture**)((byte*)manager + offset));

    public HeldTexture* G0 => At(KernelOffsets.RenderTargets.G0);
    public HeldTexture* G1 => At(KernelOffsets.RenderTargets.G1);
    public HeldTexture* G2 => At(KernelOffsets.RenderTargets.G2);
    public HeldTexture* G3 => At(KernelOffsets.RenderTargets.G3);
    public HeldTexture* G4 => At(KernelOffsets.RenderTargets.G4);
    public HeldTexture* EdgeG0 => At(KernelOffsets.RenderTargets.EdgeG0);
    public HeldTexture* EdgeG1 => At(KernelOffsets.RenderTargets.EdgeG1);
    public HeldTexture* EdgeG2 => At(KernelOffsets.RenderTargets.EdgeG2);
    public HeldTexture* EdgeG4 => At(KernelOffsets.RenderTargets.EdgeG4);
    public HeldTexture* EdgeDiffuse => At(KernelOffsets.RenderTargets.EdgeDiffuse);
    public HeldTexture* EdgeViewPosition => At(KernelOffsets.RenderTargets.EdgeViewPosition);
    public HeldTexture* SunMask => At(KernelOffsets.RenderTargets.SunMask);
    public HeldTexture* Diffuse => At(KernelOffsets.RenderTargets.Diffuse);
    public HeldTexture* SceneColor => At(KernelOffsets.RenderTargets.SceneColor);
    public HeldTexture* DepthCopy => At(KernelOffsets.RenderTargets.DepthCopy);
    public HeldTexture* DepthStencil => manager == null ? null : GameTextures.Hold(manager->DepthStencil);
    public HeldTexture* ViewPosition => manager == null ? null : GameTextures.Hold(manager->ViewPosition);
    public HeldTexture* WaterSunMask => At(KernelOffsets.RenderTargets.WaterSunMask);
    public HeldTexture* TransparentDepth => At(KernelOffsets.RenderTargets.TransparentDepth);
    public HeldTexture* ShadowAtlas => At(KernelOffsets.RenderTargets.ShadowAtlas);
    public HeldTexture* SpecialShadow => At(KernelOffsets.RenderTargets.SpecialShadow);
    public HeldTexture* CloudShadow => At(KernelOffsets.RenderTargets.CloudShadow);
    public HeldTexture* ToneMapped => At(KernelOffsets.RenderTargets.ToneMapped);
    public HeldTexture* StageB => At(KernelOffsets.RenderTargets.StageB);
    public HeldTexture* StageC => At(KernelOffsets.RenderTargets.StageC);
    public HeldTexture* StageD => At(KernelOffsets.RenderTargets.StageD);
    public HeldTexture* StageDOrSceneColor => StageD != null ? StageD : SceneColor;
    public HeldTexture* UiComposite => At(KernelOffsets.RenderTargets.UiComposite);
    public HeldTexture* UpscaleInput => At(KernelOffsets.RenderTargets.UpscaleInput);
    public HeldTexture* RoofMask => At(KernelOffsets.RenderTargets.RoofMask);
    public HeldTexture* AmbientOcclusion => At(KernelOffsets.RenderTargets.AmbientOcclusion);
    public HeldTexture* GlareSourceA => At(KernelOffsets.RenderTargets.GlareSourceA);
    public HeldTexture* GlareSourceB => At(KernelOffsets.RenderTargets.GlareSourceB);
    public HeldTexture* Velocity => manager == null ? null : GameTextures.Hold(manager->Velocity);
}
