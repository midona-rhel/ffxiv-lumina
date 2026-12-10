using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Native;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;

namespace FFXIVLumina.Core;

/// <summary>Typed accessors for FFXIV's shared render targets, keeping raw RTM offset reads in Core.</summary>
internal readonly unsafe struct FrameTargets(RenderTargetManager* manager)
{
    public static FrameTargets Current => new(RenderTargetManager.Instance());

    public bool Ready => manager != null;

    private KernelTexture* At(int offset) => manager == null ? null : *(KernelTexture**)((byte*)manager + offset);

    public KernelTexture* G0 => At(KernelOffsets.RenderTargets.G0);
    public KernelTexture* G1 => At(KernelOffsets.RenderTargets.G1);
    public KernelTexture* G2 => At(KernelOffsets.RenderTargets.G2);
    public KernelTexture* G3 => At(KernelOffsets.RenderTargets.G3);
    public KernelTexture* G4 => At(KernelOffsets.RenderTargets.G4);
    public KernelTexture* EdgeG0 => At(KernelOffsets.RenderTargets.EdgeG0);
    public KernelTexture* EdgeG1 => At(KernelOffsets.RenderTargets.EdgeG1);
    public KernelTexture* EdgeG2 => At(KernelOffsets.RenderTargets.EdgeG2);
    public KernelTexture* EdgeG4 => At(KernelOffsets.RenderTargets.EdgeG4);
    public KernelTexture* EdgeDiffuse => At(KernelOffsets.RenderTargets.EdgeDiffuse);
    public KernelTexture* EdgeViewPosition => At(KernelOffsets.RenderTargets.EdgeViewPosition);
    public KernelTexture* SunMask => At(KernelOffsets.RenderTargets.SunMask);
    public KernelTexture* Diffuse => At(KernelOffsets.RenderTargets.Diffuse);
    public KernelTexture* SceneColor => At(KernelOffsets.RenderTargets.SceneColor);
    public KernelTexture* DepthCopy => At(KernelOffsets.RenderTargets.DepthCopy);
    public KernelTexture* DepthStencil => manager == null ? null : manager->DepthStencil;
    public KernelTexture* ViewPosition => manager == null ? null : manager->ViewPosition;
    public KernelTexture* WaterSunMask => At(KernelOffsets.RenderTargets.WaterSunMask);
    public KernelTexture* TransparentDepth => At(KernelOffsets.RenderTargets.TransparentDepth);
    public KernelTexture* ShadowAtlas => At(KernelOffsets.RenderTargets.ShadowAtlas);
    public KernelTexture* SpecialShadow => At(KernelOffsets.RenderTargets.SpecialShadow);
    public KernelTexture* CloudShadow => At(KernelOffsets.RenderTargets.CloudShadow);
    public KernelTexture* ToneMapped => At(KernelOffsets.RenderTargets.ToneMapped);
    public KernelTexture* StageB => At(KernelOffsets.RenderTargets.StageB);
    public KernelTexture* StageC => At(KernelOffsets.RenderTargets.StageC);
    public KernelTexture* StageD => At(KernelOffsets.RenderTargets.StageD);
    public KernelTexture* StageDOrSceneColor => StageD != null ? StageD : SceneColor;
    public KernelTexture* UiComposite => At(KernelOffsets.RenderTargets.UiComposite);
    public KernelTexture* UpscaleInput => At(KernelOffsets.RenderTargets.UpscaleInput);
    public KernelTexture* RoofMask => At(KernelOffsets.RenderTargets.RoofMask);
    public KernelTexture* AmbientOcclusion => At(KernelOffsets.RenderTargets.AmbientOcclusion);
    public KernelTexture* GlareSourceA => At(KernelOffsets.RenderTargets.GlareSourceA);
    public KernelTexture* GlareSourceB => At(KernelOffsets.RenderTargets.GlareSourceB);
    public KernelTexture* Velocity => manager == null ? null : manager->Velocity;
}
