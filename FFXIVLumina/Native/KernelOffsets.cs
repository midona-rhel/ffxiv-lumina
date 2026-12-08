namespace FFXIVLumina.Native;

/// <summary>
/// Native renderer layouts and signatures used by Lumina. Prefer typed fields where the game bindings expose them.
/// </summary>
internal static class KernelOffsets
{
    // Kernel::DeviceDX11
    public const int DeviceRenderState = 0x88;          // 0 init, 1 normal, 2 inside resize callbacks
    public const int DeviceSortedArrays = 0xD8;         // + (half * ViewCount + view) * 8 → {u32 key, u32 pad, cmd*}[]
    public const int DeviceSortedCounts = 0x648;        // + (half * ViewCount + view) * 4
    public const int DeviceSortedHalf = 0x900;          // half written by the last PostTick (flipped after writing)
    public const int DevicePublishedArrays = 0x908;     // what the render thread receives
    public const int DevicePublishedCount = 0x910;
    public const int ViewCount = 0x57;
    public const int MainView = 0x1E;

    // Command payloads (ExecuteCommands). Draw state block: +0x10 for Draw, +0x20 for DrawIndexed(Instanced).
    public const int DrawStateVs = 0x20;
    public const int DrawStatePs = 0x28;
    public const int DrawStateGsBlock = 0x80;
    public const int DrawStateHsDsBlock = 0x88;
    public const int DrawState = 0x10;
    public const int DrawIndexedState = 0x20;
    // PS constant-buffer snapshot list in the state block: one 16-byte {u64 src, u32 sizeVec4, u32 nameId} per entry of
    // the pixel shader's CB descriptor list.
    public const int DrawStatePsConstants = 0x70;
    // the vertex shader's CB snapshot list, same entry layout (weather.shpk vs0's g_GeometryParam read there, its ids
    // checked against the shader's descriptors as for the PS)
    public const int DrawStateVsConstants = 0x60;
    // PS resource list in the state block: one 24-byte {u64 view, Kernel::Texture*, u32 packed sampler} per entry of the
    // pixel shader's resource descriptor list (filled by 0x14023CB80 from Ctx+0x1140 + id*0x18; the VS's lists are at
    // +0x60/+0x68, and +0x58 is where the state's variable part starts).
    public const int DrawStatePsResources = 0x78;
    public const int ResourceEntrySize = 0x18;
    public const int ResourceEntryTexture = 0x08;

    // Kernel shader (CS PixelShader): CB descriptor list {u16 slot, u16 sizeVec4, u32 nameId} and its count, then the
    // resource (texture + sampler) descriptor list {u32 ?, u32 nameId} and its count (u32s; 0x14023CB80).
    public const int ShaderConstantBuffers = 0x28;
    public const int ShaderConstantBufferCount = 0x40;
    public const int ShaderResources = 0x30;
    public const int ShaderResourceCount = 0x44;
    // Kernel::PixelShader (CS): size of the DXBC it was created from, and the ID3D11PixelShader the render thread binds.
    public const int PixelShaderDxbcSize = 0x58;
    public const int PixelShaderDirectXObject = 0x60;

    // Kernel::ShaderPackage: CVector {vtbl, begin +8, end +0x10} of shader pointers per kind.
    public const int PackageVs = 0x10;
    public const int PackagePs = 0x30;
    public const int PackageHs = 0x50;
    public const int PackageDs = 0x70;
    public const int PackageGs = 0x90;

    // Render::Manager embedded WaterRenderer (+0x2E390): WaterHS/DS and RiverHS/DS pointers (role of the field unverified).
    public const int ManagerWaterRenderer = 0x2E390;
    public const int WaterHs = 0x4D8;
    public const int WaterDs = 0x4E0;
    public const int RiverHs = 0x4E8;
    public const int RiverDs = 0x4F0;

    // ImmediateContextDX11 (FFXIVClientStructs agrees for +0x28/+0x50/+0x17B8).
    public const int IcRenderTargets = 0x28;            // 5 × Kernel::Texture*
    public const int IcDepthStencil = 0x50;
    public const int IcReverseDepth = 0x17B2;
    public const int IcD3DContext = 0x17B8;

    public static class RenderTargets
    {
        public const int G0 = 0x20, G1 = 0x28, G2 = 0x30, G3 = 0x38, G4 = 0x40;
        public const int SunMask = 0x48, Diffuse = 0x58, SceneColor = 0x68;
        public const int Depth = 0x70, DepthCopy = 0x88, WaterSunMask = 0xC0;
        public const int EdgeG0 = 0x98, EdgeG1 = 0xA0, EdgeG2 = 0xA8, EdgeG4 = 0xB8, EdgeDiffuse = 0xD0;
        public const int ViewPosition = 0x110, EdgeViewPosition = 0x118, ShadowAtlas = 0x128, SpecialShadow = 0x138;
        public const int RoofMask = 0x140;
        public const int CloudShadow = 0x250, RenderSize = 0x428, StageC = 0x4D0, StageD = 0x4D8;
        public const int AmbientOcclusion = 0x5F0, Velocity = 0x650;
        public const int CurrentHeight = 0x700;
    }

    public static class Texture
    {
        public const int Format = 0x58, Resource = 0x68, Srv = 0x70, Rtvs = 0x80;
        public const uint Bgra8 = 0x1450, Rg16Float = 0x2250, R11G11B10Float = 0x2350, Rgba16Float = 0x2460, D24S8 = 0x8250;
        public const uint ColorTargetFlags = 0x100008, DepthTargetFlags = 0x200008;
    }

    public static class Camera
    {
        public const int View = 0x10, Projection = 0x50, Origin = 0x90;
        public const int PreviousView = 0xA0, PreviousProjection = 0xE0;
        public const int ReferenceView = 0x1E0, ReferenceSubView = 0x1E4, OrthoHeight = 0x1FC, Jitter = 0x206;
    }

    public static class Views
    {
        public const int First = 0x08, Stride = 0x190, Flags = 0x08;
        public const int FirstSubView = 0x10, SubViewStride = 0x18, SubViewFlags = 0x08, SubViewCamera = 0x10;
        public const int MainSubViewCameras = First + MainView * Stride + FirstSubView + SubViewCamera;
        public const int MainRoofCamera = MainSubViewCameras + Roof * SubViewStride;
        public const int MainRoofFlags = MainRoofCamera - SubViewCamera + SubViewFlags;
        public const int MainCamera = 0x3028;
        public const int Scenery = 12, Roof = 5, ContextSubViewLock = 0x2F70;
        public const uint Enabled = 1, IncludeInCulling = 2, StaticObjects = 1;
        public const int MaskTableLength = 0x20;
        public const int CaptureCount = 3, GBufferTargets = 5;
        public const uint DefaultCaptureMask = 7;
        public static System.ReadOnlySpan<uint> CaptureIds => [0x18, 0x1B, 0x1D];
    }

    public static class ClearCommand
    {
        public const int Size = 0x38, Flags = 0x04, Depth = 0x18, StencilMask = 0x1D;
        public const uint AllBuffers = 7;
    }

    public static class Culling
    {
        public const int ObjectCategories = 7 * 0x50;
        public const int RefineTableDisplacement = 0x17, RefineTableInstructionEnd = 0x1B;
        public const int ObjectCount = 0xA000, ObjectStride = 0x10, ObjectType = 0x02, ObjectOwner = 0x08;
        public const int LightObjectType = 5;
    }

    public static class Environment
    {
        public const int State = 0x58, Scene = 0x08, SunDirection = 0x4F0, SunColor = 0x500, SunLight = 0x8A0;
        public const int Rain = 0x170, Wind = 0x1D8;
        public const int CurrentRain = State + Rain;
        public const int ReflectionArray = 0x8D0, ReflectionPending = 0x8EC;
        public const int DofOverrideOwner = 0x453;
        public const int LightColor = 0x28, LightSunlight = 0x20;
        public const int RainShown = 0x26, RainTexture = 0x30;
    }

    public static class RendererUtility
    {
        public const int ExposureScale = 0x8DD8;
    }

    public const int PostEffectFlags = 0x4470;
    public const int SpecialShadowCameras = 0x268, SpecialShadowViewportScale = 0x298;
    public const int DlssRequestedPreset = 0x24, GameConfigFsrSharpness = 0x5C;

    public static class Signatures
    {
        public const string CaptureSceneColor =
            "48 89 5C 24 08 57 48 83 EC 20 65 48 8B 04 25 58 00 00 00 0F B6 DA 8B 0D ?? ?? ?? ?? 48 8B 3C C8 B8 C4 03 02 00 80 3C 38 00 75 05 E8 ?? ?? ?? ?? BA 38 02 00";
        public const string CaptureCallbackDispatch =
            "48 89 5C 24 10 48 89 74 24 18 48 89 7C 24 20 55 41 54 41 55 41 56 41 57 48 8D AC 24 90 40 FC FF";
        public const string SubmitFogPlate = "41 F7 C0 00 00 00 03 0F 84 ?? ?? ?? ?? 41 54 48";
        public const string SubmitLightShaft = "4C 8B DC 55 53 56 57 41 54 49 8D 6B B1 48 81 EC D0 00 00 00 45 0F 29 43 A8";
        public const string CreateCamera = "40 53 48 83 EC 20 48 8B 05 ?? ?? ?? ?? BA 90 02";
        public const string SetCameraMatrices =
            "48 89 5C 24 10 57 48 81 EC E0 00 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 84 24 D0 00 00 00 0F";
        public const string SetDepthStencilState =
            "48 83 EC 28 80 B9 B2 17 00 00 00 74 ?? 45 33 D2 44 8B CA 41 83 E1 14";
        public const string ViewMaskTable =
            "41 BE 01 00 00 00 4C 8D 05 ?? ?? ?? ?? 66 66 0F 1F 84 00 00 00 00 00 8D 5D 18 B8 03 99 14 2F";
        public const int ViewMaskDisplacement = 9, ViewMaskInstructionEnd = 13;
        public const string RendererUtility = "48 8B 05 ?? ?? ?? ?? F3 0F 11 44 24 44 F3 0F 10 80 D4 8D 00 00";
        public const string ShadowManager = "48 8B 05 ?? ?? ?? ?? 48 85 C0 74 04 C6 40 60";
        public const string CullingRefineTable = "8D 41 EC 83 F8 2B 76 ?? 4C 8D 1D ?? ?? ?? ?? 83 F9 54 7C ?? 4C 8D 1D ?? ?? ?? ??";
        public const string RefineScenery = "48 89 5C 24 18 57 41 56 41 57 48 83 EC 20 0F B6 81 88 00 00 00 4D 8B F9 24 41 4D 8B F0";
    }
}
