namespace FFXIVLumina.Native;

/// <summary>
/// Reverse-engineered renderer offsets (game build 2026.10.06) for fields FFXIVClientStructs lacks or marks unfinished.
/// </summary>
/// <remarks>
/// - Where ClientStructs has the field, use it instead.
/// - /lumina dump confirms them on the installed build.
/// - Every reader checks what it can before trusting them.
/// </remarks>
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
    public const int WeatherView = 0x56;                // the view weather.shpk (rain) draws in

    // Command payloads (ExecuteCommands). Draw state block: +0x10 for Draw, +0x20 for DrawIndexed(Instanced).
    public const int DrawStateVs = 0x20;
    public const int DrawStatePs = 0x28;
    public const int DrawStateGsBlock = 0x80;
    // HS/DS block (0x14022D8A0 binds it when non-null; Draw/DrawIndexed then use topology table[cmd+4 + 8], 0x142150B80:
    // a triangle list becomes a 3-control-point patch list): {HS kernel, DS kernel, HS CB list, DS CB list,
    // HS resource list, DS resource list}, the lists laid out as the PS's (+0x70, +0x78) for the shader's descriptors.
    public const int DrawStateHsDsBlock = 0x88;
    public const int HsDsBlockSize = 0x30;
    public const int DrawStateIndexBuffer = 0x30;       // Kernel index buffer (IASetIndexBuffer)
    // vertex declaration, vertex buffer count and array (0x14022BFC0 sets them with the VS's input layout), VS resources
    public const int DrawStateVertexDeclaration = 0x38;
    public const int DrawStateVertexBufferCount = 0x50;
    public const int DrawStateVertexBuffers = 0x58;
    public const int DrawStateVsResources = 0x68;
    // DrawIndexed(Instanced) command: base vertex, start index, index count (per instance)
    public const int DrawIndexedBaseVertex = 0x08;
    public const int DrawIndexedStart = 0x14;
    public const int DrawIndexedCount = 0x18;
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
    // of the resources, the last this many are textures (SRV only) and the ones before them samplers only (0: every
    // entry both); then the mask of the slots they use (slots bound before and not in it are cleared). Byte 0 of a CB
    // or resource descriptor is its slot, the u32 at +4 an engine-wide name index. (0x14022F370, 0x14022EF70)
    public const int ShaderTextureCount = 0x48;
    public const int ShaderResourceSlotMask = 0x50;
    // Kernel::PixelShader (CS): size of the DXBC it was created from, and the ID3D11PixelShader the render thread binds.
    public const int PixelShaderDxbcSize = 0x58;
    public const int PixelShaderDirectXObject = 0x60;

    // Render::Manager.WaterRenderer: WaterHS/DS and RiverHS/DS pointers (role of the field unverified).
    public const int WaterHs = 0x4D8;
    public const int WaterDs = 0x4E0;
    public const int RiverHs = 0x4E8;
    public const int RiverDs = 0x4F0;

    // ImmediateContext: 5 × Kernel::Texture* bound as render targets (ClientStructs keeps this array internal)
    public const int IcRenderTargets = 0x28;
    // ImmediateContext: byte flag, 1 while reverse depth (greater-equal) is active
    public const int IcReverseDepth = 0x17B2;

    public static class RenderTargets
    {
        public const int G0 = 0x20, G1 = 0x28, G2 = 0x30, G3 = 0x38, G4 = 0x40;
        public const int SunMask = 0x48, Diffuse = 0x58, SceneColor = 0x68;
        public const int DepthCopy = 0x88, WaterSunMask = 0xC0;
        public const int EdgeG0 = 0x98, EdgeG1 = 0xA0, EdgeG2 = 0xA8, EdgeG4 = 0xB8, EdgeDiffuse = 0xD0;
        public const int EdgeViewPosition = 0x118, ShadowAtlas = 0x128, SpecialShadow = 0x138;
        public const int CloudShadow = 0x250;   // the cloud-shadow map, 256² B8G8R8A8
        // stage D's tone-mapped image at render size (after FXAA if on); the game's FSR 1 writes its result back over it
        public const int ToneMapped = 0x258;
        public const int TransparentDepth = 0xE8, StageB = 0x4C8, StageC = 0x4D0, StageD = 0x4D8;
        public const int UiComposite = 0x4E0, UpscaleInput = 0x690;
        public const int CurrentHeight = 0x700; // 16-bit, kept equal to RenderHeight (+0x702) by the resize callbacks
        public const int VelocityScalePrev = 0x728; // float2: previous frame's (Actual / Allocated) multiplied into RTM+0x650
        public const int RoofMask = 0x140;       // the roof pass's 256² mask (ClientStructs: Unk140)
        public const int GlareSourceA = 0x658, GlareSourceB = 0x660;
        public const int AmbientOcclusion = 0x5F0;   // the AO target, also the game's AO history (ClientStructs: Unk5F0)
    }

    // Render::Camera fields beyond ClientStructs
    public static class Camera
    {
        public const int PreUpdate = 0x202;
        public const int PreviousView = 0xA0, PreviousProjection = 0xE0;
        // Which earlier frame the camera builds on, and whether it jitters.
        // - ReferenceView, ReferenceSubView: whose history temporal anti-aliasing (TAA) and motion vectors reuse.
        // - Jitter: byte flag that turns projection jitter on.
        public const int ReferenceView = 0x1E0, ReferenceSubView = 0x1E4, Jitter = 0x206;
    }

    // Render::Manager view fields missing from ClientStructs, used by the capture views Lumina borrows.
    public static class Views
    {
        public const int Scenery = 12, Roof = 5;                 // subview indices of the scenery and roof passes
        public const uint Enabled = 1, IncludeInCulling = 2;     // View/SubView flag bits
        public const uint StaticObjects = 1;                     // mask table value that draws static objects only, no characters
        public const int MaskTableLength = 0x20;
        public const uint DefaultCaptureMask = 7;                // mask table value of the unused capture views
        public const int CaptureCount = 3, GBufferTargets = 5;
        public static System.ReadOnlySpan<uint> CaptureIds => [0x18, 0x1B, 0x1D];   // view slots the game never uses
    }

    // Kernel::Context subview lock, set while CharaView (a UI character preview) renders.
    // - Never record a view while it is set.
    public const int ContextSubViewLock = 0x2F70;

    // Kernel::Context's recorded commands, per view.
    // - At Context + view × ViewStride: First (first chunk), Write (write position), ChunkCount.
    // - A chunk is ChunkBytes long: EntriesPerChunk entries of EntrySize bytes ({u32 sort key, command*}), and at
    //   NextChunk the address of the next chunk.
    public static class ViewCommands
    {
        public const int ViewStride = 24, First = 0x18, Write = 0x20, ChunkCount = 0x2C;
        public const int ChunkBytes = 0x4000, EntriesPerChunk = 0x3FF, EntrySize = 16, NextChunk = 0x3FF0;
        public const int CopyDestination = 0x08, CopySource = 0x20;
    }

    public static class Culling
    {
        // The per-type category bytes, right after the seven refine tables T0..T6 of 10 slots each.
        public const int ObjectCategories = 7 * 0x50;
        // Where T0's 32-bit address offset sits in Signatures.CullingRefineTable, and where that instruction ends.
        public const int RefineTableDisplacement = 0x17, RefineTableInstructionEnd = 0x1B;
        // Layout of the culling table's 16-byte entries.
        // - The type byte sits at +0x02. Type 5 is a scene light.
        // - The owner pointer at +0x08 leads to the light data the game's lighting pass uses.
        public const int ObjectCount = 0xA000, ObjectStride = 0x10, ObjectType = 0x02, ObjectOwner = 0x08;
        public const int LightObjectType = 5;
    }

    public static class Environment
    {
        // EnvManager fields for the sun or moon: light direction, colour and light object.
        public const int SunDirection = 0x4F0, SunColor = 0x500, SunLight = 0x8A0;
        public const int DofOverrideOwner = 0x453;     // owner byte of the override block of effect 7
        public const int RainShown = 0x26;
        // Offsets inside EnvManager.EnvState for the rain block, the wind and the sun colour.
        public const int Rain = 0x170, Wind = 0x1D8, LightSunlight = 0x20;
        public const int RainTexture = 0x30;           // in the rain block
        public const int LightColor = 0x28;            // inside the light object SunLight points to
        public const int ReflectionPending = 0x8EC;    // EnvScene
    }

    // Scene::BgObject and its ModelResourceHandle, beyond ClientStructs
    public static class Scenery
    {
        public const int CullingEntry = 0x80;      // BgObject: its culling-table entry (type at +0x02)
        public const int CachedTransform = 0xB0;   // BgObject: set once the instance has moved
        public const int ModelMoved = 0x233;       // model: 1 when the model moves
        public const int ModelRadius = 0x294;      // model: what the near-camera update reads as a radius (not its size)
    }

    public static class RendererUtility
    {
        public const int ExposureScale = 0x8DD8;       // g_CommonParameter[3].x = k
    }

    public const int SpecialShadowCameras = 0x268, SpecialShadowViewportScale = 0x298;
    // Upscaling fields missing from ClientStructs (GraphicsConfig and Dlss)
    public const int GameConfigDirtyFlags = 0x08;      // GraphicsConfig: bit 0x02 | 0x08 marks an upscaler change
    public const int GameConfigDynamicStep = 0x47;     // GraphicsConfig: 0 disables dynamic +/- 9/18 px height stepping
    public const int GameConfigFsrSharpness = 0x5C;    // GraphicsConfig: RCAS sharpness in stops (0 = sharpest, default 0.25)
    public const int GameConfigFsrSharpen = 0x60;      // GraphicsConfig: byte flag enabling FSR sharpening
    public const int DlssRequestedPreset = 0x24;       // Dlss.Settings: NGX render preset immediately after Mode (+0x20)
    public const int DlssArgOwner = 0x38;              // DLSS evaluate callback arg: owning Dlss* pointer
    public const int DlssPresetImmediate = 7;          // byte offset of the preset immediate inside Signatures.DlssPreset
    public const int MaskTableDisplacement = 9, MaskTableInstructionEnd = 13;   // in Signatures.MaskTable

    public static class Signatures
    {
        // the render thread's frame: (renderer, the published main-view list {u32 key, u32 pad, cmd*}[], its count),
        // called by the render loop after the main thread's PostTick (0x1402348A0)
        public const string ExecuteFrame = "40 53 57 41 57 48 83 EC 30 48 8B 01 48 8B D9 48 89 6C 24 58";
        public const string RendererUtility = "48 8B 05 ?? ?? ?? ?? F3 0F 11 44 24 44 F3 0F 10 80 D4 8D 00 00";
        // mov rax, [ShadowManager]; test rax, rax; jz +4; mov byte [rax+0x60], … (the cascade "snap" flag)
        public const string ShadowManager = "48 8B 05 ?? ?? ?? ?? 48 85 C0 74 04 C6 40 60";
        // Manager::Render's refine dispatcher, which picks table T1 or T0 by view.
        // - Matches: lea eax,[rcx-14h]; cmp eax,2Bh; jbe; lea r11,[T1]; cmp ecx,54h; jl; lea r11,[T0]
        public const string CullingRefineTable = "8D 41 EC 83 F8 2B 76 ?? 4C 8D 1D ?? ?? ?? ?? 83 F9 54 7C ?? 4C 8D 1D ?? ?? ?? ??";
        // the BG refine itself (T0[1]): needs +0x88 & 0x41 first
        public const string RefineScenery = "48 89 5C 24 18 57 41 56 41 57 48 83 EC 20 0F B6 81 88 00 00 00 4D 8B F9 24 41 4D 8B F0";
        // Capture views (Features/EnvProbe/CaptureViews.cs)
        public const string SceneColour =
            "48 89 5C 24 08 57 48 83 EC 20 65 48 8B 04 25 58 00 00 00 0F B6 DA 8B 0D ?? ?? ?? ?? 48 8B 3C C8 B8 C4 03 02 00 80 3C 38 00 75 05 E8 ?? ?? ?? ?? BA 38 02 00";
        public const string CallbackDispatch =
            "48 89 5C 24 10 48 89 74 24 18 48 89 7C 24 20 55 41 54 41 55 41 56 41 57 48 8D AC 24 90 40 FC FF";
        public const string FogPlate = "41 F7 C0 00 00 00 03 0F 84 ?? ?? ?? ?? 41 54 48";
        public const string LightShaft = "4C 8B DC 55 53 56 57 41 54 49 8D 6B B1 48 81 EC D0 00 00 00 45 0F 29 43 A8";
        public const string CreateCamera = "40 53 48 83 EC 20 48 8B 05 ?? ?? ?? ?? BA 90 02";
        public const string SetMatrices =
            "48 89 5C 24 10 57 48 81 EC E0 00 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 84 24 D0 00 00 00 0F";
        // Manager::Render's view walk: `lea r8, [mask table]` at +6 (see MaskTableDisplacement)
        public const string MaskTable =
            "41 BE 01 00 00 00 4C 8D 05 ?? ?? ?? ?? 66 66 0F 1F 84 00 00 00 00 00 8D 5D 18 B8 03 99 14 2F";
        // Kernel SetDepthStencilState (Features/Skylighting/RoofDepthCapture.cs)
        public const string SetDepthStencilState =
            "48 83 EC 28 80 B9 B2 17 00 00 00 74 ?? 45 33 D2 44 8B CA 41 83 E1 14";
        // Dlss UpdateSettings: mov qword ptr [rdi+0C4h], <preset>; mov [rdi+0C0h], ebp
        public const string DlssPreset = "48 C7 87 C4 00 00 00 ?? 00 00 00 89 AF C0 00 00 00";
        // Dlss::CreateFeatureCallback: sets NGX params (flags at arg+0x14) and calls NVSDK_NGX_D3D11_CreateFeature
        public const string DlssCreateFeatureCb =
            "48 89 5C 24 10 48 89 74 24 18 48 89 7C 24 20 41 56 48 83 EC 20 48 8B 59 20 4C 8B F1 48 8B 05 ?? ?? ?? ?? 44 8B 01 48 8B BB 58 01 00 00";
        // Dlss::EvaluateCallback: resolves NGX_D3D11_EVALUATE_DLSS_EXT via call rel32 at +0x168
        public const string DlssEvaluateCb =
            "40 55 53 48 8D AC 24 58 FF FF FF 48 81 EC A8 01 00 00 48 8B 05 ?? ?? ?? ?? 48 8B D9 80 78 54 02";
        // Render::Camera::FillConstants (vtable slot 6): applies camera projection jitter into g_CameraParameter
        public const string FillCameraConstants =
            "40 55 57 48 8D AC 24 68 FE FF FF 48 81 EC 98 02 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 85 D0 00 00 00 48 8B 01 48 8B F9 48 89 9C 24 B8 02 00 00 FF 50 38";
    }
}
