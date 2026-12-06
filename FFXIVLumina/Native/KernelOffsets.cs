namespace FFXIVLumina.Native;

/// <summary>
/// Offsets from reverse engineering the renderer (game build 2026.10.06), for fields FFXIVClientStructs does not expose
/// or marks as unfinished. /lumina dump confirms them on the installed build; every reader checks what it can before
/// trusting them.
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
    public const int IcD3DContext = 0x17B8;
}
