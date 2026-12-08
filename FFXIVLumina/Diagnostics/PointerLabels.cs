using System.Collections.Generic;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVClientStructs.FFXIV.Client.System.Resource;
using FFXIVClientStructs.FFXIV.Client.System.Resource.Handle;
using FFXIVLumina.Native;

namespace FFXIVLumina.Diagnostics;

/// <summary>
/// Names for pointers found in commands. Everything here is compare-only: command fields are matched against known
/// objects, never dereferenced on a guess.
/// </summary>
internal sealed unsafe class PointerLabels
{
    private readonly Dictionary<nint, string> shaders = new();
    private readonly Dictionary<nint, string> targets = new();

    public int ShaderCount => shaders.Count;
    public int TargetCount => targets.Count;
    public List<string> Packages { get; } = new();

    public static PointerLabels Build()
    {
        var labels = new PointerLabels();
        labels.IndexResidentPackages();
        labels.IndexShaderCode();
        labels.IndexWaterRenderer();
        labels.IndexTargets();
        return labels;
    }

    public string Shader(nint p) => p == 0 ? "-" : shaders.TryGetValue(p, out var s) ? s : $"?{p:X}";
    public bool TryShader(nint p, out string name) => shaders.TryGetValue(p, out name!);
    public string Target(nint p) => p == 0 ? "-" : targets.TryGetValue(p, out var s) ? s : $"?{p:X}";

    /// <summary>The 60 packages ShaderManager keeps resident (Manager+0x10908); water and river are #15/#16.</summary>
    private void IndexResidentPackages()
    {
        var manager = Manager.Instance();
        if (manager == null)
            return;
        var handles = manager->ShaderManager.ShaderPackageResourceHandles;
        for (var i = 0; i < handles.Length; i++)
        {
            var handle = handles[i].Value;
            if (handle == null || handle->ShaderPackage == null)
                continue;
            var path = handle->FileName.ToString();
            var name = path[(path.LastIndexOf('/') + 1)..].Replace(".shpk", "");
            Packages.Add($"#{i} {name}");
            var pkg = handle->ShaderPackage;
            AddVector((nint*)pkg->VertexShaders.Vector.First, (nint*)pkg->VertexShaders.Vector.Last, name, "vs");
            AddVector((nint*)pkg->PixelShaders.Vector.First, (nint*)pkg->PixelShaders.Vector.Last, name, "ps");
            AddVector((nint*)pkg->HullShaders.Vector.First, (nint*)pkg->HullShaders.Vector.Last, name, "hs");
            AddVector((nint*)pkg->DomainShaders.Vector.First, (nint*)pkg->DomainShaders.Vector.Last, name, "ds");
            AddVector((nint*)pkg->GeometryShaders.Vector.First, (nint*)pkg->GeometryShaders.Vector.Last, name, "gs");
        }
    }

    public int ShaderCodeCount { get; private set; }

    /// <summary>Kernel shader of each loaded .shcd → its full game path.</summary>
    public Dictionary<nint, string> ShaderCodePaths { get; } = new();

    /// <summary>
    /// Every loaded .shcd (post effects, water reflection/tessellation, copies…): the shader category of the resource
    /// graph; ShaderCodeResourceHandle+0xB0 is the Kernel shader that draw commands reference.
    /// </summary>
    private void IndexShaderCode()
    {
        var rm = ResourceManager.Instance();
        if (rm == null || rm->ResourceGraph == null)
            return;
        ref var container = ref rm->ResourceGraph->GetContainer(ResourceCategory.Shader);
        foreach (var categoryMap in container.CategoryMaps)
        {
            if (categoryMap.Value == null)
                continue;
            foreach (var typeEntry in *categoryMap.Value)
            {
                if (typeEntry.Item2.Value == null)
                    continue;
                foreach (var handleEntry in *typeEntry.Item2.Value)
                {
                    var handle = handleEntry.Item2.Value;
                    if (handle == null)
                        continue;
                    var path = handle->FileName.ToString();
                    if (!path.EndsWith(".shcd"))
                        continue;
                    var shader = ((ShaderCodeResourceHandle*)handle)->Shader;
                    if (shader == null)
                        continue;
                    ShaderCodePaths.TryAdd((nint)shader, path);
                    if (shaders.TryAdd((nint)shader, path[(path.LastIndexOf('/') + 1)..]))
                        ShaderCodeCount++;
                }
            }
        }
    }

    private void AddVector(nint* begin, nint* end, string package, string kind)
    {
        if (begin == null || end < begin || end - begin > 100_000)
            return;
        for (var i = 0; begin + i < end; i++)
            if (begin[i] != 0)
                shaders.TryAdd(begin[i], $"{package}/{kind}{i}");
    }

    private void IndexWaterRenderer()
    {
        var manager = Manager.Instance();
        if (manager == null)
            return;
        var water = (byte*)&manager->WaterRenderer;
        foreach (var (offset, name) in new[] { (KernelOffsets.WaterHs, "WaterHS"), (KernelOffsets.WaterDs, "WaterDS"),
                     (KernelOffsets.RiverHs, "RiverHS"), (KernelOffsets.RiverDs, "RiverDS") })
        {
            var p = *(nint*)(water + offset);
            if (p != 0)
                shaders.TryAdd(p, $"Water+0x{offset:X}({name})");
        }
    }

    /// <summary>Every pointer-sized field of RenderTargetManager and the swap chain's buffers.</summary>
    private void IndexTargets()
    {
        var rtm = (byte*)RenderTargetManager.Instance();
        if (rtm != null)
            for (var off = 0x8; off + 8 <= sizeof(RenderTargetManager); off += 8)
            {
                var p = *(nint*)(rtm + off);
                if (p != 0)
                    targets.TryAdd(p, $"RTM+0x{off:X}");
            }
        var device = Device.Instance();
        if (device != null && device->SwapChain != null)
        {
            targets.TryAdd((nint)device->SwapChain->BackBuffer, "SwapChain.BackBuffer");
            targets.TryAdd((nint)device->SwapChain->DepthStencil, "SwapChain.DepthStencil");
        }
    }
}
