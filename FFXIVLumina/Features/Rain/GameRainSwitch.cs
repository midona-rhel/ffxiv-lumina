using System.Collections.Generic;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Native;

namespace FFXIVLumina.Features.Rain;

/// <summary>
/// Hides the game's own falling rain while ours draws: the pixel shaders of weather.shpk that the weather view (0x56,
/// WeatherRenderer, spliced at C/B/0xFFFFFF) draws with get a shader that discards
/// (Kernel::PixelShader +0x60 swapped, as the Fog feature does with Fog_GU). Only the variants seen drawn in view 0x56
/// while it rains are swapped; the draws stay (their vertex work remains, their pixels are dropped).
/// Only shaders of the weather.shpk that is loaded right now are touched. GameShaderSwap forgets the old ones when a
/// graphics setting change reloads it. Main thread only.
/// </summary>
internal sealed unsafe class GameRainSwitch(Feature owner)
{
    private const string PackageName = "weather.shpk";

    private readonly GameShaderSwap swap = owner.SwapGameShaders(ResidentShaders);
    private nint discard;

    /// <summary>True while any game shader runs ours. Keep calling Update while it is.</summary>
    public bool Busy => swap.Count > 0;
    public string State { get; private set; } = "off";

    /// <summary>Sets the shader that hides the rain. This keeps its own reference, freed when replaced or disposed.</summary>
    public void SetShader(nint shader)
    {
        if (shader == discard)
            return;
        swap.Restore();
        owner.RetireObject(discard);
        discard = shader;
        if (shader != 0)
            D3DCompiler.AddRef(shader);
    }

    /// <summary>The resident weather.shpk's PS vector, or an empty set.</summary>
    private static HashSet<nint> ResidentShaders()
    {
        var set = new HashSet<nint>();
        var m = Manager.Instance();
        if (m == null)
            return set;
        var handles = m->ShaderManager.ShaderPackageResourceHandles;
        for (var i = 0; i < handles.Length; i++)
        {
            var handle = handles[i].Value;
            if (handle == null || handle->ShaderPackage == null || !handle->FileName.ToString().EndsWith("/" + PackageName))
                continue;
            var begin = (nint*)handle->ShaderPackage->PixelShaders.Vector.First;
            var end = (nint*)handle->ShaderPackage->PixelShaders.Vector.Last;
            var count = (int)(end - begin);
            if (begin == null || count <= 0 || count > 256)
                return set;
            for (var p = 0; p < count; p++)
                if (begin[p] != 0)
                    set.Add(begin[p]);
            return set;
        }
        return set;
    }

    /// <summary>Hide (or show again) the game's rain; call every few frames.</summary>
    public void Update(bool hide)
    {
        var resident = swap.Refresh();
        if (!hide || discard == 0)
        {
            swap.Restore();
            State = hide ? "no discard shader" : "the game's rain shown";
            return;
        }
        foreach (var (_, cmd) in CommandLists.View(KernelOffsets.WeatherView))
        {
            var s = CommandLists.DrawState(cmd);
            if (s == null)
                continue;
            var ps = *(nint*)(s + KernelOffsets.DrawStatePs);
            if (ps != 0 && resident.Contains(ps))
                swap.Put(ps, discard);
        }
        State = $"the game's rain hidden ({swap.Count} weather.shpk shaders swapped)";
    }

    /// <summary>Puts the game's shaders back.</summary>
    public void Dispose()
    {
        swap.Restore();
        owner.RetireObject(discard);
        discard = 0;
    }
}
