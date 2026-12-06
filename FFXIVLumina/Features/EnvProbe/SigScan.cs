namespace FFXIVLumina.Features.EnvProbe;

/// <summary>
/// Byte-signature search in the game's .text, "??" for any byte, through Dalamud's ISigScanner: it searches its copy of
/// the module, taken when Dalamud started, so hooks (ours from before a plugin reload, other plugins') that rewrite
/// function starts in memory do not hide a signature; addresses are the loaded module's.
/// </summary>
internal static unsafe class SigScan
{
    /// <summary>The single match's address in the loaded game; 0 when there is none or more than one.</summary>
    public static nint FindUnique(string signature)
    {
        var all = Plugin.SigScanner.ScanAllText(signature);
        var module = Plugin.SigScanner.Module;
        // a loaded-module address, or nothing (never an address inside the copy)
        return all.Length == 1 && all[0] >= module.BaseAddress && all[0] < module.BaseAddress + module.ModuleMemorySize ? all[0] : 0;
    }

    /// <summary>The bytes at <paramref name="address"/> (loaded-module address) as Dalamud's copy has them, for
    /// RIP-relative reads (the live bytes may be a hook's).</summary>
    public static int ReadInt32(nint address)
    {
        var scanner = Plugin.SigScanner;
        return *(int*)(address - scanner.Module.BaseAddress + scanner.SearchBase);
    }
}
