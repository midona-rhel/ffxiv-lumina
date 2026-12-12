using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace FFXIVLumina.Native;

/// <summary>
/// lumina_native.dll (NativeHelper/*.c): replacements for hot game functions that game threads call directly, so no
/// managed code runs on those paths. It is loaded from a copy named by its content hash in the config folder and never
/// unloaded: game threads may still be inside it after a patch is removed, the build output stays free to rebuild, and
/// after a plugin reload the same build is the same module, state included.
/// </summary>
internal static unsafe class NativeHelper
{
    private const string FileName = "lumina_native.dll";
    private const int AbiVersion = 2;   // LP_ABI_VERSION

    /// <summary>LP_ERR_BUSY: an uninstall to try again later.</summary>
    public const int Busy = -5;

    private static nint module;

    /// <summary>Why it is not loaded; null once loaded.</summary>
    public static string? Error { get; private set; } = "not loaded";

    /// <summary>The exports of one patch (lumina_native.h); verify mode and the tick are optional.</summary>
    public readonly struct Controls(string name)
    {
        private readonly delegate* unmanaged<int, void> setVerify =
            (delegate* unmanaged<int, void>)Optional($"lp_{name}_set_verify");
        private readonly delegate* unmanaged<void> tick = (delegate* unmanaged<void>)Optional($"lp_{name}_tick");
        public readonly delegate* unmanaged<int> Uninstall = (delegate* unmanaged<int>)Export($"lp_{name}_uninstall");
        public readonly delegate* unmanaged<long*, void> Stats =
            (delegate* unmanaged<long*, void>)Export($"lp_{name}_stats");

        /// <summary>lp_&lt;name&gt;_install with the game's base address.</summary>
        public int Install()
        {
            var install = (delegate* unmanaged<byte*, int>)Export($"lp_{name}_install");
            return install((byte*)Plugin.SigScanner.Module.BaseAddress);
        }

        public void SetVerify(bool on)
        {
            if (setVerify != null)
                setVerify(on ? 1 : 0);
        }

        public void Tick()
        {
            if (tick != null)
                tick();
        }
    }

    /// <summary>Loads the helper once per plugin instance; false (and <see cref="Error"/>) if it cannot.</summary>
    public static bool Load(string pluginDirectory, string configDirectory)
    {
        if (module != 0)
            return true;
        try
        {
            var source = Path.Combine(pluginDirectory, FileName);
            if (!File.Exists(source))
            {
                Error = $"{FileName} missing (it is built with MSVC)";
                return false;
            }
            var bytes = File.ReadAllBytes(source);
            var hash = Convert.ToHexString(SHA256.HashData(bytes))[..16].ToLowerInvariant();
            var directory = Path.Combine(configDirectory, "native");
            Directory.CreateDirectory(directory);
            var copy = Path.Combine(directory, $"lumina_native_{hash}.dll");
            if (!File.Exists(copy))
            {
                File.WriteAllBytes(copy + ".tmp", bytes);
                File.Move(copy + ".tmp", copy, true);
            }
            foreach (var old in Directory.EnumerateFiles(directory, "lumina_native_*.dll"))
                if (!string.Equals(old, copy, StringComparison.OrdinalIgnoreCase))
                    TryDelete(old);   // an older build still loaded in this process stays until the game exits

            if (!NativeLibrary.TryLoad(copy, out var loaded))
            {
                Error = $"{FileName} failed to load";
                return false;
            }
            module = loaded;
            var version = ((delegate* unmanaged<int>)Export("lp_version"))();
            if (version != AbiVersion)
            {
                Error = $"{FileName} is version {version}, the plugin needs {AbiVersion}";
                module = 0;
                return false;
            }
            Error = null;
            ModuleInfo.UseSafeCopy(Export("lp_safe_copy"));
            return true;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or EntryPointNotFoundException)
        {
            Error = $"{FileName}: {e.Message}";
            module = 0;
            return false;
        }
    }

    /// <summary>An export of the loaded helper (throws if it has none of that name).</summary>
    public static nint Export(string name) => NativeLibrary.GetExport(module, name);

    private static nint Optional(string name) => NativeLibrary.TryGetExport(module, name, out var export) ? export : 0;

    /// <summary>What an install result means (LP_* in lumina_native.h); null for success.</summary>
    public static string? Describe(int result) => result switch
    {
        0 => null,
        -1 => "the game's code is not what this build expects",
        -2 => "out of memory",
        -3 => "the game's code is laid out differently",
        -4 => "already changed by another tool",
        Busy => "the game was busy; trying again every second",
        _ => $"failed ({result})",
    };

    private static void TryDelete(string path)
    {
        try
        {
            File.Delete(path);
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }
}
