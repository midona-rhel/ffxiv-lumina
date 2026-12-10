using System;
using System.IO;
using System.Runtime.InteropServices;

namespace FFXIVLumina.Native;

/// <summary>
/// FSR from AMD. First choice is FSR 4 straight from the driver's amdxcffx64.dll: it only hands it out once it sees AMD's
/// signed FidelityFX dll, so while we ask, its GetModuleHandleW import is patched to answer that lookup with the driver
/// dll itself. This works whatever the Adrenalin FSR 4 setting was at game start. Otherwise, or if the driver's FSR 4
/// fails to start, AMD's signed dll (shipped with the plugin) runs its own FSR 3.1. Knows nothing of the game: a D3D12
/// device and command list in, the upscaled image out.
/// </summary>
internal static unsafe partial class FidelityFx
{
    // ---- FFX API structs ----

    public const ulong DescCreateBackendDx12 = 0x2, DescCreateUpscale = 0x10000, DescDispatchUpscale = 0x10001;

    // FfxApiCreateContextUpscaleFlags
    public const uint CreateHighDynamicRange = 1, CreateDepthInverted = 8, CreateDepthInfinite = 16,
        CreateAutoExposure = 32, CreateDynamicResolution = 64;

    // FfxApiSurfaceFormat
    public const uint FormatRgba16F = 4, FormatRgba8Unorm = 10, FormatBgra8Unorm = 14, FormatRgb10A2Unorm = 17, FormatRg16F = 18, FormatR32F = 28;

    // FfxApiResourceUsage, FfxApiResourceState; FFX_API_RESOURCE_TYPE_TEXTURE2D
    public const uint UsageReadOnly = 0, UsageUav = 2, StateUnorderedAccess = 2, StateComputeRead = 4, Texture2D = 2;

    // ffxReturnCode_t
    public static string ReturnCode(int code) => code switch
    {
        0 => "ok", 1 => "error", 2 => "unknown desc type", 3 => "runtime error", 4 => "no provider", 5 => "out of memory",
        6 => "bad parameter", 7 => "provider has no new desc type", _ => $"code {code}",
    };

    [StructLayout(LayoutKind.Sequential)]
    public struct Header
    {
        public ulong Type;
        public Header* Next;
    }

    /// <summary>FfxApiResource: the ID3D12Resource, FfxApiResourceDescription, FfxApiResourceState (48 bytes).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct Resource
    {
        public nint Pointer;
        public uint Type, Format, Width, Height, Depth, MipCount, Flags, Usage;
        public uint State;

        public static Resource Texture(nint resource, uint format, uint width, uint height, bool uav) => new()
        {
            Pointer = resource, Type = Texture2D, Format = format, Width = width, Height = height, Depth = 1, MipCount = 1,
            Usage = uav ? UsageUav : UsageReadOnly, State = uav ? StateUnorderedAccess : StateComputeRead,
        };
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct CreateBackendDx12
    {
        public Header Header;
        public nint Device;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct CreateUpscale
    {
        public Header Header;
        public uint Flags;
        public uint MaxRenderWidth, MaxRenderHeight, MaxUpscaleWidth, MaxUpscaleHeight;
        public void* Message;
    }

    /// <summary>ffxDispatchDescUpscale (0x1B0 bytes).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct DispatchUpscale
    {
        public Header Header;
        public nint CommandList;
        public Resource Color, Depth, MotionVectors, Exposure, Reactive, TransparencyAndComposition, Output;
        public float JitterX, JitterY, MotionVectorScaleX, MotionVectorScaleY;
        public uint RenderWidth, RenderHeight, UpscaleWidth, UpscaleHeight;
        public byte EnableSharpening;
        public float Sharpness, FrameTimeDelta, PreExposure;
        public byte Reset;
        public float CameraNear, CameraFar, CameraFovAngleVertical, ViewSpaceToMetersFactor;
        public uint Flags;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct QueryProviderVersion
    {
        public Header Header;
        public ulong VersionId;
        public byte* VersionName;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct OverrideVersion
    {
        public Header Header;
        public ulong VersionId;
    }

    /// <summary>ffxQueryDescGetVersions: the upscaler versions the dll can give on a device, newest first.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct QueryVersions
    {
        public Header Header;
        public ulong CreateDescType;
        public nint Device;
        public ulong* Count;
        public ulong* Ids;
        public byte** Names;
    }

    private const ulong DescQueryVersions = 4, DescOverrideVersion = 5, DescQueryProviderVersion = 6;

    /// <summary>True when the installed AMD graphics driver provides an FSR 4 upscale context.</summary>
    public static bool DriverSupported => driver.CreateContext != null;

    /// <summary>When true, skips the driver's FSR 4 provider and uses the bundled FSR 3.1 dll.</summary>
    public static bool Fsr3Only { get; set; }

    private static readonly object gate = new();   // Load, CreateContext and DestroyContext come from different threads
    private static int contexts;                   // live contexts; the dll is unloaded when the last one goes

    private static nint sdk;
    private static delegate* unmanaged<nint*, Header*, void*, int> ffxCreateContext;
    private static delegate* unmanaged<nint*, void*, int> ffxDestroyContext;
    private static delegate* unmanaged<nint*, Header*, int> ffxDispatch;
    private static delegate* unmanaged<nint*, Header*, int> ffxQuery;

    // ---- the driver's FSR 4 provider ----

    [StructLayout(LayoutKind.Sequential)]
    private struct ProviderInterface
    {
        public ulong VersionId;
        public byte* VersionName;
        public delegate* unmanaged<ulong, byte> CanProvide;
        public delegate* unmanaged<nint*, Header*, void*, int> CreateContext;
        public delegate* unmanaged<nint*, void*, int> DestroyContext;
        public delegate* unmanaged<nint*, Header*, int> Configure;
        public delegate* unmanaged<nint*, Header*, int> Query;
        public delegate* unmanaged<nint*, Header*, int> Dispatch;
    }

    /// <summary>ExternalProviderData up to struct version 2 (0x50 bytes; version 3 adds two pointers).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct ProviderData
    {
        public uint StructVersion;
        public ulong DescType;
        public ProviderInterface Provider;
    }

    private const string DriverDll = "amdxcffx64.dll";
    private const string SdkDll = "amd_fidelityfx_dx12.dll";

    private static nint driverModule, originalGetModuleHandle;
    private static nint* patchedImport;
    private static volatile bool priming;
    private static ProviderInterface driver;   // CreateContext set: contexts come from the driver, not the dll

    /// <summary>Why the driver's FSR 4 is not used (null when it is).</summary>
    public static string? DriverError { get; private set; }

    [LibraryImport("kernel32.dll", EntryPoint = "GetModuleHandleW", StringMarshalling = StringMarshalling.Utf16)]
    private static partial nint GetModuleHandle(string name);

    [LibraryImport("kernel32.dll", EntryPoint = "LoadLibraryW", StringMarshalling = StringMarshalling.Utf16)]
    private static partial nint LoadLibrary(string path);

    [LibraryImport("kernel32.dll", EntryPoint = "GetProcAddress", StringMarshalling = StringMarshalling.Utf8)]
    private static partial nint GetProcAddress(nint module, string name);

    [LibraryImport("kernel32.dll", EntryPoint = "GetModuleFileNameW")]
    private static partial uint GetModuleFileName(nint module, char* buffer, uint size);

    [LibraryImport("kernel32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool VirtualProtect(void* address, nuint size, uint protect, uint* old);

    /// <summary>The upscaler version of the last context created ("4.1.2" from the driver, "3.1.4" from the dll).</summary>
    public static string? Version { get; private set; }

    /// <summary>
    /// Gets the driver's FSR 4 if it has one, then loads AMD's signed <paramref name="sdkDll"/> (amd_fidelityfx_dx12.dll)
    /// as the fallback, which is only required without the driver's. Returns null on success, otherwise why it failed.
    /// Any thread.
    /// </summary>
    public static string? Load(string sdkDll)
    {
        lock (gate)
            return LoadLocked(sdkDll);
    }

    private static string? LoadLocked(string sdkDll)
    {
        if (sdk != 0)
            return null;
        if (driver.CreateContext == null)
            DriverError = LoadDriver();
        var haveDriver = driver.CreateContext != null;
        if (!NativeLibrary.TryLoad(sdkDll, out var module))
            return haveDriver ? null : $"could not load {sdkDll}";
        if (!NativeLibrary.TryGetExport(module, "ffxCreateContext", out var create)
            || !NativeLibrary.TryGetExport(module, "ffxDestroyContext", out var destroy)
            || !NativeLibrary.TryGetExport(module, "ffxDispatch", out var dispatch)
            || !NativeLibrary.TryGetExport(module, "ffxQuery", out var query))
            return haveDriver ? null : $"{Path.GetFileName(sdkDll)} is missing an FFX API export";
        ffxCreateContext = (delegate* unmanaged<nint*, Header*, void*, int>)create;
        ffxDestroyContext = (delegate* unmanaged<nint*, void*, int>)destroy;
        ffxDispatch = (delegate* unmanaged<nint*, Header*, int>)dispatch;
        ffxQuery = (delegate* unmanaged<nint*, Header*, int>)query;
        sdk = module;
        return null;
    }

    /// <summary>Loads the driver dll from the folder of AMD's D3D11 or D3D12 driver, patches it and gets its upscale
    /// provider. Null when done, else why not.</summary>
    private static string? LoadDriver()
    {
        if (driverModule == 0)
        {
            driverModule = GetModuleHandle(DriverDll);
            if (driverModule == 0)
            {
                var umd = GetModuleHandle("amdxc64.dll") is var x and not 0 ? x : GetModuleHandle("amdxx64.dll");
                if (umd == 0)
                    return "not an AMD GPU";
                var name = stackalloc char[1024];
                var length = GetModuleFileName(umd, name, 1024);
                driverModule = LoadLibrary(Path.Combine(Path.GetDirectoryName(new string(name, 0, (int)length))!, DriverDll));
                if (driverModule == 0)
                    return $"{DriverDll} not found next to the AMD driver (driver too old for FSR 4?)";
            }
        }
        var update = (delegate* unmanaged<void*, uint, int>)GetProcAddress(driverModule, "UpdateFfxApiProvider");
        if (update == null)
            return $"{DriverDll} has no UpdateFfxApiProvider";
        if (!PatchGetModuleHandle())
            return $"could not patch the GetModuleHandleW import of {DriverDll}";
        try
        {
            var data = new ProviderData { StructVersion = 2, DescType = DescCreateUpscale };
            priming = true;
            update(&data, 0x50);   // sets the driver's SDK version to its own; the result does not matter
            priming = false;

            var hr = 0;
            foreach (var version in (ReadOnlySpan<uint>)[2u, 1u])   // version 1 is what every FSR 4 driver answers
            {
                data = new ProviderData { StructVersion = version, DescType = DescCreateUpscale };
                hr = update(&data, 0x50);
                if (hr >= 0 && data.Provider.CreateContext != null)
                {
                    driver = data.Provider;
                    return null;
                }
            }
            return $"the driver gave no upscale provider (hr 0x{hr:X8})";
        }
        finally
        {
            Unpatch();   // the provider works without it: nothing of ours stays hooked into the driver
        }
    }

    private static void Unpatch()
    {
        if (patchedImport == null)
            return;
        uint old;
        if (VirtualProtect(patchedImport, 8, 0x04, &old))
        {
            *patchedImport = originalGetModuleHandle;
            VirtualProtect(patchedImport, 8, old, &old);
        }
        patchedImport = null;
    }

    /// <summary>Walks the driver dll's import directory for GetModuleHandleW and points its IAT slot at
    /// <see cref="GetModuleHandleHook"/>.</summary>
    private static bool PatchGetModuleHandle()
    {
        var b = (byte*)driverModule;
        var nt = b + *(int*)(b + 0x3C);
        var imports = *(uint*)(nt + 24 + 112 + 8);   // IMAGE_NT_HEADERS64: OptionalHeader.DataDirectory[IMPORT]
        if (imports == 0)
            return false;
        for (var d = (uint*)(b + imports); d[3] != 0; d += 5)   // IMAGE_IMPORT_DESCRIPTOR: names, -, -, dll, IAT
        {
            var names = (ulong*)(b + (d[0] != 0 ? d[0] : d[4]));
            var iat = (nint*)(b + d[4]);
            for (var i = 0; names[i] != 0; i++)
            {
                if ((long)names[i] < 0)   // by ordinal
                    continue;
                var name = MemoryMarshal.CreateReadOnlySpanFromNullTerminated(b + (uint)names[i] + 2);
                if (!name.SequenceEqual("GetModuleHandleW"u8))
                    continue;
                uint old;
                if (!VirtualProtect(&iat[i], 8, 0x04, &old))   // PAGE_READWRITE
                    return false;
                originalGetModuleHandle = iat[i];
                iat[i] = (nint)(delegate* unmanaged<char*, nint>)&GetModuleHandleHook;
                VirtualProtect(&iat[i], 8, old, &old);
                patchedImport = &iat[i];
                return true;
            }
        }
        return false;
    }

    /// <summary>Only the driver dll calls this. Must not throw.</summary>
    [UnmanagedCallersOnly]
    private static nint GetModuleHandleHook(char* name)
    {
        var original = (delegate* unmanaged<char*, nint>)originalGetModuleHandle;
        if (name == null)
            return original(name);
        var s = MemoryMarshal.CreateReadOnlySpanFromNullTerminated(name);
        if (priming && s.StartsWith("amd_fidelityfx_", StringComparison.OrdinalIgnoreCase))
            return driverModule;
        var found = original(name);
        return found == 0 && s.Equals(SdkDll, StringComparison.OrdinalIgnoreCase) ? driverModule : found;
    }

    // ---- contexts ----

    /// <summary>
    /// An upscale context on <paramref name="device"/> (ID3D12Device*): the driver's FSR 4 if it starts, else the dll's
    /// FSR 3.1. 0 and the code on failure. Pass <paramref name="fromDriver"/> to <see cref="Dispatch"/> and
    /// <see cref="DestroyContext"/>.
    /// </summary>
    public static nint CreateContext(nint device, uint flags, uint maxRenderWidth, uint maxRenderHeight, uint upscaleWidth,
        uint upscaleHeight, out int code, out bool fromDriver)
    {
        lock (gate)
        {
            fromDriver = false;
            var backend = new CreateBackendDx12 { Header = { Type = DescCreateBackendDx12 }, Device = device };
            var desc = new CreateUpscale
            {
                Header = { Type = DescCreateUpscale, Next = &backend.Header }, Flags = flags,
                MaxRenderWidth = maxRenderWidth, MaxRenderHeight = maxRenderHeight,
                MaxUpscaleWidth = upscaleWidth, MaxUpscaleHeight = upscaleHeight,
            };
            nint context = 0;
            var driverFailed = false;
            if (!Fsr3Only && driver.CreateContext != null)
            {
                code = driver.CreateContext(&context, &desc.Header, null);
                if (code == 0)
                {
                    fromDriver = true;
                    contexts++;
                    Version = Name(driver.VersionName);
                    return context;
                }
                driverFailed = true;
                DriverError = $"the driver's FSR 4 did not start ({ReturnCode(code)}), using FSR 3.1";
            }
            if (sdk == 0)
            {
                code = 4;   // no provider
                return 0;
            }
            // ask for FSR 3.1 by name: left to itself the dll could pick the driver's FSR 4 again
            var force = new OverrideVersion { Header = { Type = DescOverrideVersion } };
            if ((driverFailed || Fsr3Only) && Fsr3Version(device) is var id and not 0)
            {
                force.VersionId = id;
                backend.Header.Next = &force.Header;
            }
            code = ffxCreateContext(&context, &desc.Header, null);
            if (code != 0)
                return 0;
            contexts++;
            var version = new QueryProviderVersion { Header = { Type = DescQueryProviderVersion } };
            ffxQuery(&context, &version.Header);
            Version = Name(version.VersionName);
            return context;
        }
    }

    /// <summary>The id of the newest FSR 3 the dll offers on <paramref name="device"/>; 0 if none.</summary>
    private static ulong Fsr3Version(nint device)
    {
        const int max = 16;
        ulong count = max;
        var ids = stackalloc ulong[max];
        var names = stackalloc byte*[max];
        var query = new QueryVersions
        {
            Header = { Type = DescQueryVersions }, CreateDescType = DescCreateUpscale, Device = device,
            Count = &count, Ids = ids, Names = names,
        };
        if (ffxQuery(null, &query.Header) != 0)
            return 0;
        for (var i = 0; i < (int)Math.Min(count, max); i++)
            if (names[i] != null && names[i][0] == (byte)'3')
                return ids[i];
        return 0;
    }

    private static string Name(byte* name) => name == null ? "?" : Marshal.PtrToStringUTF8((nint)name)!.TrimEnd(' ', '*');

    /// <summary>Records the upscale into <see cref="DispatchUpscale.CommandList"/>; the ffxReturnCode_t.</summary>
    public static int Dispatch(nint context, bool fromDriver, DispatchUpscale* desc)
    {
        desc->Header = new Header { Type = DescDispatchUpscale };
        return fromDriver ? driver.Dispatch(&context, &desc->Header) : ffxDispatch(&context, &desc->Header);
    }

    /// <summary>Once the GPU is done with every dispatch of it. The last one gone unloads the dll; the driver dll stays,
    /// it belongs to the graphics driver.</summary>
    public static void DestroyContext(nint context, bool fromDriver)
    {
        lock (gate)
        {
            if (context == 0)
                return;
            if (fromDriver)
                driver.DestroyContext(&context, null);
            else if (sdk != 0)
                ffxDestroyContext(&context, null);
            if (--contexts == 0 && sdk != 0)
            {
                NativeLibrary.Free(sdk);
                sdk = 0;
            }
        }
    }

    /// <summary>FSR's jitter sequence: Halton(2, 3) in render pixels, −0.5..0.5, with 8 × (display / render)² phases.</summary>
    public static (float X, float Y) Jitter(long frame, uint renderWidth, uint displayWidth)
    {
        var ratio = (float)displayWidth / renderWidth;
        var phases = Math.Max(1, (int)(8 * ratio * ratio));
        var i = (int)(frame % phases) + 1;
        return (Halton(i, 2) - 0.5f, Halton(i, 3) - 0.5f);
    }

    private static float Halton(int index, int b)
    {
        float f = 1, r = 0;
        for (; index > 0; index /= b)
        {
            f /= b;
            r += f * (index % b);
        }
        return r;
    }
}
