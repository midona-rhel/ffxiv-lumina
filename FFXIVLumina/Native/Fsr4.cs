using System;
using System.IO;
using System.Runtime.InteropServices;

namespace FFXIVLumina.Native;

/// <summary>
/// FSR 4 from the AMD driver, the way OptiScaler gets it (OptiScaler/fsr4/FSR4DriverProvider*.cpp): the driver's
/// amdxcffx64.dll hands out FFX API providers through its UpdateFfxApiProvider export, but only once it sees a signed
/// FidelityFX SDK dll (amd_fidelityfx_dx12.dll) loaded. Its GetModuleHandleW import is patched so that lookup returns
/// the driver dll itself, which is signed with the same certificate. A first request with every amd_fidelityfx_* lookup
/// answered that way has the driver take its own file version as the SDK version (it keeps the first one it sees).
/// The provider's functions take the FFX API structs of the FidelityFX SDK (MIT; ffx_api.h, ffx_upscale.h,
/// ffx_api_dx12.h), laid out below. Knows nothing of the game: a D3D12 device and command list in, FSR 4 out.
/// </summary>
internal static unsafe partial class Fsr4
{
    // ---- FFX API (ffx_api.h, ffx_upscale.h, ffx_api_dx12.h) ----

    public const ulong DescCreateBackendDx12 = 0x2, DescCreateUpscale = 0x10000, DescDispatchUpscale = 0x10001;

    // FfxApiCreateContextUpscaleFlags
    public const uint CreateHdr = 1, CreateDisplayResMv = 2, CreateMvJitterCancellation = 4, CreateDepthInverted = 8,
                      CreateDepthInfinite = 16, CreateAutoExposure = 32, CreateDynamicResolution = 64,
                      CreateNonLinearColorspace = 256;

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

    // ---- the driver's provider (OptiScaler FSR4DriverProvider.h) ----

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

    private static nint module, originalGetModuleHandle;
    private static nint* patchedImport;
    private static volatile bool priming;
    private static ProviderInterface provider;

    /// <summary>"FSR 4.0.x" or similar, once <see cref="Load"/> succeeded.</summary>
    public static string? Version { get; private set; }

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

    /// <summary>
    /// Loads the driver dll (from the folder of AMD's D3D11 or D3D12 user-mode driver, which the process has loaded),
    /// patches it and gets the upscale provider. Null when done (or done before), else why not. Any thread; call
    /// <see cref="Unload"/> before this assembly goes away, the patched import points into it.
    /// </summary>
    public static string? Load()
    {
        if (provider.CreateContext != null)
            return null;
        if (module == 0)
        {
            module = GetModuleHandle(DriverDll);
            if (module == 0)
            {
                var umd = GetModuleHandle("amdxc64.dll") is var x and not 0 ? x : GetModuleHandle("amdxx64.dll");
                if (umd == 0)
                    return "no AMD driver in this process (FSR 4 needs a Radeon RX 9000 or later)";
                var name = stackalloc char[1024];
                var length = GetModuleFileName(umd, name, 1024);
                module = LoadLibrary(Path.Combine(Path.GetDirectoryName(new string(name, 0, (int)length))!, DriverDll));
                if (module == 0)
                    return $"{DriverDll} not found next to the AMD driver (driver too old for FSR 4?)";
            }
        }
        var update = (delegate* unmanaged<void*, uint, int>)GetProcAddress(module, "UpdateFfxApiProvider");
        if (update == null)
            return $"{DriverDll} has no UpdateFfxApiProvider";
        if (patchedImport == null && !PatchGetModuleHandle())
            return $"could not patch the GetModuleHandleW import of {DriverDll}";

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
                provider = data.Provider;
                Version = data.Provider.VersionName == null ? "?" : Marshal.PtrToStringUTF8((nint)data.Provider.VersionName);
                return null;
            }
        }
        return $"the driver gave no upscale provider (hr 0x{hr:X8})";
    }

    /// <summary>Puts the driver dll's GetModuleHandleW import back (the dll stays loaded, the provider stays usable
    /// for contexts that exist; nothing needs the patch after <see cref="Load"/>).</summary>
    public static void Unload()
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
        provider = default;
        Version = null;
    }

    /// <summary>Walks the import directory of the loaded driver dll for GetModuleHandleW (from any module) and points
    /// its IAT slot at <see cref="GetModuleHandleHook"/>.</summary>
    private static bool PatchGetModuleHandle()
    {
        var b = (byte*)module;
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
            return module;
        var found = original(name);
        return found == 0 && s.Equals(SdkDll, StringComparison.OrdinalIgnoreCase) ? module : found;
    }

    // ---- contexts ----

    /// <summary>An upscale context on <paramref name="device"/> (ID3D12Device*); 0 and the code on failure.</summary>
    public static nint CreateContext(nint device, uint flags, uint maxRenderWidth, uint maxRenderHeight, uint upscaleWidth,
        uint upscaleHeight, out int code)
    {
        if (provider.CreateContext == null)
        {
            code = 4;
            return 0;
        }
        var backend = new CreateBackendDx12 { Header = { Type = DescCreateBackendDx12 }, Device = device };
        var desc = new CreateUpscale
        {
            Header = { Type = DescCreateUpscale, Next = &backend.Header }, Flags = flags,
            MaxRenderWidth = maxRenderWidth, MaxRenderHeight = maxRenderHeight,
            MaxUpscaleWidth = upscaleWidth, MaxUpscaleHeight = upscaleHeight,
        };
        nint context = 0;
        code = provider.CreateContext(&context, &desc.Header, null);
        return code == 0 ? context : 0;
    }

    /// <summary>Records the upscale into <see cref="DispatchUpscale.CommandList"/>; the ffxReturnCode_t.</summary>
    public static int Dispatch(nint context, DispatchUpscale* desc)
    {
        desc->Header = new Header { Type = DescDispatchUpscale };
        return provider.Dispatch(&context, &desc->Header);
    }

    /// <summary>Once the GPU is done with every dispatch of it.</summary>
    public static void DestroyContext(nint context)
    {
        if (context != 0 && provider.DestroyContext != null)
            provider.DestroyContext(&context, null);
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
