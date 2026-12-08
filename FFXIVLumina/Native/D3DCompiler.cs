using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;
using FFXIVLumina.Shaders;

namespace FFXIVLumina.Native;

/// <summary>
/// HLSL → DXBC with Windows' d3dcompiler_47.dll, and ID3D11Device::CreatePixelShader. Raw COM vtable calls
/// (ID3DBlob: Release 2, GetBufferPointer 3, GetBufferSize 4; ID3D11Device::CreatePixelShader 15).
/// </summary>
internal static unsafe partial class D3DCompiler
{
    [StructLayout(LayoutKind.Sequential)]
    private struct ShaderMacro
    {
        public byte* Name;
        public byte* Definition;
    }

    private const uint OptimizationLevel3 = 1 << 15;
    private const uint WarningsAreErrors = 1 << 18;
    private static readonly nint StandardFileInclude = 1; // D3D_COMPILE_STANDARD_FILE_INCLUDE: #include relative to the file

    [LibraryImport("d3dcompiler_47.dll", EntryPoint = "D3DCompile")]
    private static partial int D3DCompileNative(void* source, nuint sourceSize, byte* sourceName, ShaderMacro* defines,
        nint include, byte* entryPoint, byte* target, uint flags1, uint flags2, nint* code, nint* errors);

    /// <summary>Failed compiles on this thread so far (the feature manager tells a shader failure from others by it).</summary>
    [ThreadStatic] private static int failedCompiles;

    public static int FailedCompiles => failedCompiles;

    /// <summary>Compiles <paramref name="source"/>; returns the bytecode, or null and the compiler's messages.</summary>
    public static byte[]? Compile(string source, string path, string entry, string target,
        IReadOnlyList<(string Name, string Value)> defines, out string messages)
    {
        var handles = new List<GCHandle>();
        byte* Pin(string s)
        {
            var h = GCHandle.Alloc(Encoding.UTF8.GetBytes(s + "\0"), GCHandleType.Pinned);
            handles.Add(h);
            return (byte*)h.AddrOfPinnedObject();
        }
        try
        {
            var macros = new ShaderMacro[defines.Count + 1];
            for (var i = 0; i < defines.Count; i++)
                macros[i] = new ShaderMacro { Name = Pin(defines[i].Name), Definition = Pin(defines[i].Value) };
            var src = Encoding.UTF8.GetBytes(source);
            nint code = 0, errors = 0;
            int hr;
            fixed (byte* s = src)
            fixed (ShaderMacro* m = macros)
                hr = D3DCompileNative(s, (nuint)src.Length, Pin(path), m, StandardFileInclude, Pin(entry), Pin(target),
                    OptimizationLevel3, 0, &code, &errors);
            messages = errors != 0 ? BlobString(errors) : "";
            Release(errors);
            if (hr < 0 || code == 0)
            {
                Release(code);
                messages = $"hr 0x{hr:X8}\n{messages}";
                failedCompiles++;
                return null;
            }
            var bytes = BlobBytes(code);
            Release(code);
            try
            {
                DxbcResources.ValidateRegisters(bytes);
            }
            catch (FormatException e)
            {
                messages = $"{path} ({entry}, {target}): {e.Message}\n{messages}";
                failedCompiles++;
                return null;
            }
            return bytes;
        }
        finally
        {
            foreach (var h in handles)
                h.Free();
        }
    }

    /// <summary>ID3D11Device::CreatePixelShader; 0 on failure.</summary>
    public static nint CreatePixelShader(nint device, byte[] bytecode, out int hr)
    {
        nint shader = 0;
        fixed (byte* b = bytecode)
            hr = ((delegate* unmanaged<nint, void*, nuint, nint, nint*, int>)(*(void***)device)[15])(
                device, b, (nuint)bytecode.Length, 0, &shader);
        return hr < 0 ? 0 : shader;
    }

    /// <summary>IUnknown::AddRef (1). A COM object put into one of the game's slots gets its own reference there,
    /// because the game releases whatever its slot holds when it frees the slot's owner.</summary>
    public static void AddRef(nint com)
    {
        if (com != 0)
            ((delegate* unmanaged<nint, uint>)(*(void***)com)[1])(com);
    }

    public static void Release(nint com)
    {
        if (com != 0)
            ((delegate* unmanaged<nint, uint>)(*(void***)com)[2])(com);
    }

    private static byte[] BlobBytes(nint blob)
    {
        var vtbl = *(void***)blob;
        var data = ((delegate* unmanaged<nint, void*>)vtbl[3])(blob);
        var size = ((delegate* unmanaged<nint, nuint>)vtbl[4])(blob);
        return new ReadOnlySpan<byte>(data, (int)size).ToArray();
    }

    private static string BlobString(nint blob) => Encoding.UTF8.GetString(BlobBytes(blob)).TrimEnd('\0', '\n');
}
