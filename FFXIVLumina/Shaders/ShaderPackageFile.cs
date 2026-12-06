using System;
using System.Buffers.Binary;
using System.Collections.Generic;

namespace FFXIVLumina.Shaders;

/// <summary>
/// The DXBC blobs of a .shpk (DX11), in the order the Kernel ShaderPackage keeps its shader vectors. Only the shader
/// table is read; every blob is bounds-checked against the file.
/// </summary>
internal sealed class ShaderPackageFile
{
    private static readonly string[] Kinds = { "vs", "ps", "hs", "ds", "gs" };

    public Dictionary<string, List<byte[]>> Shaders { get; } = new();

    public static ShaderPackageFile Parse(byte[] b)
    {
        static uint U32(byte[] b, int o) => BinaryPrimitives.ReadUInt32LittleEndian(b.AsSpan(o, 4));
        static ushort U16(byte[] b, int o) => BinaryPrimitives.ReadUInt16LittleEndian(b.AsSpan(o, 2));

        if (b.Length < 0x58 || b[0] != 'S' || b[1] != 'h' || b[2] != 'P' || b[3] != 'k')
            throw new FormatException("not a ShPk");
        var version = U32(b, 4);
        if (version is not (0x0D01 or 0x0E01))
            throw new FormatException($"ShPk version 0x{version:X}");
        if (b[8] != 'D' || b[9] != 'X' || b[10] != '1' || b[11] != '1')
            throw new FormatException("not DX11");
        if (U32(b, 0xC) != b.Length)
            throw new FormatException("size field");
        var blobs = (int)U32(b, 0x10);
        var counts = new[] { U32(b, 0x18), U32(b, 0x1C), U32(b, 0x48), U32(b, 0x4C), U32(b, 0x50) };
        var o = version == 0x0E01 ? 0x58 : 0x54;
        var file = new ShaderPackageFile();
        for (var k = 0; k < Kinds.Length; k++)
        {
            var list = new List<byte[]>();
            for (var i = 0; i < counts[k]; i++)
            {
                var blobOffset = (int)U32(b, o);
                var blobSize = (int)U32(b, o + 4);
                var resources = U16(b, o + 8) + U16(b, o + 10) + U16(b, o + 14); // constants, samplers, textures
                o += 0x14 + resources * 16;
                var start = blobs + blobOffset;
                if (blobOffset < 0 || blobSize < 32 || start + blobSize > b.Length)
                    throw new FormatException($"{Kinds[k]}{i}: blob out of range");
                var d = b.AsSpan(start, Math.Min(blobSize, 20)).IndexOf("DXBC"u8);
                if (d < 0)
                    throw new FormatException($"{Kinds[k]}{i}: no DXBC");
                var dxbcSize = (int)U32(b, start + d + 24);
                if (d + dxbcSize > blobSize)
                    throw new FormatException($"{Kinds[k]}{i}: DXBC size");
                list.Add(b.AsSpan(start + d, dxbcSize).ToArray());
            }
            file.Shaders[Kinds[k]] = list;
        }
        return file;
    }
}
