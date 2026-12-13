using System;
using System.Buffers.Binary;
using System.Numerics;
using System.Text;

namespace FFXIVLumina.Layout;

/// <summary>
/// One of the game's layout files: a level (.lvb), a layer group (.lgb) or a shared group (.sgb). Structures in it point
/// at each other by byte offsets. The offsets used here come from FFXIVClientStructs (LayoutEngine/FileFormat.cs).
/// </summary>
internal sealed class LayoutFile(byte[] data)
{
    /// <summary>Tags of the sections read: a scene in .lvb and .sgb files, a layer group in .lgb files.</summary>
    public const uint SceneSection = 0x314E4353, LayerGroupSection = 0x3150474C;

    public byte[] Data { get; } = data;

    /// <summary>Start of the first section with this tag's data, or -1.</summary>
    public int Section(uint magic)
    {
        var count = U32(8);
        var p = 12;
        for (var i = 0u; i < count && p + 8 <= Data.Length; i++)
        {
            if (U32(p) == magic)
                return p + 8;
            var size = (int)U32(p + 4);
            if (size <= 0)
                break;
            p += size;
        }
        return -1;
    }

    public int I32(int p) => BinaryPrimitives.ReadInt32LittleEndian(Data.AsSpan(p));
    public uint U32(int p) => BinaryPrimitives.ReadUInt32LittleEndian(Data.AsSpan(p));
    public ushort U16(int p) => BinaryPrimitives.ReadUInt16LittleEndian(Data.AsSpan(p));
    public float F32(int p) => BinaryPrimitives.ReadSingleLittleEndian(Data.AsSpan(p));
    public Vector3 Vec3(int p) => new(F32(p), F32(p + 4), F32(p + 8));

    /// <summary>The null-terminated string at <paramref name="p"/> ("" for a zero or out-of-file offset).</summary>
    public string Str(int p)
    {
        if (p <= 0 || p >= Data.Length)
            return "";
        var end = Array.IndexOf(Data, (byte)0, p);
        return Encoding.UTF8.GetString(Data, p, (end < 0 ? Data.Length : end) - p);
    }

    /// <summary>A string stored as an offset from <paramref name="baseOffset"/> (0: none).</summary>
    public string StrAt(int baseOffset, int offsetField)
    {
        var o = I32(offsetField);
        return o > 0 ? Str(baseOffset + o) : "";
    }
}
