using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Text;

namespace FFXIVLumina.Shaders;

/// <summary>The resource bindings (RDEF chunk) of a DXBC blob: what a replacement must bind at the same registers.</summary>
internal static class DxbcResources
{
    public enum Kind { ConstantBuffer = 0, TextureBuffer = 1, Texture = 2, Sampler = 3, Other = 99 }

    public readonly record struct Binding(string Name, Kind Type, int Register, int Dimension);

    public static List<Binding> Read(byte[] dxbc)
    {
        static int I32(byte[] b, int o) => BinaryPrimitives.ReadInt32LittleEndian(b.AsSpan(o, 4));

        if (dxbc.Length < 32 || dxbc[0] != 'D' || dxbc[1] != 'X' || dxbc[2] != 'B' || dxbc[3] != 'C')
            throw new FormatException("not DXBC");
        var chunks = I32(dxbc, 28);
        for (var c = 0; c < chunks; c++)
        {
            var at = I32(dxbc, 32 + c * 4);
            if (dxbc[at] != 'R' || dxbc[at + 1] != 'D' || dxbc[at + 2] != 'E' || dxbc[at + 3] != 'F')
                continue;
            var rdef = at + 8;
            var count = I32(dxbc, rdef + 8);
            var offset = I32(dxbc, rdef + 12);
            var result = new List<Binding>();
            for (var i = 0; i < count; i++)
            {
                var e = rdef + offset + i * 32;
                var nameAt = rdef + I32(dxbc, e);
                var end = Array.IndexOf(dxbc, (byte)0, nameAt);
                var name = Encoding.ASCII.GetString(dxbc, nameAt, end - nameAt);
                var type = I32(dxbc, e + 4);
                result.Add(new Binding(name, type is >= 0 and <= 3 ? (Kind)type : Kind.Other, I32(dxbc, e + 20), I32(dxbc, e + 12)));
            }
            return result;
        }
        throw new FormatException("no RDEF chunk");
    }

    /// <summary>
    /// Preprocessor defines for a replacement source: REG_&lt;name&gt; = its register (b/t/s + index) and HAS_&lt;name&gt; = 1,
    /// with '.' in names ("g_SamplerFoo.T", ".S") turned into '_'.
    /// </summary>
    public static List<(string Name, string Value)> Defines(List<Binding> bindings)
    {
        var defines = new List<(string, string)>();
        foreach (var b in bindings)
        {
            var prefix = b.Type switch { Kind.ConstantBuffer => "b", Kind.Texture or Kind.TextureBuffer => "t", Kind.Sampler => "s", _ => null };
            if (prefix == null)
                continue;
            var name = b.Name.Replace('.', '_');
            defines.Add(($"REG_{name}", $"{prefix}{b.Register}"));
            defines.Add(($"HAS_{name}", "1"));
        }
        return defines;
    }
}
