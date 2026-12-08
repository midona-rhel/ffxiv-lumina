using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Text;

namespace FFXIVLumina.Shaders;

/// <summary>The resource bindings (RDEF chunk) of a DXBC blob: what a replacement must bind at the same registers.</summary>
internal static class DxbcResources
{
    public enum Kind
    {
        ConstantBuffer, TextureBuffer, Texture, Sampler, TypedUav, Structured, StructuredUav,
        ByteAddress, ByteAddressUav, AppendUav, ConsumeUav, CounterUav,
    }

    public readonly record struct Binding(string Name, Kind Type, int Register, int Count, int Dimension)
    {
        public char Namespace => Type switch
        {
            Kind.ConstantBuffer => 'b',
            Kind.Texture or Kind.TextureBuffer or Kind.Structured or Kind.ByteAddress => 't',
            Kind.Sampler => 's',
            Kind.TypedUav or Kind.StructuredUav or Kind.ByteAddressUav or Kind.AppendUav or Kind.ConsumeUav or Kind.CounterUav => 'u',
            _ => throw new FormatException($"Unknown resource type {(int)Type} for {Name}"),
        };
        public string Slot => $"{Namespace}{Register}";
    }

    public static List<Binding> Read(byte[] dxbc)
    {
        static int I32(byte[] b, int o) => BinaryPrimitives.ReadInt32LittleEndian(b.AsSpan(o, 4));

        if (dxbc.Length < 32 || dxbc[0] != 'D' || dxbc[1] != 'X' || dxbc[2] != 'B' || dxbc[3] != 'C')
            throw new FormatException("not DXBC");
        var chunks = I32(dxbc, 28);
        if (chunks < 0 || chunks > (dxbc.Length - 32) / 4)
            throw new FormatException("Invalid DXBC chunk table");
        for (var c = 0; c < chunks; c++)
        {
            var at = I32(dxbc, 32 + c * 4);
            if (at < 0 || at > dxbc.Length - 8)
                throw new FormatException("Invalid DXBC chunk offset");
            if (dxbc[at] != 'R' || dxbc[at + 1] != 'D' || dxbc[at + 2] != 'E' || dxbc[at + 3] != 'F')
                continue;
            var rdef = at + 8;
            var size = I32(dxbc, at + 4);
            if (size < 16 || size > dxbc.Length - rdef)
                throw new FormatException("Invalid RDEF chunk size");
            var count = I32(dxbc, rdef + 8);
            var offset = I32(dxbc, rdef + 12);
            if (count < 0 || offset < 0 || offset > size || count > (size - offset) / 32)
                throw new FormatException("Invalid RDEF binding table");
            var result = new List<Binding>();
            for (var i = 0; i < count; i++)
            {
                var e = rdef + offset + i * 32;
                var nameOffset = I32(dxbc, e);
                if (nameOffset < 0 || nameOffset >= size)
                    throw new FormatException("Invalid RDEF binding name");
                var nameAt = rdef + nameOffset;
                var end = Array.IndexOf(dxbc, (byte)0, nameAt, size - nameOffset);
                if (end < 0)
                    throw new FormatException("Unterminated RDEF binding name");
                var name = Encoding.ASCII.GetString(dxbc, nameAt, end - nameAt);
                var type = I32(dxbc, e + 4);
                result.Add(new Binding(name, (Kind)type, I32(dxbc, e + 20), I32(dxbc, e + 24), I32(dxbc, e + 12)));
            }
            return result;
        }
        throw new FormatException("no RDEF chunk");
    }

    public static void ValidateRegisters(byte[] dxbc)
    {
        var occupied = new Dictionary<(char Namespace, int Register), string>();
        foreach (var binding in Read(dxbc))
        {
            char ns = binding.Namespace;
            int limit = ns switch { 'b' => 14, 's' => 16, 't' => 128, _ => 64 };
            if (binding.Register < 0 || binding.Register >= limit || binding.Count <= 0 || binding.Count > limit - binding.Register)
                throw new FormatException($"{binding.Name} uses an invalid range at {binding.Slot}");
            for (int i = binding.Register; i < binding.Register + binding.Count; i++)
            {
                if (occupied.TryGetValue((ns, i), out var other))
                    throw new FormatException($"{binding.Name} and {other} overlap at {ns}{i}");
                occupied.Add((ns, i), binding.Name);
            }
        }
    }

    /// <summary>Checks that a compiled replacement shader's bindings don't clash with the game's shader.</summary>
    /// <remarks>
    /// - A binding on one of Lumina's own slots, the SLOT_ defines, must not overlap any game binding.
    /// - Any other binding that overlaps a game binding must have the same type.
    /// - Textures and unordered access views (UAVs) must also have the same dimension.
    /// </remarks>
    public static void ValidateReplacement(List<Binding> original, byte[] replacement,
                                           IReadOnlyList<(string Name, string Value)> defines)
    {
        var slots = new HashSet<(char Namespace, int Register)>();
        foreach (var (name, value) in defines)
            if (name.StartsWith("SLOT_", StringComparison.Ordinal) && value.Length > 1
                && int.TryParse(value.AsSpan(1), out var register))
                slots.Add((value[0], register));
        foreach (var binding in Read(replacement))
        {
            var owned = false;
            for (var r = binding.Register; r < binding.Register + binding.Count && !owned; r++)
                owned = slots.Contains((binding.Namespace, r));
            foreach (var stock in original)
            {
                if (binding.Namespace != stock.Namespace || binding.Register + binding.Count <= stock.Register
                    || stock.Register + stock.Count <= binding.Register)
                    continue;
                bool resource = binding.Namespace is 't' or 'u';
                if (owned || binding.Type != stock.Type || (resource && binding.Dimension != stock.Dimension))
                    throw new FormatException($"{binding.Name} at {binding.Slot} conflicts with the game's {stock.Name} at {stock.Slot}");
            }
        }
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
