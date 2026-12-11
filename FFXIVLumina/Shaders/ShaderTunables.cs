using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.RegularExpressions;

namespace FFXIVLumina.Shaders;

/// <summary>
/// The tunables of a replacement shader, read from its source: every "#define NAME number // [min, max] label | help" line is
/// one (a whole-number [0, 1] one is a toggle), "// ## Name" starts a section. The source's numbers are the defaults;
/// <see cref="Apply"/> writes other values into those lines before compiling.
/// </summary>
internal sealed partial class ShaderTunables
{
    public sealed record Tunable(string Name, string Label, string Section, float Default, float Min, float Max, bool Whole, string Help)
    {
        public bool Toggle => Whole && Min == 0 && Max == 1;
        // A debug view (*_DEBUG, *_VIEW): read at runtime so switching it never recompiles, and never saved.
        public bool DebugOnly => Whole && (Name.EndsWith("_DEBUG", StringComparison.Ordinal) || Name.EndsWith("_VIEW", StringComparison.Ordinal));
    }

    [GeneratedRegex(@"^#define\s+(\w+)\s+(-?[\d.]+)\s*//\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\][^\S\r\n]*([^|\r\n]+?)\s*\|[^\S\r\n]*(.*)$", RegexOptions.Multiline)]
    private static partial Regex DefineLine();

    [GeneratedRegex(@"^//\s*##\s*(.+?)\s*$", RegexOptions.Multiline)]
    private static partial Regex SectionLine();

    public List<Tunable> Items { get; } = new();

    public static ShaderTunables Parse(string source)
    {
        var result = new ShaderTunables();
        var sections = new List<(int At, string Name)>();
        foreach (Match m in SectionLine().Matches(source))
            sections.Add((m.Index, m.Groups[1].Value));
        foreach (Match m in DefineLine().Matches(source))
        {
            var section = "";
            foreach (var (at, name) in sections)
                if (at < m.Index)
                    section = name;
            result.Items.Add(new Tunable(
                m.Groups[1].Value, m.Groups[5].Value.Trim(), section,
                float.Parse(m.Groups[2].Value, CultureInfo.InvariantCulture),
                float.Parse(m.Groups[3].Value, CultureInfo.InvariantCulture),
                float.Parse(m.Groups[4].Value, CultureInfo.InvariantCulture),
                !m.Groups[2].Value.Contains('.'),
                m.Groups[6].Value.Trim()));
        }
        return result;
    }

    /// <summary>
    /// The source with the given values in place of the defaults (names it does not list are ignored), and the tunables
    /// in <paramref name="runtime"/> (name → float index in cbuffer LuminaParams) read from that buffer instead.
    /// </summary>
    public static string Apply(string source, IReadOnlyDictionary<string, float> values,
                               IReadOnlyDictionary<string, int>? runtime = null)
    {
        if (values.Count == 0 && (runtime == null || runtime.Count == 0))
            return source;
        return DefineLine().Replace(source, m =>
        {
            string text;
            var g = m.Groups[2];
            if (runtime != null && runtime.TryGetValue(m.Groups[1].Value, out var index))
            {
                text = $"(LuminaParams[{index >> 2}].{"xyzw"[index & 3]})";
                return m.Value[..(g.Index - m.Index)] + text + m.Value[(g.Index - m.Index + g.Length)..];
            }
            if (!values.TryGetValue(m.Groups[1].Value, out var v))
                return m.Value;
            var whole = !m.Groups[2].Value.Contains('.');
            text = whole ? ((int)System.MathF.Round(v)).ToString(CultureInfo.InvariantCulture)
                         : v.ToString("0.0#######", CultureInfo.InvariantCulture);
            return m.Value[..(g.Index - m.Index)] + text + m.Value[(g.Index - m.Index + g.Length)..];
        });
    }
}
