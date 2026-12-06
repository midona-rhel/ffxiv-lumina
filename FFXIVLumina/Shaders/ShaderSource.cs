using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;

namespace FFXIVLumina.Shaders;

/// <summary>
/// A replacement shader's source as it is compiled: the file with every <c>#include "file"</c> (relative to the file
/// that includes it) inlined once, tunable values written into every file (<see cref="ShaderTunables.Apply"/>), and
/// #line directives around each inlined file so compiler messages name the right file and line. With a runtime layout
/// the float tunables read cbuffer LuminaParams (Core/ParamBuffer.cs), declared at the top.
/// </summary>
internal static partial class ShaderSource
{
    [GeneratedRegex(@"^\s*#include\s+""([^""]+)""\s*$")]
    private static partial Regex IncludeLine();

    /// <summary>A compile key: the defines the (inlined) source mentions, then the source. A define whose name is not in
    /// the text cannot change the result, so switching an unrelated feature (FEATURE_&lt;ID&gt;) leaves the key as it was.</summary>
    public static string Key(string source, IEnumerable<(string Name, string Value)> defines)
    {
        var sb = new StringBuilder();
        foreach (var (name, value) in defines)
            if (source.Contains(name, StringComparison.Ordinal))
                sb.Append(name).Append('=').Append(value).Append(';');
        return sb.Append('\n').Append(source).ToString();
    }

    public static string Load(string path, IReadOnlyDictionary<string, float> values,
                              IReadOnlyDictionary<string, int>? runtime = null)
    {
        var sb = new StringBuilder();
        if (runtime is { Count: > 0 })
        {
            sb.Append($"cbuffer LuminaParams : register(SLOT_PARAMS) {{ float4 LuminaParams[{Core.ParamBuffer.MaxFloats / 4}]; }}\n");
            // the game's directional light: rgb colour × intensity, w the sun's share of it (Core/ParamBuffer.cs SunIndex)
            sb.Append($"#define LUMINA_SUN LuminaParams[{Core.ParamBuffer.SunIndex / 4}]\n");
            // its direction, world space, toward the light (Core/ParamBuffer.cs SunDirIndex)
            sb.Append($"#define LUMINA_SUN_DIR LuminaParams[{Core.ParamBuffer.SunDirIndex / 4}]\n");
            // the game's cloud shadow: world → its map, rows 0, 1, 3, and x 1 when on (Core/ParamBuffer.cs CloudIndex)
            sb.Append($"#define LUMINA_CLOUD0 LuminaParams[{Core.ParamBuffer.CloudIndex / 4}]\n");
            sb.Append($"#define LUMINA_CLOUD1 LuminaParams[{Core.ParamBuffer.CloudIndex / 4 + 1}]\n");
            sb.Append($"#define LUMINA_CLOUD3 LuminaParams[{Core.ParamBuffer.CloudIndex / 4 + 2}]\n");
            sb.Append($"#define LUMINA_CLOUD_ON LuminaParams[{Core.ParamBuffer.CloudIndex / 4 + 3}]\n");
            // the game's directional light as its lighting used it: diffuse, specular colour, distance fade (ParamBuffer.LightIndex)
            sb.Append($"#define LUMINA_LIGHT_DIFFUSE LuminaParams[{Core.ParamBuffer.LightIndex / 4}]\n");
            sb.Append($"#define LUMINA_LIGHT_SPECULAR LuminaParams[{Core.ParamBuffer.LightIndex / 4 + 1}]\n");
            sb.Append($"#define LUMINA_LIGHT_FADE LuminaParams[{Core.ParamBuffer.LightIndex / 4 + 2}]\n");
            // features' switches read at runtime: x Fog on, y Sky on (Core/ParamBuffer.cs SwitchIndex)
            sb.Append($"#define LUMINA_SWITCHES LuminaParams[{Core.ParamBuffer.SwitchIndex / 4}]\n");
        }
        Append(Path.GetFullPath(path), values, runtime, sb, new HashSet<string>(StringComparer.OrdinalIgnoreCase));
        return sb.ToString();
    }

    private static void Append(string path, IReadOnlyDictionary<string, float> values,
                               IReadOnlyDictionary<string, int>? runtime, StringBuilder sb, HashSet<string> seen)
    {
        if (!seen.Add(path))
            return; // every file once, like #pragma once
        var name = path.Replace('\\', '/');
        var lines = ShaderTunables.Apply(File.ReadAllText(path), values, runtime).Split('\n');
        sb.Append($"#line 1 \"{name}\"\n");
        for (var i = 0; i < lines.Length; i++)
        {
            var line = lines[i].TrimEnd('\r');
            var include = IncludeLine().Match(line);
            if (!include.Success)
            {
                sb.Append(line).Append('\n');
                continue;
            }
            Append(Path.GetFullPath(Path.Combine(Path.GetDirectoryName(path)!, include.Groups[1].Value)), values,
                   runtime, sb, seen);
            sb.Append($"#line {i + 2} \"{name}\"\n");
        }
    }
}
