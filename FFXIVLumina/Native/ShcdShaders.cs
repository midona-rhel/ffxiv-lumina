using System;
using System.Collections.Generic;
using System.Text;
using FFXIVClientStructs.FFXIV.Client.System.Resource;
using FFXIVClientStructs.FFXIV.Client.System.Resource.Handle;

namespace FFXIVLumina.Native;

/// <summary>
/// The Kernel shaders of loaded .shcd files (resource graph, shader category), by file name. A graphics setting change
/// can unload and reload them: a Kernel shader pointer is only valid while it is still listed here.
/// Cost: the graph holds thousands of shaders, so a walk is ~0.1 ms of the main thread (measured by the sky). The shaders
/// of every name asked for so far are kept from the last walk, and the graph is walked again only when that can have
/// changed: the number of handles in the shader category changed (one was unloaded or loaded), the zone changed, the
/// game's system configuration changed (<see cref="Invalidate"/>: graphics settings reload shaders), a name is asked for
/// the first time, or a wanted shader was still loading at the last walk.
/// </summary>
internal static unsafe class ShcdShaders
{
    private static readonly object Gate = new();
    private static readonly HashSet<string> Wanted = new(StringComparer.Ordinal);
    private static readonly List<(string Name, string Path, nint Shader)> Cache = new();
    private static bool stale = true;
    private static ulong handleCount;
    private static volatile int generation;

    /// <summary>Incremented whenever loaded shaders may have changed (territory or graphics setting change).</summary>
    public static int Generation => generation;

    /// <summary>Walk the graph again on the next <see cref="Find"/> (the game's system configuration changed).</summary>
    public static void Invalidate()
    {
        lock (Gate)
        {
            stale = true;
            generation++;
        }
    }

    public static List<(string Path, nint Shader)> Find(IReadOnlyCollection<string> names)
    {
        var result = new List<(string, nint)>();
        lock (Gate)
        {
            foreach (var n in names)
                if (Wanted.Add(n))
                    stale = true;
            var count = HandleCount();
            if (stale || count != handleCount)
            {
                handleCount = count;
                Walk();
                generation++;
            }
            foreach (var (name, path, shader) in Cache)
                foreach (var n in names)
                    if (n == name)
                    {
                        result.Add((path, shader));
                        break;
                    }
        }
        return result;
    }

    /// <summary>The number of handles in the shader category: the size of each type's handle map (no walk of the maps).</summary>
    private static ulong HandleCount()
    {
        var rm = ResourceManager.Instance();
        if (rm == null || rm->ResourceGraph == null)
            return 0;
        ulong count = 0;
        ref var container = ref rm->ResourceGraph->GetContainer(ResourceCategory.Shader);
        foreach (var categoryMap in container.CategoryMaps)
        {
            if (categoryMap.Value == null)
                continue;
            foreach (var typeEntry in *categoryMap.Value)
                if (typeEntry.Item2.Value != null)
                    count += (ulong)typeEntry.Item2.Value->Count;
        }
        return count;
    }

    /// <summary>Every loaded .shcd whose file name is wanted; stale stays set while a wanted one is still loading.</summary>
    private static void Walk()
    {
        Cache.Clear();
        stale = false;
        var rm = ResourceManager.Instance();
        if (rm == null || rm->ResourceGraph == null)
        {
            stale = true;
            return;
        }
        ref var container = ref rm->ResourceGraph->GetContainer(ResourceCategory.Shader);
        foreach (var categoryMap in container.CategoryMaps)
        {
            if (categoryMap.Value == null)
                continue;
            foreach (var typeEntry in *categoryMap.Value)
            {
                if (typeEntry.Item2.Value == null)
                    continue;
                foreach (var handleEntry in *typeEntry.Item2.Value)
                {
                    var handle = handleEntry.Item2.Value;
                    if (handle == null)
                        continue;
                    // compared as bytes: a string is made only for a match (the graph holds thousands of shaders)
                    var path = handle->FileName.AsSpan();
                    if (!path.EndsWith(".shcd"u8))
                        continue;
                    var name = path[(path.LastIndexOf((byte)'/') + 1)..];
                    var wanted = WantedName(name);
                    if (wanted == null)
                        continue;
                    var shader = ((ShaderCodeResourceHandle*)handle)->Shader;
                    if (shader != null)
                        Cache.Add((wanted, Encoding.UTF8.GetString(path), (nint)shader));
                    else
                        stale = true;   // still loading: look again next time
                }
            }
        }
    }

    // names are ASCII file names: byte-for-char equality
    private static string? WantedName(ReadOnlySpan<byte> name)
    {
        foreach (var n in Wanted)
        {
            if (n.Length != name.Length)
                continue;
            var i = 0;
            while (i < name.Length && name[i] == n[i])
                i++;
            if (i == name.Length)
                return n;
        }
        return null;
    }
}
