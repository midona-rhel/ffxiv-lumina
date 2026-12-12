using System.Collections.Generic;
using System.Linq;

namespace FFXIVLumina.Layout;

/// <summary>
/// How a light sits in the layout. A light in a shared group with meshes is part of a lamp the designers built; a light
/// placed on its own may or may not sit on anything that glows.
/// </summary>
public enum LightPlacement
{
    /// <summary>In a shared group that also holds meshes or effects, its fixture.</summary>
    Attached,
    /// <summary>In a shared group with no mesh or effect in it.</summary>
    GroupWithoutFixture,
    /// <summary>Placed directly in a layer, outside any shared group.</summary>
    TopLevel,
}

/// <summary>A light and the members of the shared group it belongs to.</summary>
public sealed record LightFixture(int Light, LightPlacement Placement, int Group, IReadOnlyList<int> Meshes, IReadOnlyList<int> Effects)
{
    public bool Floating => Placement != LightPlacement.Attached;
}

public static class LightFixtures
{
    /// <summary>Each light with its fixture: the meshes and effects anywhere under its own shared group.</summary>
    public static List<LightFixture> Find(ZoneLayout zone)
    {
        var result = new List<LightFixture>();
        var all = zone.Instances;
        for (var i = 0; i < all.Count; i++)
        {
            if (all[i].Type != InstanceType.Light)
                continue;
            var group = all[i].Parent;
            if (group < 0)
            {
                result.Add(new LightFixture(i, LightPlacement.TopLevel, -1, [], []));
                continue;
            }
            var members = Subtree(zone, group).ToList();
            var meshes = members.Where(m => all[m].Type == InstanceType.BgPart).ToList();
            var effects = members.Where(m => all[m].Type == InstanceType.Vfx).ToList();
            var placement = meshes.Count + effects.Count > 0 ? LightPlacement.Attached : LightPlacement.GroupWithoutFixture;
            result.Add(new LightFixture(i, placement, group, meshes, effects));
        }
        return result;
    }

    private static IEnumerable<int> Subtree(ZoneLayout zone, int root)
    {
        var stack = new Stack<int>(zone.Instances[root].Children);
        while (stack.Count > 0)
        {
            var i = stack.Pop();
            yield return i;
            foreach (var c in zone.Instances[i].Children)
                stack.Push(c);
        }
    }
}
