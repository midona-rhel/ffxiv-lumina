using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics;
using Dalamud.Bindings.ImGui;
using Dalamud.Hooking;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVClientStructs.FFXIV.Client.LayoutEngine;
using FFXIVClientStructs.FFXIV.Client.LayoutEngine.Group;
using FFXIVClientStructs.FFXIV.Client.LayoutEngine.Layer;
using AxisAlignedBounds = FFXIVClientStructs.FFXIV.Common.Math.AxisAlignedBounds;
using FFXIVLumina.Core;
using Lumina.Excel.Sheets;
using RenderLight = FFXIVClientStructs.FFXIV.Client.Graphics.Render.Light;
using SceneLight = FFXIVClientStructs.FFXIV.Client.Graphics.Scene.Light;

namespace FFXIVLumina.Features.Light;

/// <summary>
/// Applies the map editor's light fix list to the game's own placed lights, so the game's lighting and every Lumina
/// effect that reads lights see the fixed ones. A light is fixed once, when the game sets it up; the game's own
/// per-frame updates (time-of-day colour, night lights switching on) go through two hooks that keep the fix.
/// Switching the feature off puts every light back as the level placed it.
/// </summary>
internal sealed unsafe class LightFeature : Feature
{
    /// <summary>Vanilla: the level's lights as they are. Fog only: lights without a physical source stay out of the
    /// fog, nothing else changes. Real light: the whole fix list, lights placed on their lamps.</summary>
    public enum LightMode { Vanilla, FogOnly, RealLight }

    private const int LayoutReady = 7;
    // A merge only borrows a clipping box from a light on the same lamp, as the editor does.
    private const float MergeReach = 1.5f;

    private delegate void SetPropertiesDelegate(LightLayoutInstance* light, nint file);
    private delegate void SetColorDelegate(LightLayoutInstance* light, Vector4* colour);
    private delegate void SetActiveDelegate(ILayoutInstance* instance, byte active);
    private delegate void DestroyPrimaryDelegate(LightLayoutInstance* light);

    /// <summary>A light the fix list changed, with what the level gave it, to put it back.</summary>
    private sealed class Fixed
    {
        public Vector3 Position, Scale;
        public Quaternion Rotation;
        public AxisAlignedBounds Box;
        public LightShape Shape;
        public nint Scene;
        public bool RequestedActive;
        public float Energy = 1f;
        public bool Off;
        /// <summary>The light it was folded into (InstanceKey &lt;&lt; 32 | SubId), or 0.</summary>
        public ulong Keeper;
        public ulong Key;
        public bool Changed, Moved, BorrowedBox;
        public List<nint>? Parts;
    }

    private LightFixes? fixes;
    private string? fixError;
    private readonly Dictionary<nint, Fixed> lights = new();
    private readonly List<(nint Light, nint Part)> parts = new();
    // lights the game set up since the last frame
    private readonly HashSet<nint> added = new();
    private Hook<SetPropertiesDelegate>? setPropertiesHook;
    private Hook<SetColorDelegate>? setColorHook;
    private Hook<SetActiveDelegate>? setActiveHook;
    private Hook<DestroyPrimaryDelegate>? destroyPrimaryHook;
    private LayoutManager* readyLayout;
    private uint levelTerritory;
    private string level = "";
    private int mainThread, offThread, shadowedSpots, boxesKept;

    public LightMode Mode { get; private set; } = LightMode.RealLight;

    public override string Id => "light";
    public override string Title => "Light";
    public override string Summary => "Places light on lamps and keeps room fills from glowing in fog.";

    protected override string? OnEnable()
    {
        try
        {
            fixes = LightFixes.Load(Path.Combine(Plugin.PluginInterface.AssemblyLocation.DirectoryName!, "lights.json"));
            fixError = null;
        }
        catch (Exception e) when (e is IOException or System.Text.Json.JsonException)
        {
            fixError = e.Message;
            return $"the light fix list could not be read: {e.Message}";
        }
        return null;
    }

    protected override void OnDisable() => Restore();

    public override void Dispose() => Restore();

    public override string Status => !Enabled ? "off"
        : Mode == LightMode.Vanilla ? "vanilla, no light changed"
        : fixError ?? $"{Label(Mode)}: {Count(f => f.Changed)} lights fixed in {(level.Length > 0 ? level : "no level")}, {parts.Count} added by splits";

    public override void Update()
    {
        if (!Enabled || fixError != null || Mode == LightMode.Vanilla)
            return;
        mainThread = Environment.CurrentManagedThreadId;
        var world = LayoutWorld.Instance();
        var layout = world == null ? null : world->ActiveLayout;
        if (layout == null || layout->InitState != LayoutReady)
        {
            readyLayout = null;
            return;
        }
        var map = Lights(layout);
        if (map == null)
            return;
        if (setPropertiesHook == null)
        {
            foreach (var (_, light) in *map)
            {
                try
                {
                    Hook((LightLayoutInstance*)light.Value);
                }
                catch (Exception e)
                {
                    // Never retain light pointers without destruction tracking. Retry on the next enable.
                    fixError = $"light hooks failed: {e.Message}";
                    Restore();
                    return;
                }
                break;
            }
            if (setPropertiesHook == null)
                return;   // empty map: wait to scan until the first light arrives
        }
        if (readyLayout != layout)
        {
            // Lights set up while the zone loads get their clipping boxes only once the layout is ready, so they are
            // fixed now; lights that come later are fixed the frame after the game sets them up, once it is done
            // with them (a group's lights are switched on after their setup).
            readyLayout = layout;
            added.Clear();
            foreach (var (_, light) in *map)
                Apply((LightLayoutInstance*)light.Value);
        }
        foreach (var light in added)
            Apply((LightLayoutInstance*)light);
        added.Clear();
        FollowParts();
    }

    private void Hook(LightLayoutInstance* any)
    {
        var table = any->VirtualTable;
        var interop = Plugin.Interop;
        setPropertiesHook = interop.HookFromAddress<SetPropertiesDelegate>((nint)table->SetProperties, SetPropertiesDetour);
        setColorHook = interop.HookFromAddress<SetColorDelegate>((nint)table->SetColor, SetColorDetour);
        // shared by every layout instance type; the detour looks only at lights it turned off
        setActiveHook = interop.HookFromAddress<SetActiveDelegate>((nint)table->SetActive, SetActiveDetour);
        destroyPrimaryHook = interop.HookFromAddress<DestroyPrimaryDelegate>((nint)table->DestroyPrimary, DestroyPrimaryDetour);
        destroyPrimaryHook.Enable();
        setColorHook.Enable();
        setActiveHook.Enable();
        setPropertiesHook.Enable();
    }

    private void SetPropertiesDetour(LightLayoutInstance* light, nint file)
    {
        setPropertiesHook!.Original(light, file);
        if (Environment.CurrentManagedThreadId != mainThread)
        {
            offThread++;
            return;
        }
        added.Add((nint)light);
    }

    private void SetColorDetour(LightLayoutInstance* light, Vector4* colour)
    {
        // The game squares this colour, so the energy factor goes in as its square root.
        if (Environment.CurrentManagedThreadId == mainThread && lights.TryGetValue((nint)light, out var f) && f.Energy != 1f)
        {
            var scaled = *colour * MathF.Sqrt(f.Energy);
            setColorHook!.Original(light, &scaled);
            return;
        }
        setColorHook!.Original(light, colour);
    }

    private void SetActiveDetour(ILayoutInstance* instance, byte active)
    {
        if (Environment.CurrentManagedThreadId == mainThread && lights.TryGetValue((nint)instance, out var f) && f.Off)
        {
            f.RequestedActive = active != 0;
            active = 0;
        }
        setActiveHook!.Original(instance, active);
    }

    private void DestroyPrimaryDetour(LightLayoutInstance* light)
    {
        added.Remove((nint)light);
        if (lights.Remove((nint)light, out var f))
            Forget(light, f);
        destroyPrimaryHook!.Original(light);
    }

    private void Apply(LightLayoutInstance* light)
    {
        if (fixes == null || lights.ContainsKey((nint)light))
            return;
        var scene = light->GraphicsObject;
        if (scene == null || scene->RenderLight == null)
            return;
        var render = scene->RenderLight;
        var key = (ulong)light->Id.InstanceKey << 32 | light->SubId;
        var record = Record(light);
        if (record == null)
            return;
        var placed = $"inst:{level}:{KeyText(key)}";
        // Fog only keeps the source marks and nothing that moves, merges, splits or rescales a light.
        var real = Mode == LightMode.RealLight;
        var (offsets, share) = real ? fixes.Placements(record) : ([Vector3.Zero], 1f);
        var into = real ? fixes.Into(record, placed) : null;
        var point = real && fixes.Point(record, placed);
        var f = new Fixed
        {
            Key = key, Scene = (nint)scene, Position = scene->Position, Rotation = scene->Rotation, Scale = scene->Scale, Box = render->MaxRange,
            Shape = render->LightShape, RequestedActive = scene->IsVisible, Energy = real ? share * fixes.Energy(record, placed) : 1f,
            Off = into != null, Keeper = into != null ? Resolve(key, into) : 0,
        };
        var noSource = fixes.NoSource(record);
        // Every light is kept, also unchanged ones: a merge looks up the light it was folded into.
        f.Changed = noSource || f.Energy != 1f || f.Off || offsets[0] != Vector3.Zero || offsets.Length > 1 || point;
        lights[(nint)light] = f;
        if (!f.Changed)
            return;
        if (noSource)
            SceneLights.WithoutSource.Add((nint)scene);
        if (f.Off)
            setActiveHook!.Original((ILayoutInstance*)light, 0);   // our own suppression must not overwrite the game's request
        if (point && render->LightShape == LightShape.SpotLight)
        {
            // Whether the game reuses a spot's shadow for a point light is unknown, so shadowed spots stay spots.
            if ((render->LightFlags & (LightFlags.ObjectShadows | LightFlags.CharacterShadows)) == 0)
                render->LightShape = LightShape.PointLight;
            else
                shadowedSpots++;
        }
        f.Moved = offsets[0] != Vector3.Zero;
        Place(light, f, offsets[0]);
        // A split line (shape 5) is one short line per physical source, sharing the level line's length (its x scale).
        var scale = (int)f.Shape == 5 && offsets.Length > 1 ? f.Scale with { X = f.Scale.X / offsets.Length } : f.Scale;
        if (scale != f.Scale)
            light->SetScaleImpl(&scale);
        if (f.Energy != 1f)
        {
            Vector4 own;
            light->GetColor(&own);
            light->SetColor(&own);
        }
        scene->UpdateCulling();
        for (var i = 1; i < offsets.Length; i++)
            AddPart(light, f, offsets[i], scale);
        if (f.Keeper != 0)
            FitMergedBox(f.Keeper);
        FitMergedBox(key);
    }

    /// <summary>Moves a light by an offset in its own axes and units. Its clipping box stays where the level put it.</summary>
    private static void Place(LightLayoutInstance* light, Fixed f, Vector3 offset)
    {
        if (offset == Vector3.Zero)
            return;
        var metres = offset * f.Scale;
        var position = f.Position + Vector3.Transform(metres, f.Rotation);
        light->SetTranslationImpl(&position);
        if (HasBox(f.Box))
            light->GraphicsObject->RenderLight->MaxRange = Shifted(f.Box, -metres);
    }

    /// <summary>
    /// A split adds a light the level does not have. It copies the level light's settings and follows its colour and
    /// on/off state every frame (<see cref="FollowParts"/>).
    /// </summary>
    private void AddPart(LightLayoutInstance* light, Fixed f, Vector3 offset, Vector3 scale)
    {
        var source = light->GraphicsObject;
        SceneLight* part;
        // the name the game gives the lights it adds for cutscenes
        fixed (byte* name = "Client.System.Scheduler.Instance.LightObject\0"u8)
            part = SceneLight.Create(source->RenderLight->LightShape, name, null);
        if (part == null)
            return;
        var metres = offset * f.Scale;
        part->Position = f.Position + Vector3.Transform(metres, f.Rotation);
        part->Rotation = f.Rotation;
        part->Scale = scale;
        part->IsTransformChanged = true;
        CopySettings(part->RenderLight, source->RenderLight);
        part->RenderLight->MaxRange = HasBox(f.Box) ? Shifted(f.Box, -metres) : RenderLight.UnlimitedMaxRange;
        part->IsVisible = source->IsVisible;
        part->UpdateCulling();
        (f.Parts ??= new()).Add((nint)part);
        parts.Add(((nint)light, (nint)part));
    }

    /// <summary>The settings the game fills from the level's light data. The transform pointer, the bounds and the
    /// fade are the part's own.</summary>
    private static void CopySettings(RenderLight* to, RenderLight* from)
    {
        to->LightFlags = from->LightFlags;
        *(ushort*)((byte*)to + 0x1A) = *(ushort*)((byte*)from + 0x1A);
        to->Color = from->Color;
        to->Intensity = from->Intensity;
        to->ShadowPlaneNear = from->ShadowPlaneNear;
        to->ShadowPlaneFar = from->ShadowPlaneFar;
        to->FalloffType = from->FalloffType;
        to->FlatLightSkewAngleDegrees = from->FlatLightSkewAngleDegrees;
        to->FalloffFactor = from->FalloffFactor;
        to->SpotLightAngleDegrees = from->SpotLightAngleDegrees;
        to->AngularFalloffDegrees = from->AngularFalloffDegrees;
        to->Range = from->Range;
        to->CharacterShadowRange = from->CharacterShadowRange;
        // Dawntrail's light fields
        Buffer.MemoryCopy((byte*)from + 0xE0, (byte*)to + 0xE0, 0x28, 0x28);
        Buffer.MemoryCopy((byte*)from + 0x10C, (byte*)to + 0x10C, 0x0C, 0x0C);
        *((byte*)to + 0x11D) = *((byte*)from + 0x11D);
    }

    /// <summary>Split parts share their level light's energy, so they take its colour, range and visibility as it
    /// changes with the time of day.</summary>
    private void FollowParts()
    {
        foreach (var (light, p) in parts)
        {
            var from = ((LightLayoutInstance*)light)->GraphicsObject;
            var part = (SceneLight*)p;
            if (from == null || from->RenderLight == null || !lights.TryGetValue(light, out var owner) || (nint)from != owner.Scene)
            {
                part->IsVisible = false;
                continue;
            }
            var src = from->RenderLight;
            var dst = part->RenderLight;
            part->IsVisible = from->IsVisible;
            if (dst->Color == src->Color && dst->Intensity == src->Intensity && dst->Range == src->Range)
                continue;
            dst->Color = src->Color;
            dst->Intensity = src->Intensity;
            dst->Range = src->Range;
            dst->CharacterShadowRange = src->CharacterShadowRange;
            part->UpdateCulling();
        }
    }

    /// <summary>
    /// A merged light takes the largest clipping box of the lights folded into it, where the level puts that box. The
    /// box turns with the light, so a point light takes that light's rotation too; a spot or flat light, whose
    /// rotation shapes its light, takes it only if its rotation is already the same.
    /// </summary>
    private void FitMergedBox(ulong keeperKey)
    {
        var keeper = LightAt(keeperKey);
        if (keeper == null || !lights.TryGetValue((nint)keeper, out var k) || !HasBox(k.Box))
            return;
        var scene = keeper->GraphicsObject;
        if (scene == null || (nint)scene != k.Scene || scene->RenderLight == null)
            return;
        Fixed? best = null;
        foreach (var f in lights.Values)
            if (f.Keeper == keeperKey && HasBox(f.Box) && Volume(f.Box) > Volume(best?.Box ?? k.Box)
                && Vector3.Distance(PlacedAt(f), scene->Position) <= MergeReach)
                best = f;
        if (best == null)
            return;
        var point = scene->RenderLight->LightShape == LightShape.PointLight;
        if (!point && MathF.Abs(Quaternion.Dot(best.Rotation, scene->Rotation)) < 0.9999f)
        {
            boxesKept++;
            return;
        }
        var offset = Vector3.Transform(best.Position - (Vector3)scene->Position, Quaternion.Conjugate(best.Rotation));
        if (point)
        {
            var rotation = best.Rotation;
            keeper->SetRotationImpl(&rotation);
        }
        scene->RenderLight->MaxRange = Shifted(best.Box, offset);
        scene->UpdateCulling();
        k.Changed = k.BorrowedBox = true;
    }

    /// <summary>Where a folded light ended up after its own move; the merge reach is measured from there.</summary>
    private Vector3 PlacedAt(Fixed f)
    {
        var light = LightAt(f.Key);
        return light != null && (nint)light->GraphicsObject == f.Scene ? light->GraphicsObject->Position : f.Position;
    }

    /// <summary>Puts every fixed light back as the level placed it and removes the lights splits added.</summary>
    private void Restore()
    {
        setPropertiesHook?.Dispose();
        setColorHook?.Dispose();
        setActiveHook?.Dispose();
        destroyPrimaryHook?.Dispose();
        setPropertiesHook = null;
        setColorHook = null;
        setActiveHook = null;
        destroyPrimaryHook = null;
        foreach (var (p, f) in lights)
        {
            var light = (LightLayoutInstance*)p;
            Forget(light, f);
            if (!f.Changed)
                continue;
            var scene = light->GraphicsObject;
            if (scene == null || (nint)scene != f.Scene || scene->RenderLight == null)
                continue;
            var (position, rotation, scale) = (f.Position, f.Rotation, f.Scale);
            light->SetTranslationImpl(&position);
            light->SetRotationImpl(&rotation);
            light->SetScaleImpl(&scale);
            scene->RenderLight->MaxRange = f.Box;
            scene->RenderLight->LightShape = f.Shape;
            if (f.Energy != 1f)
            {
                Vector4 own;
                light->GetColor(&own);
                light->SetColor(&own);
            }
            if (f.Off)
                light->SetActive(f.RequestedActive);
            scene->UpdateCulling();
        }
        lights.Clear();
        added.Clear();
        readyLayout = null;
    }

    private void Forget(LightLayoutInstance* light, Fixed f)
    {
        SceneLights.WithoutSource.Remove(f.Scene);
        if (f.Parts == null)
            return;
        foreach (var p in f.Parts)
        {
            var part = (SceneLight*)p;
            part->CleanupRender();
            part->Dtor(1);
        }
        parts.RemoveAll(x => x.Light == (nint)light);
    }

    /// <summary>
    /// The light's record key: "lgb:level:key" when the level places it, "sgb:file#id" inside a shared group. A light
    /// in a group packs its own file id into the lowest used byte of its SubId; clearing that byte gives its group.
    /// </summary>
    private string? Record(LightLayoutInstance* light)
    {
        var layout = light->Layout;
        if (layout == null)
            return null;
        if (layout->TerritoryTypeId != levelTerritory)
        {
            levelTerritory = layout->TerritoryTypeId;
            var bg = Plugin.Data.GetExcelSheet<TerritoryType>().GetRowOrDefault(levelTerritory)?.Bg.ExtractText() ?? "";
            level = bg[(bg.LastIndexOf('/') + 1)..];
        }
        var sub = light->SubId;
        if (sub == 0)
            return $"lgb:{level}:{KeyText((ulong)light->Id.InstanceKey << 32)}";
        var shift = BitOperations.TrailingZeroCount(sub) & ~7;
        var group = Instance(layout, InstanceType.SharedGroup, (ulong)light->Id.InstanceKey << 32 | (sub & ~(0xFFu << shift)));
        if (group == null)
            return null;
        return $"sgb:{((SharedGroupLayoutInstance*)group)->GetPrimaryPath()}#{(sub >> shift) & 0xFF}";
    }

    /// <summary>The light another was folded into: a placed light's key, or a record in the same group copy.</summary>
    private static ulong Resolve(ulong key, string into)
    {
        var hash = into.IndexOf('#');
        if (into.StartsWith("sgb:", StringComparison.Ordinal) && hash > 0)
        {
            var sub = (uint)key;
            var shift = BitOperations.TrailingZeroCount(sub) & ~7;
            var id = uint.Parse(into[(hash + 1)..]);
            return key & ~(0xFFul << shift) | (ulong)id << shift;
        }
        var text = into[(into.LastIndexOf(':') + 1)..];
        return ulong.Parse(text[..8], System.Globalization.NumberStyles.HexNumber) << 32
               | ulong.Parse(text[9..], System.Globalization.NumberStyles.HexNumber);
    }

    private static string KeyText(ulong key) => $"{key >> 32:X8}.{(uint)key:X8}";

    private LightLayoutInstance* LightAt(ulong key) =>
        readyLayout == null ? null : (LightLayoutInstance*)Instance(readyLayout, InstanceType.Light, key);

    private static ILayoutInstance* Instance(LayoutManager* layout, InstanceType type, ulong key)
    {
        if (!layout->InstancesByType.TryGetValuePointer(type, out var map) || map->Value == null)
            return null;
        return map->Value->TryGetValuePointer(key, out var instance) ? instance->Value : null;
    }

    private static FFXIVClientStructs.STD.StdMap<ulong, FFXIVClientStructs.Interop.Pointer<ILayoutInstance>>* Lights(LayoutManager* layout) =>
        layout->InstancesByType.TryGetValuePointer(InstanceType.Light, out var map) ? map->Value : null;

    private static bool HasBox(AxisAlignedBounds box) => box.Max.X < RenderLight.UnlimitedMaxRange.Max.X;

    private static AxisAlignedBounds Shifted(AxisAlignedBounds box, Vector3 by) => new() { Min = (Vector3)box.Min + by, Max = (Vector3)box.Max + by };

    private static float Volume(AxisAlignedBounds b) => (b.Max.X - b.Min.X) * (b.Max.Y - b.Min.Y) * (b.Max.Z - b.Min.Z);

    private const string ModeSetting = "mode";

    private static string Label(LightMode m) => m switch
    {
        LightMode.Vanilla => "Vanilla",
        LightMode.FogOnly => "Fog only",
        _ => "Real light",
    };

    public override IReadOnlyDictionary<string, string>? Settings => new Dictionary<string, string> { [ModeSetting] = Mode.ToString() };

    public override string? SetSetting(string name, string value)
    {
        if (name != ModeSetting)
            return $"{Id} has no setting {name}";
        if (!Enum.TryParse<LightMode>(value, true, out var mode) || !Enum.IsDefined(mode))
            return $"mode: {string.Join(", ", Enum.GetNames<LightMode>())}";
        if (mode == Mode)
            return null;
        Mode = mode;
        // Every light goes back as the level placed it; the next frame applies the new mode to all of them.
        Restore();
        return null;
    }

    public override void DrawSettings(Action<string, string> set)
    {
        ImGui.SetNextItemWidth(220);
        if (ImGui.BeginCombo("Mode", Label(Mode)))
        {
            foreach (var v in Enum.GetValues<LightMode>())
                if (ImGui.Selectable(Label(v), v == Mode))
                    set(ModeSetting, v.ToString());
            ImGui.EndCombo();
        }
        if (ImGui.IsItemHovered())
            ImGui.SetTooltip("Vanilla: the game's lights untouched. Fog only: lights with no lamp stay out of the fog. "
                             + "Real light: lights placed on their lamps.");
    }

    public override object? DebugState => new
    {
        Mode = Mode.ToString(),
        Level = level,
        Lights = lights.Count,
        Changed = Count(f => f.Changed),
        Moved = Count(f => f.Moved),
        MergeBoxes = Count(f => f.BorrowedBox),
        NoSource = SceneLights.WithoutSource.Count,
        Off = Count(f => f.Off),
        Energy = Count(f => f.Energy != 1f),
        SplitParts = parts.Count,
        ShadowedSpotsKept = shadowedSpots,
        MergeBoxesKept = boxesKept,
        OffThread = offThread,
        Error = fixError,
    };

    private int Count(Func<Fixed, bool> which)
    {
        var n = 0;
        foreach (var f in lights.Values)
            n += which(f) ? 1 : 0;
        return n;
    }
}
