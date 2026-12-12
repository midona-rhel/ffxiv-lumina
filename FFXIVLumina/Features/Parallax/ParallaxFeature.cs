using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;

namespace FFXIVLumina.Features.Parallax;

/// <summary>
/// Replaces the game's parallax occlusion on background materials.
/// <list type="bullet">
/// <item>Everywhere: a corrected version of itself. <see cref="ParallaxPatch"/> rewrites the parallax pixel shaders'
/// DXBC with this feature's tunables (Shaders/Parallax/parallax.hlsli) on a worker, and their D3D objects are swapped
/// into the packages' Kernel shaders, so every draw that uses them gets ours. Two packages carry the same compiled
/// parallax: bg.shpk (objects: walls, paving, props; 1280 of 3850 pixel shaders) and terrain.shpk (zone terrain:
/// cliffs, rocks, ground; 160 of 486).</item>
/// <item>Terrain, with TESS_ON: real geometry instead (<see cref="TerrainTessellation"/>), and the terrain shaders'
/// parallax removed.</item>
/// </list>
/// Main thread only, except the builds and TerrainTessellation's render-thread patching.
/// </summary>
internal sealed unsafe class ParallaxFeature : Feature
{
    private const string TunableFile = "Parallax/parallax.hlsli";
    private const string TerrainPackage = "terrain.shpk";
    private const int CheckFrames = 60;

    private sealed class Target(string name)
    {
        public readonly string Name = name;
        public GameShaderSwap Swap = null!;
        public Dictionary<int, byte[]>? Originals;    // PS index → the game's DXBC, for the parallax ones
        public Dictionary<int, ShaderPackageFile.Resource[]>? Resources;   // their resources (names, slots)
        public Dictionary<int, nint>? Current;        // our D3D pixel shaders, by PS index
        public nint Package, FirstPs;
        public int Count, Problems;
    }

    private readonly Target[] targets = [new("bg.shpk"), new(TerrainPackage)];
    private Target Terrain => targets[1];
    private ShaderProgram<TerrainTessellation.Objects> tessProgram = null!;
    private TerrainTessellation tess = null!;
    private Task<Dictionary<int, nint>[]>? building;
    private (ParallaxPatch.Settings Patch, bool Tess) buildingSettings, currentSettings;
    private int frame;
    private string state = "off", tessError = "";

    public override string Id => "parallax";
    public override string Title => "Parallax";
    public override string Summary =>
        "Fixes the game's parallax on terrain, rocks, walls and paving, and can give terrain real geometry near the camera instead.";
    public override bool ChangesGameDraws => true;
    public override IReadOnlyList<string> TunableFiles => [TunableFile];

    public override string Status => !Enabled ? "off (the game's parallax)"
        : state + (currentSettings.Tess ? $"; terrain tessellation: {(tessError != "" ? tessError : tess.Status)}" : "");

    protected override void Setup()
    {
        foreach (var t in targets)
            t.Swap = SwapGameShaders(() => [.. Resident(t.Name, out var ps, out _) != 0 ? ps : []]);
        tessProgram = AddShaders<TerrainTessellation.Objects>("Parallax/terrain_tess.hlsl", (b, o) =>
        {
            for (var v = 0; v < TerrainTessellation.Variants; v++)
                if (TerrainTessellation.Valid(v))
                {
                    o->Shaders[v * 2] = b.Hull("HSMain", TerrainTessellation.Defines(v));
                    o->Shaders[v * 2 + 1] = b.Domain("DSMain", TerrainTessellation.Defines(v));
                }
        });
        tess = new TerrainTessellation(this, tessProgram);
    }

    protected override string? OnEnable()
    {
        var probe = new ParallaxPatch.Settings(true, 8, 42, 1, false);
        foreach (var t in targets.Where(t => t.Originals == null))
        {
            var path = $"shader/sm5/shpk/{t.Name}";
            var bytes = Plugin.Data.GetFile(path)?.Data;
            if (bytes == null)
                return $"cannot read {path}";
            var file = ShaderPackageFile.Parse(bytes);
            var ps = file.Shaders["ps"];
            t.Originals = new Dictionary<int, byte[]>();
            t.Resources = new Dictionary<int, ShaderPackageFile.Resource[]>();
            for (var i = 0; i < ps.Count; i++)
                if (ParallaxPatch.Apply(ps[i], probe) != null)
                {
                    t.Originals[i] = ps[i];
                    t.Resources[i] = file.Resources["ps"][i];
                }
        }
        Build();
        return null;
    }

    protected override void OnDisable()
    {
        tess.Stop();
        if (building != null)
        {
            try
            {
                foreach (var set in building.Result)
                    Release(set);   // switched off while building: wait for it, then free what it made
            }
            catch (AggregateException)
            {
            }
            building = null;
        }
        foreach (var t in targets)
        {
            Forget(t);
            Release(t.Current);
            t.Current = null;
        }
        currentSettings = default;
        state = "off";
    }

    public override void ShadersChanged()
    {
        if (Enabled && Read() != (building != null ? buildingSettings : currentSettings))
            Build();
    }

    protected override void OnReady() => tess.Rebuilt();

    public override void Dispose()
    {
        if (Enabled)
            OnDisable();
        tess.Dispose();
    }

    private float V(string name, float fallback) => Host.Values.TryGetValue(name, out var v) ? v : fallback;

    private (ParallaxPatch.Settings, bool) Read() =>
        (new ParallaxPatch.Settings(V("PARALLAX_ON", 1) >= 0.5f, MathF.Round(V("PARALLAX_STEPS", 12)),
                                    MathF.Round(V("PARALLAX_GRAZING_STEPS", 36)), V("PARALLAX_FALLOFF", 2),
                                    V("PARALLAX_CLAMP", 1) >= 0.5f),
         V("TESS_ON", 1) >= 0.5f);

    /// <summary>Rewrites and creates every parallax shader with the current settings, on a worker (one build at a time:
    /// a change made meanwhile is built when this one ends). With tessellation on, the terrain's parallax is removed.</summary>
    private void Build()
    {
        if (building != null)
            return;
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
        {
            state = "no D3D11 device";
            return;
        }
        var dev = (nint)device->D3D11Forwarder;
        var sources = targets.Select(t => t.Originals!).ToArray();
        buildingSettings = Read();
        var perTarget = targets.Select(t => t == Terrain && buildingSettings.Tess
            ? buildingSettings.Patch with { On = false } : buildingSettings.Patch).ToArray();
        state = "building the parallax shaders";
        building = Task.Run(() =>
        {
            var made = sources.Select(s => new Dictionary<int, nint>(s.Count)).ToArray();
            try
            {
                for (var k = 0; k < sources.Length; k++)
                    foreach (var (index, dxbc) in sources[k])
                    {
                        var code = ParallaxPatch.Apply(dxbc, perTarget[k])
                                   ?? throw new InvalidOperationException($"ps{index}: not patchable");
                        var shader = D3D11.CreateShader(dev, D3D11.CreatePixelShaderIndex, code, out var hr);
                        if (shader == 0)
                            throw new InvalidOperationException($"ps{index}: CreatePixelShader hr 0x{hr:X8}");
                        made[k][index] = shader;
                    }
            }
            catch
            {
                foreach (var s in made.SelectMany(m => m.Values))
                    D3DCompiler.Release(s);
                throw;
            }
            return made;
        });
    }

    private void Release(Dictionary<int, nint>? shaders)
    {
        if (shaders == null)
            return;
        foreach (var s in shaders.Values)
            RetireObject(s);
    }

    public override void Update()
    {
        if (!Enabled)
            return;
        var force = false;
        if (building is { IsCompleted: true } task)
        {
            building = null;
            if (task.IsFaulted)
            {
                state = $"failed: {task.Exception?.GetBaseException().Message}";
                Log.Error($"parallax: {state}");
                return;
            }
            for (var k = 0; k < targets.Length; k++)
            {
                Release(targets[k].Current);   // retired after a few frames: the slots get the new set below first
                targets[k].Current = task.Result[k];
            }
            currentSettings = buildingSettings;
            force = true;
            if (Read() != currentSettings)
                Build();
        }
        // the tessellation waits for its shaders; once they are built it starts at the next check
        if (!force && ++frame < CheckFrames && (!currentSettings.Tess || tess.Active || tessProgram.Current == null))
            return;
        frame = 0;
        foreach (var t in targets)
            Apply(t, force);
        UpdateTessellation(force);
        var s = currentSettings.Patch;
        state = string.Join(", ", targets.Select(t => $"{t.Name} {t.Count}" + (t.Problems > 0 ? $" ({t.Problems} left alone: {t.Swap.Problem})" : "")))
                + (s.On ? $" parallax shaders: {s.Steps} + {s.GrazingSteps} steps, falloff {s.Falloff:0.#}, "
                          + (s.Clamp ? "grazing shift capped" : "grazing shift as the game's")
                        : " shaders with the parallax removed");
    }

    private void UpdateTessellation(bool force)
    {
        if (!currentSettings.Tess || Terrain.Package == 0)
        {
            tess.Stop();
            tessError = "";
            return;
        }
        if (tess.Active && !force)
            return;
        var pkg = Resident(TerrainPackage, out var ps, out var vs);
        if (pkg == 0)
            return;
        tessError = tess.Start(ps, vs, Terrain.Resources!, out var error) ? "" : error ?? "waiting for its shaders";
    }

    public override void Record(nint context)
    {
        if (!currentSettings.Tess)
            return;
        var camera = Host.PerspectiveCamera;
        var (_, height) = Host.Geometry.RenderSize;
        if (camera == null || height == 0)
            return;
        tess.SetParameters(camera.ProjectionMatrix.M22 * height * 0.5f, V("TESS_TARGET_PX", 8), V("TESS_MAX_FACTOR", 16),
                           V("TESS_FADE_START", 15), V("TESS_FADE_END", 40), V("TESS_TILE_YALMS", 8),
                           V("TESS_DEPTH", 1), V("TESS_CENTER", 0.5f));
    }

    /// <summary>Puts our shaders into the package's resident Kernel pixel shaders: a new set, or a package the game
    /// (re)loaded since the last check.</summary>
    private void Apply(Target t, bool force)
    {
        if (t.Current == null)
            return;
        var pkg = Resident(t.Name, out var ps, out _);
        var first = ps.Length > 0 ? ps[0] : 0;
        if (!force && pkg == t.Package && first == t.FirstPs)
            return;
        if (pkg == 0)
        {
            Forget(t);
            if (t == Terrain)
                tess.Stop();
            return;
        }
        if (pkg != t.Package || first != t.FirstPs)
        {
            t.Swap.Refresh();   // reloaded: forget the old kernels
            if (t == Terrain)
                tess.Stop();   // its kernels are gone: started again below
        }
        t.Count = t.Problems = 0;
        foreach (var (index, ours) in t.Current)
        {
            if (index >= ps.Length || ps[index] == 0)
                continue;
            if (t.Swap.Put(ps[index], ours, $"{t.Name} ps{index}"))
                t.Count++;
            else
                t.Problems++;
        }
        t.Package = pkg;
        t.FirstPs = first;
    }

    private static void Forget(Target t)
    {
        t.Swap.Restore();
        t.Package = t.FirstPs = 0;
        t.Count = 0;
    }

    private static nint Resident(string name, out nint[] ps, out nint[] vs)
    {
        ps = vs = [];
        var manager = Manager.Instance();
        if (manager == null)
            return 0;
        var handles = manager->ShaderManager.ShaderPackageResourceHandles;
        for (var i = 0; i < handles.Length; i++)
        {
            var handle = handles[i].Value;
            if (handle == null || handle->ShaderPackage == null || !handle->FileName.ToString().EndsWith("/" + name))
                continue;
            var p = handle->ShaderPackage;
            ps = Vector((nint*)p->PixelShaders.Vector.First, (nint*)p->PixelShaders.Vector.Last);
            vs = Vector((nint*)p->VertexShaders.Vector.First, (nint*)p->VertexShaders.Vector.Last);
            return (nint)p;
        }
        return 0;
    }

    private static nint[] Vector(nint* first, nint* last) =>
        first == null || last < first ? [] : new ReadOnlySpan<nint>(first, (int)(last - first)).ToArray();
}
