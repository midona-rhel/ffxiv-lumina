using FFXIVLumina.Core;

namespace FFXIVLumina.Features.Water;

/// <summary>
/// The Water feature's screen-space reflection (Water/Reflections/ssr.hlsli, reflection.hlsli): a per-pixel march along
/// the wave-bent reflected ray through the scene's view-space positions, sampling the scene colour where it hits. The
/// march is code in the water surface shader; this part builds the depth pyramid it walks (<see cref="HiZPass"/>) and,
/// while it runs, stops the game's own water reflection passes (<see cref="GameWaterReflection"/>), whose result the
/// replacement surface shader does not read.
/// </summary>
internal sealed class ReflectionsPart : WaterPart
{
    private readonly GameWaterReflection game = new();
    private readonly HiZPass hiz;

    public ReflectionsPart(FeatureManager manager)
    {
        hiz = new HiZPass(manager);
        manager.Profiler.Add("water", "C/9 Lumina Hi-Z build", HiZPass.BuildKey - 1, HiZPass.BuildKey + 1);
        // the parts of the game's stage-9 reflection work (from a frame dump): Hi-Z build 0x40000, its general SSR
        // (wet floors etc.) 0x40001..0x40004, the water reflection chain 0x40005..0x403E8
        manager.Profiler.Add(null, "C/9 game Hi-Z + general SSR", 0xC9040000, 0xC9040004);
        // the chain without Lumina's own passes inside it (Hi-Z 0x40300, cube resolve 0x40310): mask draws 0x40006,
        // trace draws 0x40328.., blurs and merge 0x403E8
        manager.Profiler.Add(null, "C/9 game water refl: mask", 0xC9040005, 0xC90402FF);
        manager.Profiler.Add(null, "C/9 game water refl: trace", 0xC9040311, 0xC90403E7);
        manager.Profiler.Add(null, "C/9 game water refl: blur + merge", 0xC90403E7, 0xC90403E9);
    }

    public override string Name => "reflections";

    public override string Status => Enabled ? game.State : "off (the game's water reflection)";

    public override object DebugState => new
    {
        gameReflection = game.State, shadersDiscarding = game.Swapped, riverDrawn = game.RiverSeen, hiZ = hiz.State,
    };

    protected override string? OnEnable() => hiz.Start();

    protected override void OnDisable()
    {
        game.Restore("reflections off: game's water reflection running");
        hiz.Stop();
    }

    public override void Update()
    {
        game.Update(Enabled);
        hiz.Update();
    }

    public override void Record(nint context) => hiz.Record(context);

    public override void Dispose()
    {
        game.Dispose();
        hiz.Dispose();
    }
}
