using System;
using System.Collections.Generic;

namespace FFXIVLumina.Core;

/// <summary>
/// The D3D11 slots Lumina binds its own inputs at, in one place. The water shaders use up to t16 and s14 (every
/// variant's RDEF), and a slot bound before the water surface stays bound through its draws.
/// Every replacement shader is compiled with <see cref="Defines"/>, so HLSL writes register(SLOT_SUN_MASK), never a number.
/// </summary>
internal static class TextureSlots
{
    /// <summary>PS t20: the water's sun-shadow mask, RTM+0xC0 (R8, 1 = lit), bound around stage 9 by the Water feature.</summary>
    public const uint SunMask = 20;

    /// <summary>PS and DS b13: cbuffer LuminaParams, the float tunables (<see cref="ParamBuffer"/>). The water PS use b0..b6.</summary>
    public const uint Params = 13;

    /// <summary>
    /// The Water feature's FFT wave field (Features/Water/Waves/WavesPart.cs), bound from the end of stage 3 through
    /// the water Z draws of stage A (the water draws of stages 4, 9 and A tessellate): HS/DS/PS b12 cbuffer WavesFrame,
    /// DS/PS t21 the field (Texture2DArray: per layer a slice of slopes, height and slope variance and a slice of
    /// horizontal displacement and whitecap foam; Shaders/Water/Waves/ocean.hlsli), s15 its sampler (the water PS use
    /// s0..s14; s15 is the last). OceanResources.BindDraw sets two SRVs from t21, so t22 is cleared with it. The water
    /// DS (WaterDS.shcd) uses only b0, b2, b3, t0, s0.
    /// </summary>
    public const uint WavesFrame = 12;
    public const uint WavesDisplacement = 21;
    public const uint WavesSampler = 15;

    /// <summary>DS and PS t28: the zone bed map (the zone bake, Water/Shore/ZoneBakeService.cs, else Skylighting's
    /// TopDownCapture; R32F world y) for the water depth under the waves, bound with the wave field (the water shaders
    /// use up to t16).</summary>
    public const uint WavesBed = 28;

    /// <summary>
    /// The env cube (Features/EnvProbe/EnvProbeService.cs), bound for the PS that read it: t24 the cube (TextureCube
    /// RGBA16F, rgb radiance, a distance) and b11 its cbuffer ProbeFrame (Shaders/Water/EnvProbe/probe.hlsli).
    /// </summary>
    public const uint ProbeColor = 24;
    public const uint ProbeFrame = 11;

    /// <summary>
    /// PS t26: the Sky feature's map of the game's sky (Shaders/Sky/sky_map.hlsl, RGBA16F, mips), bound around the water
    /// surface draws (0xC90403EF..0xC9FFFFFF), sampled with the water's g_SamplerReflectionArray sampler.
    /// </summary>
    public const uint SkyMap = 26;

    /// <summary>
    /// PS b10: the Fog feature's cbuffer FogFrame (Shaders/Fog/atmosphere.hlsli: the game fog's constants of the last
    /// frame), bound around the water surface draws (0xC90403EE..0xC9FFFFFF) so reflections get the same atmosphere.
    /// </summary>
    public const uint FogFrame = 10;

    /// <summary>
    /// PS t27: the Bloom feature's blurred image (Shaders/Bloom/composite.hlsli, half size), bound from 0xCDFFFFF8
    /// (before stage D's post) to 0xCE000001, read by Lumina's tone map (ToneMapping.shcd's slot, t0/t1 only).
    /// </summary>
    public const uint Bloom = 27;

    /// <summary>PS t29: the Bloom feature's blurred emissive glare (half size, sqrt encoded), bound with <see cref="Bloom"/>.</summary>
    public const uint BloomGlare = 29;

    /// <summary>PS s14: the Bloom feature's linear clamp sampler for <see cref="Bloom"/>, bound over the same keys (the
    /// water PS use s14 only in stage 9; the post shaders of stage D use s0..s1).</summary>
    public const uint BloomSampler = 14;

    /// <summary>
    /// The Water feature's caustics (Features/Water/Caustics/CausticsPart.cs), bound around the water surface draws
    /// (0xC90403F1..0xC9FFFFFF): PS t17 G-buffer 2 (albedo, RTM+0x30), t18 LightDiffuse (RTM+0x58), t19 the caustic
    /// map, b9 cbuffer CausticsFrame (the water PS use up to t16 and b0..b6).
    /// </summary>
    public const uint CausticsAlbedo = 17;
    public const uint CausticsLight = 18;
    public const uint CausticsMap = 19;
    public const uint CausticsFrame = 9;

    /// <summary>PS t30: the game's cloud-shadow map, RTM+0x250 (256², B8G8R8A8: .xy near, .zw far, as its directional
    /// lighting reads it), bound with the sun mask around stage 9 by the Water feature for the sun glint.</summary>
    public const uint CloudShadow = 30;

    /// <summary>
    /// The Fog feature's volumetric light (Features/Fog/FogFeature.cs, FogVolume.cs), bound for the game's fog draw
    /// (moved after the VFX: 0xCBFFFFF8..0xCBFFFFFB, else 0xCA1FFFFF..0xCA200001; Fog_GU.shcd uses t0..t3, s0..s3,
    /// b0..b3): PS b12 cbuffer VolumeFrame (also CS b12 in its own passes), t23 the integrated volume, s12 its linear
    /// clamp sampler; for the sun-visibility debug view (VOL_DEBUG 2) t25 the cascade atlas (RTM+0x128), t31 the game's
    /// sun mask (RTM+0x48), s13 a comparison sampler.
    /// High slots: when the engine binds the fog draw it nulls the slots the previous draw's shader used that Fog_GU
    /// does not, and after the move that previous draw is a VFX (seen binding t0..t6, b0..b8, s0..s6), which would wipe
    /// low slots bound before it.
    /// </summary>
    public const uint VolumeFrame = 12;
    public const uint Volume = 23;
    public const uint VolumeSampler = 12;
    public const uint VolumeAtlas = 25;
    public const uint VolumeMask = 31;
    public const uint VolumeCompare = 13;

    [Flags]
    private enum Stage { Pixel = 1, Hull = 2, Domain = 4, Compute = 8 }
    private readonly record struct Slot(string Name, char Kind, uint First, Stage Stages, uint Start, uint End, uint Count = 1);

    private const uint WaterStart = 0xC90403EC, WaterEnd = 0xCA000000;
    private const uint WaveStart = 0xC3FFFFF0, WaveEnd = 0xCA0000F1;
    private const uint FogStart = 0xCA1FFFEF, FogEnd = 0xCBFFFFFC;
    private const uint BloomStart = 0xCDFFFFF8, BloomEnd = 0xCE000002;
    private const Stage WaterStages = Stage.Pixel | Stage.Domain;

    private static readonly Slot[] slots =
    [
        new("SLOT_CAUSTICS_ALBEDO", 't', CausticsAlbedo, Stage.Pixel, WaterStart, WaterEnd),
        new("SLOT_CAUSTICS_LIGHT", 't', CausticsLight, Stage.Pixel, WaterStart, WaterEnd),
        new("SLOT_CAUSTICS_MAP", 't', CausticsMap, Stage.Pixel, WaterStart, WaterEnd),
        new("SLOT_CAUSTICS_FRAME", 'b', CausticsFrame, Stage.Pixel, WaterStart, WaterEnd),
        new("SLOT_PROBE_COLOR", 't', ProbeColor, Stage.Pixel, WaterStart, WaterEnd),
        new("SLOT_PROBE_FRAME", 'b', ProbeFrame, Stage.Pixel, WaterStart, WaterEnd),
        new("SLOT_SKY_MAP", 't', SkyMap, Stage.Pixel, WaterStart, FogEnd),
        new("SLOT_FOG_FRAME", 'b', FogFrame, Stage.Pixel, WaterStart, WaterEnd),
        new("SLOT_BLOOM", 't', Bloom, Stage.Pixel, BloomStart, BloomEnd),
        new("SLOT_BLOOM_GLARE", 't', BloomGlare, Stage.Pixel, BloomStart, BloomEnd),
        new("SLOT_BLOOM_SAMPLER", 's', BloomSampler, Stage.Pixel, BloomStart, BloomEnd),
        new("SLOT_SUN_MASK", 't', SunMask, Stage.Pixel, WaterStart, WaterEnd),
        new("SLOT_CLOUD_SHADOW", 't', CloudShadow, Stage.Pixel, WaterStart, WaterEnd),
        new("SLOT_PARAMS", 'b', Params, WaterStages | Stage.Compute, 0, uint.MaxValue),
        new("SLOT_WAVES_FRAME", 'b', WavesFrame, WaterStages | Stage.Hull, WaveStart, WaveEnd),
        new("SLOT_WAVES_DISP", 't', WavesDisplacement, WaterStages, WaveStart, WaveEnd, Count: 2),
        new("SLOT_WAVES_SAMPLER", 's', WavesSampler, WaterStages, WaveStart, WaveEnd),
        new("SLOT_WAVES_BED", 't', WavesBed, WaterStages, WaveStart, WaveEnd),
        new("SLOT_VOLUME_FRAME", 'b', VolumeFrame, Stage.Pixel | Stage.Compute, FogStart, FogEnd),
        new("SLOT_VOLUME", 't', Volume, Stage.Pixel, FogStart, FogEnd),
        new("SLOT_VOLUME_SAMPLER", 's', VolumeSampler, Stage.Pixel, FogStart, FogEnd),
        new("SLOT_VOLUME_ATLAS", 't', VolumeAtlas, Stage.Pixel, FogStart, FogEnd),
        new("SLOT_VOLUME_MASK", 't', VolumeMask, Stage.Pixel, FogStart, FogEnd),
        new("SLOT_VOLUME_COMPARE", 's', VolumeCompare, Stage.Pixel, FogStart, FogEnd),
    ];

    public static IReadOnlyList<(string Name, string Value)> Defines { get; } = BuildDefines();

    private static List<(string Name, string Value)> BuildDefines()
    {
        var defines = new List<(string, string)>(slots.Length);
        for (int i = 0; i < slots.Length; i++)
        {
            var a = slots[i];
            for (int j = 0; j < i; j++)
            {
                var b = slots[j];
                Stage stages = a.Stages & b.Stages;
                if (a.Kind == b.Kind && stages != 0 && a.Start < b.End && b.Start < a.End
                    && a.First < b.First + b.Count && b.First < a.First + a.Count)
                    throw new InvalidOperationException($"{a.Name} and {b.Name} overlap at {a.Kind}{Math.Max(a.First, b.First)} ({stages})");
            }
            defines.Add((a.Name, $"{a.Kind}{a.First}"));
        }
        return defines;
    }
}
