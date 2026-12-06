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
    /// The Water feature's reflections, bound around the water surface draws (stage 9, 0xC90403ED..0xC9FFFFFF): PS t23
    /// Lumina's depth pyramid (Features/Water/Reflections/HiZPass.cs, Shaders/Water/Reflections/hiz.hlsl: R32F, k =
    /// 1/w, mip L = closest of 2^L pixels); PS t24 the environment cube (Features/EnvProbe/EnvProbeService.cs:
    /// TextureCube RGBA16F, rgb radiance, a distance) and b11 its cbuffer ProbeFrame. Sampled with the water's own
    /// g_SamplerReflectionArray sampler (no sampler slot is left: s15 is the wave field's).
    /// </summary>
    public const uint SsrHiZ = 23;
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
    /// The Fog feature's volumetric light (Features/Fog/FogVolume.cs), bound for the game's fog draw (0xCA1FFFFE..
    /// 0xCA200001; Fog_GU.shcd uses t0..t3, s0..s3, b0..b3): PS b8 cbuffer VolumeFrame (also CS b8 in its own passes),
    /// t4 the integrated volume, s4 its linear clamp sampler; for the sun-visibility debug view (VOL_DEBUG 2) t5 the
    /// cascade atlas (RTM+0x128), t6 the game's sun mask (RTM+0x48), s5 a comparison sampler.
    /// </summary>
    public const uint VolumeFrame = 8;
    public const uint Volume = 4;
    public const uint VolumeSampler = 4;
    public const uint VolumeAtlas = 5;
    public const uint VolumeMask = 6;
    public const uint VolumeCompare = 5;

    public static IReadOnlyList<(string Name, string Value)> Defines { get; } =
    [
        ("SLOT_CAUSTICS_ALBEDO", $"t{CausticsAlbedo}"),
        ("SLOT_CAUSTICS_LIGHT", $"t{CausticsLight}"),
        ("SLOT_CAUSTICS_MAP", $"t{CausticsMap}"),
        ("SLOT_CAUSTICS_FRAME", $"b{CausticsFrame}"),
        ("SLOT_SSR_HIZ", $"t{SsrHiZ}"),
        ("SLOT_PROBE_COLOR", $"t{ProbeColor}"),
        ("SLOT_PROBE_FRAME", $"b{ProbeFrame}"),
        ("SLOT_SKY_MAP", $"t{SkyMap}"),
        ("SLOT_FOG_FRAME", $"b{FogFrame}"),
        ("SLOT_BLOOM", $"t{Bloom}"),
        ("SLOT_BLOOM_SAMPLER", $"s{BloomSampler}"),
        ("SLOT_SUN_MASK", $"t{SunMask}"),
        ("SLOT_CLOUD_SHADOW", $"t{CloudShadow}"),
        ("SLOT_PARAMS", $"b{Params}"),
        ("SLOT_WAVES_FRAME", $"b{WavesFrame}"),
        ("SLOT_WAVES_DISP", $"t{WavesDisplacement}"),
        ("SLOT_WAVES_SAMPLER", $"s{WavesSampler}"),
        ("SLOT_WAVES_BED", $"t{WavesBed}"),
        ("SLOT_VOLUME_FRAME", $"b{VolumeFrame}"),
        ("SLOT_VOLUME", $"t{Volume}"),
        ("SLOT_VOLUME_SAMPLER", $"s{VolumeSampler}"),
        ("SLOT_VOLUME_ATLAS", $"t{VolumeAtlas}"),
        ("SLOT_VOLUME_MASK", $"t{VolumeMask}"),
        ("SLOT_VOLUME_COMPARE", $"s{VolumeCompare}"),
    ];
}
