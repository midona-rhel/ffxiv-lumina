using System;
using FFXIVClientStructs.FFXIV.Client.Graphics.Environment;
using FFXIVLumina.Native;
using RenderManager = FFXIVClientStructs.FFXIV.Client.Graphics.Render.Manager;

namespace FFXIVLumina.Core;

/// <summary>
/// What the game's environment (weather) says this frame, for features to drive their shaders with.
/// Wind: EnvState.Wind {Direction, Angle, Speed} at EnvState+0x1D8 (EnvState at EnvManager+0x58), filled from the zone's
/// weather data and blended over weather changes. ClientStructs does not name these fields.
/// The weather (<see cref="State"/>): one snapshot per frame of the game's own weather, its change and what it blends,
/// which the weather-driven features map to their parameters without clocks of their own.
/// Main thread.
/// </summary>
internal static unsafe class GameEnvironment
{
    private const int EnvStateOffset = 0x58;
    private const int WindOffset = 0x1D8;

    public readonly record struct Wind(float Direction, float Angle, float Speed);

    // ---- the weather snapshot: one reading per frame that every weather-driven feature maps to its own parameters,
    // with no clock of its own ----

    /// <summary>
    /// The game's weather this frame (<see cref="State"/>). The environment (EnvState) is what the game blends over a
    /// weather change, an env-space change (caves, interiors) and the time of day, so its values are used as they come;
    /// the transition fields only say which change runs and how far it is.
    /// </summary>
    /// <param name="Asked">EnvManager+0x27 (ClientStructs ActiveWeather): the weather asked for; flips as a change starts.</param>
    /// <param name="Shown">EnvManager+0x26: the weather the environment shows or blends toward (0 when
    /// the asked weather is not in this zone's table, which then renders the default environment).</param>
    /// <param name="From">The weather shown before the running (or the last) change. The game keeps none: remembered here.</param>
    /// <param name="Transitioning">A weather change runs: +0x14 (ActiveTransitionTime, its length) &gt; 0 and +0x1C &lt; 1.</param>
    /// <param name="Progress">+0x1C (TransitionProgress) while one runs, linear as the game blends; 1 when none runs.</param>
    /// <param name="Length">+0x14, seconds; 0 when none runs.</param>
    /// <param name="RainAmount">The environment's raindrops (EnvState+0x170, EnvManager+0x1C8): the game's own "is it
    /// raining" test reads it (&gt; 0). The game blends it, except that it snaps when the rain texture id (+0x30 of the
    /// block) differs; during a change where the id differs from the one before it, the snap is
    /// stepped by the game's own Progress from the value before the change.</param>
    /// <param name="Rain">How hard it rains, 0..<see cref="RainMax"/>: RainAmount × <see cref="RainPerAmount"/>.</param>
    /// <param name="Wind">EnvState.Wind as the game blends it; null without an environment.</param>
    /// <param name="BackgroundWetness">The game's own background wetness: g_WetnessParameter[0].x (bg PS b4) of a
    /// background G-buffer draw of the last published frame, which the game raises in rain and lowers after it, and
    /// which its background shaders write into G1.a (× upward facing × baked sky visibility). 0 until read in this zone (not NaN: /feature serialises it); the last reading is kept while no background draw
    /// has it (<see cref="WetnessSource"/> says which).</param>
    public readonly record struct WeatherState(
        byte Asked, byte Shown, byte From, bool Transitioning, float Progress, float Length,
        float RainAmount, float Rain, Wind? Wind, float BackgroundWetness);

    /// <summary>The one place the game's rain amount is given a physical scale. The game's raindrops for weather 7 (Rain) read 0.5 in Kugane and 0.6 in
    /// Western Thanalan; 0.5 is taken as intensity 1 (moderate rain, RainFeature.RainRateAtOne mm/h). The scale of the
    /// other rain weathers is unverified.</summary>
    public const float RainPerAmount = 2f, RainMax = 1.5f;

    private const int ShownOffset = 0x26, RainTextureOffset = 0x30;
    // the background G-buffer draws of stage 2: plain BG at order 0x600000.., special BG (dithered, dissolving,
    // flagged) at 0..; g_WetnessParameter is bg PS b4
    private const uint PlainBgFrom = 0xC2600000, PlainBgTo = 0xC2800000, SpecialBgFrom = 0xC2000000, SpecialBgTo = 0xC2200000;
    private const int WetnessSlot = 4;
    // by name, not slot alone: some BG shaders have another cbuffer at b4 (a plane equation), which would otherwise be
    // read as the wetness whenever such a shader is the first one drawn. A shader's cbuffer descriptor carries the
    // name's runtime id (HandleManager); the shader packages map name CRCs to those ids (ShaderPackage.Constants).
    private const uint WetnessCrc = 0x4D9F3ACD;   // Client::Graphics::crc32("g_WetnessParameter")
    private static uint lastHeldId;               // diagnostics: what b4 held at the last miss
    private static uint wetnessId;                // its id this session, 0 until a loaded package lists it

    private static readonly DrawConstants Constants = new();
    private static long stateFrame = -1;
    private static WeatherState state;
    private static bool haveLast, wasTransitioning;
    private static byte lastShown, fromWeather;
    private static float lastRain, fromRain, wetness;
    private static System.Numerics.Vector4 lastWetnessValue;
    private static bool lastWetnessRead;   // WetnessSource holds the text of lastWetnessValue
    private static uint lastRainTexture, fromRainTexture;

    /// <summary>What the background wetness reading found last (debug).</summary>
    public static string WetnessSource { get; private set; } = "not read yet";

    /// <summary>The game's weather this frame, read once per frame (main thread).</summary>
    public static WeatherState State
    {
        get
        {
            var f = FFXIVClientStructs.FFXIV.Client.System.Framework.Framework.Instance();
            var frame = f == null ? 0 : (long)f->FrameCounter;
            if (frame != stateFrame)
            {
                stateFrame = frame;
                state = ReadState();
            }
            return state;
        }
    }

    private static WeatherState ReadState()
    {
        var manager = EnvManager.Instance();
        if (manager == null)
        {
            // title screen, loading: the next environment starts afresh (a zone change is not a weather change)
            haveLast = wasTransitioning = false;
            wetness = 0f;
            WetnessSource = "no environment";
            return new WeatherState(0, 0, 0, false, 1, 0, 0, 0, null, 0f);
        }
        var m = (byte*)manager;
        var length = manager->ActiveTransitionTime;
        var progress = manager->TransitionProgress;
        var shown = m[ShownOffset];
        var transitioning = float.IsFinite(length) && float.IsFinite(progress) && length > 0 && progress < 1;
        progress = transitioning ? Math.Clamp(progress, 0f, 1f) : 1f;

        var block = m + EnvStateOffset + RainOffset;
        var rain = *(float*)block;
        rain = float.IsFinite(rain) ? Math.Max(rain, 0f) : 0f;
        var rainTexture = *(uint*)(block + RainTextureOffset);

        if (!haveLast)
        {
            haveLast = true;
            fromWeather = shown;
        }
        else if (shown != lastShown || (transitioning && !wasTransitioning))
        {
            // a change starts: what it starts from is last frame's (the game may already have snapped this frame)
            if (shown != lastShown)
                fromWeather = lastShown;
            fromRain = lastRain;
            fromRainTexture = lastRainTexture;
        }
        lastShown = shown;
        lastRain = rain;
        lastRainTexture = rainTexture;
        wasTransitioning = transitioning;

        var amount = transitioning && rainTexture != fromRainTexture ? fromRain + (rain - fromRain) * progress : rain;
        ReadBackgroundWetness();
        return new WeatherState(manager->ActiveWeather, shown, fromWeather, transitioning, progress,
            transitioning ? length : 0, amount, Math.Clamp(amount * RainPerAmount, 0f, RainMax), ReadWind(), wetness);
    }

    /// <summary>g_WetnessParameter[0].x of the first background G-buffer draw (plain, else special) of the last
    /// published main view (<see cref="DrawConstants"/>). Kept as it was when there is none.</summary>
    private static void ReadBackgroundWetness()
    {
        lastWetnessRead = WetnessSource.StartsWith("bg draw", StringComparison.Ordinal) && lastWetnessRead;
        if (wetnessId == 0 && (wetnessId = NameId(WetnessCrc)) == 0)
        {
            WetnessSource = "g_WetnessParameter in no loaded shader package (last reading kept)";
            return;
        }
        var value = stackalloc System.Numerics.Vector4[1];
        ModuleInfo.BeginReadScope();
        try
        {
            if (!Constants.BeginFrame())
            {
                WetnessSource = "no main-view list (last reading kept)";
                return;
            }
            if (!(Constants.Find(PlainBgFrom, PlainBgTo, WetnessSlot, 1, out var draw, wetnessId)
                  || Constants.Find(SpecialBgFrom, SpecialBgTo, WetnessSlot, 1, out draw, wetnessId)))
            {
                // diagnostics: what the first background draw has at that slot instead (text rebuilt only when it changes)
                var other = Constants.Find(PlainBgFrom, PlainBgTo, WetnessSlot, 1, out var any)
                            || Constants.Find(SpecialBgFrom, SpecialBgTo, WetnessSlot, 1, out any);
                var held = other ? Constants.NameAt(any, WetnessSlot) : uint.MaxValue;
                if (held != lastHeldId || !WetnessSource.StartsWith("no background", StringComparison.Ordinal))
                    WetnessSource = other
                        ? $"no background draw with g_WetnessParameter (id 0x{wetnessId:X}; b{WetnessSlot} holds 0x{held:X}; last reading kept)"
                        : "no background draw with g_WetnessParameter (last reading kept)";
                lastHeldId = held;
                return;
            }
            if (!Constants.Read(draw, WetnessSlot, 1, value) || !float.IsFinite(value->X))
            {
                WetnessSource = "g_WetnessParameter not readable (last reading kept)";
                return;
            }
            wetness = value->X;
            if (*value != lastWetnessValue || !lastWetnessRead)   // the text only when it changes (no per-frame string)
                WetnessSource = $"bg draw: {value->X:0.###} {value->Y:0.###} {value->Z:0.###} {value->W:0.###} (id 0x{wetnessId:X})";
            (lastWetnessValue, lastWetnessRead) = (*value, true);
        }
        finally
        {
            ModuleInfo.EndReadScope();
        }
    }

    /// <summary>The runtime name id of the constant whose name CRC is <paramref name="crc"/>, from the first loaded shader
    /// package that lists it; 0 if none does.</summary>
    private static uint NameId(uint crc)
    {
        var m = RenderManager.Instance();
        if (m == null)
            return 0;
        var handles = m->ShaderManager.ShaderPackageResourceHandles;
        for (var i = 0; i < handles.Length; i++)
        {
            var handle = handles[i].Value;
            if (handle == null || handle->ShaderPackage == null)
                continue;
            foreach (ref readonly var c in handle->ShaderPackage->ConstantsSpan)
                if (c.CRC == crc && c.Id != 0)
                    return c.Id;
        }
        return 0;
    }

    /// <summary>The weather id the environment is showing (or blending to); 0 without an environment.</summary>
    public static byte Weather()
    {
        var manager = EnvManager.Instance();
        return manager == null ? (byte)0 : manager->ActiveWeather;
    }

    /// <summary>
    /// Switches the weather for testing (EnvManager.ActiveWeather and TransitionTime). Not held: the
    /// game's own weather schedule, or a plugin that holds the weather, may change it back.
    /// </summary>
    public static bool SetWeather(byte id, float transitionSeconds)
    {
        var manager = EnvManager.Instance();
        if (manager == null)
            return false;
        manager->ActiveWeather = id;
        manager->TransitionTime = transitionSeconds;
        return true;
    }

    /// <summary>
    /// The game's directional light this frame: xyz its colour × intensity (the env light's Render::Light at
    /// EnvManager+0x8A0, ColorIntensity at +0x28: rgb, intensity; what the deferred directional light shades with),
    /// w the share of it that is the sun. The env light is the sun by day and the moon by night: its colour is EnvState's
    /// sunlight colour squared (EnvState+0x20) by day and its moonlight colour squared (+0x2C) by night, both stored as
    /// square roots (read live: day (0.63, 0.87, 1)² = env (0.40, 0.75, 1); night in rain (0.42, 0.51, 0.70)² = env
    /// (0.18, 0.26, 0.49)). Share = the sun colour's luminance (squared) over the light's, at most 1: 1 by day, about
    /// 0.02 at night (the sunlight colour is then near black), between while the light turns from one to the other.
    /// Zero without an environment.
    /// </summary>
    public static System.Numerics.Vector4 ReadSunLight()
    {
        var m = (byte*)EnvManager.Instance();
        if (m == null)
            return default;
        var light = *(byte**)(m + EnvLightOffset);
        if (light == null)
            return default;
        var c = (float*)(light + LightColorOffset);
        var sun = (float*)(m + EnvStateOffset + SunlightOffset);
        // the sun's colour (squared, as the light gets it) over the light's own: 1 when the light is the sun
        var ls = 0.2126f * sun[0] * sun[0] + 0.7152f * sun[1] * sun[1] + 0.0722f * sun[2] * sun[2];
        var ll = 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
        var share = ll > 1e-6f ? Math.Clamp(ls / ll, 0f, 1f) : 0f;
        var i = c[3];
        var v = new System.Numerics.Vector4(c[0] * i, c[1] * i, c[2] * i, share);
        return float.IsFinite(v.X + v.Y + v.Z + v.W) ? v : default;
    }

    private const int EnvLightOffset = 0x8A0, LightColorOffset = 0x28, SunlightOffset = 0x20;

    /// <summary>
    /// The directional light's direction this frame, world space, toward the light: EnvManager+0x4F0 (the direction
    /// the light travels) negated, as the volumetric fog (Features/Fog/FogVolume.cs) and the rain use
    /// it. Straight up when there is no environment or the vector is not a unit vector.
    /// </summary>
    public static System.Numerics.Vector3 ReadSunDirection()
    {
        var m = (byte*)EnvManager.Instance();
        if (m == null)
            return System.Numerics.Vector3.UnitY;
        var travel = *(System.Numerics.Vector3*)(m + EnvSunDirectionOffset);
        return MathF.Abs(travel.Length() - 1f) < 0.05f ? -System.Numerics.Vector3.Normalize(travel) : System.Numerics.Vector3.UnitY;
    }

    private const int EnvSunDirectionOffset = 0x4F0;

    private const int RainOffset = 0x170;

    /// <summary>The wind of the current weather; null when there is no environment (title screen, loading).</summary>
    public static Wind? ReadWind()
    {
        var manager = (byte*)EnvManager.Instance();
        if (manager == null)
            return null;
        var w = (float*)(manager + EnvStateOffset + WindOffset);
        return new Wind(w[0], w[1], w[2]);
    }
}
