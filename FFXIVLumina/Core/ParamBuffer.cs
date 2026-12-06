using System;
using System.Runtime.InteropServices;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;

namespace FFXIVLumina.Core;

/// <summary>
/// The features' float tunables as runtime shader parameters, so a slider never recompiles: one constant buffer
/// (cbuffer LuminaParams, b<see cref="TextureSlots.Params"/>, <see cref="MaxFloats"/> floats) that ShaderSource declares
/// in every replacement shader, with each float tunable's #define rewritten to its element. A feature binds it around
/// its own draws with <see cref="PushBind"/> / <see cref="PushUnbind"/>; the values are copied into the command, so
/// the render thread uploads exactly what the main thread had when it recorded the frame.
/// D3D11 vtables: ID3D11Device::CreateBuffer 3; ID3D11DeviceContext PSSetConstantBuffers 16, UpdateSubresource 48,
/// DSSetConstantBuffers 66 (d3d11.h method order).
/// </summary>
internal sealed unsafe class ParamBuffer : IDisposable
{
    public const int MaxFloats = 256;   // 64 float4, 1 KiB

    /// <summary>
    /// The last float4 is not a tunable: the game's directional light this frame, for every shader (ShaderSource
    /// defines LUMINA_SUN as it): rgb its colour × intensity (what the game's deferred directional light uses: the
    /// env light, EnvManager+0x8A0), w the share of it that is the sun (0 at night, when the moon is the light;
    /// GameEnvironment.ReadSunLight). Set by FeatureManager.Update.
    /// </summary>
    public const int SunIndex = MaxFloats - 4;

    /// <summary>
    /// The float4 before it, not a tunable either: the directional light's direction this frame, world space, toward the
    /// light (xyz; w 0), as the volumetric fog uses it (EnvManager+0x4F0 negated; GameEnvironment.ReadSunDirection).
    /// ShaderSource defines LUMINA_SUN_DIR as it. Set by FeatureManager.Update.
    /// </summary>
    public const int SunDirIndex = MaxFloats - 8;

    /// <summary>
    /// The four float4 before it, not tunables: the game's cloud shadow this frame, as its directional lighting reads it
    /// (directionallighting ps2: g_CloudShadowMatrix b4 × g_CameraParameter's view b1, from the last published frame's
    /// directional light draw): rows 0, 1 and 3 of world → cloud-shadow map, then x 1 when the game has cloud shadows
    /// on (g_LightParam[24].x > 0), 0 when off or not read. ShaderSource defines LUMINA_CLOUD0, LUMINA_CLOUD1,
    /// LUMINA_CLOUD3 and LUMINA_CLOUD_ON as them. Set by the Water feature (WaterFeature.ReadCloudShadow).
    /// </summary>
    public const int CloudIndex = MaxFloats - 24;

    /// <summary>
    /// The three float4 before it, not tunables: the game's directional light as its directional lighting used it in the
    /// last published frame (directionallighting, g_LightParam b2 of the same draw as the cloud shadow): [2].rgb its
    /// diffuse colour, [3].rgb its specular colour, [4] its distance fade (fade.xy = clamp(cube([4].xy · P.z + [4].z),
    /// [4].w, 1), P.z view depth, x diffuse, y specular). All 0 when the game draws no directional light. ShaderSource
    /// defines LUMINA_LIGHT_DIFFUSE, LUMINA_LIGHT_SPECULAR and LUMINA_LIGHT_FADE as them. Set by the Water feature.
    /// </summary>
    public const int LightIndex = MaxFloats - 36;

    /// <summary>
    /// The float4 before it, not a tunable: switches of features whose inputs another feature's shader reads, so that
    /// switching them recompiles nothing: x the Fog feature on (the water's cbuffer FogFrame is bound), y the Sky
    /// feature on (its map is bound for the water); z, w 0. 1 on, 0 off. ShaderSource defines LUMINA_SWITCHES as it.
    /// Set by FeatureManager.Update. A shader reads it only where it binds LuminaParams (the water).
    /// </summary>
    public const int SwitchIndex = MaxFloats - 40;

    [StructLayout(LayoutKind.Sequential)]
    private struct Arg
    {
        public nint Buffer;   // 0: unbind
        public fixed float Values[MaxFloats];
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct BufferDesc
    {
        public uint ByteWidth, Usage, BindFlags, CpuAccessFlags, MiscFlags, StructureByteStride;
    }

    private readonly float[] values = new float[MaxFloats];
    private nint buffer;
    private bool failed;

    public void Set(int index, float value) => values[index] = value;

    /// <summary>Uploads the current values and binds the buffer (PS and DS) at sort key <paramref name="key"/>.</summary>
    public bool PushBind(nint context, uint key)
    {
        if (!Ensure())
            return false;
        var arg = new Arg { Buffer = buffer };
        for (var i = 0; i < MaxFloats; i++)
            arg.Values[i] = values[i];
        return RenderHook.PushCallback(context, key, &OnCommand, arg);
    }

    /// <summary>Unbinds the buffer at sort key <paramref name="key"/> (after the draws that use it).</summary>
    public bool PushUnbind(nint context, uint key) =>
        buffer != 0 && RenderHook.PushCallback(context, key, &OnCommand, new Arg());

    private bool Ensure()
    {
        if (buffer != 0 || failed)
            return buffer != 0;
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            return false;
        var dev = (nint)device->D3D11Forwarder;
        var desc = new BufferDesc { ByteWidth = MaxFloats * 4, Usage = 0 /* DEFAULT */, BindFlags = 4 /* CONSTANT_BUFFER */ };
        nint created = 0;
        var hr = ((delegate* unmanaged<nint, BufferDesc*, void*, nint*, int>)(*(void***)dev)[3])(dev, &desc, null, &created);
        if (hr < 0 || created == 0)
        {
            failed = true;
            Plugin.Log.Error($"LuminaParams: CreateBuffer hr 0x{hr:X8}");
            return false;
        }
        buffer = created;
        return true;
    }

    [UnmanagedCallersOnly]
    private static void OnCommand(void* argument)
    {
        try
        {
            OnCommandBody(argument);
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("params", nameof(OnCommand), e);
        }
    }

    private static void OnCommandBody(void* argument)
    {
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        var arg = (Arg*)argument;
        var vtbl = *(void***)ctx;
        var b = arg->Buffer;
        if (b != 0)
            ((delegate* unmanaged<nint, nint, uint, void*, void*, uint, uint, void>)vtbl[48])(ctx, b, 0, null, arg->Values, 0, 0);
        ((delegate* unmanaged<nint, uint, uint, nint*, void>)vtbl[16])(ctx, TextureSlots.Params, 1, &b);
        ((delegate* unmanaged<nint, uint, uint, nint*, void>)vtbl[66])(ctx, TextureSlots.Params, 1, &b);
    }

    /// <summary>Like <see cref="PushBind"/> for compute shaders: uploads the current values and binds the buffer at CS
    /// b<see cref="TextureSlots.Params"/> (ID3D11DeviceContext::CSSetConstantBuffers, 71) at sort key
    /// <paramref name="key"/>.</summary>
    public bool PushBindCompute(nint context, uint key)
    {
        if (!Ensure())
            return false;
        var arg = new Arg { Buffer = buffer };
        for (var i = 0; i < MaxFloats; i++)
            arg.Values[i] = values[i];
        return RenderHook.PushCallback(context, key, &OnComputeCommand, arg);
    }

    /// <summary>Unbinds the CS buffer at sort key <paramref name="key"/> (after the dispatches that use it).</summary>
    public bool PushUnbindCompute(nint context, uint key) =>
        buffer != 0 && RenderHook.PushCallback(context, key, &OnComputeCommand, new Arg());

    [UnmanagedCallersOnly]
    private static void OnComputeCommand(void* argument)
    {
        try
        {
            OnComputeCommandBody(argument);
        }
        catch (System.Exception e)
        {
            NativeGuard.Fault("params", nameof(OnComputeCommand), e);
        }
    }

    private static void OnComputeCommandBody(void* argument)
    {
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        var arg = (Arg*)argument;
        var vtbl = *(void***)ctx;
        var b = arg->Buffer;
        if (b != 0)
            ((delegate* unmanaged<nint, nint, uint, void*, void*, uint, uint, void>)vtbl[48])(ctx, b, 0, null, arg->Values, 0, 0);
        ((delegate* unmanaged<nint, uint, uint, nint*, void>)vtbl[71])(ctx, TextureSlots.Params, 1, &b);
    }

    /// <summary>After the render hook has waited out recorded commands.</summary>
    public void Dispose()
    {
        if (buffer == 0)
            return;
        ((delegate* unmanaged<nint, uint>)(*(void***)buffer)[2])(buffer);
        buffer = 0;
    }
}
