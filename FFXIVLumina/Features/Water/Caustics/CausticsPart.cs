using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;

namespace FFXIVLumina.Features.Water;

/// <summary>
/// The Water feature's caustics on what lies under the water (Shaders/Water/Caustics/caustics.hlsli, where the model is). The light is added by
/// the water surface pixel shader to the bed it shows (the only place a submerged pixel is seen from above the water,
/// with its depth known), so it costs nothing where no water is drawn and adds no pass. This part makes the map
/// once (<see cref="CausticMap"/>: a looping animation of traced light, on a worker) and binds what the shader reads
/// around the water surface draws (0xC90403F1..0xC9FFFFFF): the animation (Texture2DArray, a slice per frame), G-buffer
/// 2 (albedo, RTM+0x30), LightDiffuse (RTM+0x58: the game's direct light, shadowed) and cbuffer CausticsFrame (where
/// each layer is in its loop, worked out here in double, and the wind's direction).
/// </summary>
internal sealed unsafe class CausticsPart : WaterPart
{
    private const uint BindKey = 0xC90403F1;     // after the water's own binds (0x403EC..0x403EF), before its surface
    private const uint UnbindKey = 0xC9FFFFFF;   // end of stage 9
    private const int RtmAlbedo = 0x30, RtmLightDiffuse = 0x58;
    // layer B: the same animation read at 1/LayerB the size, so its ripples run √LayerB as fast (ω = √(g k))
    private const double LayerB = 1.7;
    private const long ReleaseMilliseconds = 500;
    // yalms one repeat of the pattern spans (its cells are about a seventh of it)
    private const double CausticSize = 4.0;

    [StructLayout(LayoutKind.Sequential)]
    private struct Arg
    {
        public nint Buffer;                   // 0: unbind
        public nint Map;                      // the map's SRV
        public KernelTexture* Albedo, Light;  // their views are read on the render thread (a resize re-creates them)
        public Vector4 Move, Info, Weather;   // the cbuffer, in order (UpdateSubresource copies from Move)
    }

    private readonly IPluginLog log;
    private readonly Stopwatch clock = Stopwatch.StartNew();
    private Task<Half[][][]>? building;
    private readonly CancellationTokenSource cancel = new();
    private nint texture, srv, buffer;
    private string state = "off";
    private Vector2 windDir = new(1, 0);
    private float rain;
    private long buildStart;
    private long lastRecordTick;

    public CausticsPart(IPluginLog log) => this.log = log;

    public override string Name => "caustics";
    public override string Status => Enabled ? state : "off";

    public override object DebugState => new { state, map = srv != 0, wind = $"{windDir.X:F2} {windDir.Y:F2}", sunLight = GameEnvironment.ReadSunLight().ToString(), rain };

    protected override string? OnEnable()
    {
        if (srv == 0 && building == null)
        {
            buildStart = Stopwatch.GetTimestamp();
            building = Task.Run(() => CausticMap.Build(cancel.Token));
            state = "making the caustic map";
        }
        else
            state = "on";
        return null;
    }

    protected override void OnDisable() => state = "off";

    public override void Update()
    {
        if (building is { IsCompleted: true } done)
        {
            building = null;
            if (done.IsFaulted)
            {
                state = $"caustic map failed: {done.Exception?.InnerException?.Message}";
                log.Error(done.Exception!, "caustics: map");
            }
            else
            {
                var built = Stopwatch.GetElapsedTime(buildStart).TotalMilliseconds;
                var t0 = Stopwatch.GetTimestamp();
                Upload(done.Result);
                log.Info($"caustics: animation made in {built:F0} ms (worker), uploaded in {Stopwatch.GetElapsedTime(t0).TotalMilliseconds:F1} ms (main thread)");
            }
        }
        var weather = GameEnvironment.State;
        if (Enabled)
            rain = MathF.Min(weather.Rain, 1f);   // the rain feature's intensity scale, before its RAIN_AMOUNT
        if (Enabled && weather.Wind is { } w && float.IsFinite(w.Direction))
            windDir = new Vector2(-MathF.Sin(w.Direction), -MathF.Cos(w.Direction));   // as the waves (WavesPart)
    }

    private void Upload(Half[][][] frames)
    {
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
        {
            state = "no device";
            return;
        }
        var dev = (nint)device->D3D11Forwarder;
        texture = CreateImmutable(dev, frames, out var hr);
        srv = texture == 0 ? 0 : D3D11.CreateShaderResourceView(dev, texture, out hr);
        buffer = srv == 0 ? 0 : D3D11.CreateConstantBuffer(dev, (uint)(3 * sizeof(Vector4)), out hr);
        if (buffer == 0)
        {
            state = $"could not create the caustic map: hr 0x{hr:X8}";
            ReleaseAll();
            return;
        }
        state = "on";
    }

    /// <summary>An IMMUTABLE R16F 2D texture array, a slice per frame, every mip given (CreateTexture2D, device vtable 5).</summary>
    private static nint CreateImmutable(nint device, Half[][][] frames, out int hr)
    {
        var mipCount = frames[0].Length;
        var desc = stackalloc uint[11];
        desc[0] = CausticMap.Size; desc[1] = CausticMap.Size; desc[2] = (uint)mipCount; desc[3] = (uint)frames.Length;
        desc[4] = FormatR16Float; desc[5] = 1; desc[6] = 0;
        desc[7] = 1;                                // D3D11_USAGE_IMMUTABLE
        desc[8] = D3D11.BindShaderResource; desc[9] = 0; desc[10] = 0;
        var handles = frames.SelectMany(f => f).Select(m => GCHandle.Alloc(m, GCHandleType.Pinned)).ToArray();
        try
        {
            var data = new SubresourceData[handles.Length];   // subresource = slice × mips + mip
            for (var i = 0; i < handles.Length; i++)
            {
                var size = (uint)Math.Max(CausticMap.Size >> (i % mipCount), 1);
                data[i] = new SubresourceData { Mem = handles[i].AddrOfPinnedObject(), Pitch = size * 2, SlicePitch = 0 };
            }
            nint created = 0;
            fixed (SubresourceData* d = data)
                hr = ((delegate* unmanaged<nint, uint*, SubresourceData*, nint*, int>)(*(void***)device)[5])(device, desc, d, &created);
            return hr < 0 ? 0 : created;
        }
        finally
        {
            foreach (var h in handles)
                h.Free();
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct SubresourceData
    {
        public nint Mem;
        public uint Pitch, SlicePitch;
    }

    public override void Record(nint context)
    {
        if (srv == 0 || buffer == 0)
            return;
        var rtm = (byte*)RenderTargetManager.Instance();
        if (rtm == null)
            return;
        var albedo = *(KernelTexture**)(rtm + RtmAlbedo);
        var light = *(KernelTexture**)(rtm + RtmLightDiffuse);
        if (albedo == null || light == null)
            return;

        // where each layer is in its loop: the animation runs for a tile of TileYalms; at CausticSize the
        // ripples are size / TileYalms as long, so they run √(TileYalms / size) as fast (ω = √(g k)), and layer B (read at
        // 1/LayerB the size) √LayerB faster again. Frames 0..Frames, worked out in double (the clock never wraps here)
        const double size = CausticSize;
        var t = clock.Elapsed.TotalSeconds;
        var rate = Math.Sqrt(CausticMap.TileYalms / size) / CausticMap.Period;
        var frameA = Frac(t * rate) * CausticMap.Frames;
        var frameB = Frac(t * rate * Math.Sqrt(LayerB) + 0.37) * CausticMap.Frames;
        var move = new Vector4((float)frameA, (float)frameB, windDir.X, windDir.Y);
        var arg = new Arg
        {
            Buffer = buffer, Map = srv, Albedo = albedo, Light = light,
            Move = move, Info = new Vector4(1, (float)size, CausticMap.Frames, (float)LayerB),   // a yalm is a unit
            // the rain's ripples break up the focus: what is left of the caustics, 1 - the game's rain
            // (GameEnvironment.State.Rain: moderate rain = 1)
            Weather = new Vector4(1 - rain, 0, 0, 0),
        };
        if (RenderHook.PushCallback(context, BindKey, &OnBind, arg))
            RenderHook.PushCallback(context, UnbindKey, &OnBind, new Arg());
        lastRecordTick = Environment.TickCount64;
    }

    private static double Frac(double x) => x - Math.Floor(x);

    private const uint FormatR16Float = 54;   // DXGI_FORMAT_R16_FLOAT

    [UnmanagedCallersOnly]
    private static void OnBind(void* argument)
    {
        try
        {
            OnBindBody(argument);
        }
        catch (Exception e)
        {
            WaterGuard.Fault("caustics OnBind", e);
        }
    }

    private static void OnBindBody(void* argument)
    {
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        var a = (Arg*)argument;
        if (a->Buffer != 0)
            D3D11.UpdateSubresource(ctx, a->Buffer, &a->Move);
        var albedo = a->Albedo == null ? 0 : (nint)a->Albedo->D3D11ShaderResourceView;
        var light = a->Light == null ? 0 : (nint)a->Light->D3D11ShaderResourceView;
        D3D11Views.PsSetShaderResource(ctx, TextureSlots.CausticsMap, a->Map);
        D3D11Views.PsSetShaderResource(ctx, TextureSlots.CausticsAlbedo, albedo);
        D3D11Views.PsSetShaderResource(ctx, TextureSlots.CausticsLight, light);
        D3D11Views.PsSetConstantBuffer(ctx, TextureSlots.CausticsFrame, a->Buffer);
    }

    private void ReleaseAll()
    {
        D3DCompiler.Release(srv);
        D3DCompiler.Release(texture);
        D3DCompiler.Release(buffer);
        srv = texture = buffer = 0;
    }

    public override void Dispose()
    {
        var since = Environment.TickCount64 - lastRecordTick;
        if (lastRecordTick != 0 && since < ReleaseMilliseconds)
            Thread.Sleep((int)(ReleaseMilliseconds - since));   // the render thread may still bind them for a frame or two
        cancel.Cancel();
        try
        {
            building?.Wait(2000);
        }
        catch (AggregateException)
        {
            // cancelled
        }
        ReleaseAll();
    }
}
