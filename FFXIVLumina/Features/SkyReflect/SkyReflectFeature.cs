using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Environment;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVLumina.Core;
using FFXIVLumina.Features.EnvProbe;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;

namespace FFXIVLumina.Features.SkyReflect;

/// <summary>
/// The live sky in the game's reflections: Fresnel surfaces (BG and characters) reflect the sky's colour and brightness
/// where the game's baked reflection cube saw sky, instead of its ambient SH (Shaders/SkyReflect/sky_reflect.hlsl has
/// the game's formula and what is written).
/// Mechanism: the game's reflection cube array g_SamplerReflectionArray (<c>*(EnvScene+0x8D0)</c>, EnvScene =
/// <c>*(EnvManager+8)</c>; 256², 8 mips, 6 layers per EnvLocation, B8G8R8A8) keeps its
/// Kernel::Texture; its SRV (+0x70, read by the game when a command runs) points at ours, an RGBA16F array of the same
/// shape that a copy pass fills from the game's texture (again while its copy-pending byte +0x8EC is set). The game picks
/// a record of g_AmbientParamArray per pixel, so every slice a record points at (o+9.w) is live, with that record's
/// constants: after a copy each live slice gets every mip (one slice per frame), then one mip of one slice per frame,
/// round robin over (slice, mip). Geometry stays the bake's; only its sky directions (bake alpha 0) take the sky map
/// (SkyMapFeature), and of those, while the water holds the env cube (<see cref="EnvProbeService"/>; this feature never
/// keeps it capturing), only where it saw nothing. A bake without sky (interiors, caves, housing) comes out unchanged. A
/// slice two records point at with different constants stays baked. The probe constants come from the service's
/// lighting read, which runs without the cube.
/// References as in DepthOfField/GameDofSwitch.cs: the slot holds one reference to ours (AddRef'd when put in); while it does we own the
/// game's original. Restored on disable and unload; when the game recreates the array (zone, variant) or its views, the
/// original is released (the game released ours) and the new array is matched.
/// </summary>
internal sealed unsafe class SkyReflectFeature : Feature
{
    private const string ShaderFile = "SkyReflect/sky_reflect.hlsl";
    private const uint Key = 0xC9040318;           // after the env cube (0x40310) and the sky map (0x40301), stage 9
    // Binds the tunables buffer around the pass, because CSLive writes the SKYREFLECT_DEBUG view into the cubes itself
    private const uint ParamsBindKey = Key - 1, ParamsUnbindKey = Key + 1;
    private const int EnvScene = 0x8, SceneArray = 0x8D0, ScenePending = 0x8EC;
    private const int TextureSrv = 0x70;
    private const uint Size = 256, Mips = 8;
    private const uint FormatBgra8 = 87;           // DXGI_FORMAT_B8G8R8A8_UNORM (engine 0x1450)
    private const uint Half4 = D3D11Views.FormatR16G16B16A16Float;
    private const int PendingFrames = 3;           // the copy repeats this many frames after the game's copy is done
    private const long RetireMilliseconds = 500;
    private static readonly uint[] LobeSamples = [1, 8, 16, 16, 16, 16, 16, 16];
    private const uint FormatR32Uint = 42;
    private const int CountSlots = 64;             // cubes the sky count covers (debug)
    private const int CountTexels = 32 * 32 * 6;   // per cube at mip 3 (sky_reflect.hlsl COUNT_MIP)
    private const int MapDoNotWait = 0x100000;     // D3D11_MAP_FLAG_DO_NOT_WAIT

    [StructLayout(LayoutKind.Sequential)]
    private struct Pipeline
    {
        public nint Copy, Live, Count, Constants, Sampler;
    }

    /// <summary>Ours, matched to one game array: its texture and views, and views of the game's texture.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Array
    {
        public KernelTexture* Game;     // the game's Kernel::Texture (compared, never dereferenced once replaced)
        public nint GameResource;       // its ID3D11Texture2D (our views hold it)
        public nint BakedLayers, BakedCubes;   // our SRVs of the game's texture: Texture2DArray, TextureCubeArray
        public nint Texture, Srv;
        // one cube the passes write (UAV per mip, 6 layers), then copied into ours: ours may be bound as an SRV in any
        // stage when the pass runs, and binding a UAV of it would make D3D11 unbind that SRV behind the game's back
        public nint Scratch;
        public fixed long Uav[(int)Mips];
        public uint Cubes;
        public int Copied;              // render thread: 1 once every layer of every mip was copied
        // debug: sky texels per cube (CSCount at each full copy → staging, mapped without waiting a later frame)
        public nint CountTexture, CountUav, CountStaging;
        public int CountState;          // 0 none, 1 copied to staging (render thread maps it), 2 SkyTexels valid
        public fixed uint SkyTexels[CountSlots];
    }

    /// <summary>cbuffer Live (sky_reflect.hlsl).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Constants
    {
        public uint Slice, Mip, Size, Samples, FirstLayer, ReadyMask;
        public float Alpha;
        public uint UseProbe;
        public float SceneScale, RefScale, RefOffset, Mode, ShScale, SkyScale, Pad1, Pad2;
        public Vector4 Sh0, Sh1, Sh2, SkySh0, SkySh1, SkySh2, View0, View1, View2;
    }

    private struct Arg
    {
        public Pipeline* Pipeline;
        public Array* Array;
        public uint CopyFirst, CopyCount;   // cubes to copy (every mip); CopyCount 0: none
        public uint LiveMips;               // bit per mip of slice C.Slice to rewrite
        public nint Sky, Probe;
        public int MarkCopied;
        public int Count;                   // 1: count the bake's sky texels after the copy (debug)
        public Constants C;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct TextureDesc
    {
        public uint Width, Height, MipLevels, ArraySize, Format, SampleCount, SampleQuality, Usage, BindFlags,
                    CpuAccessFlags, MiscFlags;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MappedSubresource
    {
        public void* Data;
        public uint RowPitch, DepthPitch;
    }

    /// <summary>One cube of the array: the first record pointing at it and what this frame does with it.</summary>
    private struct Slot
    {
        public int Record, Records, Shape;   // Record -1: no record points at it
        public bool Conflict, Inside, Live, Written, Fill;   // Written: holds live texels; Fill: every mip next
        public Constants C;
    }

    private readonly FeatureManager manager;
    private readonly IPluginLog log;
    private readonly EnvProbeService probe;
    private readonly List<(nint Block, int Kind, long Tick)> retired = new();   // kind 0 pipeline, 1 array, 2 COM
    private readonly PipelineBuild build = new();   // compiles and creates on a worker (Core/PipelineBuild.cs)
    private Pipeline* pipeline;
    private string? compiledSource;   // the source the pipeline was built, or is being built, from
    private Array* array;
    private nint original;          // the game's SRV, ours to hold while ours is in the slot
    private bool swapped;
    private int pending;            // frames the copy still repeats
    private Slot[] slots = [];      // per cube of the array (main thread)
    private bool anyLive;
    private bool restoreAll;        // live texels written but nothing may be live now: copy the whole bake back
    private int cameraRecord = -1;  // the record bg_composite picks at the camera (debug)
    private uint cursor;            // round robin over (slice, mip)
    private uint frame;
    private long lastRecordTick;
    private string state = "off";
    private string liveState = "";

    public SkyReflectFeature(FeatureManager manager, IPluginLog log)
    {
        this.manager = manager;
        this.log = log;
        probe = EnvProbeService.Register(manager);
        manager.Profiler.Add("skyreflect", "C/9 Lumina sky reflections", ParamsBindKey - 1, ParamsUnbindKey + 1);
    }

    public override string Id => "skyreflect";
    public override string Title => "Sky reflections";
    public override string Summary =>
        "Glossy and metal surfaces reflect the live sky (its colour and brightness, from the sky map) where the game's " +
        "baked reflection saw sky, instead of the zone's ambient light. The baked buildings, terrain and interiors in the " +
        "reflections stay the game's (an interior's bake has no sky, so it stays as it was).";

    public override string Status => !Enabled ? "off (the game's baked reflections)" : $"{state}{liveState}";
    public override IReadOnlyList<string> TunableFiles => [ShaderFile];

    public override object DebugState => new
    {
        state,
        live = liveState,
        swapped,
        cubes = array == null ? 0 : (int)array->Cubes,
        copied = array != null && Volatile.Read(ref array->Copied) != 0,
        pending,
        cameraRecord,
        slices = SliceLines(),
        probe = probe.Status,
        megabytes = array == null ? 0 : Math.Round(array->Cubes * 6 * 4.0 / 3 * Size * Size * 8 / 1048576, 1),
    };

    protected override string? OnEnable()
    {
        try
        {
            StartBuild();
        }
        catch (Exception e)
        {
            log.Error($"skyreflect: {e.Message}");
            return e.Message.Split('\n')[0];
        }
        probe.AcquireLighting(this);
        state = "compiling the shaders (the game's baked reflections until then)";
        return null;
    }

    protected override void OnDisable()
    {
        build.Cancel();
        Unswap();
        RetireArray();
        RetirePipeline();
        probe.ReleaseLighting(this);
        compiledSource = null;
        slots = [];
        anyLive = restoreAll = false;
        state = "off";
        liveState = "";
    }

    public override void ShadersChanged()
    {
        if (!Enabled)
            return;
        try
        {
            StartBuild();
        }
        catch (Exception e)
        {
            state = $"cannot read the shaders (old ones kept): {e.Message.Split('\n')[0]}";
            log.Error($"skyreflect: {e.Message}");
        }
    }

    // compiles on a worker (PipelineBuild); the old pipeline, or none, is used until TakeBuild swaps the new one in
    private void StartBuild()
    {
        var path = manager.ShaderPath(ShaderFile);
        var source = Source();
        if (source == compiledSource)
            return;
        compiledSource = source;
        var defines = new List<(string Name, string Value)>(manager.Defines);
        var device = Device3D();
        build.Start(device, () => (nint)Build(device, source, path, defines), b => Release(b, 0));
    }

    private void TakeBuild()
    {
        if (!build.TryTake(out var built, out var error))
            return;
        if (error != null)
        {
            state = pipeline == null ? $"shaders failed (the game's baked reflections): {error.Split('\n')[0]}"
                                     : $"recompile failed (old shaders kept): {error.Split('\n')[0]}";
            log.Error($"skyreflect: {error}");
            return;
        }
        if (!Enabled)
        {
            Release(built, 0);
            return;
        }
        RetirePipeline();
        pipeline = (Pipeline*)built;
    }

    private string Source() => ShaderSource.Load(manager.ShaderPath(ShaderFile), manager.Values, manager.ParamLayout);

    // ---- main thread ----

    public override void Update()
    {
        TakeBuild();
        probe.Update();
        var now = Environment.TickCount64;
        for (var i = retired.Count - 1; i >= 0; i--)
        {
            if (now - retired[i].Tick < RetireMilliseconds)
                continue;
            Release(retired[i].Block, retired[i].Kind);
            retired.RemoveAt(i);
        }
        if (!Enabled || pipeline == null)
            return;
        frame++;
        var env = (byte*)EnvManager.Instance();
        var scene = env == null ? null : *(byte**)(env + EnvScene);
        var game = scene == null ? null : *(KernelTexture**)(scene + SceneArray);
        if (array != null && (array->Game != game || (nint)game->D3D11Texture2D != array->GameResource
                              || swapped && *(nint*)((byte*)game + TextureSrv) != array->Srv))
        {
            // the game made a new array, or new D3D objects in it: the original back if ours is still in the slot, else
            // the game released ours with the old views and the original is ours to release (Unswap); ours and our
            // views of its old texture are retired
            Unswap();
            RetireArray();
            slots = [];
            anyLive = restoreAll = false;
        }
        if (game == null)
        {
            state = "no reflection array (loading)";
            liveState = "";
            return;
        }
        if (array == null && !Create(game))
            return;
        if (*(scene + ScenePending) != 0)
            pending = PendingFrames;
        if (!swapped && Volatile.Read(ref array->Copied) != 0)
        {
            var slot = (nint*)((byte*)game + TextureSrv);
            original = *slot;
            D3DCompiler.AddRef(array->Srv);   // the slot's reference
            Interlocked.Exchange(ref *slot, array->Srv);
            swapped = true;
        }
        state = swapped ? $"on: {array->Cubes} cubes, ours in the game's array" : "copying the game's array";
        ChooseLive();
    }

    /// <summary>Which slices are live this frame, with their record's constants: every slice a record points at (the
    /// first such record; bg_composite picks records per pixel), unless two records give it different constants.</summary>
    private void ChooseLive()
    {
        var why = "";
        var sky = manager.Find("sky");
        var a = probe.AmbientBytes;
        var count = a.Length >= 4 ? BitConverter.ToUInt32(a) : 0;
        if (slots.Length != array->Cubes)
            slots = new Slot[array->Cubes];
        for (var s = 0; s < slots.Length; s++)
        {
            ref var slot = ref slots[s];
            slot.Record = -1;
            slot.Records = slot.Shape = 0;
            slot.Conflict = slot.Inside = slot.Live = false;
        }
        anyLive = false;
        cameraRecord = -1;
        if (sky == null || !sky.Enabled)
            why = "sky map off";
        else if (probe.CompositeAge > 4 || count == 0 || count > 65 || a.Length < (int)count * 12 * 16 + 16)
            why = "no probe constants";
        else if (probe.SceneScale <= 0)
            why = "no scene scale";
        else
        {
            var v = MemoryMarshal.Cast<byte, Vector4>(a);
            var view = probe.LightingView;
            // the env cube's "saw nothing" only while the water holds it (never kept capturing for this alone)
            var faces = probe.Faces;
            uint ready = 0;
            for (var f = 0; f < 6 && probe.Running; f++)
                if (faces[f].W > 0)
                    ready |= 1u << f;
            for (var i = 0; i < (int)count; i++)
            {
                var o = 12 * i;
                var inside = i == count - 1 || Contains(v, o);   // the last record is the default (unbounded)
                if (inside && cameraRecord < 0)
                    cameraRecord = i;
                var s = (int)(v[o + 9].W + 0.1f);
                if (s < 0 || s >= slots.Length)
                    continue;
                ref var slot = ref slots[s];
                var c = new Constants
                {
                    Slice = (uint)s, ReadyMask = ready, SceneScale = probe.SceneScale,
                    RefScale = v[o + 9].X, RefOffset = v[o + 9].Y, Mode = v[o + 9].Z, ShScale = v[o + 7].W,
                    SkyScale = v[0].Y, Sh0 = v[o + 4], Sh1 = v[o + 5], Sh2 = v[o + 6],
                    SkySh0 = v[1], SkySh1 = v[2], SkySh2 = v[3], View0 = view[0], View1 = view[1], View2 = view[2],
                };
                if (slot.Records++ == 0)
                {
                    slot.Record = i;
                    slot.Shape = BitConverter.SingleToInt32Bits(v[o + 14].W);
                    slot.Inside = inside;
                    slot.C = c;
                }
                else if (c.RefScale != slot.C.RefScale || c.RefOffset != slot.C.RefOffset || c.Mode != slot.C.Mode
                         || c.ShScale != slot.C.ShScale || c.Sh0 != slot.C.Sh0 || c.Sh1 != slot.C.Sh1 || c.Sh2 != slot.C.Sh2)
                    slot.Conflict = true;
            }
            int live = 0, conflicts = 0;
            for (var s = 0; s < slots.Length; s++)
            {
                ref var slot = ref slots[s];
                slot.Live = slot.Record >= 0 && !slot.Conflict;
                live += slot.Live ? 1 : 0;
                conflicts += slot.Conflict ? 1 : 0;
            }
            anyLive = live > 0;
            why = (probe.Running ? $"sky where the bake has sky and the env cube ({BitOperations.PopCount(ready)}/6 faces) saw nothing"
                                 : "sky where the bake has sky (env cube off)")
                  + (conflicts > 0 ? $"; {conflicts} shared with different constants stay baked" : "");
            why = $"; {live} of {slots.Length} slices live, {why}";
        }
        if (!anyLive)
        {
            for (var s = 0; s < slots.Length; s++)
                restoreAll |= slots[s].Written;
            why = $"; baked ({why})";
        }
        liveState = why;
    }

    /// <summary>Debug: per slice its record, shape, the camera inside, the bake's sky share, what runs.</summary>
    private string[] SliceLines()
    {
        var t = array;
        var counted = t != null && Volatile.Read(ref t->CountState) == 2;
        var lines = new string[slots.Length];
        for (var s = 0; s < slots.Length; s++)
        {
            var slot = slots[s];
            var share = counted && s < CountSlots ? $"{100.0 * t->SkyTexels[s] / CountTexels:0.#}%" : "?";
            var shape = slot.Shape switch { 0 => "unbounded", 1 => "sphere", 3 => "cylinder", _ => $"box ({slot.Shape})" };
            lines[s] = slot.Record < 0
                ? $"{s}: no record, sky {share}, baked"
                : $"{s}: record {slot.Record}{(slot.Records > 1 ? $" (+{slot.Records - 1})" : "")}, {shape}, camera " +
                  $"{(slot.Inside ? "inside" : "outside")}, sky {share}, {(slot.Conflict ? "baked (records disagree)" : slot.Live ? "live" : "baked")}";
        }
        return lines;
    }

    /// <summary>bg_composite's volume test at the view origin (the camera): the record's local position is its
    /// view → local rows' translation.</summary>
    private static bool Contains(ReadOnlySpan<Vector4> v, int o)
    {
        var shape = BitConverter.SingleToInt32Bits(v[o + 14].W);
        if (shape == 0)
            return true;
        var p = new Vector3(v[o + 10].W, v[o + 11].W, v[o + 12].W);
        var range = new Vector3(p.X >= 0 ? v[o + 13].W : v[o + 13].X, p.Y >= 0 ? v[o + 14].X : v[o + 13].Y,
                                p.Z >= 0 ? v[o + 14].Y : v[o + 13].Z);
        var edge = range * (Vector3.One - Vector3.Abs(p));
        if (MathF.Min(MathF.Min(edge.X, edge.Z), MathF.Min(edge.Y, 1f)) <= 0)
            return false;
        if (shape == 1)
            return p.LengthSquared() < 1;
        if (shape == 3)
            return p.X * p.X + p.Z * p.Z < 1;
        return true;
    }

    public override void Record(nint context)
    {
        probe.Record(context);
        if (pipeline == null || array == null)
            return;
        var arg = new Arg { Pipeline = pipeline, Array = array };
        var copied = Volatile.Read(ref array->Copied) != 0;
        if (!copied || pending > 0 || restoreAll)
        {
            // the whole bake (again): every live slice then gets every mip
            arg.CopyCount = array->Cubes;
            arg.MarkCopied = copied ? 0 : 1;
            arg.Count = !copied || pending > 0 ? 1 : 0;
            if (pending > 0)
                pending--;
            for (var s = 0; s < slots.Length; s++)
            {
                slots[s].Written = false;
                slots[s].Fill = true;
            }
            restoreAll = false;
        }
        else
        {
            // one slice that holds live texels but is not live now: back to the bake
            for (var s = 0; s < slots.Length; s++)
                if (slots[s].Written && !slots[s].Live)
                {
                    arg.CopyFirst = (uint)s;
                    arg.CopyCount = 1;
                    slots[s].Written = false;
                    slots[s].Fill = true;
                    break;
                }
        }
        nint sky = 0;
        var pick = swapped && anyLive ? Pick(out arg.LiveMips) : -1;
        if (pick >= 0 && (sky = (manager.Find("sky") as Sky.SkyMapFeature)?.SkyMapSrvForRecord() ?? 0) != 0)
        {
            arg.Sky = sky;
            arg.Probe = probe.RadianceForRecord;   // 0 unless the water holds the cube and it recorded this frame
            arg.C = slots[pick].C;
            arg.C.UseProbe = arg.Probe != 0 ? 1u : 0u;
            slots[pick].Written = true;
            if (arg.LiveMips == (1u << (int)Mips) - 1)
                slots[pick].Fill = false;
        }
        else
            arg.LiveMips = 0;
        var mapCount = Volatile.Read(ref array->CountState) == 1;
        if (arg.CopyCount == 0 && arg.LiveMips == 0 && !mapCount)
        {
            if (sky != 0)
                D3DCompiler.Release(sky);
            return;
        }
        if (sky != 0)
            retired.Add((sky, 2, Environment.TickCount64));   // the SkyMapFeature reference, released after the frame
        manager.Params.PushBindCompute(context, ParamsBindKey);   // if not bound, the shader reads 0, so no debug view
        var pushed = RenderHook.PushCallback(context, Key, &OnFrame, arg);
        manager.Params.PushUnbindCompute(context, ParamsUnbindKey);
        if (!pushed)
            return;
        lastRecordTick = Environment.TickCount64;
    }

    /// <summary>This frame's live work: the first live slice still to fill (every mip), else the next live (slice, mip)
    /// of the round robin; -1 when none.</summary>
    private int Pick(out uint mips)
    {
        for (var s = 0; s < slots.Length; s++)
            if (slots[s].Live && slots[s].Fill)
            {
                mips = (1u << (int)Mips) - 1;
                return s;
            }
        var n = (uint)slots.Length * Mips;
        for (uint k = 0; k < n; k++)
        {
            var at = (cursor + k) % n;
            var s = (int)(at / Mips);
            if (!slots[s].Live)
                continue;
            cursor = at + 1;
            mips = 1u << (int)(at % Mips);
            return s;
        }
        mips = 0;
        return -1;
    }

    // ---- render thread ----

    [UnmanagedCallersOnly]
    private static void OnFrame(void* argument)
    {
        try
        {
            OnFrameBody(argument);
        }
        catch (Exception e)
        {
            NativeGuard.Fault("skyreflect", "OnFrame", e);
        }
    }

    private static void OnFrameBody(void* argument)
    {
        var a = (Arg*)argument;
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        var p = a->Pipeline;
        var t = a->Array;
        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            // nothing of the game's bound for output in the CS stage while its texture is read (D3D11 would drop the
            // SRV); the saved UAVs come back with the rest
            var none = stackalloc nint[D3D11State.Slots];
            D3D11State.CsSetUnorderedAccessViews(ctx, D3D11State.Slots, none);
            D3D11State.CsSetConstantBuffer(ctx, p->Constants);
            D3D11Views.CsSetSampler(ctx, 0, p->Sampler);
            D3D11Views.CsSetShaderResource(ctx, 0, t->BakedLayers);
            var c = a->C;
            var counted = false;
            if (a->CopyCount > 0)
            {
                D3D11State.CsSetShader(ctx, p->Copy);
                for (var cube = a->CopyFirst; cube < a->CopyFirst + a->CopyCount; cube++)
                {
                    for (uint m = 0; m < Mips; m++)
                    {
                        var n = Size >> (int)m;
                        c.Mip = m;
                        c.Size = n;
                        c.FirstLayer = cube * 6;
                        D3D11.UpdateSubresource(ctx, p->Constants, &c);
                        D3D11Views.CsSetUnorderedAccessView(ctx, 0, (nint)t->Uav[m]);
                        D3D11.Dispatch(ctx, (n + 7) / 8, (n + 7) / 8, 6);
                    }
                    D3D11Views.CsSetUnorderedAccessView(ctx, 0, 0);
                    for (uint m = 0; m < Mips; m++)
                        CopyOut(ctx, t, cube, m);
                }
                if (a->MarkCopied != 0)
                    Volatile.Write(ref t->Copied, 1);
                if (a->Count != 0)
                {
                    D3D11State.CsSetShader(ctx, p->Count);
                    D3D11Views.CsSetUnorderedAccessView(ctx, 1, t->CountUav);
                    D3D11.Dispatch(ctx, Math.Min(t->Cubes, (uint)CountSlots), 1, 1);
                    D3D11Views.CsSetUnorderedAccessView(ctx, 1, 0);
                    ((delegate* unmanaged<nint, nint, nint, void>)(*(void***)ctx)[47])(ctx, t->CountStaging, t->CountTexture);
                    Volatile.Write(ref t->CountState, 1);
                    counted = true;   // mapped from the next frame on
                }
            }
            if (!counted && Volatile.Read(ref t->CountState) == 1)
                MapCount(ctx, t);
            if (a->LiveMips != 0)
            {
                D3D11Views.CsSetShaderResource(ctx, 1, t->BakedCubes);
                D3D11Views.CsSetShaderResource(ctx, 2, a->Probe);
                D3D11Views.CsSetShaderResource(ctx, 3, a->Sky);
                D3D11State.CsSetShader(ctx, p->Live);
                for (uint m = 0; m < Mips; m++)
                {
                    if ((a->LiveMips & (1u << (int)m)) == 0)
                        continue;
                    var n = Size >> (int)m;
                    c.Mip = m;
                    c.Size = n;
                    c.Samples = LobeSamples[m];
                    var r = m >= 6 ? 1f : 1f - MathF.Sqrt(1f - m / 6f);   // the game's mip = 6 · (1 − (1 − r)²)
                    c.Alpha = MathF.Max(r * r, 1e-4f);
                    D3D11.UpdateSubresource(ctx, p->Constants, &c);
                    D3D11Views.CsSetUnorderedAccessView(ctx, 0, (nint)t->Uav[m]);
                    D3D11.Dispatch(ctx, (n + 7) / 8, (n + 7) / 8, 6);
                }
                D3D11Views.CsSetUnorderedAccessView(ctx, 0, 0);
                for (uint m = 0; m < Mips; m++)
                    if ((a->LiveMips & (1u << (int)m)) != 0)
                        CopyOut(ctx, t, a->C.Slice, m);
            }
            D3D11Views.CsSetUnorderedAccessView(ctx, 0, 0);
            for (uint s = 0; s < 4; s++)
                D3D11Views.CsSetShaderResource(ctx, s, 0);
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);
        }
    }

    // debug: the sky counts, when the GPU is done with them (never waits)
    private static void MapCount(nint ctx, Array* t)
    {
        var vt = *(void***)ctx;
        MappedSubresource mapped;
        var hr = ((delegate* unmanaged<nint, nint, uint, uint, uint, MappedSubresource*, int>)vt[14])(
            ctx, t->CountStaging, 0, 1 /* READ */, MapDoNotWait, &mapped);
        if (hr < 0)
            return;   // DXGI_ERROR_WAS_STILL_DRAWING: next frame
        var n = Math.Min(t->Cubes, (uint)CountSlots);
        for (var i = 0; i < n; i++)
            t->SkyTexels[i] = ((uint*)mapped.Data)[i];
        ((delegate* unmanaged<nint, nint, uint, void>)vt[15])(ctx, t->CountStaging, 0);
        Volatile.Write(ref t->CountState, 2);
    }

    // the scratch cube's mip m → cube `cube` of ours (6 faces; subresource = mip + layer · mips)
    private static void CopyOut(nint ctx, Array* t, uint cube, uint m)
    {
        var copy = (delegate* unmanaged<nint, nint, uint, uint, uint, uint, nint, uint, void*, void>)(*(void***)ctx)[46];
        for (uint f = 0; f < 6; f++)
            copy(ctx, t->Texture, m + (cube * 6 + f) * Mips, 0, 0, 0, t->Scratch, m + f * Mips, null);
    }

    // ---- creating, swapping, releasing (main thread) ----

    private static nint Device3D()
    {
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            throw new InvalidOperationException("no D3D11 device");
        return (nint)device->D3D11Forwarder;
    }

    // worker thread (PipelineBuild): touches no feature or manager state
    private static Pipeline* Build(nint device, string source, string path, List<(string Name, string Value)> defines)
    {
        var p = (Pipeline*)NativeMemory.AllocZeroed((nuint)sizeof(Pipeline));
        try
        {
            p->Copy = Shader(device, source, path, defines, "CSCopy");
            p->Live = Shader(device, source, path, defines, "CSLive");
            p->Count = Shader(device, source, path, defines, "CSCount");
            p->Constants = D3D11.CreateConstantBuffer(device, (uint)sizeof(Constants), out var hr);
            p->Sampler = D3D11Views.CreateLinearClampSampler(device);
            if (p->Constants == 0 || p->Sampler == 0)
                throw new InvalidOperationException($"constants / sampler: hr 0x{hr:X8}");
            return p;
        }
        catch
        {
            Release((nint)p, 0);
            throw;
        }
    }

    private static nint Shader(nint device, string source, string path, List<(string Name, string Value)> defines, string entry)
    {
        var code = D3DCompiler.Compile(source, path, entry, "cs_5_0", defines, out var messages)
                   ?? throw new InvalidOperationException($"{entry}: {messages}");
        var shader = D3D11.CreateShader(device, D3D11.CreateComputeShaderIndex, code, out var hr);
        return shader != 0 ? shader : throw new InvalidOperationException($"create {entry}: hr 0x{hr:X8}");
    }

    /// <summary>Ours for the game's array, when it is the shape this build makes (256², 8 mips, B8G8R8A8, cubes).</summary>
    private bool Create(KernelTexture* game)
    {
        var resource = (nint)game->D3D11Texture2D;
        if (resource == 0 || *(nint*)((byte*)game + TextureSrv) == 0)
        {
            state = "reflection array has no views yet";
            return false;
        }
        TextureDesc desc;
        ((delegate* unmanaged<nint, TextureDesc*, void>)(*(void***)resource)[10])(resource, &desc);   // GetDesc
        if (desc.Width != Size || desc.Height != Size || desc.MipLevels != Mips || desc.Format != FormatBgra8
            || desc.ArraySize == 0 || desc.ArraySize % 6 != 0 || (desc.MiscFlags & D3D11Views.MiscTextureCube) == 0)
        {
            state = $"reflection array not as expected ({desc.Width}x{desc.Height}, {desc.MipLevels} mips, format {desc.Format}, " +
                    $"{desc.ArraySize} layers, misc 0x{desc.MiscFlags:X}): left alone";
            return false;
        }
        var device = Device3D();
        var cubes = desc.ArraySize / 6;
        var t = (Array*)NativeMemory.AllocZeroed((nuint)sizeof(Array));
        t->Game = game;
        t->GameResource = resource;
        t->Cubes = cubes;
        t->Texture = D3D11Views.CreateTexture(device, Size, Size, Mips, desc.ArraySize, Half4, D3D11.BindShaderResource,
                                              D3D11Views.MiscTextureCube, out var hr);
        t->Scratch = D3D11Views.CreateTexture(device, Size, Size, Mips, 6, Half4, D3D11.BindUnorderedAccess, 0, out var hr2);
        var ok = t->Texture != 0 && t->Scratch != 0;
        if (ok)
        {
            t->Srv = D3D11Views.CreateSrv(device, t->Texture, Half4, D3D11Views.SrvTextureCubeArray, 0, Mips, 0, cubes);
            for (uint m = 0; m < Mips; m++)
            {
                t->Uav[m] = D3D11Views.CreateUav(device, t->Scratch, Half4, D3D11Views.UavTexture2DArray, m, 0, 6);
                ok &= t->Uav[m] != 0;
            }
            t->BakedLayers = D3D11Views.CreateSrv(device, resource, FormatBgra8, D3D11Views.SrvTexture2DArray, 0, Mips, 0, desc.ArraySize);
            t->BakedCubes = D3D11Views.CreateSrv(device, resource, FormatBgra8, D3D11Views.SrvTextureCubeArray, 0, Mips, 0, cubes);
            ok &= t->Srv != 0 && t->BakedLayers != 0 && t->BakedCubes != 0;
            t->CountTexture = D3D11Views.CreateTexture(device, CountSlots, 1, 1, 1, FormatR32Uint, D3D11.BindUnorderedAccess, 0, out _);
            t->CountUav = t->CountTexture == 0 ? 0 : D3D11Views.CreateUav(device, t->CountTexture, FormatR32Uint, D3D11Views.UavTexture2D, 0);
            var staging = new TextureDesc
            {
                Width = CountSlots, Height = 1, MipLevels = 1, ArraySize = 1, Format = FormatR32Uint, SampleCount = 1,
                Usage = 3 /* STAGING */, CpuAccessFlags = 0x20000 /* READ */,
            };
            nint st = 0;
            ((delegate* unmanaged<nint, TextureDesc*, void*, nint*, int>)(*(void***)device)[5])(device, &staging, null, &st);
            t->CountStaging = st;
            ok &= t->CountUav != 0 && t->CountStaging != 0;
        }
        if (!ok)
        {
            Release((nint)t, 1);
            state = $"could not create ours ({cubes} cubes): hr 0x{hr:X8} / 0x{hr2:X8}";
            return false;
        }
        array = t;
        swapped = false;
        slots = [];
        return true;
    }

    /// <summary>The game's SRV back in its slot when the array and ours in it are still there; else the game released
    /// ours already and the original is ours to release.</summary>
    private void Unswap()
    {
        if (!swapped || array == null)
            return;
        var env = (byte*)EnvManager.Instance();
        var scene = env == null ? null : *(byte**)(env + EnvScene);
        var game = scene == null ? null : *(KernelTexture**)(scene + SceneArray);
        var slot = game == null ? null : (nint*)((byte*)game + TextureSrv);
        if (game == array->Game && *slot == array->Srv)
        {
            Interlocked.Exchange(ref *slot, original);
            D3DCompiler.Release(array->Srv);   // the slot's reference
        }
        else
            D3DCompiler.Release(original);
        original = 0;
        swapped = false;
    }

    private void RetireArray()
    {
        if (array != null)
            retired.Add(((nint)array, 1, Environment.TickCount64));
        array = null;
    }

    private void RetirePipeline()
    {
        if (pipeline != null)
            retired.Add(((nint)pipeline, 0, Environment.TickCount64));
        pipeline = null;
    }

    private static void Release(nint block, int kind)
    {
        if (block == 0)
            return;
        if (kind == 2)
        {
            D3DCompiler.Release(block);
            return;
        }
        if (kind == 1)
        {
            var t = (Array*)block;
            for (var m = 0; m < Mips; m++)
                D3DCompiler.Release((nint)t->Uav[m]);
            D3DCompiler.Release(t->Srv);
            D3DCompiler.Release(t->Texture);
            D3DCompiler.Release(t->Scratch);
            D3DCompiler.Release(t->BakedLayers);
            D3DCompiler.Release(t->BakedCubes);
            D3DCompiler.Release(t->CountUav);
            D3DCompiler.Release(t->CountTexture);
            D3DCompiler.Release(t->CountStaging);
        }
        else
        {
            var p = (Pipeline*)block;
            D3DCompiler.Release(p->Copy);
            D3DCompiler.Release(p->Live);
            D3DCompiler.Release(p->Count);
            D3DCompiler.Release(p->Constants);
            D3DCompiler.Release(p->Sampler);
        }
        NativeMemory.Free((void*)block);
    }

    /// <summary>After OnDisable (the game's SRV is back): waits out the commands recorded last, then releases.</summary>
    public override void Dispose()
    {
        build.Dispose();
        var since = Environment.TickCount64 - lastRecordTick;
        if (lastRecordTick != 0 && since < RetireMilliseconds)
            Thread.Sleep((int)(RetireMilliseconds - since));
        foreach (var r in retired)
            Release(r.Block, r.Kind);
        retired.Clear();
        EnvProbeService.Unregister();
    }
}
