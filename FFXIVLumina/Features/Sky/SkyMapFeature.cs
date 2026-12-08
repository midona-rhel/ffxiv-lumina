using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;

namespace FFXIVLumina.Features.Sky;

/// <summary>
/// The game's sky as a small map (Shaders/Sky/sky_map.hlsl: the upper hemisphere, longitude × elevation, RGBA16F,
/// mips) that the water reflects where SSR and the env probes find nothing (Shaders/Sky/sky.hlsli SkyRadiance). The
/// game's own environment there is a baked, colourless cube times its ambient light, which gives a pale lavender instead
/// of the blue sky.
/// Inputs, from the game's sky draw of the last published frame (Sky.shcd / Sky2.shcd, stage 7, key 0xC7000000): its
/// cSkyParam snapshot and its 3D sky texture(s) from the draw's PS resource list (Kernel::Texture's SRV, Texture3D),
/// kept with a reference of our own. The map is built at stage 9 order 0x40301 and bound to the water PS at
/// t<see cref="TextureSlots.SkyMap"/> from 0x403EF to the end of stage 9. Clouds are not in the map: the game draws them
/// after the sky, into its own target.
/// Debug views (SKY_DEBUG) run in the map's own pass.
/// - The tunables buffer LuminaParams is bound for the build's compute shader, so CSSky can read the view.
/// - At 0x40304 the map is copied into the scene colour's top-left corner.
/// </summary>
internal sealed unsafe class SkyMapFeature : Feature
{
    public const uint Width = 128, Height = 64, Mips = 6;
    private const uint BuildKey = 0xC9040301;
    private const uint ParamsBindKey = BuildKey - 1, ParamsUnbindKey = BuildKey + 1;
    private const uint ViewKey = BuildKey + 3;   // debug view copy: after the build, before the env cube (0x40310)
    private const int RtmSceneColour = 0x68;
    private const uint FormatRgba16F = 0x2460;   // the engine format of both the scene colour and the map
    private const uint BindKey = 0xC90403EF;
    private const uint UnbindKey = 0xC9FFFFFF;
    private const string ShaderFile = "Sky/sky_map.hlsl";
    private const long RetireMilliseconds = 500;
    private const int ValidateFrames = 300;
    private static readonly string[] SkyShaders = ["Sky.shcd", "Sky2.shcd", "Clear.shcd"];

    [StructLayout(LayoutKind.Sequential)]
    private struct Pipeline
    {
        public nint Sky, Down, Constants, Sampler;
        public nint Texture, Srv;
        public fixed long MipSrv[(int)Mips];
        public fixed long MipUav[(int)Mips];
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MapConstants
    {
        public Vector4 P0, P1, P2, P3, P4, P5;
        public uint SizeX, SizeY, Level, Two;   // Two: 0 Sky, 1 Sky2, 2 Clear (colour in P0); Level: CSDown's mip
    }

    private struct BuildArg
    {
        public Pipeline* Pipeline;
        public nint Sky1, Sky2;     // SRVs we hold a reference to
        public MapConstants Constants;
    }

    private struct BindArg
    {
        public nint Srv;   // 0: unbind
    }

    private struct ViewArg
    {
        public Pipeline* Pipeline;
        public Texture* Scene;
    }

    private readonly FeatureManager manager;
    private readonly List<(nint Block, nint Com, long Tick)> retired = new();
    private Pipeline* pipeline;
    private nint srvVtable;
    private nint held1, held2;          // the sky textures' SRVs, AddRef'd
    private readonly Vector4[] param = new Vector4[6];
    private bool haveParams, two, seenThisFrame;
    private int mode;                   // 0 Sky, 1 Sky2, 2 Clear
    private HashSet<nint> clearShaders = new();
    private HashSet<nint> skyShaders = new();
    private int shaderRefresh;
    private bool guarded = true;        // reads through ModuleInfo's guard (VirtualQuery): a shader's first reads
    private readonly HashSet<nint> validated = new();   // sky / clear shaders whose constants were read once guarded

    // Where a sky PS keeps its 3D texture(s): the qwords at list + Pos1 / Pos2 (list = *(state + ListOffset); Pos2 < 0:
    // one texture), each the SRV itself (Inner < 0) or an object holding it at +Inner. Found once per shader under the
    // guard (Locate); after that only those qwords are read.
    private readonly record struct Location(int ListOffset, int Pos1, int Pos2, int Inner);
    private readonly Dictionary<nint, Location> locations = new();
    private readonly Dictionary<nint, int> searchedAt = new();   // a PS the fallback search ran for: that frame
    private readonly Dictionary<nint, int> failedAt = new();     // a PS whose textures were not found: that frame
    private const int RetryFrames = 30;   // a failed Locate is not tried again sooner (e.g. while a weather's texture loads)
    private static readonly int TextureSrv = (int)Marshal.OffsetOf<Texture>(nameof(Texture.D3D11ShaderResourceView));
    private int frame, stateKey = -1;
    private string state = "off", found = "";
    private long lastRecordTick;

    public SkyMapFeature(FeatureManager manager)
    {
        this.manager = manager;
        manager.Profiler.Add("sky", "C/9 Lumina sky map debug view", ViewKey - 1, ViewKey + 1);
    }

    public override string Id => "sky";
    public override string Title => "Sky map";
    // The game's own sky as a small map that the water reflects where nothing on screen or in the env cube is in the
    // way, instead of the game's baked environment (a pale, colourless cube). Needs Water on.
    public override string Summary => "Shows the real sky in water reflections.";
    public override bool DefaultOn => true;
    public override string Status => Enabled ? state : "off (the water reflects the game's baked environment)";
    public override IReadOnlyList<string> TunableFiles => [ShaderFile];

    private double readMs, findMs;

    private static double DebugMs(long start) =>
        (System.Diagnostics.Stopwatch.GetTimestamp() - start) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;

    public override object DebugState => new
    {
        state,
        found,
        readMs,
        findMs,
        two,
        mode = mode == 2 ? "Clear" : mode == 1 ? "Sky2" : "Sky",
        param = haveParams ? Array.ConvertAll(param, p => $"{p.X:0.####} {p.Y:0.####} {p.Z:0.####} {p.W:0.####}") : null,
    };

    protected override string? OnEnable()
    {
        try
        {
            pipeline = Build();
            lastRecordTick = 0;
            locations.Clear();
            searchedAt.Clear();
            failedAt.Clear();
            validated.Clear();
            stateKey = -1;
            state = "waiting for the game's sky draw";
            return null;
        }
        catch (Exception e)
        {
            Plugin.Log.Error($"sky: {e.Message}");
            return e.Message.Split('\n')[0];
        }
    }

    protected override void OnDisable()
    {
        Retire((nint)pipeline, 0);
        pipeline = null;
        Retire(0, held1);
        Retire(0, held2);
        held1 = held2 = 0;
        haveParams = false;
        stateKey = -1;
        state = "off";
    }

    /// <summary>For another feature's Record (main thread): the sky map's SRV (Shaders/Sky/sky.hlsli: RGBA16F, all mips),
    /// AddRef'd, so the caller Releases it; 0 while the feature is off or no build has been pushed since it was turned
    /// on. Once one has been pushed the map holds a sky (this frame's if the build runs at stage 9 before the caller's
    /// draw, else the last frame's).</summary>
    internal nint SkyMapSrvForRecord()
    {
        if (!Enabled || pipeline == null || lastRecordTick == 0 || pipeline->Srv == 0)
            return 0;
        D3DCompiler.AddRef(pipeline->Srv);
        return pipeline->Srv;
    }

    public override void Update()
    {
        var now = Environment.TickCount64;
        for (var i = retired.Count - 1; i >= 0; i--)
        {
            if (now - retired[i].Tick < RetireMilliseconds)
                continue;
            if (retired[i].Block != 0)
                Release((Pipeline*)retired[i].Block);
            D3DCompiler.Release(retired[i].Com);
            retired.RemoveAt(i);
        }
    }

    public override void Record(nint context)
    {
        if (pipeline == null || manager.Find("water")?.Enabled != true)
            return;
        var readStart = System.Diagnostics.Stopwatch.GetTimestamp();   // debug timing
        ModuleInfo.BeginReadScope();   // its guarded reads share VirtualQuery results (ModuleInfo)
        try
        {
            ReadSkyDraw();
        }
        finally
        {
            ModuleInfo.EndReadScope();
        }
        if (!haveParams)
        {
            readMs = DebugMs(readStart);
            return;   // nothing seen yet: the water falls back to the game's environment (sky.hlsli)
        }
        var clear = mode == 2;
        if (!clear && held1 == 0)
        {
            readMs = DebugMs(readStart);
            return;
        }
        var constants = new MapConstants
        {
            P0 = param[0], P1 = param[1], P2 = param[2], P3 = param[3], P4 = param[4], P5 = param[5],
            Two = clear ? 2u : two && held2 != 0 ? 1u : 0u,
        };
        var sky1 = clear ? 0 : held1;
        var sky2 = !clear && two ? held2 : 0;
        var arg = new BuildArg { Pipeline = pipeline, Sky1 = sky1, Sky2 = sky2, Constants = constants };
        manager.Params.PushBindCompute(context, ParamsBindKey);   // if not bound, CSSky reads 0, so no debug view
        var built = RenderHook.PushCallback(context, BuildKey, &OnBuild, arg);
        manager.Params.PushUnbindCompute(context, ParamsUnbindKey);
        if (built)
        {
            var scene = manager.DebugMode(this, "SKY_DEBUG") != 0 ? SceneColour() : null;
            if (scene != null)
                RenderHook.PushCallback(context, ViewKey, &OnView, new ViewArg { Pipeline = pipeline, Scene = scene });
            RenderHook.PushCallback(context, BindKey, &OnBind, new BindArg { Srv = pipeline->Srv });
            RenderHook.PushCallback(context, UnbindKey, &OnBind, new BindArg());
            lastRecordTick = Environment.TickCount64;
            var key = (clear ? 1 : 0) | (two ? 2 : 0) | (seenThisFrame ? 4 : 0);   // the string only when it changes
            if (key != stateKey)
            {
                stateKey = key;
                state = $"on: {Width}×{Height} map, " + (clear ? "Clear (flat sky)" : two ? "Sky2 (two weathers)" : "Sky")
                        + (seenThisFrame ? "" : ", no sky draw last frame: the last one kept");
            }
        }
        readMs = DebugMs(readStart);
    }

    /// <summary>The scene colour, or null if it has a different format or is too small for the map.</summary>
    private static Texture* SceneColour()
    {
        var rtm = (byte*)FFXIVClientStructs.FFXIV.Client.Graphics.Render.RenderTargetManager.Instance();
        var scene = rtm == null ? null : *(Texture**)(rtm + RtmSceneColour);
        return scene != null && (uint)scene->TextureFormat == FormatRgba16F && scene->AllocatedWidth >= Width
               && scene->AllocatedHeight >= Height ? scene : null;
    }

    // ---- reading the game's sky draw (main thread) ----

    /// <summary>
    /// The sky the game drew in the last published main view (stage 7): Sky.shcd / Sky2.shcd (cSkyParam at b2 and the
    /// 3D sky texture(s)), else Clear.shcd (the flat sky of some weathers, fog: cClearColor at b0, written as is). With
    /// none of them (indoors, a frame without a sky) the last one found is kept.
    /// Cost: the stage-7 commands are found by a binary search of the sorted list (no copy of the view's thousands of
    /// commands), and the pointers they lead to are read directly except the first time a shader is seen and while its
    /// texture location is found, where each read goes through ModuleInfo's VirtualQuery guard (tens of µs per region).
    /// The loaded sky shaders are looked up again every <see cref="ValidateFrames"/> frames.
    /// </summary>
    private void ReadSkyDraw()
    {
        seenThisFrame = false;
        frame++;
        if (skyShaders.Count == 0 || ++shaderRefresh >= ValidateFrames)
        {
            shaderRefresh = 0;
            skyShaders = new HashSet<nint>();
            clearShaders = new HashSet<nint>();
            var findStart = System.Diagnostics.Stopwatch.GetTimestamp();   // debug: what the search costs
            foreach (var (path, shader) in ShcdShaders.Find(SkyShaders))
                (path.EndsWith("/Clear.shcd") ? clearShaders : skyShaders).Add(shader);
            findMs = DebugMs(findStart);
            // shaders no longer loaded: forget what was found for them (a new one is read under the guard first)
            validated.RemoveWhere(p => !skyShaders.Contains(p) && !clearShaders.Contains(p));
            foreach (var p in new List<nint>(locations.Keys))
                if (!skyShaders.Contains(p))
                    locations.Remove(p);
            if (skyShaders.Count == 0 && clearShaders.Count == 0)
            {
                stateKey = -1;
                state = "waiting: Sky.shcd not loaded";
                return;
            }
        }
        if (!SkyStageRange(out var list, out var first, out var end))
            return;
        byte* clearState = null;
        for (var i = first; i < end; i++)
        {
            var cmd = *(nint*)(list + i * 16 + 8);
            if (cmd == 0 || *(int*)cmd != 5)
                continue;
            var s = (byte*)cmd + KernelOffsets.DrawState;
            var ps = *(nint*)(s + KernelOffsets.DrawStatePs);
            if (clearShaders.Contains(ps))
            {
                clearState = s;
                continue;
            }
            if (!skyShaders.Contains(ps) || !ReadShaderConstants(s, ps, 2, 6))
                continue;
            FindTextures(s);
            mode = two ? 1 : 0;
            seenThisFrame = true;
            return;
        }
        if (clearState != null && ReadShaderConstants(clearState, *(nint*)(clearState + KernelOffsets.DrawStatePs), 0, 1))
        {
            mode = 2;
            seenThisFrame = true;
        }
    }

    /// <summary>ReadConstants, guarded the first time for each shader (its descriptors and the snapshot list's layout
    /// are then known; the objects belong to a draw of the frame being read, so they are alive).</summary>
    private bool ReadShaderConstants(byte* s, nint ps, int slot, int count)
    {
        guarded = !validated.Contains(ps);
        var ok = ReadConstants(s, slot, count);
        if (ok && guarded)
            validated.Add(ps);
        guarded = false;
        return ok;
    }

    /// <summary>The main view's sorted list (last published) and the index range of its stage-7 keys (0xC7xxxxxx).</summary>
    private static bool SkyStageRange(out nint list, out int first, out int end)
    {
        list = 0;
        first = end = 0;
        var device = (byte*)Device.Instance();
        if (device == null || *(int*)(device + KernelOffsets.DeviceRenderState) != 1)
            return false;
        var half = *(device + KernelOffsets.DeviceSortedHalf) & 1;
        list = *(nint*)(device + KernelOffsets.DeviceSortedArrays + (half * KernelOffsets.ViewCount + KernelOffsets.MainView) * 8);
        var count = *(int*)(device + KernelOffsets.DeviceSortedCounts + (half * KernelOffsets.ViewCount + KernelOffsets.MainView) * 4);
        if (list == 0 || count <= 0 || count > 1_000_000)
            return false;
        first = LowerBound(list, count, 0xC7000000);
        end = LowerBound(list, count, 0xC8000000);
        return end > first;
    }

    private static int LowerBound(nint list, int count, uint key)
    {
        int lo = 0, hi = count;
        while (lo < hi)
        {
            var mid = (lo + hi) >> 1;
            if (*(uint*)(list + mid * 16) < key)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    }

    /// <summary>Guarded (ModuleInfo, VirtualQuery) on validation frames, a plain copy otherwise.</summary>
    private bool Read(nint address, int bytes, void* output)
    {
        if (guarded)
            return ModuleInfo.TryRead(address, bytes, output);
        if (address < 0x10000 || (address & 3) != 0)
            return false;
        Buffer.MemoryCopy((void*)address, output, bytes, bytes);
        return true;
    }

    private bool ReadPointer(nint address, out nint value)
    {
        nint v = 0;
        var ok = (address & 7) == 0 && Read(address, 8, &v);
        value = ok ? v : 0;
        return ok;
    }

    /// <summary>The draw's snapshot of the PS cbuffer at <paramref name="slot"/> (count float4) into param: the pixel
    /// shader's CB descriptors {u16 slot, u16 sizeVec4, u32 id} paired with the state's snapshot list {src, size, id}
    /// (as CommandLists.PsConstants).</summary>
    private bool ReadConstants(byte* s, int slot, int count)
    {
        var ps = *(nint*)(s + KernelOffsets.DrawStatePs);
        var list = *(nint*)(s + KernelOffsets.DrawStatePsConstants);
        ushort n;
        nint descriptors;
        if (ps == 0 || list == 0 || !Read(ps + KernelOffsets.ShaderConstantBufferCount, 2, &n)
            || !ReadPointer(ps + KernelOffsets.ShaderConstantBuffers, out descriptors) || n == 0 || n > 16)
            return false;
        for (var i = 0; i < n; i++)
        {
            ulong desc;
            nint source;
            if (!Read(descriptors + i * 8, 8, &desc) || !ReadPointer(list + i * 16, out source))
                return false;
            if ((int)(desc & 0xFF) != slot || source == 0)
                continue;
            var p = stackalloc Vector4[6];
            if (!Read(source, sizeof(Vector4) * count, p))
                return false;
            for (var k = 0; k < count; k++)
                if (!(float.IsFinite(p[k].X) && float.IsFinite(p[k].Y) && float.IsFinite(p[k].Z) && float.IsFinite(p[k].W)))
                    return false;
            for (var k = 0; k < 6; k++)
                param[k] = k < count ? p[k] : default;
            haveParams = true;
            return true;
        }
        return false;
    }

    /// <summary>
    /// The sky texture(s) of this draw: only the qwords its shader's <see cref="Location"/> names are read. A texture
    /// other than the ones held (the weather changed it) is checked to be a Texture3D view before it is taken; if it is
    /// not, the location is dropped and found again.
    /// </summary>
    private void FindTextures(byte* s)
    {
        var ps = *(nint*)(s + KernelOffsets.DrawStatePs);
        if (!locations.TryGetValue(ps, out var at) && !Locate(s, ps, out at))
            return;   // what is held stays
        nint list;
        if (!ReadPointer((nint)(s + at.ListOffset), out list) || list == 0)
            return;
        var srv1 = SrvAt(list, at.Pos1, at.Inner);
        var srv2 = at.Pos2 >= 0 ? SrvAt(list, at.Pos2, at.Inner) : 0;
        if (srv1 == 0 || !Known(srv1) || srv2 != 0 && !Known(srv2))
        {
            locations.Remove(ps);
            return;
        }
        two = srv2 != 0;
        Hold(ref held1, srv1);
        Hold(ref held2, srv2);
    }

    private bool Known(nint srv) => srv == held1 || srv == held2 || IsTexture3DView(srv);

    /// <summary>
    /// Finds where a sky PS keeps its Texture3D SRVs, every read guarded: first the mapped path (the PS resource list at
    /// state+<see cref="KernelOffsets.DrawStatePsResources"/>, the shader's resource count, each entry's Kernel::Texture
    /// and its D3D11ShaderResourceView); if that holds none, a search of the state block (each pointer in it as a list
    /// whose qwords are the SRV itself or an object holding it), at most once per <see cref="ValidateFrames"/> frames
    /// per shader.
    /// </summary>
    private bool Locate(byte* s, nint ps, out Location at)
    {
        if (failedAt.TryGetValue(ps, out var failed) && frame - failed < RetryFrames)
        {
            at = default;
            return false;
        }
        var wasGuarded = guarded;
        guarded = true;
        try
        {
            uint count;
            if (Read(ps + KernelOffsets.ShaderResourceCount, 4, &count) && count is > 0 and <= 16
                && Find(s, new Location(KernelOffsets.DrawStatePsResources, -1, -1, TextureSrv), (int)count,
                        KernelOffsets.ResourceEntrySize, KernelOffsets.ResourceEntryTexture, out at))
            {
                found = $"PS resource list (state+0x{KernelOffsets.DrawStatePsResources:X}, {count} entries), entry {at.Pos1 / KernelOffsets.ResourceEntrySize}"
                        + (at.Pos2 >= 0 ? $" and {at.Pos2 / KernelOffsets.ResourceEntrySize}" : "");
                locations[ps] = at;
                failedAt.Remove(ps);
                return true;
            }
            failedAt[ps] = frame;
            if (searchedAt.TryGetValue(ps, out var when) && frame - when < ValidateFrames)
            {
                at = default;
                return false;
            }
            searchedAt[ps] = frame;
            for (var off = 0x30; off <= 0xB8; off += 8)
                for (var inner = -8; inner <= 0x100; inner += 8)
                    if (Find(s, new Location(off, -1, -1, inner), 12, 8, 0, out at))
                    {
                        found = $"search: state+0x{off:X} list, " + (inner < 0 ? "the SRV itself" : $"SRV at +0x{inner:X} of the entry");
                        Plugin.Log.Warning($"sky: no Texture3D in the PS resource list; found by the search at {found}");
                        locations[ps] = at;
                        failedAt.Remove(ps);
                        return true;
                    }
            stateKey = -1;
            state = "sky texture not found in the draw state";
            at = default;
            return false;
        }
        finally
        {
            guarded = wasGuarded;
        }
    }

    /// <summary>The first two distinct Texture3D SRVs among <paramref name="count"/> qwords of the list at
    /// state+where.ListOffset (qword i at i·stride + field); the location of them, or false.</summary>
    private bool Find(byte* s, Location where, int count, int stride, int field, out Location at)
    {
        at = where;
        nint list;
        if (!ReadPointer((nint)(s + where.ListOffset), out list) || list == 0)
            return false;
        int pos1 = -1, pos2 = -1;
        nint first = 0;
        for (var i = 0; i < count; i++)
        {
            var pos = i * stride + field;
            var srv = SrvAt(list, pos, where.Inner);
            if (srv == 0 || srv == first || !Known(srv))
                continue;
            if (pos1 < 0)
            {
                pos1 = pos;
                first = srv;
            }
            else
            {
                pos2 = pos;
                break;
            }
        }
        at = where with { Pos1 = pos1, Pos2 = pos2 };
        return pos1 >= 0;
    }

    /// <summary>The qword at list+pos taken as the SRV (inner &lt; 0) or as an object holding it at +inner; 0 if unreadable.</summary>
    private nint SrvAt(nint list, int pos, int inner)
    {
        if (!ReadPointer(list + pos, out var entry) || entry == 0)
            return 0;
        if (inner < 0)
            return entry;
        return ReadPointer(entry + inner, out var srv) ? srv : 0;
    }

    private void Hold(ref nint held, nint srv)
    {
        if (srv == held)
            return;
        D3DCompiler.AddRef(srv);
        Retire(0, held);
        held = srv;
    }

    private bool IsTexture3DView(nint srv)
    {
        nint vt;
        if (!ModuleInfo.TryReadPointers(srv, 1, &vt) || vt != srvVtable)
            return false;
        var desc = stackalloc uint[10];
        ((delegate* unmanaged<nint, uint*, void>)(*(void***)srv)[8])(srv, desc);   // ID3D11ShaderResourceView::GetDesc
        return desc[1] == 8;   // D3D11_SRV_DIMENSION_TEXTURE3D
    }

    // ---- render thread ----

    [UnmanagedCallersOnly]
    private static void OnBuild(void* argument)
    {
        try
        {
            OnBuildBody(argument);
        }
        catch (Exception e)
        {
            NativeGuard.Fault("sky", nameof(OnBuild), e);
        }
    }

    private static void OnBuildBody(void* argument)
    {
        var a = (BuildArg*)argument;
        var ctx = RenderHook.D3DContext();
        if (ctx == 0)
            return;
        var p = a->Pipeline;
        D3D11State saved;
        D3D11State.Capture(&saved, ctx);
        try
        {
            D3D11State.SetRenderTarget(ctx, 0);
            D3D11State.CsSetConstantBuffer(ctx, p->Constants);
            D3D11Views.CsSetSampler(ctx, 0, p->Sampler);
            var c = a->Constants;
            for (uint m = 0; m < Mips; m++)
            {
                c.SizeX = Math.Max(Width >> (int)m, 1u);
                c.SizeY = Math.Max(Height >> (int)m, 1u);
                c.Level = m;
                D3D11.UpdateSubresource(ctx, p->Constants, &c);
                D3D11Views.CsSetShaderResource(ctx, 2, 0);
                D3D11Views.CsSetUnorderedAccessView(ctx, 0, (nint)p->MipUav[m]);
                if (m == 0)
                {
                    D3D11Views.CsSetShaderResource(ctx, 0, a->Sky1);
                    D3D11Views.CsSetShaderResource(ctx, 1, a->Sky2);
                    D3D11State.CsSetShader(ctx, p->Sky);
                }
                else
                {
                    D3D11Views.CsSetShaderResource(ctx, 2, (nint)p->MipSrv[m - 1]);
                    D3D11State.CsSetShader(ctx, p->Down);
                }
                D3D11.Dispatch(ctx, (c.SizeX + 7) / 8, (c.SizeY + 7) / 8, 1);
            }
            D3D11Views.CsSetUnorderedAccessView(ctx, 0, 0);
            for (uint t = 0; t < 3; t++)
                D3D11Views.CsSetShaderResource(ctx, t, 0);
        }
        finally
        {
            D3D11State.Restore(&saved, ctx);
        }
    }

    /// <summary>Debug view: copies the map's top mip into the scene colour's top-left corner.</summary>
    [UnmanagedCallersOnly]
    private static void OnView(void* argument)
    {
        try
        {
            var a = (ViewArg*)argument;
            var ctx = RenderHook.D3DContext();
            var scene = (nint)a->Scene->D3D11Texture2D;
            if (ctx == 0 || scene == 0 || a->Pipeline->Texture == 0)
                return;
            D3D11State saved;
            D3D11State.Capture(&saved, ctx);
            try
            {
                D3D11State.SetRenderTarget(ctx, 0);
                D3D11.CopyTopLeft(ctx, scene, a->Pipeline->Texture, Width, Height);
            }
            finally
            {
                D3D11State.Restore(&saved, ctx);
            }
        }
        catch (Exception e)
        {
            NativeGuard.Fault("sky", nameof(OnView), e);
        }
    }

    [UnmanagedCallersOnly]
    private static void OnBind(void* argument)
    {
        try
        {
            OnBindBody(argument);
        }
        catch (Exception e)
        {
            NativeGuard.Fault("sky", nameof(OnBind), e);
        }
    }

    private static void OnBindBody(void* argument)
    {
        var ctx = RenderHook.D3DContext();
        if (ctx != 0)
            D3D11Views.PsSetShaderResource(ctx, TextureSlots.SkyMap, ((BindArg*)argument)->Srv);
    }

    // ---- main thread: creating and releasing ----

    private Pipeline* Build()
    {
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            throw new InvalidOperationException("no D3D11 device");
        var d = (nint)device->D3D11Forwarder;
        var source = ShaderSource.Load(manager.ShaderPath(ShaderFile), manager.Values, manager.ParamLayout);
        var p = (Pipeline*)NativeMemory.AllocZeroed((nuint)sizeof(Pipeline));
        try
        {
            p->Sky = Shader(d, source, "CSSky");
            p->Down = Shader(d, source, "CSDown");
            p->Constants = D3D11.CreateConstantBuffer(d, (uint)sizeof(MapConstants), out var hr);
            p->Sampler = D3D11Views.CreateLinearClampSampler(d);
            const uint format = D3D11Views.FormatR16G16B16A16Float;
            p->Texture = D3D11Views.CreateTexture(d, Width, Height, Mips, 1, format,
                                                  D3D11.BindShaderResource | D3D11.BindUnorderedAccess, 0, out var hr2);
            if (p->Constants == 0 || p->Sampler == 0 || p->Texture == 0)
                throw new InvalidOperationException($"sky map resources: hr 0x{hr:X8} / 0x{hr2:X8}");
            p->Srv = D3D11Views.CreateSrv(d, p->Texture, format, D3D11Views.SrvTexture2D, 0, Mips);
            for (uint m = 0; m < Mips; m++)
            {
                p->MipSrv[m] = D3D11Views.CreateSrv(d, p->Texture, format, D3D11Views.SrvTexture2D, m, 1);
                p->MipUav[m] = D3D11Views.CreateUav(d, p->Texture, format, D3D11Views.UavTexture2D, m);
                if (p->MipSrv[m] == 0 || p->MipUav[m] == 0)
                    throw new InvalidOperationException($"sky map views of mip {m}");
            }
            if (p->Srv == 0)
                throw new InvalidOperationException("sky map SRV");
            srvVtable = *(nint*)p->Srv;
            return p;
        }
        catch
        {
            Release(p);
            throw;
        }
    }

    private nint Shader(nint device, string source, string entry)
    {
        var code = D3DCompiler.Compile(source, manager.ShaderPath(ShaderFile), entry, "cs_5_0", manager.Defines,
                                       out var messages)
                   ?? throw new InvalidOperationException($"{entry}: {messages}");
        var shader = D3D11.CreateShader(device, D3D11.CreateComputeShaderIndex, code, out var hr);
        return shader != 0 ? shader : throw new InvalidOperationException($"create {entry}: hr 0x{hr:X8}");
    }

    private void Retire(nint block, nint com)
    {
        if (block != 0 || com != 0)
            retired.Add((block, com, Environment.TickCount64));
    }

    private static void Release(Pipeline* p)
    {
        if (p == null)
            return;
        for (var m = 0; m < Mips; m++)
        {
            D3DCompiler.Release((nint)p->MipSrv[m]);
            D3DCompiler.Release((nint)p->MipUav[m]);
        }
        D3DCompiler.Release(p->Srv);
        D3DCompiler.Release(p->Texture);
        D3DCompiler.Release(p->Sky);
        D3DCompiler.Release(p->Down);
        D3DCompiler.Release(p->Constants);
        D3DCompiler.Release(p->Sampler);
        NativeMemory.Free(p);
    }

    public override void Dispose()
    {
        if (Enabled)
            OnDisable();
        var since = Environment.TickCount64 - lastRecordTick;
        if (lastRecordTick != 0 && since < RetireMilliseconds)
            Thread.Sleep((int)(RetireMilliseconds - since));
        foreach (var r in retired)
        {
            if (r.Block != 0)
                Release((Pipeline*)r.Block);
            D3DCompiler.Release(r.Com);
        }
        retired.Clear();
    }
}
