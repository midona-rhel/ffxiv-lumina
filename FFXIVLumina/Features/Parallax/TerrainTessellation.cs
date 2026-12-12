using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading;
using Dalamud.Hooking;
using FFXIVLumina.Core;
using FFXIVLumina.Shaders;
using KO = FFXIVLumina.Native.KernelOffsets;

namespace FFXIVLumina.Features.Parallax;

/// <summary>
/// Real geometry for the terrain in place of its parallax, in the main view and in its shadows.
/// <list type="bullet">
/// <item>G-buffer (main view, subview C, stage 2): the terrain.shpk draws whose pixel shader has the parallax get a hull
/// and domain shader (Shaders/Parallax/terrain_tess.hlsl) through the draw state's HS/DS block (+0x88): the engine binds
/// it and draws the triangle list as patches. Its CB and resource lists are built per draw from the draw's own PS lists
/// (camera, material, normal maps), plus our TessParams.</item>
/// <item>Depth pre-pass (stage 1): the G-buffer pass tests against the pre-pass depth without writing its own, so the
/// pre-pass draws of the same meshes take the G-buffer draw's vertex shader, vertex streams, VS lists and HS/DS block
/// (they keep their pixel shader, ps0: SV_POSITION only, and their render states).</item>
/// <item>Shadow cascades (subviews 0-4, stage 1): the game draws a terrain plate's shadow in one call over the plate's
/// own shadow mesh (its own vertices, all materials). When the plate's G-buffer submeshes cover exactly as many indices,
/// that call is replaced by one per submesh, drawn like the G-buffer's (its VS and vertex streams) with the cascade's
/// camera (the shadow draw's VS lists: the same CB layout) and the SHADOW kernels, which project with that camera's
/// main-view-to-clip matrix: displaced where the submesh is, flat (LAYERS 0) where it has no parallax. The new draws
/// need a longer list, so the executor is given a copy with them in place. Plates not in the main view keep the game's.</item>
/// </list>
/// Where: on the render thread, at the start of each frame (a hook on its frame executor, 0x1402348A0), in the
/// published main-view list: every draw is there, whichever thread recorded it, and none has run yet. Everything built
/// per frame lives in <see cref="arena"/>, reused every frame (the engine reads it only while it executes the frame).
/// The main thread publishes a read-only <see cref="Snapshot"/>; the render thread only reads it.
/// </summary>
internal sealed unsafe class TerrainTessellation : IDisposable
{
    // terrain.shpk vertex shaders of the parallax draws and their output layouts (terrain_tess.hlsl LAYOUT)
    public static readonly int[] LayoutVs = [8, 9, 10];
    private const int ShadowVsIndex = 0;   // terrain.shpk's shadow VS (b0 camera, b1 instancing, position only)
    // 0..11: shadow × layout × layers (1, 2), index shadow * 6 + layout * 2 + layers - 1 (layout 8 has no layer
    // weight: no 2); 12..14: the flat shadow (LAYERS 0) per layout
    public const int Variants = 15;
    public static int Variant(bool shadow, int layout, int layers) =>
        layers == 0 ? 12 + layout : (shadow ? 6 : 0) + layout * 2 + layers - 1;
    public static bool Valid(int variant) => variant >= 12 || variant % 6 != 1;
    public static (string, string)[] Defines(int variant) => variant >= 12
        ? [("LAYOUT", LayoutVs[variant - 12].ToString()), ("LAYERS", "0"), ("SHADOW", "1")]
        : [("LAYOUT", LayoutVs[variant % 6 / 2].ToString()), ("LAYERS", (variant % 2 + 1).ToString()),
           ("SHADOW", (variant / 6).ToString())];

    private const int ArenaBytes = 8 << 20;
    private const int MaxResources = 4;
    private const int ParamsVec4 = 2;
    private const int ParamBuffers = 3;   // rotated every frame, so the engine's CB cache sees a new source
    private const int BlockBytes = KO.HsDsBlockSize + 3 * 16 + MaxResources * KO.ResourceEntrySize;
    private const int CommandBytes = 0xC0;   // a DrawIndexed(Instanced) command: header and state (+0x20 .. +0xB0)

    [StructLayout(LayoutKind.Sequential)]
    public struct Objects
    {
        public fixed long Shaders[Variants * 2];   // HS, DS per variant
    }

    // a fake Kernel shader the engine binds as HS or DS: descriptor lists, counts, slot mask, the D3D object
    [StructLayout(LayoutKind.Explicit, Size = 0xB0)]
    private struct KernelShader
    {
        [FieldOffset(KO.ShaderConstantBuffers)] public ulong* Constants;
        [FieldOffset(KO.ShaderResources)] public ulong* Resources;
        [FieldOffset(KO.ShaderConstantBufferCount)] public uint ConstantCount;
        [FieldOffset(KO.ShaderResourceCount)] public uint ResourceCount;
        [FieldOffset(KO.ShaderTextureCount)] public uint TextureCount;
        [FieldOffset(KO.ShaderResourceSlotMask)] public uint SlotMask;
        [FieldOffset(KO.PixelShaderDirectXObject)] public nint Object;
        [FieldOffset(0x70)] public fixed ulong Descriptors[7];   // 3 CB, then up to 4 resource descriptors
    }

    /// <summary>A parallax pixel shader: where its inputs are in a draw's lists, its layer count, our kernels.</summary>
    private sealed class Pixel
    {
        public int Camera, Material, Layers;
        public readonly int[] Resources = new int[MaxResources];   // the draw's resource entries, in our order
        public readonly KernelShader*[] Hs = new KernelShader*[6], Ds = new KernelShader*[6];   // by layout, + 3 shadow
    }

    private sealed class Snapshot
    {
        public readonly Dictionary<nint, Pixel> Pixels = new();
        public readonly HashSet<nint> TerrainPs = new();         // every terrain.shpk pixel shader
        public readonly Dictionary<nint, int> Layouts = new();   // VS kernel → layout index
        public nint ShadowVs;
        public readonly KernelShader*[] FlatHs = new KernelShader*[3], FlatDs = new KernelShader*[3];   // by layout
        public readonly List<nint> Kernels = new();
    }

    // a G-buffer submesh of a terrain plate: its index range, its draw's state, and how it was tessellated (null: not)
    private readonly record struct Submesh(uint Start, uint Count, nint State, int Layout, Pixel? Pixel);

    private readonly Feature owner;
    private readonly ShaderProgram<Objects> program;
    private Hook<ExecuteFrameDelegate>? hook;
    private Snapshot? snapshot;                                  // read by the render thread
    private readonly byte* arena = (byte*)NativeMemory.AlignedAlloc(ArenaBytes, 16);
    private readonly float* parameters = (float*)NativeMemory.AlignedAlloc(ParamBuffers * ParamsVec4 * 16, 16);
    private readonly float[] settings = new float[ParamsVec4 * 4];      // written by the main thread, copied per frame
    // render thread only, cleared every frame
    private readonly Dictionary<(nint, uint, uint, int), Submesh> meshes = new();   // tessellated mesh → its G-buffer draw
    private readonly Dictionary<(nint, int), List<Submesh>> plates = new();          // index buffer, base vertex → submeshes
    private int paramIndex, used;
    private volatile int lastTessellated, lastPrepass, lastShadow, lastSkipped;
    private double patchMs;   // the render thread's patching time, smoothed

    private delegate void ExecuteFrameDelegate(nint renderer, nint list, int count);

    public TerrainTessellation(Feature owner, ShaderProgram<Objects> program)
    {
        this.owner = owner;
        this.program = program;
    }

    public bool Active => snapshot != null;
    public string Status => snapshot == null ? "off"
        : $"{lastTessellated} terrain draws tessellated (and {lastPrepass} pre-pass draws, {lastShadow} shadow submeshes), "
          + $"{lastSkipped} skipped, {patchMs:0.000} ms render thread";

    /// <summary>The frame's TessParams (main thread; the render thread copies them at its next frame).</summary>
    public void SetParameters(float pixelsPerUnit, float targetPixels, float maxFactor, float fadeStart, float fadeEnd,
                              float tileYalms, float depth, float center)
    {
        lock (settings)
        {
            settings[0] = pixelsPerUnit;
            settings[1] = targetPixels;
            settings[2] = maxFactor;
            settings[3] = fadeStart;
            settings[4] = fadeEnd;
            settings[5] = tileYalms;
            settings[6] = depth;
            settings[7] = center;
        }
    }

    /// <summary>Starts (or restarts, after a reload or a rebuild) with terrain.shpk's resident kernels: <paramref name="ps"/>
    /// the pixel shaders, <paramref name="vs"/> the vertex shaders, <paramref name="slots"/> each parallax PS's
    /// resources by index. False when the shaders are not built yet or the hook cannot be made.</summary>
    public bool Start(nint[] ps, nint[] vs, IReadOnlyDictionary<int, ShaderPackageFile.Resource[]> slots, out string? error)
    {
        error = null;
        if (program.Current == null)
            return false;
        if (hook == null)
        {
            if (!Plugin.SigScanner.TryScanText(KO.Signatures.ExecuteFrame, out var address))
            {
                error = "the render thread's frame executor was not found (game update?)";
                return false;
            }
            hook = Plugin.Interop.HookFromAddress<ExecuteFrameDelegate>(address, Detour);
            hook.Enable();
        }
        var next = new Snapshot { ShadowVs = vs.Length > ShadowVsIndex ? vs[ShadowVsIndex] : 0 };
        foreach (var p in ps)
            if (p != 0)
                next.TerrainPs.Add(p);
        for (var i = 0; i < LayoutVs.Length; i++)
            if (LayoutVs[i] < vs.Length && vs[LayoutVs[i]] != 0)
                next.Layouts[vs[LayoutVs[i]]] = i;
        nint cameraSource = 0;
        Pixel? cameraPixel = null;
        foreach (var (index, resources) in slots)
            if (index < ps.Length && ps[index] != 0 && Describe(ps[index], resources) is { } pixel)
            {
                MakeKernels(ps[index], pixel, next);
                next.Pixels[ps[index]] = pixel;
                (cameraSource, cameraPixel) = (ps[index], pixel);
            }
        if (cameraPixel != null)
            MakeFlatKernels(*(*(ulong**)(cameraSource + KO.ShaderConstantBuffers) + cameraPixel.Camera), next);
        Replace(next);
        return true;
    }

    public void Stop() => Replace(null);

    /// <summary>A new build of the shaders: point every kernel at its objects.</summary>
    public void Rebuilt()
    {
        var s = snapshot;
        var objects = program.Current;
        if (s == null || objects == null)
            return;
        foreach (var pixel in s.Pixels.Values)
            for (var k = 0; k < 6; k++)
            {
                var variant = Variant(k >= 3, k % 3, pixel.Layers);
                if (pixel.Hs[k] != null)
                    pixel.Hs[k]->Object = (nint)objects->Shaders[variant * 2];
                if (pixel.Ds[k] != null)
                    pixel.Ds[k]->Object = (nint)objects->Shaders[variant * 2 + 1];
            }
        for (var layout = 0; layout < 3; layout++)
            if (s.FlatHs[layout] != null)
            {
                s.FlatHs[layout]->Object = (nint)objects->Shaders[Variant(true, layout, 0) * 2];
                s.FlatDs[layout]->Object = (nint)objects->Shaders[Variant(true, layout, 0) * 2 + 1];
            }
    }

    private void Replace(Snapshot? next)
    {
        var old = Interlocked.Exchange(ref snapshot, next);
        if (old != null)
            foreach (var k in old.Kernels)
                owner.Host.Retirement.Add(k, p => NativeMemory.Free((void*)p), owner.Host.Frame);   // after the frames that used them
    }

    /// <summary>The draw-list indices of the pixel shader's camera and material CBs and its normal maps' samplers and
    /// textures, found by slot (byte 0 of a kernel descriptor; <paramref name="resources"/> from the package file).</summary>
    private static Pixel? Describe(nint kernel, ShaderPackageFile.Resource[] resources)
    {
        int Slot(string name, ShaderPackageFile.ResourceKind kind) =>
            Array.Find(resources, r => r.Name == name && r.Kind == kind) is { Name: not null } r ? r.Slot : -1;
        var cbs = *(ulong**)(kernel + KO.ShaderConstantBuffers);
        var descriptors = *(ulong**)(kernel + KO.ShaderResources);
        var cbCount = *(int*)(kernel + KO.ShaderConstantBufferCount);
        var count = *(int*)(kernel + KO.ShaderResourceCount);
        var textures = *(int*)(kernel + KO.ShaderTextureCount);
        if (cbs == null || descriptors == null || cbCount is <= 0 or > 16 || count is <= 0 or > 64 || textures <= 0 || textures > count)
            return null;
        int CbIndex(int slot)
        {
            for (var i = 0; slot >= 0 && i < cbCount; i++)
                if ((int)(cbs[i] & 0xFF) == slot)
                    return i;
            return -1;
        }
        int ResourceIndex(int slot, bool texture)
        {
            for (var i = texture ? count - textures : 0; slot >= 0 && i < (texture ? count : count - textures); i++)
                if ((int)(descriptors[i] & 0xFF) == slot)
                    return i;
            return -1;
        }
        var layers = Slot("g_SamplerNormalMap1", ShaderPackageFile.ResourceKind.Texture) >= 0 ? 2 : 1;
        var pixel = new Pixel
        {
            Camera = CbIndex(Slot("g_CameraParameter", ShaderPackageFile.ResourceKind.Constants)),
            Material = CbIndex(Slot("g_MaterialParameter", ShaderPackageFile.ResourceKind.Constants)),
            Layers = layers,
        };
        // our order: the samplers (s0, s1), then the textures (t0, t1)
        for (var l = 0; l < layers; l++)
        {
            var name = $"g_SamplerNormalMap{l}";
            pixel.Resources[l] = ResourceIndex(Slot(name, ShaderPackageFile.ResourceKind.Sampler), false);
            pixel.Resources[layers + l] = ResourceIndex(Slot(name, ShaderPackageFile.ResourceKind.Texture), true);
        }
        for (var i = 0; i < layers * 2; i++)
            if (pixel.Resources[i] < 0)
                return null;
        return pixel.Camera >= 0 && pixel.Material >= 0 ? pixel : null;
    }

    private KernelShader* NewKernel(Snapshot into, int variant, int domain)
    {
        var kernel = (KernelShader*)NativeMemory.AllocZeroed((nuint)sizeof(KernelShader));
        into.Kernels.Add((nint)kernel);
        kernel->Constants = kernel->Descriptors;
        kernel->Resources = kernel->Descriptors + 3;
        kernel->Object = (nint)program.Current->Shaders[variant * 2 + domain];
        return kernel;
    }

    // our HS and DS kernels for each layout the pixel shader can follow (two layers need the layer weight: not vs8),
    // main view and shadow: b0 camera, b1 material, b2 TessParams; the DS's normal maps s0, s1, t0, t1
    private void MakeKernels(nint ps, Pixel pixel, Snapshot into)
    {
        var cbs = *(ulong**)(ps + KO.ShaderConstantBuffers);
        var descriptors = *(ulong**)(ps + KO.ShaderResources);
        for (var k = 0; k < 6; k++)
        {
            var variant = Variant(k >= 3, k % 3, pixel.Layers);
            if (!Valid(variant))
                continue;
            for (var domain = 0; domain < 2; domain++)
            {
                var kernel = NewKernel(into, variant, domain);
                var material = cbs[pixel.Material];
                kernel->Descriptors[0] = cbs[pixel.Camera] & ~0xFFUL;
                kernel->Descriptors[1] = (material & ~0xFFUL) | 1;
                kernel->Descriptors[2] = (material & 0xFFFFFFFF_00000000UL) | ((ulong)ParamsVec4 << 16) | 2;
                kernel->ConstantCount = 3;
                if (domain == 1)
                {
                    for (var i = 0; i < pixel.Layers * 2; i++)
                        kernel->Descriptors[3 + i] = (descriptors[pixel.Resources[i]] & ~0xFFUL) | (uint)(i % pixel.Layers);
                    kernel->ResourceCount = (uint)pixel.Layers * 2;
                    kernel->TextureCount = (uint)pixel.Layers;
                    kernel->SlotMask = pixel.Layers == 2 ? 3u : 1u;
                }
                (domain == 0 ? pixel.Hs : pixel.Ds)[k] = kernel;
            }
        }
    }

    // the flat shadow kernels: b0 camera, b2 TessParams (the list's middle entry, b1, is a repeat of the camera)
    private void MakeFlatKernels(ulong camera, Snapshot into)
    {
        for (var layout = 0; layout < 3; layout++)
            for (var domain = 0; domain < 2; domain++)
            {
                var kernel = NewKernel(into, Variant(true, layout, 0), domain);
                kernel->Descriptors[0] = camera & ~0xFFUL;
                kernel->Descriptors[1] = (camera & ~0xFFUL) | 1;
                kernel->Descriptors[2] = (camera & 0xFFFFFFFF_00000000UL) | ((ulong)ParamsVec4 << 16) | 2;
                kernel->ConstantCount = 3;
                (domain == 0 ? into.FlatHs : into.FlatDs)[layout] = kernel;
            }
    }

    // ---- render thread ----

    private void Detour(nint renderer, nint list, int count)
    {
        try
        {
            if (snapshot is { } s && list != 0 && count is > 0 and < 1_000_000)
            {
                var start = System.Diagnostics.Stopwatch.GetTimestamp();
                (list, count) = Patch(s, list, count);
                patchMs = patchMs * 0.95 + System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds * 0.05;
            }
        }
        catch (Exception e)
        {
            NativeGuard.Fault("parallax", nameof(Detour), e);
            snapshot = null;
        }
        hook!.Original(renderer, list, count);
    }

    private byte* Allocate(int bytes)
    {
        if (used + bytes > ArenaBytes)
            return null;
        var p = arena + used;
        used += (bytes + 15) & ~15;
        return p;
    }

    /// <summary>Patches this frame's draws; returns the list to execute (the game's, or a copy with the shadow
    /// submeshes in place of their plates' shadow draws).</summary>
    private (nint List, int Count) Patch(Snapshot s, nint list, int count)
    {
        var p = parameters + paramIndex * ParamsVec4 * 4;
        paramIndex = (paramIndex + 1) % ParamBuffers;
        lock (settings)
            for (var i = 0; i < ParamsVec4 * 4; i++)
                p[i] = settings[i];
        used = 0;
        int tessellated = 0, prepass = 0, shadow = 0, skipped = 0;
        meshes.Clear();
        foreach (var submeshes in plates.Values)
            submeshes.Clear();
        // the list is sorted by key: the G-buffer stage is [0xC2000000, 0xC3000000), the pre-pass the stage before it
        int prepassStart = LowerBound(list, count, 0xC1000000), gbufferStart = LowerBound(list, count, 0xC2000000),
            gbufferEnd = LowerBound(list, count, 0xC3000000);
        for (var i = gbufferStart; i < gbufferEnd; i++)
        {
            var cmd = *(nint*)(list + i * 16 + 8);
            if (cmd == 0 || *(int*)cmd is not (6 or 7))
                continue;
            var st = (byte*)cmd + KO.DrawIndexedState;
            var ps = *(nint*)(st + KO.DrawStatePs);
            if (!s.TerrainPs.Contains(ps) || !s.Layouts.TryGetValue(*(nint*)(st + KO.DrawStateVs), out var layout))
                continue;
            Pixel? done = null;
            if (s.Pixels.TryGetValue(ps, out var pixel) && *(nint*)(st + KO.DrawStateHsDsBlock) == 0)
            {
                var block = Allocate(BlockBytes);
                if (block != null && Tessellate(st, st, null, pixel, layout, block, p))
                {
                    done = pixel;
                    tessellated++;
                }
                else
                    skipped++;
            }
            var sub = new Submesh(*(uint*)(cmd + KO.DrawIndexedStart), *(uint*)(cmd + KO.DrawIndexedCount), (nint)st, layout, done);
            if (done != null)
                meshes[Mesh(cmd)] = sub;
            var plate = (*(nint*)(st + KO.DrawStateIndexBuffer), *(int*)(cmd + KO.DrawIndexedBaseVertex));
            if (!plates.TryGetValue(plate, out var list2))
                plates[plate] = list2 = new List<Submesh>();
            list2.Add(sub);
        }
        if (tessellated == 0)
        {
            (lastTessellated, lastPrepass, lastShadow, lastSkipped) = (0, 0, 0, skipped);
            return (list, count);
        }
        // the pre-pass draws of the same meshes: the same vertex processing, so they write the displaced depth
        for (var i = prepassStart; i < gbufferStart; i++)
        {
            var cmd = *(nint*)(list + i * 16 + 8);
            if (cmd == 0 || *(int*)cmd is not (6 or 7) || !meshes.TryGetValue(Mesh(cmd), out var twin))
                continue;
            var st = (byte*)cmd + KO.DrawIndexedState;
            var from = (byte*)twin.State;
            TakeVertexProcessing(st, from);
            *(nint*)(st + KO.DrawStateVsConstants) = *(nint*)(from + KO.DrawStateVsConstants);
            *(nint*)(st + KO.DrawStateVsResources) = *(nint*)(from + KO.DrawStateVsResources);
            *(nint*)(st + KO.DrawStateHsDsBlock) = *(nint*)(from + KO.DrawStateHsDsBlock);
            prepass++;
        }
        // the shadow cascades (subviews 0-4, stage 1): a copy of the list where each terrain plate shadow draw whose
        // plate has a tessellated submesh is replaced by its submeshes
        var copy = (byte*)null;
        var n = 0;
        for (var i = 0; i < count; i++)
        {
            var key = *(uint*)(list + i * 16);
            var cmd = *(nint*)(list + i * 16 + 8);
            if (key >> 28 <= 4 && ((key >> 24) & 0xF) == 1 && Split(s, cmd, p) is { } submeshes)
            {
                if (copy == null)
                {
                    // the entries before this one, then room for the rest and the extra draws
                    copy = Allocate((count + 4096) * 16);
                    if (copy == null)
                        break;
                    Buffer.MemoryCopy((void*)list, copy, (long)count * 16, (long)i * 16);
                    n = i;
                }
                foreach (var clone in submeshes)
                {
                    if (n >= count + 4096)
                        break;
                    *(uint*)(copy + n * 16) = key;
                    *(uint*)(copy + n * 16 + 4) = *(uint*)(list + i * 16 + 4);
                    *(nint*)(copy + n * 16 + 8) = clone;
                    n++;
                    shadow++;
                }
                continue;
            }
            if (copy != null && n < count + 4096)
            {
                Buffer.MemoryCopy((void*)(list + i * 16), copy + n * 16, 16, 16);
                n++;
            }
        }
        (lastTessellated, lastPrepass, lastShadow, lastSkipped) = (tessellated, prepass, shadow, skipped);
        return copy != null && n <= count + 4096 ? ((nint)copy, n) : (list, count);
    }

    private readonly List<nint> clones = new();   // render thread only

    /// <summary>A terrain plate's shadow draw whose plate has a tessellated submesh and whose G-buffer submeshes cover
    /// exactly its index count: one new draw per submesh, from a copy of the shadow draw (its render states and camera)
    /// drawing the submesh's range with the G-buffer draw's vertex processing and our SHADOW kernels. Null otherwise.</summary>
    private List<nint>? Split(Snapshot s, nint cmd, float* p)
    {
        if (cmd == 0 || *(int*)cmd is not (6 or 7))
            return null;
        var st = (byte*)cmd + KO.DrawIndexedState;
        if (*(nint*)(st + KO.DrawStateVs) != s.ShadowVs || *(nint*)(st + KO.DrawStateHsDsBlock) != 0
            || !plates.TryGetValue((*(nint*)(st + KO.DrawStateIndexBuffer), *(int*)(cmd + KO.DrawIndexedBaseVertex)), out var submeshes)
            || submeshes.Count == 0)
            return null;
        uint total = 0;
        var any = false;
        foreach (var sub in submeshes)
        {
            total += sub.Count;
            any |= sub.Pixel != null;
        }
        var camera = CameraEntry(st);
        if (!any || total != *(uint*)(cmd + KO.DrawIndexedCount) || camera == null)
            return null;
        clones.Clear();
        foreach (var sub in submeshes)
        {
            var clone = Allocate(CommandBytes);
            var block = Allocate(BlockBytes);
            if (clone == null || block == null)
                return null;
            Buffer.MemoryCopy((void*)cmd, clone, CommandBytes, CommandBytes);
            *(uint*)(clone + KO.DrawIndexedStart) = sub.Start;
            *(uint*)(clone + KO.DrawIndexedCount) = sub.Count;
            var cst = clone + KO.DrawIndexedState;
            var ok = sub.Pixel != null
                ? Tessellate(cst, (byte*)sub.State, camera, sub.Pixel, sub.Layout + 3, block, p)
                : Flat(cst, camera, s, sub.Layout, block, p);
            if (!ok)
                return null;
            TakeVertexProcessing(cst, (byte*)sub.State);   // keeps its own VS lists: the cascade's camera
            clones.Add((nint)clone);
        }
        return clones;
    }

    // the G-buffer draw's vertex shader and vertex streams (its VS reads the normal and uvs the DS needs)
    private static void TakeVertexProcessing(byte* st, byte* from)
    {
        *(nint*)(st + KO.DrawStateVs) = *(nint*)(from + KO.DrawStateVs);
        *(nint*)(st + KO.DrawStateVertexDeclaration) = *(nint*)(from + KO.DrawStateVertexDeclaration);
        *(uint*)(st + KO.DrawStateVertexBufferCount) = *(uint*)(from + KO.DrawStateVertexBufferCount);
        *(nint*)(st + KO.DrawStateVertexBuffers) = *(nint*)(from + KO.DrawStateVertexBuffers);
    }

    // a shadow draw's g_CameraParameter entry: its VS's b0 (the game's shadow VS: b0 camera, b1 instancing)
    private static byte* CameraEntry(byte* st)
    {
        var vs = *(nint*)(st + KO.DrawStateVs);
        var list = *(byte**)(st + KO.DrawStateVsConstants);
        if (vs == 0 || list == null)
            return null;
        var descriptors = *(ulong**)(vs + KO.ShaderConstantBuffers);
        var count = *(int*)(vs + KO.ShaderConstantBufferCount);
        for (var i = 0; descriptors != null && i < count && i < 16; i++)
            if ((descriptors[i] & 0xFF) == 0)
                return list + i * 16;
        return null;
    }

    private static int LowerBound(nint list, int count, uint key)
    {
        int lo = 0, hi = count;
        while (lo < hi)
        {
            var mid = (lo + hi) >>> 1;
            if (*(uint*)(list + mid * 16) < key)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    }

    private static (nint, uint, uint, int) Mesh(nint cmd) =>
        (*(nint*)(cmd + KO.DrawIndexedState + KO.DrawStateIndexBuffer), *(uint*)(cmd + KO.DrawIndexedStart),
         *(uint*)(cmd + KO.DrawIndexedCount), *(int*)(cmd + KO.DrawIndexedBaseVertex));

    /// <summary>Gives the draw at <paramref name="st"/> our HS/DS (kernels <paramref name="k"/>; block and lists at
    /// <paramref name="block"/>), from the material and normal maps of the G-buffer draw <paramref name="from"/> and
    /// <paramref name="camera"/> (null: from's own). False when the material has no height depth or a list is missing.</summary>
    private static bool Tessellate(byte* st, byte* from, byte* camera, Pixel pixel, int k, byte* block, float* parameters)
    {
        var cbList = *(byte**)(from + KO.DrawStatePsConstants);
        var resList = *(byte**)(from + KO.DrawStatePsResources);
        if (cbList == null || resList == null || pixel.Ds[k] == null)
            return false;
        var materialEntry = cbList + pixel.Material * 16;
        var material = *(float**)materialEntry;
        if (material == null || *(uint*)(materialEntry + 8) < 16 || !(material[14 * 4 + 3] > 0f || pixel.Layers == 2 && material[15 * 4 + 3] > 0f))
            return false;
        var cb = block + KO.HsDsBlockSize;
        var res = cb + 3 * 16;
        Buffer.MemoryCopy(camera != null ? camera : cbList + pixel.Camera * 16, cb, 16, 16);
        Buffer.MemoryCopy(materialEntry, cb + 16, 16, 16);
        Parameters(cb + 32, parameters, *(uint*)(materialEntry + 12));
        for (var i = 0; i < pixel.Layers * 2; i++)
            Buffer.MemoryCopy(resList + pixel.Resources[i] * KO.ResourceEntrySize, res + i * KO.ResourceEntrySize,
                              KO.ResourceEntrySize, KO.ResourceEntrySize);
        SetBlock(st, block, pixel.Hs[k], pixel.Ds[k], cb, res);
        return true;
    }

    /// <summary>The flat shadow kernels for a submesh without the parallax: the camera (twice: b0, b1) and TessParams.</summary>
    private static bool Flat(byte* st, byte* camera, Snapshot s, int layout, byte* block, float* parameters)
    {
        if (s.FlatDs[layout] == null)
            return false;
        var cb = block + KO.HsDsBlockSize;
        Buffer.MemoryCopy(camera, cb, 16, 16);
        Buffer.MemoryCopy(camera, cb + 16, 16, 16);
        Parameters(cb + 32, parameters, *(uint*)(camera + 12));
        SetBlock(st, block, s.FlatHs[layout], s.FlatDs[layout], cb, cb + 3 * 16);
        return true;
    }

    // a CB list entry {src, size in vec4, id} for TessParams
    private static void Parameters(byte* entry, float* parameters, uint id)
    {
        *(float**)entry = parameters;
        *(uint*)(entry + 8) = ParamsVec4;
        *(uint*)(entry + 12) = id;
    }

    private static void SetBlock(byte* st, byte* block, KernelShader* hs, KernelShader* ds, byte* cb, byte* res)
    {
        var b = (nint*)block;
        b[0] = (nint)hs;
        b[1] = (nint)ds;
        b[2] = (nint)cb;    // HS CBs
        b[3] = (nint)cb;    // DS CBs
        b[4] = (nint)res;   // HS resources (none declared)
        b[5] = (nint)res;   // DS resources
        *(nint*)(st + KO.DrawStateHsDsBlock) = (nint)block;
    }

    public void Dispose()
    {
        Replace(null);
        hook?.Dispose();   // the plugin is unloading: RenderHook waits out the frames in flight before the assembly goes
        hook = null;
        // the arena and parameters may still be read by a frame in flight; they are small: left to the process
    }
}
