using System;
using System.Collections.Generic;
using System.Threading;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Native;

namespace FFXIVLumina.Features.Water;

/// <summary>
/// Stops the game's own water reflection work while Lumina's SSR replaces it: stage 9, orders 0x40005..0x403E8
/// (from a frame dump: WaterReflectionMask draws per water mesh, WaterRaytracingHigh Hi-Z trace at half
/// resolution, FirstBlur X/Y, SecondBlur X/Y, BlurMerge into RTM+0x5A0 = g_SamplerReflectionMap). Lumina's water
/// surface never reads that result, so the work is wasted.
/// Mechanism: the same as the water replacement: the Kernel::PixelShader (+0x60) of those .shcd shaders is pointed at
/// a pixel shader that discards. The commands, targets and states stay the game's (nothing is skipped or reordered);
/// only the per-pixel work goes. The clears still run, so RTM+0x5A0 reads as 0 ("no hit") for anything that samples it.
/// Not touched: the game's general SSR (ReflectionRaytracingPS etc. at order 0x40003, the "real-time reflections"
/// option for wet floors etc.) and the Hi-Z build it shares (0xC9040000).
/// Rivers (river.shpk, not replaced yet) do read RTM+0x5A0: while a river draws in stage 9 the game's shaders are put
/// back, checked every <see cref="ScanFrames"/> frames.
/// References: every slot holding the discard shader owns one reference to it (AddRef'd when put in), because the game
/// releases what a slot holds when it frees the shader (a graphics setting change reloads the .shcd files). While a
/// slot holds the discard shader, we own the reference of the game's original. A swapped shader that is no longer
/// loaded is forgotten without touching its memory, and its original released.
/// </summary>
internal sealed unsafe class GameWaterReflection
{
    private const int ScanFrames = 30;
    private const int ReleaseDelayMs = 500;

    // the water reflection chain seen in the dump, plus the Low trace (same role at the lower reflection setting)
    private static readonly string[] Names =
    [
        "WaterReflectionMaskPS.shcd", "WaterRaytracingHighPS.shcd", "WaterRaytracingLowPS.shcd",
        "WaterReflectionFirstBlurPS.shcd", "WaterReflectionSecondBlurPS.shcd", "WaterReflectionBlurMergePS.shcd",
    ];

    private readonly Dictionary<nint, nint> swapped = new();   // Kernel::PixelShader → original ID3D11PixelShader
    private nint discardShader;
    private bool failed;
    private int frame = ScanFrames - 1;
    private long lastRestoreTick;

    public string State { get; private set; } = "game's water reflection running";
    public bool RiverSeen { get; private set; }
    public int Swapped => swapped.Count;

    /// <summary>Every frame (main thread). <paramref name="want"/>: Lumina's SSR is what the water uses.</summary>
    public void Update(bool want)
    {
        if (!want)
        {
            if (swapped.Count > 0)
                Restore("SSR or Water off: game's water reflection running");
            return;
        }
        if (++frame < ScanFrames)
            return;
        frame = 0;
        RiverSeen = RiverDrawn();
        if (RiverSeen)
        {
            if (swapped.Count > 0)
                Restore("a river is drawn (it reads the game's reflection): game's water reflection running");
            else
                State = "a river is drawn (it reads the game's reflection): game's water reflection running";
            return;
        }
        Apply();
    }

    private void Apply()
    {
        if (failed || !EnsureShader())
            return;
        var discardVtable = *(nint*)discardShader;
        var found = FindShaders();
        ForgetUnloaded(found);
        foreach (var (path, shader) in found)
        {
            var slot = (nint*)(shader + KernelOffsets.PixelShaderDirectXObject);
            var current = *slot;
            if (current == discardShader || current == 0)
                continue;
            // a reloaded shader at the address of one we swapped: that one's original is ours to release
            if (swapped.Remove(shader, out var stale))
                D3DCompiler.Release(stale);
            // only a real ID3D11PixelShader of the same device has the same vtable as ours (guarded read: +0x60 of a
            // .shcd Kernel shader is assumed to match Kernel::PixelShader of the packages)
            nint vtable = 0;
            if (!ModuleInfo.TryRead(current, 8, &vtable) || vtable != discardVtable)
            {
                State = $"{path}: unexpected object at +0x60, left alone";
                continue;
            }
            swapped[shader] = current;
            D3DCompiler.AddRef(discardShader);
            Interlocked.Exchange(ref *slot, discardShader);
        }
        State = $"game's water reflection off ({swapped.Count} shaders discard)";
    }

    /// <summary>Puts the game's shaders back where ours is still in place (a reloaded resource has its own).</summary>
    public void Restore(string state)
    {
        if (swapped.Count > 0)
        {
            var live = new HashSet<nint>();
            foreach (var (_, shader) in FindShaders())
                live.Add(shader);
            foreach (var (shader, original) in swapped)
            {
                var slot = (nint*)(shader + KernelOffsets.PixelShaderDirectXObject);
                if (live.Contains(shader) && *slot == discardShader)
                {
                    Interlocked.Exchange(ref *slot, original);   // the original's reference goes back to the game
                    D3DCompiler.Release(discardShader);          // the slot's reference (ours keeps it alive)
                }
                else
                    D3DCompiler.Release(original);   // unloaded or reloaded: the game released the slot's reference
            }
            swapped.Clear();
            lastRestoreTick = System.Environment.TickCount64;
        }
        State = state;
    }

    /// <summary>Swapped shaders the game has unloaded since: forget them (their memory is gone), release originals.</summary>
    private void ForgetUnloaded(List<(string Path, nint Shader)> found)
    {
        if (swapped.Count == 0)
            return;
        var live = new HashSet<nint>();
        foreach (var (_, shader) in found)
            live.Add(shader);
        foreach (var shader in new List<nint>(swapped.Keys))
            if (!live.Contains(shader))
            {
                D3DCompiler.Release(swapped[shader]);
                swapped.Remove(shader);
            }
    }

    private bool EnsureShader()
    {
        if (discardShader != 0)
            return true;
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
            return false;
        // no inputs: links with any vertex shader; discard: no target is written
        const string source = "float4 main() : SV_Target0 { discard; return 0; }";
        var code = D3DCompiler.Compile(source, "lumina_discard.hlsl", "main", "ps_5_0", [], out var messages);
        discardShader = code == null ? 0 : D3DCompiler.CreatePixelShader((nint)device->D3D11Forwarder, code, out _);
        if (discardShader == 0)
        {
            failed = true;
            State = $"could not create the discard shader: {messages}";
            Plugin.Log.Error($"ssr: {State}");
        }
        return discardShader != 0;
    }

    /// <summary>The loaded .shcd Kernel shaders named in <see cref="Names"/>.</summary>
    private static List<(string Path, nint Shader)> FindShaders() => ShcdShaders.Find(Names);

    // river.shpk's pixel shaders, kept from the last look at the shader manager's package slots: looked at again when the
    // zone changes, when a slot they came from no longer holds the same package and PS vector (a reload), and every
    // RiverRefreshFrames calls (a river package loaded later in the same zone)
    private const int RiverRefreshFrames = 20;   // calls (one per ScanFrames frames): about 600 frames
    private static readonly HashSet<nint> River = new();
    private static readonly List<(int Slot, nint Handle, nint Package, nint Begin)> RiverSlots = new();
    private static uint riverZone = uint.MaxValue;
    private static int riverAge;

    /// <summary>Did the last published main view draw a river.shpk pixel shader in stage 9?</summary>
    private static bool RiverDrawn()
    {
        var manager = Manager.Instance();
        if (manager == null)
            return false;
        var handles = manager->ShaderManager.ShaderPackageResourceHandles;
        var gm = FFXIVClientStructs.FFXIV.Client.Game.GameMain.Instance();
        var zone = gm == null ? 0u : gm->CurrentTerritoryTypeId;
        var fresh = zone == riverZone && ++riverAge < RiverRefreshFrames;
        foreach (var (slot, handle, package, begin) in RiverSlots)
        {
            var h = handles[slot].Value;
            if ((nint)h != handle || (nint)h->ShaderPackage != package
                || *(nint*)((byte*)h->ShaderPackage + KernelOffsets.PackagePs + 8) != begin)
                fresh = false;
        }
        if (!fresh)
        {
            riverZone = zone;
            riverAge = 0;
            River.Clear();
            RiverSlots.Clear();
            for (var i = 0; i < handles.Length; i++)
            {
                var handle = handles[i].Value;
                if (handle == null || handle->ShaderPackage == null || !handle->FileName.AsSpan().EndsWith("/river.shpk"u8))
                    continue;
                var vector = (byte*)handle->ShaderPackage + KernelOffsets.PackagePs;
                var begin = *(nint**)(vector + 8);
                var end = *(nint**)(vector + 0x10);
                if (begin == null || end < begin || end - begin > 100_000)
                    continue;
                RiverSlots.Add((i, (nint)handle, (nint)handle->ShaderPackage, (nint)begin));
                for (var p = begin; p < end; p++)
                    if (*p != 0)
                        River.Add(*p);
            }
        }
        if (River.Count == 0 || !CommandLists.Range(KernelOffsets.MainView, 0xC9000000, 0xCA000000, out var list, out var first, out var stop))
            return false;
        for (var i = first; i < stop; i++)
        {
            var cmd = CommandLists.Command(list, i);
            var state = cmd == 0 ? null : CommandLists.DrawState(cmd);
            if (state != null && River.Contains(*(nint*)(state + KernelOffsets.DrawStatePs)))
                return true;
        }
        return false;
    }

    /// <summary>After the feature is off: the render thread may still bind our shader for a frame or two.</summary>
    public void Dispose()
    {
        Restore("disposed");
        if (discardShader == 0)
            return;
        var since = System.Environment.TickCount64 - lastRestoreTick;
        if (since < ReleaseDelayMs)
            Thread.Sleep((int)(ReleaseDelayMs - since));
        D3DCompiler.Release(discardShader);
        discardShader = 0;
    }
}
