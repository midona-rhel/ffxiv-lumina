using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;

namespace FFXIVLumina.Features.Water;

/// <summary>
/// Swaps the D3D objects of the water's hull and domain shaders (WaterHS.shcd / WaterDS.shcd) for Lumina's
/// (Water/Waves/water_tess.hlsl HSMain / DSMain). Their Kernel shader objects are found through the water draws themselves:
/// a draw's HS/DS block (draw state +0x88) holds {HS kernel, DS kernel, …}. Like the pixel shaders, Kernel +0x58 is the
/// size of the DXBC they were made from (a different size: modded, left alone) and +0x60 the ID3D11HullShader /
/// ID3D11DomainShader the render thread binds.
/// The game's registers stay valid because the DS declares the same constant buffers at the same slots.
/// Main thread only, except the compile: HS+DS are compiled and created on a worker (Task.Run) and swapped in on the
/// main thread by <see cref="Update"/> (a compile is 60-150 ms: never on the main thread). Old objects are released
/// some frames after being unbound.
/// References: a slot holding our shader owns one reference to it (AddRef'd when put in), because the game releases
/// what a slot holds when it frees the Kernel shader; while ours is in a slot, we own the reference of the game's
/// original. A graphics setting change can unload and reload WaterHS/DS.shcd: before any write, and every
/// <see cref="CheckFrames"/> frames, the kernels are checked to still be the loaded ones, and if not they are forgotten
/// without touching their memory (the feature then replaces the new ones).
/// </summary>
internal sealed unsafe class TessellationReplacer : IDisposable
{
    private const string SourceFile = "Water/Waves/water_tess.hlsl";
    private const string HsPath = "shader/sm5/shcd/WaterHS.shcd";
    private const string DsPath = "shader/sm5/shcd/WaterDS.shcd";
    // DXBC sizes of this build's WaterHS/WaterDS, used when the game data cannot be read
    private const uint HsSizeKnown = 3008, DsSizeKnown = 5256;
    private const int ReleaseDelay = 8;
    private const int CheckFrames = 30;
    private static readonly string[] Names = ["WaterHS.shcd", "WaterDS.shcd"];
    private int checkFrame;

    private readonly FeatureManager manager;
    private readonly IDataManager data;
    private readonly IPluginLog log;
    private readonly List<(nint Object, int Frames)> releases = new();
    private nint hsKernel, dsKernel, hsOriginal, dsOriginal, hsMine, dsMine;
    private string? compiledSource;   // the key (source + defines) of the shaders in the slots
    private uint? hsExpected, dsExpected;
    private string? failedSource;   // a key that failed to compile is not retried until it changes

    private readonly record struct Built(nint Hs, nint Ds, string Key, string? Error);
    private Task<Built>? compiling;
    private string? compilingKey;
    private Built? ready;             // compiled, not in the slots yet

    public TessellationReplacer(FeatureManager manager, IDataManager data, IPluginLog log)
    {
        this.manager = manager;
        this.data = data;
        this.log = log;
    }

    public bool Active => hsMine != 0;
    public string State { get; private set; } = "off";
    public string? Error { get; private set; }

    /// <summary>Replaces once both kernels are found (call every few frames while wanted); returns true when active.</summary>
    public bool Start()
    {
        if (Active)
            return true;
        hsExpected ??= FileDxbcSize(HsPath) ?? HsSizeKnown;
        dsExpected ??= FileDxbcSize(DsPath) ?? DsSizeKnown;
        var found = Find(hsExpected.Value, dsExpected.Value, out var hs, out var ds, out var other);
        if (!found)
        {
            State = other != null
                ? $"tessellated draws bind HS/DS of DXBC sizes {other}, not WaterHS/DS's {hsExpected}/{dsExpected} (modded?): left alone"
                : "no tessellated water draw this frame (tessellation off, or no water in view)";
            return false;
        }
        if (!Loaded(hs, ds))
        {
            State = "the water's HS/DS are not the loaded WaterHS/WaterDS.shcd (cannot follow reloads): left alone";
            return false;
        }
        var key = Key(out var source, out var defines);
        if (key == null)
            return false;
        if (ready is not { } built || built.Key != key)
        {
            Request(key, source!, defines!);
            State = compiling != null ? "compiling WaterHS/WaterDS replacements" : State;
            return false;
        }
        ready = null;
        hsKernel = hs;
        dsKernel = ds;
        hsOriginal = *(nint*)(hs + KernelOffsets.PixelShaderDirectXObject);
        dsOriginal = *(nint*)(ds + KernelOffsets.PixelShaderDirectXObject);
        Swap(built.Hs, built.Ds, built.Key);
        State = "WaterHS/WaterDS replaced";
        return true;
    }

    /// <summary>Re-reads the source; recompiles (on a worker) if it or the defines changed; <see cref="Update"/> swaps
    /// the result in. Keeps the old shaders on an error.</summary>
    public void Recompile()
    {
        if (!Active)
            return;
        var key = Key(out var source, out var defines);
        if (key == null || key == compiledSource)
            return;
        Request(key, source!, defines!);
    }

    public void Stop()
    {
        if (!Active)
            return;
        if (!Loaded(hsKernel, dsKernel))
        {
            ForgetReloaded();
            State = "the game's WaterHS/WaterDS";
            return;
        }
        Restore(hsKernel, hsOriginal, hsMine);
        Restore(dsKernel, dsOriginal, dsMine);
        hsMine = dsMine = hsOriginal = dsOriginal = hsKernel = dsKernel = 0;
        compiledSource = null;
        State = "the game's WaterHS/WaterDS";
    }

    public void Update()
    {
        if (compiling is { IsCompleted: true } task)
        {
            compiling = null;
            compilingKey = null;
            var built = task.Result;
            if (built.Error != null)
            {
                Error = built.Error;
                failedSource = built.Key;
                log.Error($"waves: {Error}");
            }
            else
            {
                Error = null;
                if (ready is { } stale)
                {
                    D3DCompiler.Release(stale.Hs);
                    D3DCompiler.Release(stale.Ds);
                }
                ready = built;
            }
            // the source or defines changed while it compiled: once more
            if (Key(out var source, out var defines) is { } now && now != built.Key)
                Request(now, source!, defines!);
        }
        // a recompile of the active shaders: swap it in (Start takes it when not active)
        if (Active && ready is { } next)
        {
            if (!Loaded(hsKernel, dsKernel))
                ForgetReloaded();
            else
            {
                ready = null;
                Swap(next.Hs, next.Ds, next.Key);
            }
        }
        if (Active && ++checkFrame >= CheckFrames)
        {
            checkFrame = 0;
            if (!Loaded(hsKernel, dsKernel))
                ForgetReloaded();
        }
        for (var i = releases.Count - 1; i >= 0; i--)
        {
            var (obj, frames) = releases[i];
            if (frames > 1)
            {
                releases[i] = (obj, frames - 1);
                continue;
            }
            D3DCompiler.Release(obj);
            releases.RemoveAt(i);
        }
    }

    private void Swap(nint newHs, nint newDs, string key)
    {
        compiledSource = key;
        D3DCompiler.AddRef(newHs);   // the slots' references
        D3DCompiler.AddRef(newDs);
        Interlocked.Exchange(ref *(nint*)(hsKernel + KernelOffsets.PixelShaderDirectXObject), newHs);
        Interlocked.Exchange(ref *(nint*)(dsKernel + KernelOffsets.PixelShaderDirectXObject), newDs);
        foreach (var old in new[] { hsMine, dsMine })
            if (old != 0)
            {
                releases.Add((old, ReleaseDelay));   // the slot's reference
                releases.Add((old, ReleaseDelay));   // ours
            }
        hsMine = newHs;
        dsMine = newDs;
    }

    /// <summary>Puts the game's shader back if the slot still holds ours; releases ours (and the slot's reference).</summary>
    private void Restore(nint kernel, nint original, nint mine)
    {
        var slot = (nint*)(kernel + KernelOffsets.PixelShaderDirectXObject);
        if (*slot == mine)
        {
            Interlocked.Exchange(ref *slot, original);   // the original's reference goes back to the game
            releases.Add((mine, ReleaseDelay));          // the slot's reference
        }
        else
            releases.Add((original, ReleaseDelay));      // recreated: the game released the slot's reference
        releases.Add((mine, ReleaseDelay));              // ours
    }

    /// <summary>Are these still the Kernel shaders of the loaded WaterHS.shcd and WaterDS.shcd?</summary>
    private static bool Loaded(nint hs, nint ds)
    {
        bool h = false, d = false;
        foreach (var (path, shader) in ShcdShaders.Find(Names))
        {
            if (shader == hs && path.EndsWith("/WaterHS.shcd"))
                h = true;
            if (shader == ds && path.EndsWith("/WaterDS.shcd"))
                d = true;
        }
        return h && d;
    }

    /// <summary>The game unloaded or reloaded WaterHS/DS: forget the old kernels (their memory is gone) and release our
    /// own references and the originals' we held; the slots' references were released by the game.</summary>
    private void ForgetReloaded()
    {
        if (hsMine == 0)
            return;
        releases.Add((hsMine, ReleaseDelay));
        releases.Add((dsMine, ReleaseDelay));
        releases.Add((hsOriginal, ReleaseDelay));
        releases.Add((dsOriginal, ReleaseDelay));
        hsMine = dsMine = hsOriginal = dsOriginal = hsKernel = dsKernel = 0;
        compiledSource = null;
        State = "WaterHS/WaterDS were reloaded by the game; replacing again";
        log.Information($"waves: {State}");
    }

    /// <summary>The current source with the tunables' values, and the defines; their key (null: unreadable).</summary>
    private string? Key(out string? source, out List<(string Name, string Value)>? defines)
    {
        defines = null;
        try
        {
            source = ShaderSource.Load(manager.ShaderPath(SourceFile), manager.Values);
        }
        catch (Exception e)
        {
            source = null;
            Error = $"cannot read {SourceFile}: {e.Message}";
            return null;
        }
        defines = manager.Defines.ToList();
        return source + "\n" + string.Join(";", defines.Select(d => $"{d.Name}={d.Value}"));
    }

    /// <summary>Compiles and creates HS+DS on a worker; one at a time (a newer key is requested again once it ends).</summary>
    private void Request(string key, string source, List<(string Name, string Value)> defines)
    {
        if (key == failedSource || key == compilingKey || compiling != null && !compiling.IsCompleted)
            return;
        var device = Device.Instance();
        if (device == null || device->D3D11Forwarder == null)
        {
            Error = "no D3D11 device";
            return;
        }
        var dev = (nint)device->D3D11Forwarder;
        var path = manager.ShaderPath(SourceFile);
        compilingKey = key;
        compiling = Task.Run(() => CompileOnWorker(dev, path, source, defines, key));
    }

    private static Built CompileOnWorker(nint dev, string path, string source, List<(string Name, string Value)> defines,
                                         string key)
    {
        try
        {
            var hsCode = D3DCompiler.Compile(source, path, "HSMain", "hs_5_0", defines, out var hsMessages);
            var dsCode = D3DCompiler.Compile(source, path, "DSMain", "ds_5_0", defines, out var dsMessages);
            if (hsCode == null || dsCode == null)
                return new Built(0, 0, key, hsCode == null ? $"HSMain: {hsMessages}" : $"DSMain: {dsMessages}");
            var hs = D3D11.CreateShader(dev, OceanResources.CreateHullShaderIndex, hsCode, out var hr);
            var ds = hs == 0 ? 0 : D3D11.CreateShader(dev, OceanResources.CreateDomainShaderIndex, dsCode, out hr);
            if (hs == 0 || ds == 0)
            {
                D3DCompiler.Release(hs);
                return new Built(0, 0, key, $"CreateHullShader/CreateDomainShader hr 0x{hr:X8}");
            }
            return new Built(hs, ds, key, null);
        }
        catch (Exception e)
        {
            return new Built(0, 0, key, e.Message);
        }
    }

    /// <summary>
    /// The HS and DS kernels of the main view's water draws (stages 4, 9, A): the tessellated draws whose kernels have
    /// WaterHS/DS's DXBC sizes (river.shpk's draws bind RiverHS/DS). <paramref name="other"/>: sizes seen otherwise.
    /// </summary>
    private static bool Find(uint hsSize, uint dsSize, out nint hs, out nint ds, out string? other)
    {
        hs = ds = 0;
        other = null;
        var pair = stackalloc nint[2];
        foreach (var (key, cmd) in CommandLists.Walk(KernelOffsets.MainView))
        {
            var stage = (key >> 24) & 0xF;
            if (stage is not (4 or 9 or 0xA))
                continue;
            var state = CommandLists.DrawState(cmd);
            if (state == null)
                continue;
            var block = *(nint*)(state + KernelOffsets.DrawStateHsDsBlock);
            if (block == 0 || !ModuleInfo.TryReadPointers(block, 2, pair) || pair[0] == 0 || pair[1] == 0)
                continue;
            uint a, b;
            if (!ModuleInfo.TryRead(pair[0] + KernelOffsets.PixelShaderDxbcSize, 4, &a)
                || !ModuleInfo.TryRead(pair[1] + KernelOffsets.PixelShaderDxbcSize, 4, &b))
                continue;
            if (a != hsSize || b != dsSize)
            {
                other = $"{a}/{b}";
                continue;
            }
            hs = pair[0];
            ds = pair[1];
            return true;
        }
        return false;
    }

    private uint? FileDxbcSize(string path)
    {
        var bytes = data.GetFile(path)?.Data;
        if (bytes == null)
            return null;
        for (var i = 0; i + 28 <= bytes.Length; i++)
            if (bytes[i] == 'D' && bytes[i + 1] == 'X' && bytes[i + 2] == 'B' && bytes[i + 3] == 'C')
                return BitConverter.ToUInt32(bytes, i + 24);
        return null;
    }

    public void Dispose()
    {
        Stop();
        try
        {
            compiling?.Wait(5000);
        }
        catch (AggregateException)
        {
        }
        if (compiling is { IsCompletedSuccessfully: true } last && last.Result.Error == null)
            releases.AddRange([(last.Result.Hs, 0), (last.Result.Ds, 0)]);
        if (ready is { } unused)
            releases.AddRange([(unused.Hs, 0), (unused.Ds, 0)]);
        compiling = null;
        ready = null;
        if (releases.Count > 0)
            Thread.Sleep(150);
        foreach (var (obj, _) in releases)
            D3DCompiler.Release(obj);
        releases.Clear();
    }
}
