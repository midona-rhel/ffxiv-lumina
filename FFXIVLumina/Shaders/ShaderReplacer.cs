using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Dalamud.Plugin.Services;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Native;

namespace FFXIVLumina.Shaders;

/// <summary>
/// Replaces the pixel shaders of one shader package that the main view draws in one stage with one HLSL file.
/// Lazy and generic: every variant the game draws is compiled from the same source with the original's own resource
/// registers (its RDEF → REG_/HAS_ defines) plus the features' defines, then its Kernel::PixelShader's
/// ID3D11PixelShader (+0x60) is swapped. Everything the engine does around the draw (states, CBs, textures by slot,
/// the other stages) stays the game's. Main thread only, except the compiles and the creation of the ID3D11PixelShader
/// (thread pool: creating a large one takes the driver 100-250 ms, a visible stall on the main thread), which the main
/// thread then swaps in. The device is free-threaded unless it was created D3D11_CREATE_DEVICE_SINGLETHREADED (checked
/// once; then the main thread creates them). Swapped-out objects are released some frames after being unbound.
/// References: a slot holding our shader owns one reference to it (AddRef'd when put in), because the game releases
/// what a slot holds when it frees the Kernel shader; while ours is in a slot, we own the reference of the game's
/// original. A graphics setting change can unload and reload the package: that is checked every frame before anything
/// touches a Kernel shader, and a reloaded package's old shaders are forgotten without touching their memory.
/// </summary>
internal sealed unsafe class ShaderReplacer : IDisposable
{
    private const int ScanInterval = 30;     // frames between looks for newly drawn variants
    private const int ReleaseDelay = 6;      // frames before a swapped-out object of ours is released

    private sealed class Variant
    {
        public nint KernelShader;
        public nint Original;
        public nint Replacement;
        public bool Compiling;
        public bool LeftAlone;   // not the game data's shader (modded): never replaced
        public string? Error;
    }

    private readonly FeatureManager manager;
    private readonly string label;
    private readonly string packagePath;
    private readonly string packageName;
    private readonly int stage;
    private readonly string sourcePath;
    private readonly IDataManager data;
    private readonly IChatGui chat;
    private readonly IPluginLog log;
    private readonly Dictionary<int, Variant> variants = new();
    // a compile's result; Created: the ID3D11PixelShader made on the worker (one reference, ours until swapped in), 0
    // when it is to be made on the main thread or creation failed (Hr)
    private readonly ConcurrentQueue<(int Index, int Generation, byte[]? Code, string Messages, nint Created, int Hr)> compiled = new();
    private volatile bool disposed;

    private const int CreationFlagsIndex = 38;   // ID3D11Device::GetCreationFlags
    private const uint SingleThreaded = 0x1;     // D3D11_CREATE_DEVICE_SINGLETHREADED
    private static int workerCreate = -1;        // -1 not checked yet, 0 main thread, 1 worker

    /// <summary>Main thread: may the workers create shaders on the device (not created single-threaded)?</summary>
    private bool WorkerCreate(nint device)
    {
        if (workerCreate < 0 && device != 0)
        {
            var flags = ((delegate* unmanaged<nint, uint>)(*(void***)device)[CreationFlagsIndex])(device);
            workerCreate = (flags & SingleThreaded) == 0 ? 1 : 0;
            log.Information($"D3D11 device creation flags 0x{flags:X}: replacement pixel shaders are created on " +
                            (workerCreate == 1 ? "the compile workers" : "the main thread (single-threaded device)"));
        }
        return workerCreate == 1;
    }
    private readonly List<(nint Object, int Frames)> releases = new();
    private ShaderPackageFile? package;
    // one read and parse per package path, shared by its replacers (water: surface and G-buffer); read-only once parsed
    private static readonly Dictionary<string, ShaderPackageFile> parsed = new();
    private Dictionary<nint, int>? indexOf;   // Kernel::PixelShader* → index in the package
    private nint residentPackage, residentBegin;   // the resident package's ShaderPackage* and PS vector, when resolved
    private string? source;
    private string? sourceError;
    private int generation;
    private int frame;
    private string? compiledKey;   // the source and defines the variants were last compiled with
    private readonly Func<IEnumerable<(string Name, string Value)>>? extraDefines;

    /// <param name="label">for messages ("water")</param>
    /// <param name="packagePath">game path, e.g. shader/sm5/shpk/water.shpk</param>
    /// <param name="stage">the sort key's stage nibble of the draws to replace (9: PASS_WATER)</param>
    /// <param name="sourceFile">relative to the Shaders folder</param>
    /// <param name="extraDefines">defines of the owner's own (e.g. a debug view), added to the features' when compiling</param>
    public ShaderReplacer(FeatureManager manager, string label, string packagePath, int stage, string sourceFile,
                          IDataManager data, IChatGui chat, IPluginLog log,
                          Func<IEnumerable<(string Name, string Value)>>? extraDefines = null)
    {
        this.extraDefines = extraDefines;
        this.manager = manager;
        this.label = label;
        this.packagePath = packagePath;
        packageName = packagePath[(packagePath.LastIndexOf('/') + 1)..];
        this.stage = stage;
        sourcePath = manager.ShaderPath(sourceFile);
        this.data = data;
        this.chat = chat;
        this.log = log;
    }

    public bool Active { get; private set; }

    /// <summary>Starts replacing (variants compile as they are drawn); null, or why it cannot.</summary>
    public string? Start()
    {
        if (Active)
            return null;
        var error = LoadSource() ?? LoadPackage();
        if (error != null)
            return error;
        Active = true;
        frame = ScanInterval - 1; // scan on the next frame
        return null;
    }

    /// <summary>The game's shaders back; returns how many were restored.</summary>
    public int Stop()
    {
        Active = false;
        if (indexOf != null && !PackageStillResident())
        {
            ForgetReloaded();
            return 0;
        }
        return RestoreAll();
    }

    /// <summary>Re-reads the source (with the current tunables) and recompiles every replaced variant, when the source or
    /// the defines differ from what they were compiled with (another feature switched, a runtime parameter committed: no
    /// change, no recompile) or a variant failed.</summary>
    public void Recompile()
    {
        if (!Active)
            return;
        if (LoadSource() is { } error)
        {
            log.Error($"[Lumina] {error}");
            return;
        }
        var key = Key();
        if (key == compiledKey && variants.Values.All(v => v.Error == null))
            return;
        compiledKey = key;
        generation++;
        foreach (var (index, v) in variants)
        {
            if (v.LeftAlone)
                continue;
            v.Error = null;
            StartCompile(index, v);
        }
    }

    /// <summary>Variants that failed to compile or be created, with the compiler's messages (debug bridge).</summary>
    public Dictionary<string, string> Errors =>
        variants.Where(v => v.Value.Error != null).ToDictionary(v => $"ps{v.Key}", v => v.Value.Error!);

    public string Status
    {
        get
        {
            if (!Active)
                return sourceError ?? "game's shaders";
            var replaced = variants.Where(v => v.Value.Replacement != 0).Select(v => $"ps{v.Key}").ToList();
            var failed = variants.Where(v => v.Value.Error != null).Select(v => $"ps{v.Key}").ToList();
            var compiling = variants.Count(v => v.Value.Compiling);
            return $"{replaced.Count} replaced [{string.Join(", ", replaced)}]" +
                   (compiling > 0 ? $", {compiling} compiling" : "") +
                   (failed.Count > 0 ? $", failed: {string.Join(", ", failed)}" : "");
        }
    }

    private string? LoadSource()
    {
        try
        {
            source = ShaderSource.Load(sourcePath, manager.Values, manager.ParamLayout);
            sourceError = null;
            return null;
        }
        catch (Exception e)
        {
            sourceError = $"cannot read {sourcePath}: {e.Message}";
            return sourceError;
        }
    }

    /// <summary>The original DXBC of every PS (from the game data) and the Kernel shaders of the resident package.</summary>
    private string? LoadPackage()
    {
        if (package != null && indexOf != null)
            return null;
        if (package == null)
            lock (parsed)
                parsed.TryGetValue(packagePath, out package);
        if (package == null)
        {
            var file = data.GetFile(packagePath);
            if (file == null)
                return $"{packagePath} not found in the game data";
            try
            {
                package = ShaderPackageFile.Parse(file.Data);
            }
            catch (Exception e)
            {
                return $"{packagePath}: {e.Message}";
            }
            lock (parsed)
                parsed[packagePath] = package;
        }
        var renderManager = Manager.Instance();
        if (renderManager == null)
            return "Render.Manager not ready";
        var handles = renderManager->ShaderManager.ShaderPackageResourceHandles;
        for (var i = 0; i < handles.Length; i++)
        {
            var handle = handles[i].Value;
            if (handle == null || handle->ShaderPackage == null || !handle->FileName.ToString().EndsWith("/" + packageName))
                continue;
            var vector = (byte*)handle->ShaderPackage + KernelOffsets.PackagePs;
            var begin = *(nint**)(vector + 8);
            var end = *(nint**)(vector + 0x10);
            var count = (int)(end - begin);
            if (begin == null || count != package.Shaders["ps"].Count)
                return $"{packageName} in memory has {count} pixel shaders, the game data {package.Shaders["ps"].Count} (modded?)";
            indexOf = new Dictionary<nint, int>();
            for (var p = 0; p < count; p++)
                if (begin[p] != 0)
                    indexOf[begin[p]] = p;
            residentPackage = (nint)handle->ShaderPackage;
            residentBegin = (nint)begin;
            return null;
        }
        return $"{packageName} is not resident (go where it is drawn)";
    }

    public void Update()
    {
        TickReleases();
        if (indexOf != null && !PackageStillResident())
            ForgetReloaded();
        while (compiled.TryDequeue(out var result))
            Apply(result.Index, result.Generation, result.Code, result.Messages, result.Created, result.Hr);
        if (!Active || ++frame < ScanInterval)
            return;
        frame = 0;
        if (indexOf == null && LoadPackage() != null)
            return;   // not resident again yet
        Scan();
    }

    /// <summary>Is the package we resolved still the resident one (same ShaderPackage, same PS vector)?</summary>
    private bool PackageStillResident()
    {
        var renderManager = Manager.Instance();
        if (renderManager == null)
            return false;
        var handles = renderManager->ShaderManager.ShaderPackageResourceHandles;
        for (var i = 0; i < handles.Length; i++)
        {
            var handle = handles[i].Value;
            if (handle == null || (nint)handle->ShaderPackage != residentPackage)
                continue;
            return *(nint*)((byte*)handle->ShaderPackage + KernelOffsets.PackagePs + 8) == residentBegin
                   && handle->FileName.ToString().EndsWith("/" + packageName);
        }
        return false;
    }

    /// <summary>
    /// The game unloaded or reloaded the package (a graphics setting change): its Kernel shaders are gone, and the game
    /// released the references their slots held. Forget them without touching their memory; release our own reference of
    /// each replacement and the game's originals we held. The new package is resolved and replaced on the next scan.
    /// </summary>
    private void ForgetReloaded()
    {
        var n = 0;
        foreach (var v in variants.Values)
        {
            if (v.Replacement != 0)
            {
                releases.Add((v.Replacement, ReleaseDelay));
                n++;
            }
            if (v.Replacement != 0 && v.Original != 0)
                releases.Add((v.Original, ReleaseDelay));
        }
        variants.Clear();
        indexOf = null;
        residentPackage = residentBegin = 0;
        generation++;
        frame = ScanInterval - 1;
        log.Information($"{label}: {packageName} was reloaded by the game; {n} replacements dropped, replacing again");
    }

    private void TickReleases()
    {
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

    /// <summary>Draws of the main view in our stage whose pixel shader is one of the package's, not handled yet.</summary>
    private void Scan()
    {
        if (indexOf == null)
            return;
        foreach (var (key, cmd) in CommandLists.Walk(KernelOffsets.MainView))
        {
            if (((key >> 24) & 0xF) != stage)
                continue;
            var state = CommandLists.DrawState(cmd);
            if (state == null)
                continue;
            var ps = *(nint*)(state + KernelOffsets.DrawStatePs);
            if (ps == 0 || !indexOf.TryGetValue(ps, out var index) || variants.ContainsKey(index))
                continue;
            var v = new Variant { KernelShader = ps };
            variants[index] = v;
            var expected = package!.Shaders["ps"][index].Length;
            var actual = *(uint*)(ps + KernelOffsets.PixelShaderDxbcSize);
            if (actual != expected)
            {
                v.Error = $"ps{index}: in-memory DXBC size {actual} ≠ game data {expected}, left alone";
                v.LeftAlone = true;
                log.Error($"{label} {v.Error}");
                continue;
            }
            StartCompile(index, v);
        }
    }

    /// <summary>What a compile depends on: the source as loaded (compile-time tunables in it) and those of the features'
    /// and the owner's defines it names (another feature's FEATURE_ switch it never reads changes nothing); the variants'
    /// own registers come from the game data and do not change.</summary>
    private string Key()
    {
        var defines = extraDefines == null ? manager.Defines : manager.Defines.Concat(extraDefines());
        return source + "\n//" + string.Join(";", defines.Where(d => source != null && source.Contains(d.Name, StringComparison.Ordinal)).Select(d => d.Name + "=" + d.Value));
    }

    private void StartCompile(int index, Variant v)
    {
        if (v.Compiling || source == null || package == null)
            return;
        compiledKey ??= Key();
        v.Compiling = true;
        var src = source;
        var path = sourcePath;
        var original = package.Shaders["ps"][index];
        var featureDefines = extraDefines == null ? manager.Defines : manager.Defines.Concat(extraDefines()).ToList();
        var gen = generation;
        var d3d = Device.Instance();
        var device = d3d == null ? 0 : (nint)d3d->D3D11Forwarder;
        var create = WorkerCreate(device);
        Task.Run(() =>
        {
            try
            {
                var stock = DxbcResources.Read(original);
                var defines = DxbcResources.Defines(stock);
                defines.AddRange(featureDefines);
                var code = D3DCompiler.Compile(src, path, "main", "ps_5_0", defines, out var messages);
                if (code != null)
                    DxbcResources.ValidateReplacement(stock, code, src, defines);
                nint created = 0;
                var hr = 0;
                if (code != null && create && !disposed)
                    created = D3DCompiler.CreatePixelShader(device, code, out hr);
                compiled.Enqueue((index, gen, code, messages, created, hr));
            }
            catch (Exception e)
            {
                compiled.Enqueue((index, gen, null, e.Message, 0, 0));
            }
            if (disposed)
                DrainCompiled();   // Dispose may have drained before this result was queued
        });
    }

    /// <summary>Releases the shaders of results nobody will apply (any thread; each result is taken once).</summary>
    private void DrainCompiled()
    {
        while (compiled.TryDequeue(out var result))
            D3DCompiler.Release(result.Created);
    }

    private void Apply(int index, int gen, byte[]? code, string messages, nint created, int hr)
    {
        if (!variants.TryGetValue(index, out var v))
        {
            D3DCompiler.Release(created);
            return;
        }
        v.Compiling = false;
        if (gen != generation)
        {
            D3DCompiler.Release(created);
            StartCompile(index, v); // source or defines changed while compiling
            return;
        }
        if (!Active)
        {
            D3DCompiler.Release(created);
            return;
        }
        if (code == null)
        {
            v.Error = messages;
            log.Error($"{label} ps{index} compile:\n{messages}");
            return;
        }
        if (messages.Length > 0)
            log.Warning($"{label} ps{index}:\n{messages}");
        if (created == 0 && hr == 0)
        {
            // not made on the worker (single-threaded device, or no device when the compile started)
            var device = Device.Instance();
            if (device == null || device->D3D11Forwarder == null)
                return;
            created = D3DCompiler.CreatePixelShader((nint)device->D3D11Forwarder, code, out hr);
        }
        if (created == 0)
        {
            v.Error = $"CreatePixelShader hr 0x{hr:X8}";
            log.Error($"{label} ps{index}: {v.Error}");
            return;
        }
        var slot = (nint*)(v.KernelShader + KernelOffsets.PixelShaderDirectXObject);
        if (v.Replacement != 0 && *slot != v.Replacement)
        {
            // the slot no longer holds ours: the game recreated this shader at the same address
            D3DCompiler.Release(created);
            ForgetReloaded();
            return;
        }
        if (v.Original == 0)
            v.Original = *slot;   // the game's reference is ours while our shader is in the slot
        var old = v.Replacement;
        D3DCompiler.AddRef(created);   // the slot's reference
        Interlocked.Exchange(ref *slot, created);
        v.Replacement = created;
        v.Error = null;
        if (old != 0)
        {
            releases.Add((old, ReleaseDelay));   // the slot's reference
            releases.Add((old, ReleaseDelay));   // ours
        }
        log.Information($"{label} ps{index} replaced");
    }

    private int RestoreAll()
    {
        var n = 0;
        foreach (var v in variants.Values)
        {
            if (v.Replacement == 0)
                continue;
            var slot = (nint*)(v.KernelShader + KernelOffsets.PixelShaderDirectXObject);
            if (*slot == v.Replacement)
            {
                Interlocked.Exchange(ref *slot, v.Original);   // the original's reference goes back to the game
                releases.Add((v.Replacement, ReleaseDelay));   // the slot's reference
            }
            else if (v.Original != 0)
                releases.Add((v.Original, ReleaseDelay));      // recreated: the game released the slot's reference
            releases.Add((v.Replacement, ReleaseDelay));       // ours
            v.Replacement = 0;
            n++;
        }
        variants.Clear();
        generation++;
        return n;
    }

    public void Dispose()
    {
        disposed = true;
        DrainCompiled();
        if (Stop() > 0 || releases.Count > 0)
            Thread.Sleep(150); // let the render thread finish frames that bound our objects
        foreach (var (obj, _) in releases)
            D3DCompiler.Release(obj);
        releases.Clear();
    }
}
