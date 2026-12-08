using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;

namespace FFXIVLumina.Core;

internal enum BuildState { Ready, Building, Failed }

/// <summary>What the feature base drives on every shader program, whatever its block type.</summary>
internal interface IShaderProgram : IDisposable
{
    string File { get; }
    bool AutoBuild { get; }
    string? Error { get; }
    BuildState Rebuild();
    bool Take();
    void Drop();
}

/// <summary>
/// The D3D objects one feature builds from one shader file, kept in a native block <typeparamref name="T"/> (a struct of
/// COM pointers only, read by the feature's render callbacks). Made with Feature.AddShaders; the feature base takes care
/// of the rest:
/// - built on a worker (PipelineBuild), with the current tunables and defines;
/// - skipped when the source and the defines it mentions are what was built already, or what failed last time;
/// - the previous block is used until the new one is ready, then retired (freed after the render thread is done);
/// - with <see cref="AutoBuild"/>, built when the feature is switched on and after every shader change, dropped when it
///   is switched off. Otherwise the feature calls <see cref="Request"/> itself (several variants of one file).
/// Main thread, except the build function, which runs on the worker and must only use what it is given.
/// </summary>
internal sealed unsafe class ShaderProgram<T> : IShaderProgram where T : unmanaged
{
    public delegate void Builder(ShaderBuilder shaders, T* block);

    private static readonly int Objects = GpuRetirement.Objects<T>();
    private readonly Feature owner;
    private readonly Builder build;
    private readonly Func<int, IEnumerable<(string Name, string Value)>>? variantDefines;
    private readonly PipelineBuild worker = new();
    private string? currentKey, pendingKey, failedKey;
    private int pendingVariant, lastVariant;

    public ShaderProgram(Feature owner, string file, Builder build, bool autoBuild,
                         Func<int, IEnumerable<(string Name, string Value)>>? variantDefines)
    {
        this.owner = owner;
        this.build = build;
        this.variantDefines = variantDefines;
        File = file;
        AutoBuild = autoBuild;
    }

    /// <summary>The shader file, relative to the Shaders folder. Its tunables belong to the owning feature.</summary>
    public string File { get; }

    public bool AutoBuild { get; }

    /// <summary>The built objects, or null until the first build is ready.</summary>
    public T* Current { get; private set; }

    /// <summary>The variant <see cref="Current"/> was built for; -1 when there is none.</summary>
    public int CurrentVariant { get; private set; } = -1;

    /// <summary>Why the last build or request failed (its first error line), or null.</summary>
    public string? Error { get; private set; }

    /// <summary>Starts building <paramref name="variant"/> with the current source and defines, unless exactly that is
    /// built, being built, or failed before.</summary>
    public BuildState Request(int variant = 0)
    {
        lastVariant = variant;
        nint device;
        string source;
        var path = owner.Host.ShaderPath(File);
        try
        {
            device = Gpu.Device();
            source = ShaderSource.Load(path, owner.Host.Values, owner.Host.ParamLayout);
        }
        catch (Exception e)
        {
            Fail(e.Message);
            return BuildState.Failed;
        }
        var defines = owner.Host.Defines.ToList();
        if (variantDefines != null)
            defines.AddRange(variantDefines(variant));
        var key = ShaderSource.Key(source, defines);
        if (key == currentKey)
        {
            Cancel();   // back to what is built: a build in flight for something else is not wanted
            CurrentVariant = variant;
            return BuildState.Ready;
        }
        if (key == failedKey)
            return BuildState.Failed;
        if (key == pendingKey)
            return BuildState.Building;
        pendingKey = key;
        pendingVariant = variant;
        worker.Start(device, () => Create(device, source, path, defines), b => GpuRetirement.ReleaseBlock(b, Objects));
        return BuildState.Building;
    }

    /// <summary>Forgets a build in flight; <see cref="Current"/> stays.</summary>
    public void Cancel()
    {
        worker.Cancel();
        pendingKey = null;
    }

    BuildState IShaderProgram.Rebuild() => Request(lastVariant);

    /// <summary>Adopts a finished build; true when <see cref="Current"/> changed.</summary>
    bool IShaderProgram.Take()
    {
        if (!worker.TryTake(out var built, out var error))
            return false;
        var key = pendingKey;
        var variant = pendingVariant;
        pendingKey = null;
        if (error != null)
        {
            failedKey = key;
            Fail(error);
            return false;
        }
        Retire();
        Current = (T*)built;
        CurrentVariant = variant;
        currentKey = key;
        Error = null;
        return true;
    }

    /// <summary>Cancels and retires everything: the next request builds from scratch.</summary>
    public void Drop()
    {
        Cancel();
        Retire();
        Error = null;
    }

    public void Dispose()
    {
        worker.Dispose();
        pendingKey = null;
        Retire();
    }

    // worker thread: touches no feature or manager state
    private nint Create(nint device, string source, string path, List<(string Name, string Value)> defines)
    {
        var block = (T*)NativeMemory.AllocZeroed((nuint)sizeof(T));
        try
        {
            build(new ShaderBuilder(device, source, path, defines), block);
            return (nint)block;
        }
        catch
        {
            GpuRetirement.ReleaseBlock((nint)block, Objects);
            throw;
        }
    }

    private void Retire()
    {
        owner.RetireBlock((nint)Current, Objects, 0);
        Current = null;
        CurrentVariant = -1;
        currentKey = null;
    }

    private void Fail(string error)
    {
        var lines = error.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        Error = lines.FirstOrDefault(l => l.Contains("error", StringComparison.OrdinalIgnoreCase)) ?? lines.FirstOrDefault() ?? error;
        owner.Log.Error($"{owner.Id}: {File}: {error}" + (Current != null ? " (keeping the previous build)" : ""));
    }
}

/// <summary>Makes the objects of one build (worker thread). Every method throws with the reason when it fails; the
/// block is then released by <see cref="ShaderProgram{T}"/>.</summary>
internal sealed class ShaderBuilder(nint device, string source, string path, IReadOnlyList<(string Name, string Value)> defines)
{
    public nint Device => device;

    public nint Compute(string entry, params (string Name, string Value)[] extra) =>
        Shader(entry, "cs_5_0", D3D11.CreateComputeShaderIndex, extra);

    public nint Vertex(string entry, params (string Name, string Value)[] extra) =>
        Shader(entry, "vs_5_0", D3D11.CreateVertexShaderIndex, extra);

    public nint Pixel(string entry, params (string Name, string Value)[] extra) =>
        Shader(entry, "ps_5_0", D3D11.CreatePixelShaderIndex, extra);

    public nint Blend(in D3D11.BlendDesc desc) =>
        Gpu.Check(D3D11.CreateBlendState(device, desc, out var hr), hr, "CreateBlendState");

    public nint DepthStencil(in D3D11.DepthStencilDesc desc) =>
        Gpu.Check(D3D11.CreateDepthStencilState(device, desc, out var hr), hr, "CreateDepthStencilState");

    public nint Rasterizer(in D3D11.RasterizerDesc desc) =>
        Gpu.Check(D3D11.CreateRasterizerState(device, desc, out var hr), hr, "CreateRasterizerState");

    public nint LinearClampSampler() =>
        Gpu.Check(D3D11Views.CreateLinearClampSampler(device), -1, "CreateSamplerState");

    public nint ConstantBuffer(uint bytes) =>
        Gpu.Check(D3D11.CreateConstantBuffer(device, bytes, out var hr), hr, "CreateBuffer");

    private nint Shader(string entry, string target, int createIndex, (string Name, string Value)[] extra)
    {
        var all = extra.Length == 0 ? defines : defines.Concat(extra).ToList();
        var code = D3DCompiler.Compile(source, path, entry, target, all, out var messages)
                   ?? throw new InvalidOperationException($"{entry}{string.Concat(extra.Select(d => $" {d.Name}={d.Value}"))}: {messages}");
        return Gpu.Check(D3D11.CreateShader(device, createIndex, code, out var hr), hr, $"create {entry}");
    }
}
