using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using FFXIVLumina.Native;
using FFXIVLumina.Shaders;

namespace FFXIVLumina.Core;

internal enum BuildState { Ready, Building, Failed }

/// <summary>What the Feature base class calls on every shader program.</summary>
internal interface IShaderProgram : IDisposable
{
    string File { get; }
    bool AutoBuild { get; }
    string? Error { get; }
    BuildState Rebuild();
    bool Take();
    void Drop();
}

/// <summary>The shaders and other D3D objects a feature builds from one shader file.</summary>
/// <remarks>
/// Create one with Feature.AddShaders. The objects live in <typeparamref name="T"/>, a native struct that render
/// callbacks can read. It holds object pointers, after an optional header of plain data.
/// <list type="bullet">
/// <item>Builds run on a worker thread, with the current tunables and defines.</item>
/// <item>A variant is a number the feature picks, such as a mode or a size. The build function can read it.</item>
/// <item>A build is skipped if nothing it depends on changed since the last build, or since the last failed one.</item>
/// <item>The old objects stay in use until the new build is ready. Then they are freed once the render thread is done
/// with them.</item>
/// <item>With <see cref="AutoBuild"/>, the base class builds it when the feature is switched on and after shader
/// changes, and frees it when the feature is switched off. Without it, the feature calls <see cref="Request"/>.</item>
/// <item>Everything here runs on the main thread, except the build function.</item>
/// </list>
/// </remarks>
internal sealed unsafe class ShaderProgram<T> : IShaderProgram where T : unmanaged
{
    public delegate void Builder(ShaderBuilder shaders, T* block);

    private readonly int objects, offset;
    private readonly Feature owner;
    private readonly Builder build;
    private readonly Func<int, IEnumerable<(string Name, string Value)>>? variantDefines;
    private readonly PipelineBuild worker = new();
    private string? currentKey, pendingKey, failedKey;
    private int pendingVariant, lastVariant;

    public ShaderProgram(Feature owner, string file, Builder build, bool autoBuild,
                         Func<int, IEnumerable<(string Name, string Value)>>? variantDefines, int offset)
    {
        this.offset = offset;
        objects = GpuRetirement.Objects<T>(offset);
        this.owner = owner;
        this.build = build;
        this.variantDefines = variantDefines;
        File = file;
        AutoBuild = autoBuild;
    }

    /// <summary>The shader file, relative to the Shaders folder.</summary>
    public string File { get; }

    public bool AutoBuild { get; }

    /// <summary>The objects of the newest finished build. Null until the first build is ready.</summary>
    public T* Current { get; private set; }

    /// <summary>The variant <see cref="Current"/> was built for, or -1 if there is none.</summary>
    public int CurrentVariant { get; private set; } = -1;

    /// <summary>The first error line of the last failure, or null.</summary>
    public string? Error { get; private set; }

    /// <summary>Starts a build of <paramref name="variant"/>. Does nothing if that exact build is done, running, or
    /// failed before.</summary>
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
            defines = ShaderBuilder.Merge(defines, variantDefines(variant).ToArray());
        var key = $"{variant}\n{ShaderSource.Key(source, defines)}";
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
        worker.Start(device, () => Create(device, source, path, defines, variant),
                     b => GpuRetirement.ReleaseBlock(b, objects, offset));
        return BuildState.Building;
    }

    /// <summary>Stops waiting for a running build. <see cref="Current"/> stays as it is.</summary>
    public void Cancel()
    {
        worker.Cancel();
        pendingKey = null;
    }

    BuildState IShaderProgram.Rebuild() => Request(lastVariant);

    /// <summary>Takes a finished build into use. Returns true if <see cref="Current"/> changed.</summary>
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

    /// <summary>Stops any running build and frees the current objects. The next request builds from scratch.</summary>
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

    // runs on the worker thread, so it must not touch the feature or the feature manager
    private nint Create(nint device, string source, string path, List<(string Name, string Value)> defines, int variant)
    {
        var block = (T*)NativeMemory.AllocZeroed((nuint)sizeof(T));
        try
        {
            build(new ShaderBuilder(device, source, path, defines, variant), block);
            return (nint)block;
        }
        catch
        {
            GpuRetirement.ReleaseBlock((nint)block, objects, offset);
            throw;
        }
    }

    private void Retire()
    {
        owner.RetireBlock((nint)Current, objects, offset);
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

/// <summary>Makes the objects of one build. Used on the worker thread.</summary>
/// <remarks>Every method throws with the reason if it fails. The build's objects are then freed for you.</remarks>
internal sealed class ShaderBuilder(nint device, string source, string path, IReadOnlyList<(string Name, string Value)> defines,
                                    int variant)
{
    public nint Device => device;

    /// <summary>The variant being built, as passed to Request.</summary>
    public int Variant => variant;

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

    /// <summary>The defines with the extra ones added. An extra define replaces one of the same name.</summary>
    internal static List<(string Name, string Value)> Merge(IEnumerable<(string Name, string Value)> defines,
                                                            (string Name, string Value)[] extra) =>
        defines.Where(d => !extra.Any(e => e.Name == d.Name)).Concat(extra).ToList();

    private nint Shader(string entry, string target, int createIndex, (string Name, string Value)[] extra)
    {
        var all = Merge(defines, extra);
        var code = D3DCompiler.Compile(source, path, entry, target, all, out var messages)
                   ?? throw new InvalidOperationException($"{entry}{string.Concat(extra.Select(d => $" {d.Name}={d.Value}"))}: {messages}");
        return Gpu.Check(D3D11.CreateShader(device, createIndex, code, out var hr), hr, $"create {entry}");
    }
}

internal static class PixelShaderProgram
{
    internal static unsafe nint Handle(this ShaderProgram<nint> program) =>
        program.Current == null ? 0 : *program.Current;
}
