#if DEBUG
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Dalamud.Interface.Textures;
using Dalamud.Plugin.Services;

namespace FFXIVLumina.Bridge;

/// <summary>
/// Debug builds only: a local web server (127.0.0.1:47998) that tools/lumina.py uses to drive Lumina without chat
/// commands — run /lumina commands, read and set shader tunables, run the frame dump and wait for its result, take a
/// screenshot. Every answer is JSON; everything that touches the game runs on its main thread.
/// </summary>
internal sealed class DebugBridge : IDisposable
{
    public const int Port = 47998;

    public interface IHost
    {
        string Execute(string args);
        (string Text, int Count) LastDump { get; }
        Core.FeatureManager Features { get; }
        bool WindowOpen { get; set; }
        string OutputDirectory { get; }
    }

    private readonly IHost host;
    private readonly IFramework framework;
    private readonly ITextureProvider textures;
    private readonly ITextureReadbackProvider readback;
    private readonly IPluginLog log;
    private readonly TcpListener listener = new(IPAddress.Loopback, Port);
    private readonly CancellationTokenSource stop = new();

    public DebugBridge(IHost host, IFramework framework, ITextureProvider textures, ITextureReadbackProvider readback,
                       IPluginLog log)
    {
        this.host = host;
        this.framework = framework;
        this.textures = textures;
        this.readback = readback;
        this.log = log;
        try
        {
            listener.Start();
            _ = Task.Run(AcceptLoop);
            log.Information($"[Bridge] listening on http://127.0.0.1:{Port}/");
        }
        catch (Exception e)
        {
            log.Error($"[Bridge] could not listen on {Port}: {e.Message}");
        }
    }

    public void Dispose()
    {
        // stop the listener before cancelling: a pending accept on a cancelled token throws during unload
        try { listener.Stop(); } catch { }
        try { stop.Cancel(); } catch { }
        stop.Dispose();
    }

    private async Task AcceptLoop()
    {
        while (!stop.IsCancellationRequested)
        {
            TcpClient client;
            try { client = await listener.AcceptTcpClientAsync(stop.Token); }
            catch { break; }
            _ = Task.Run(() => Serve(client));
        }
    }

    private async Task Serve(TcpClient client)
    {
        using (client)
        {
            try
            {
                // this request's own flow (thread pool): replies are formatted invariantly; main-thread work: OnMain
                CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
                var stream = client.GetStream();
                var buffer = new byte[16384];
                var read = await stream.ReadAsync(buffer, stop.Token);
                if (read <= 0)
                    return;
                var first = Encoding.UTF8.GetString(buffer, 0, read).Split("\r\n", 2)[0].Split(' ');
                if (first.Length < 2)
                    return;
                var url = first[1];
                var q = url.IndexOf('?');
                var path = q < 0 ? url : url[..q];
                var query = new List<(string, string)>();
                foreach (var pair in (q < 0 ? "" : url[(q + 1)..]).Split('&', StringSplitOptions.RemoveEmptyEntries))
                {
                    var eq = pair.IndexOf('=');
                    query.Add((WebUtility.UrlDecode(eq < 0 ? pair : pair[..eq]), WebUtility.UrlDecode(eq < 0 ? "1" : pair[(eq + 1)..])));
                }
                string body;
                var status = 200;
                try
                {
                    body = await Route(path, query);
                }
                catch (Exception e)
                {
                    status = 500;
                    body = Json(new { error = e.GetType().Name, message = e.Message });
                }
                var payload = Encoding.UTF8.GetBytes(body);
                var header = Encoding.ASCII.GetBytes($"HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\n" +
                                                     $"Content-Length: {payload.Length}\r\nConnection: close\r\n\r\n");
                await stream.WriteAsync(header, stop.Token);
                await stream.WriteAsync(payload, stop.Token);
            }
            catch (Exception e)
            {
                log.Warning($"[Bridge] request failed: {e.Message}");
            }
        }
    }

    /// <summary>
    /// Leak check: full GCs until unloaded plugin copies are gone (a collectible context needs two or more: the
    /// loader allocator's scout is finalized first), then every load context and assembly named like ours. A copy that
    /// survives is held by something static outside it, such as a serializer cache that holds one of our types (the
    /// reason Core/ConfigStore.cs does not use Dalamud's config methods).
    /// </summary>
    private static string LoadedCopies()
    {
        for (var i = 0; i < 3; i++)
        {
            GC.Collect();
            GC.WaitForPendingFinalizers();
            GC.Collect();
        }
        var name = typeof(DebugBridge).Assembly.GetName().Name;
        var mine = System.Runtime.Loader.AssemblyLoadContext.GetLoadContext(typeof(DebugBridge).Assembly);
        var contexts = new List<object>();
        foreach (var c in System.Runtime.Loader.AssemblyLoadContext.All)
        {
            try
            {
                if (c.Assemblies.Any(a => a.GetName().Name == name))
                    contexts.Add(new { name = c.Name, collectible = c.IsCollectible, current = c == mine });
            }
            catch (Exception e)
            {
                contexts.Add(new { name = c.Name, error = e.Message });
            }
        }
        var assemblies = AppDomain.CurrentDomain.GetAssemblies()
            .Where(a => a.GetName().Name == name)
            .Select(a => a.ManifestModule.ModuleVersionId.ToString())
            .ToList();
        using var process = System.Diagnostics.Process.GetCurrentProcess();
        var modules = process.Modules.Cast<System.Diagnostics.ProcessModule>()
            .Count(m => string.Equals(m.ModuleName, name + ".dll", StringComparison.OrdinalIgnoreCase));
        return Json(new { copies = contexts.Count, contexts, assemblies = assemblies.Count, moduleVersionIds = assemblies, modules });
    }

    /// <summary>Runs a handler on the game's main thread under the invariant culture (numbers in replies as "0.5" and
    /// "-1", whatever the system's locale), and puts the thread's culture back after.</summary>
    private Task<T> OnMain<T>(Func<T> handler) => framework.RunOnFrameworkThread(() =>
    {
        var culture = CultureInfo.CurrentCulture;
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        try
        {
            return handler();
        }
        finally
        {
            CultureInfo.CurrentCulture = culture;
        }
    });

    private static string Json(object value) => JsonSerializer.Serialize(value, new JsonSerializerOptions { WriteIndented = true });

    private static string? Get(List<(string Key, string Value)> query, string key) =>
        query.FirstOrDefault(p => p.Key == key).Value;

    private async Task<string> Route(string path, List<(string Key, string Value)> query)
    {
        switch (path)
        {
            case "/":
            case "/help":
                return Json(new
                {
                    routes = new[]
                    {
                        "/command?text=water on   (any /lumina command; returns its chat text)",
                        "/features   (id, title, on, status)",
                        "/feature?id=water[&on=1|0]   (one feature: on, status, its debug state; on= switches it)",
                        "/setting?feature=upscaling&mode=Performance   (a feature's non-shader settings; none given: lists them)",
                        "/gameconfig?name=ReflectionType_DX11[&value=N]   (read or set a game system option, uint)",
                        "/master?on=1|0   (Lumina's master switch: off = the game's own rendering; features keep their on/off)",
                        "/perf[?on=1|0]   (GPU ms per main-view stage and per feature range, averaged; first call switches timing on)",
                        "/window?open=1   (the Lumina window open or closed; shot ui to see it)",
                        "/env[?weather=7&transition=5]   (the environment this frame: weather, wind direction (radians), angle, speed; weather= switches it for testing)",
                        "/tunables   (feature, name, section, value, default, min, max, help)",
                        "/set?NAME=value&NAME=value   (tunables of any feature; recompiles once)",
                        "/reset?feature=water   (that feature's tunables to their defaults; all=1: every feature's)",
                        "/dump   (runs /lumina dump, waits for the files)",
                        "/screenshot?ui=0   (PNG of the game, saved to the output folder; ui=1 keeps plugin windows)",
                        "/bgobjects?radius=60&near=25   (BG objects around the camera: model, radius, scale, skeleton, moved flags, what the env cube's static filter does with each)",
                        "/cubefilter?on=0|1   (debug: the env cube's static filter on or off; its faces redraw)",
                        "/cubefaces?what=radiance   (the env cube's six faces as one PNG, +X -X +Y / -Y +Z -Z: radiance, albedo, normal, distance or visibility)",
                        "/alc   (leak check: 3 full GCs, then the loaded copies of this plugin's assembly; 1 when old ones unloaded; blocks the game for the GCs)",
                    },
                });
            case "/alc":
                return LoadedCopies();
            case "/command":
            {
                var text = Get(query, "text") ?? "";
                return Json(new { text = await OnMain(() => host.Execute(text)) });
            }
            case "/features":
                return await OnMain(() => Json(host.Features.Features.Select(f => new
                {
                    id = f.Id, title = f.Title, on = f.Enabled, status = f.Status,
                })));
            case "/feature":
            {
                var id = Get(query, "id") ?? "";
                var on = Get(query, "on");
                return await OnMain(() =>
                {
                    var f = host.Features.Find(id);
                    if (f == null)
                        return Json(new { error = $"no feature {id}; see /features" });
                    string? result = null;
                    if (on != null)
                        result = host.Features.SetEnabled(f, on == "1");
                    return Json(new { id = f.Id, on = f.Enabled, status = f.Status, result, debug = f.DebugState });
                });
            }
            case "/setting":
            {
                var id = Get(query, "feature") ?? "";
                return await OnMain(() =>
                {
                    var f = host.Features.Find(id);
                    if (f == null)
                        return Json(new { error = $"no feature {id}; see /features" });
                    var errors = query.Where(p => p.Key != "feature")
                                      .Select(p => (p.Key, Error: host.Features.ApplySetting(f, p.Key, p.Value)))
                                      .Where(p => p.Error != null)
                                      .ToDictionary(p => p.Key, p => p.Error);
                    return Json(new { feature = f.Id, settings = f.Settings, errors });
                });
            }
            case "/master":
            {
                var on = Get(query, "on");
                return await OnMain(() =>
                {
                    var result = on == null ? null : host.Features.SetLuminaOn(on == "1");
                    return Json(new { on = host.Features.LuminaOn, result });
                });
            }
            case "/perf":
            {
                var on = Get(query, "on");
                var wasOn = await OnMain(() =>
                {
                    var before = host.Features.Profiler.Enabled;
                    host.Features.Profiler.Enabled = on == null || on == "1";
                    return before;
                });
                if (!wasOn && on != "0")
                    await Task.Delay(2000, stop.Token);   // let the averages settle
                return await OnMain(() => Json(new
                {
                    timing = host.Features.Profiler.Enabled,
                    counters = host.Features.Profiler.Counters,
                    lumina = host.Features.LuminaOn,
                    features = host.Features.Features.Where(f => f.Enabled).Select(f => f.Id),
                    ms = host.Features.Profiler.Results().Select(r => new { r.Name, r.Ms }),
                    peak = host.Features.Profiler.CpuPeaks().Select(r => new { r.Name, r.Ms }),
                }));
            }
            case "/window":
            {
                var open = Get(query, "open");
                return await OnMain(() =>
                {
                    if (open != null)
                        host.WindowOpen = open == "1";
                    return Json(new { open = host.WindowOpen });
                });
            }
            case "/gameconfig":
            {
                var name = Get(query, "name") ?? "";
                var value = Get(query, "value");
                return await OnMain(() =>
                {
                    if (!Enum.TryParse<Dalamud.Game.Config.SystemConfigOption>(name, out var option))
                        return Json(new { error = $"no system option {name}" });
                    if (value != null)
                    {
                        if (!uint.TryParse(value, out var v))
                            return Json(new { error = $"value {value} is not a whole number" });
                        Plugin.GameConfig.Set(option, v);
                    }
                    return Json(new { name = option.ToString(),
                                      value = Plugin.GameConfig.TryGet(option, out uint now) ? now : (uint?)null });
                });
            }
            case "/env":
            {
                var setWeather = Get(query, "weather");
                var transition = Get(query, "transition");
                return await OnMain(() =>
                {
                    if (setWeather != null && byte.TryParse(setWeather, out var id))
                        Core.GameEnvironment.SetWeather(id, float.TryParse(transition, NumberStyles.Float,
                            CultureInfo.InvariantCulture, out var t) ? t : 5f);
                    var wind = Core.GameEnvironment.ReadWind();
                    return Json(new
                    {
                        weather = Core.GameEnvironment.Weather(),
                        wind = wind == null ? null : new { wind.Value.Direction, wind.Value.Angle, wind.Value.Speed },
                    });
                });
            }
            case "/tunables":
                return await OnMain(() => Json(host.Features.Features.SelectMany(
                    f => host.Features.Tunables(f).Select(t => new
                    {
                        Feature = f.Id, t.Name, t.Section, value = host.Features.Value(f, t), @default = t.Default,
                        t.Min, t.Max, t.Help,
                    }))));
            case "/set":
            {
                var values = new List<(string, float)>();
                foreach (var (key, value) in query)
                {
                    if (!float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out var f))
                        return Json(new { error = $"{key}={value}: not a number; nothing changed" });
                    values.Add((key, f));
                }
                var unknown = await OnMain(() => host.Features.SetValues(values, "bridge set"));
                return Json(new { ok = unknown.Count == 0, unknown });
            }
            case "/reset":
            {
                // every feature's saved values only when asked for explicitly (all=1): a bare /reset is refused
                var id = Get(query, "feature");
                if (id == null && Get(query, "all") != "1")
                    return Json(new { error = "reset needs feature=ID, or all=1 for every feature's tunables; nothing changed" });
                return await OnMain(() =>
                {
                    var f = id == null ? null : host.Features.Find(id);
                    if (id != null && f == null)
                        return Json(new { error = $"no feature {id}" });
                    host.Features.Reset(f, "bridge reset");
                    return Json(new { ok = true });
                });
            }
            case "/dump":
            {
                var before = host.LastDump.Count;
                var start = await OnMain(() => host.Execute("dump"));
                if (!await WaitFor(() => host.LastDump.Count != before, 20))
                    return Json(new { error = "no dump within 20 s", start });
                return Json(new { start, result = host.LastDump.Text });
            }
            case "/screenshot":
                return await Screenshot(Get(query, "ui") == "1");
            case "/bgobjects":
            {
                var radius = float.TryParse(Get(query, "radius"), NumberStyles.Float, CultureInfo.InvariantCulture, out var r) ? r : 60f;
                var near = float.TryParse(Get(query, "near"), NumberStyles.Float, CultureInfo.InvariantCulture, out var n) ? n : 25f;
                return await OnMain(() =>
                {
                    var camera = Diagnostics.BgObjects.CameraPosition();
                    return camera == null ? Json(new { error = "no camera" })
                        : Json(Diagnostics.BgObjects.Around(camera.Value, radius, near));
                });
            }
            case "/cubefilter":
            {
                var on = Get(query, "on");
                return await OnMain(() =>
                {
                    if (host.Features.Find("water") is not Features.Water.WaterFeature w)
                        return Json(new { error = "no water feature" });
                    if (on != null)
                        w.EnvProbe.FilterOn = on == "1";
                    return Json(new { filter = w.EnvProbe.FilterOn });
                });
            }
            case "/cubefaces":
                return await CubeFaces(Get(query, "what") ?? "radiance");
            default:
                return Json(new { error = $"unknown route {path}; see /help" });
        }
    }

    private static readonly string[] CubeChannels = ["radiance", "albedo", "normal", "distance", "visibility"];

    private async Task<string> CubeFaces(string what)
    {
        var channel = Array.IndexOf(CubeChannels, what);
        if (channel < 0)
            return Json(new { error = "what: " + string.Join(", ", CubeChannels) });
        var asked = await OnMain(() =>
            host.Features.Find("water") is Features.Water.WaterFeature w && w.EnvProbe.RequestReadback(channel));
        if (!asked)
            return Json(new { error = "the env cube is off or a readback is pending" });
        byte[]? pixels = null;
        uint n = 0;
        var failed = false;
        await WaitFor(() => OnMain(() =>
        {
            var w = (Features.Water.WaterFeature)host.Features.Find("water")!;
            pixels = w.EnvProbe.TakeReadback(out n, out failed);
            return pixels != null || failed;
        }).Result, 10);
        if (pixels == null)
            return Json(new { error = failed ? "readback failed" : "no readback within 10 s" });
        // a 3 × 2 sheet: faces 0 1 2 on top, 3 4 5 below
        var w3 = (int)n * 3;
        var sheet = new byte[w3 * (int)n * 2 * 4];
        for (var f = 0; f < 6; f++)
            for (var y = 0; y < n; y++)
                Array.Copy(pixels, (f * n * n + y * n) * 4, sheet,
                           (((f / 3) * (int)n + y) * w3 + (f % 3) * (int)n) * 4, n * 4);
        using var texture = textures.CreateFromRaw(RawImageSpecification.Rgba32(w3, (int)n * 2), sheet, "Lumina cube faces");
        var dir = Path.Combine(host.OutputDirectory, "screens");
        Directory.CreateDirectory(dir);
        var file = Path.Combine(dir, $"cube-{what}-{DateTime.Now:yyyyMMdd-HHmmss-fff}.png");
        var png = readback.GetSupportedImageEncoderInfos().First(c => c.MimeTypes.Contains("image/png"));
        await using (var stream = File.Create(file))
            await readback.SaveToStreamAsync(texture, png.ContainerGuid, stream, leaveWrapOpen: true,
                                             leaveStreamOpen: true, cancellationToken: stop.Token);
        return Json(new { path = file, faceSize = n });
    }

    private async Task<bool> WaitFor(Func<bool> done, int seconds)
    {
        var end = DateTime.UtcNow.AddSeconds(seconds);
        while (DateTime.UtcNow < end)
        {
            if (done())
                return true;
            await Task.Delay(100, stop.Token);
        }
        return done();
    }

    private async Task<string> Screenshot(bool withPluginUi)
    {
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(stop.Token);
        timeout.CancelAfter(TimeSpan.FromSeconds(15));
        var viewport = await OnMain(() => Dalamud.Bindings.ImGui.ImGui.GetMainViewport().ID);
        using var texture = await textures.CreateFromImGuiViewportAsync(new ImGuiViewportTextureArgs
        {
            ViewportId = viewport,
            AutoUpdate = false,
            TakeBeforeImGuiRender = !withPluginUi,
        }, "Lumina bridge screenshot", timeout.Token);
        var dir = Path.Combine(host.OutputDirectory, "screens");
        Directory.CreateDirectory(dir);
        var file = Path.Combine(dir, $"shot-{DateTime.Now:yyyyMMdd-HHmmss-fff}.png");
        var png = readback.GetSupportedImageEncoderInfos().First(c => c.MimeTypes.Contains("image/png"));
        await using (var stream = File.Create(file))
            await readback.SaveToStreamAsync(texture, png.ContainerGuid, stream, leaveWrapOpen: true,
                                             leaveStreamOpen: true, cancellationToken: timeout.Token);
        return Json(new { path = file, width = texture.Width, height = texture.Height });
    }
}
#endif
