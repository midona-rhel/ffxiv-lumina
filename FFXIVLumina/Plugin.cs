using System;
using System.Collections.Concurrent;
using System.IO;
using System.Runtime.InteropServices;
using Dalamud.Game.Command;
using Dalamud.IoC;
using Dalamud.Plugin;
using Dalamud.Plugin.Services;
using FFXIVLumina.Core;
using FFXIVLumina.Diagnostics;
using FFXIVLumina.Features.SSGI;
using FFXIVLumina.Features.Upscaling;
using FFXIVLumina.Features.Water;
using FFXIVLumina.UI;

namespace FFXIVLumina;

public sealed partial class Plugin : IDalamudPlugin
{
    private const string Command = "/lumina";
    private const int ProbeFrames = 3;

    [PluginService] internal static IDalamudPluginInterface PluginInterface { get; private set; } = null!;
    [PluginService] internal static ICommandManager Commands { get; private set; } = null!;
    [PluginService] internal static IFramework Framework { get; private set; } = null!;
    [PluginService] internal static IChatGui Chat { get; private set; } = null!;
    [PluginService] internal static IPluginLog Log { get; private set; } = null!;
    [PluginService] internal static IGameInteropProvider Interop { get; private set; } = null!;
    [PluginService] internal static IDataManager Data { get; private set; } = null!;
    [PluginService] internal static ITextureProvider Textures { get; private set; } = null!;
    [PluginService] internal static ITextureReadbackProvider Readback { get; private set; } = null!;
    [PluginService] internal static IGameConfig GameConfig { get; private set; } = null!;
    [PluginService] internal static IClientState ClientState { get; private set; } = null!;
    [PluginService] internal static IGameGui GameGui { get; private set; } = null!;
    [PluginService] internal static ISigScanner SigScanner { get; private set; } = null!;

    private readonly RenderHook renderHook;
    private readonly CallbackProbe probe = new();
    private readonly Configuration config;
    private readonly FeatureManager features;
    private readonly MapLights mapLights;
    private readonly LuminaWindow window;
#if DEBUG
    private readonly Bridge.DebugBridge bridge;
    private readonly MapEditorWindow mapEditor;
#endif
    private readonly ConcurrentDictionary<string, uint> threads = new();
    private PointerLabels? pendingLabels;
    private int framesUntilDump = -1;

    public Plugin()
    {
        try
        {
            config = ConfigStore.Load(PluginInterface.GetPluginConfigDirectory(), PluginInterface.ConfigFile.FullName, Log);
            config.Migrate();
            features = new FeatureManager(config, SaveConfig,
                Path.Combine(PluginInterface.AssemblyLocation.DirectoryName!, "Shaders"), Log);
            mapLights = new MapLights(Log);
            features.Add(
                new WaterFeature(features, Data, Chat, Log),
                new Features.ClusteredLighting.ClusteredLightingFeature(features, Log),
                new SsgiFeature(features, Log),
                new UpscalingFeature(Log));
            features.Add(new Features.MotionBlur.MotionBlurFeature(features, Log));
            features.Add(new Features.Sky.SkyMapFeature(features));
            features.Add(new Features.Fog.FogFeature(features, Log, mapLights));
            features.Add(new Features.Tonemap.TonemapFeature(features, Log));
            features.Add(new Features.DepthOfField.DepthOfFieldFeature(features, Log));
            features.Add(new Features.Skylighting.SkylightingFeature(features, Log));
            features.Add(new Features.Bloom.BloomFeature(features, Log));
            features.Add(new Features.Rain.RainFeature(features, Log));
            features.Add(new Features.Wetness.WetnessFeature(features, Log));
            features.Add(new Features.Hair.HairFeature(features, Log));
            features.Add(new Features.SkyReflect.SkyReflectFeature(features, Log));
#if DEBUG
            mapEditor = new MapEditorWindow(mapLights, Data, Framework, Log);
            window = new LuminaWindow(features, Log, mapEditor.Open);
#else
            window = new LuminaWindow(features, Log);
#endif
            renderHook = new RenderHook(Interop, Log);
            renderHook.MainViewRecorders += features.Record;
            renderHook.MainViewRecorders += features.Profiler.Record;
            renderHook.MainViewRecorders += probe.Record;
            Commands.AddHandler(Command, new CommandInfo(OnCommand)
            {
                HelpMessage = "(no arguments): the Lumina window, a tab per feature. " +
                              "<feature> on|off|status (water, sky, …); reload: re-read the shader files; status. " +
                              "dump: record one frame of the render command lists, with observer callbacks, to the plugin config folder.",
            });
            Framework.Update += OnUpdate;
#if DEBUG
            bridge = new Bridge.DebugBridge(this, Framework, Textures, Readback, Log);
#endif
            // the window stays usable in GPose (Dalamud hides plugin UI there by default)
            PluginInterface.UiBuilder.DisableGposeUiHide = true;
            PluginInterface.UiBuilder.Draw += OnDraw;
            PluginInterface.UiBuilder.OpenConfigUi += OpenWindow;
            PluginInterface.UiBuilder.OpenMainUi += OpenWindow;
        }
        catch
        {
            // Dalamud never calls Dispose for a constructor that threw: hooks and features already built would
            // outlive the load
            try
            {
                Dispose();
            }
            catch (Exception e)
            {
                Log.Error(e, "dispose after a failed load failed");
            }
            throw;
        }
    }

    /// <summary>Our own file, not Dalamud's SavePluginConfig (Core/ConfigStore.cs: that keeps unloaded assemblies alive).</summary>
    private void SaveConfig() => ConfigStore.Save(config, PluginInterface.GetPluginConfigDirectory(), Log);

    private void OpenWindow() => window.IsOpen = true;

    private void OnCommand(string command, string args)
    {
        if (args.Trim().Length == 0)
        {
            window.IsOpen = !window.IsOpen;
            return;
        }
        try
        {
            Chat.Print("[Lumina] " + Execute(args));
        }
        catch (Exception e)
        {
            Log.Error(e, $"/lumina {args} failed");
            Chat.PrintError($"[Lumina] {args}: {e.Message}");
        }
    }

    /// <summary>One /lumina command (main thread); returns what to print. Also used by the debug bridge.</summary>
    internal string Execute(string args)
    {
        var words = args.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (features.Execute(words) is { } result)
            return result;
        if (words is not ["dump"])
            return $"{features.Usage}\n{Command} dump";
        if (framesUntilDump >= 0)
            return "dump already in progress";
        threads["command handler"] = GetCurrentThreadId();
        pendingLabels = PointerLabels.Build();
        // Probe commands recorded in frame N run on the render thread during N+1. The walk in Update of frame M reads
        // what PostTick of M-1 published, so the probe stays armed up to the dump: the dumped frame then contains the
        // probe's own commands, and the hits of the earlier armed frames have already executed.
        framesUntilDump = ProbeFrames + 3;
        probe.Arm(framesUntilDump + 1);
        return "recording…";
    }

    /// <summary>The last dump's result line and how many dumps have finished (debug bridge).</summary>
    internal (string Text, int Count) LastDump { get; private set; } = ("", 0);

    private void OnUpdate(IFramework framework)
    {
        threads["Framework.Update"] = GetCurrentThreadId();
        mapLights.Update();
#if DEBUG
        mapEditor.Update();
#endif
        features.Update();
        if (framesUntilDump < 0 || --framesUntilDump > 0)
            return;
        framesUntilDump = -1;
        probe.Disarm();
        try
        {
            var dir = Path.Combine(PluginInterface.GetPluginConfigDirectory(), "dumps");
            var (tsv, summary) = FrameDump.Run(dir, pendingLabels ?? PointerLabels.Build(), probe, threads);
            Chat.Print($"[Lumina] wrote {summary}");
            LastDump = ($"wrote {summary} ({tsv})", LastDump.Count + 1);
            Log.Info($"Frame dump: {tsv} / {summary}");
        }
        catch (Exception e)
        {
            Log.Error(e, "Frame dump failed");
            Chat.PrintError($"[Lumina] dump failed: {e.Message}");
        }
    }

    // UiBuilder.Draw runs inside Dalamud's Present hook: its thread is the Present thread.
    private void OnDraw()
    {
        threads["UiBuilder.Draw (Present)"] = GetCurrentThreadId();
        window.Draw();
#if DEBUG
        mapEditor.Draw();
#endif
    }

    [LibraryImport("kernel32.dll")]
    private static partial uint GetCurrentThreadId();

    public void Dispose()
    {
#if DEBUG
        bridge?.Dispose();
#endif
        PluginInterface.UiBuilder.Draw -= OnDraw;
        PluginInterface.UiBuilder.OpenConfigUi -= OpenWindow;
        PluginInterface.UiBuilder.OpenMainUi -= OpenWindow;
        Framework.Update -= OnUpdate;
        Commands.RemoveHandler(Command);
        features?.Dispose(); // the game's own shaders back before this assembly goes away
        renderHook?.Dispose(); // stops recording, then waits out the callbacks already recorded
        mapLights?.Dispose();
        features?.Params.Dispose();
        features?.Profiler.Dispose();
    }
}
