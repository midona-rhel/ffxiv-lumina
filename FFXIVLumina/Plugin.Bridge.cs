#if DEBUG
using System.IO;
using FFXIVLumina.Bridge;
using FFXIVLumina.Core;

namespace FFXIVLumina;

// What the debug bridge (Bridge/DebugBridge.cs, Debug builds only) reaches in the plugin.
public sealed partial class Plugin : DebugBridge.IHost
{
    string DebugBridge.IHost.Execute(string args) => Execute(args);
    (string Text, int Count) DebugBridge.IHost.LastDump => LastDump;
    FeatureManager DebugBridge.IHost.Features => features;
    bool DebugBridge.IHost.WindowOpen { get => window.IsOpen; set => window.IsOpen = value; }
    string DebugBridge.IHost.OutputDirectory => Path.Combine(PluginInterface.GetPluginConfigDirectory(), "dumps");
}
#endif
