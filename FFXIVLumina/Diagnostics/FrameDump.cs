using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using FFXIVClientStructs.FFXIV.Client.Graphics.Environment;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVLumina.Native;

namespace FFXIVLumina.Diagnostics;

/// <summary>
/// Walks the sorted command lists the last PostTick published (main thread, Framework.Update: the render thread only
/// reads them and nothing frees them before the next PostTick). Writes the frame in execution order, starting at view
/// 0x1E and following ExecuteSubCommandList, plus a summary that checks the known renderer layout (KernelOffsets).
/// </summary>
internal static unsafe class FrameDump
{
    private static readonly string[] TypeNames =
    {
        "SetTarget", "Viewport", "MultiViewport", "Scissor", "Clear", "Draw", "DrawIndexed", "DrawIndexedInstanced",
        "Dispatch", "DispatchIndirect", "None", "CopySubresourceRegion", "CopyTexture", "CopyResource", "Callback",
        "Query", "None2", "SaveTextureToFile", "SetSaveTextureFilePath", "ExecuteSubCommandList", "SaveRenderTargets",
        "RestoreRenderTargets",
    };

    private readonly record struct Entry(int Seq, int Depth, int View, uint Key, int Type, string Detail, string? Constants);

    /// <summary>
    /// Post chain (keys 0xCC…/0xCD…: exposure, tone curve, colour filter) and every water/river draw (all stages).
    /// </summary>
    private static bool WantsConstants(int view, uint key, int type, string detail) =>
        (view == KernelOffsets.MainView && type == 5 && key >= 0xCC000000 && key <= 0xCDFFFFFF)
        || (type is 6 or 7 && (detail.Contains("PS=water/") || detail.Contains("PS=river/")));

    /// <summary>Formats with the invariant culture (dot decimals) whatever the system locale; restores it afterwards.</summary>
    public static (string Tsv, string Summary) Run(string directory, PointerLabels labels, CallbackProbe probe,
        IEnumerable<KeyValuePair<string, uint>> threads)
    {
        var culture = CultureInfo.CurrentCulture;
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        try
        {
            return RunInvariant(directory, labels, probe, threads);
        }
        finally
        {
            CultureInfo.CurrentCulture = culture;
        }
    }

    private static (string Tsv, string Summary) RunInvariant(string directory, PointerLabels labels, CallbackProbe probe,
        IEnumerable<KeyValuePair<string, uint>> threads)
    {
        var device = (byte*)Device.Instance();
        var sb = new StringBuilder();
        if (device == null)
            throw new InvalidOperationException("Device.Instance() is null");

        var renderState = *(int*)(device + KernelOffsets.DeviceRenderState);
        var half = *(device + KernelOffsets.DeviceSortedHalf) & 1;
        nint ArrayOf(int view) => *(nint*)(device + KernelOffsets.DeviceSortedArrays + (half * KernelOffsets.ViewCount + view) * 8);
        int CountOf(int view) => *(int*)(device + KernelOffsets.DeviceSortedCounts + (half * KernelOffsets.ViewCount + view) * 4);

        // --- frame in execution order ---
        var entries = new List<Entry>();
        var visiting = new HashSet<int>();
        var printedSources = new Dictionary<nint, int>(); // CB src pointer → seq that printed it (camera/common CBs repeat)
        void Walk(int view, int depth)
        {
            var list = ArrayOf(view);
            var count = CountOf(view);
            if (list == 0 || count <= 0 || count > 1_000_000 || !visiting.Add(view) || depth > 6)
                return;
            for (var i = 0; i < count; i++)
            {
                var key = *(uint*)(list + i * 16);
                var cmd = *(byte**)(list + i * 16 + 8);
                if (cmd == null)
                    continue;
                var type = *(int*)cmd;
                var detail = Describe(cmd, type, labels);
                var constants = WantsConstants(view, key, type, detail)
                    ? PsConstants(cmd + (type == 5 ? KernelOffsets.DrawState : KernelOffsets.DrawIndexedState), entries.Count, printedSources)
                    : null;
                entries.Add(new Entry(entries.Count, depth, view, key, type, detail, constants));
                if (type == 0x13)
                    Walk(*(int*)(cmd + 4), depth + 1);
            }
            visiting.Remove(view);
        }
        if (renderState == 1)
            Walk(KernelOffsets.MainView, 0);

        var stamp = DateTime.Now.ToString("yyyyMMdd-HHmmss");
        Directory.CreateDirectory(directory);
        var tsvPath = Path.Combine(directory, $"frame-{stamp}.tsv");
        using (var w = new StreamWriter(tsvPath))
        {
            w.WriteLine("seq\tdepth\tview\tkey\tsubview\tstage\torder\ttype\tdetail");
            foreach (var e in entries)
                w.WriteLine($"{e.Seq}\t{e.Depth}\t0x{e.View:X2}\t{e.Key:X8}\t{e.Key >> 28:X}\t{(e.Key >> 24) & 0xF:X}\t{e.Key & 0xFFFFFF:X6}\t{TypeName(e.Type)}\t{e.Detail}");
        }

        // --- summary ---
        sb.AppendLine($"FFXIV Lumina frame dump {stamp}");
        sb.AppendLine($"game base 0x{ModuleInfo.GameBase:X}");
        sb.AppendLine();
        sb.AppendLine("== Device sorted lists ==");
        sb.AppendLine($"render state (+0x88) = {renderState} (expect 1)");
        sb.AppendLine($"half (+0x900) = {half}");
        var published = *(nint*)(device + KernelOffsets.DevicePublishedArrays);
        var publishedCount = *(uint*)(device + KernelOffsets.DevicePublishedCount);
        var tableAddr = (nint)(device + KernelOffsets.DeviceSortedArrays + half * KernelOffsets.ViewCount * 8);
        sb.AppendLine($"+0x908 = 0x{published:X}; table of this half = 0x{tableAddr:X} ({(published == tableAddr ? "MATCH: +0x908 is the per-view table" : "no match")}); " +
                      $"view 0x1E array = 0x{ArrayOf(KernelOffsets.MainView):X} ({(published == ArrayOf(KernelOffsets.MainView) ? "MATCH: +0x908 is the 0x1E array" : "no match")})");
        sb.AppendLine($"+0x910 = {publishedCount}; view 0x1E count = {CountOf(KernelOffsets.MainView)} ({(publishedCount == CountOf(KernelOffsets.MainView) ? "MATCH" : "no match")})");
        sb.AppendLine("non-empty views (count):");
        for (var v = 0; v < KernelOffsets.ViewCount; v++)
            if (CountOf(v) > 0)
                sb.Append($" 0x{v:X2}:{CountOf(v)}");
        sb.AppendLine();
        sb.AppendLine($"executed entries walked from view 0x1E: {entries.Count}");
        sb.AppendLine();

        sb.AppendLine("== Main view 0x1E, subview C: commands per stage ==");
        foreach (var g in entries.Where(e => e.View == KernelOffsets.MainView && e.Key >> 28 == 0xC)
                     .GroupBy(e => (e.Key >> 24) & 0xF).OrderBy(g => g.Key))
            sb.AppendLine($"stage {g.Key:X}: " + string.Join(", ", g.GroupBy(e => TypeName(e.Type)).Select(t => $"{t.Key}×{t.Count()}")));
        sb.AppendLine();

        sb.AppendLine("== Render-target binds (SetTarget) in view 0x1E, in order ==");
        foreach (var e in entries.Where(e => e.View == KernelOffsets.MainView && e.Type == 0))
            sb.AppendLine($"{e.Key:X8}  {e.Detail}");
        sb.AppendLine();

        sb.AppendLine("== Draws by package and stage (all views walked) ==");
        foreach (var g in entries.Where(e => e.Type is 5 or 6 or 7)
                     .GroupBy(e => (Pkg: PackageOf(e.Detail), View: e.View, Sub: e.Key >> 28, Stage: (e.Key >> 24) & 0xF))
                     .OrderBy(g => g.Key.Pkg).ThenBy(g => g.Key.View).ThenBy(g => g.Key.Sub).ThenBy(g => g.Key.Stage))
            sb.AppendLine($"{g.Key.Pkg,-22} view 0x{g.Key.View:X2} sub {g.Key.Sub:X} stage {g.Key.Stage:X}: {g.Count()} draws");
        sb.AppendLine();

        sb.AppendLine("== Water / river draws: shaders used ==");
        foreach (var e in entries.Where(e => e.Detail.Contains("water/") || e.Detail.Contains("river/") || e.Detail.Contains("Water+")))
            sb.AppendLine($"{e.View:X2} {e.Key:X8} {TypeName(e.Type)} {e.Detail}");
        sb.AppendLine();

        sb.AppendLine("== Main view stages 9–F, everything except plain geometry, in execution order ==");
        foreach (var e in entries.Where(e => e.View == KernelOffsets.MainView && e.Key >= 0xC9000000
                                             && !(e.Type is 6 or 7 && !e.Detail.Contains("water/") && !e.Detail.Contains("river/"))))
            sb.AppendLine($"{e.Seq,5} {e.Key:X8} {TypeName(e.Type),-22} {e.Detail}");
        sb.AppendLine();

        sb.AppendLine("== PS constant buffers as recorded in each draw (cbN = register slot): water/river draws, then post chain ==");
        foreach (var e in entries.Where(e => e.Constants != null && e.Type != 5).Concat(entries.Where(e => e.Constants != null && e.Type == 5)))
            sb.AppendLine($"{e.Seq,5} {e.Key:X8} {e.Detail}\n{e.Constants}");
        sb.AppendLine();

        AppendColorFilter(sb);

        sb.AppendLine("== Callbacks in the frame ==");
        foreach (var e in entries.Where(e => e.Type == 0xE))
            sb.AppendLine($"{e.View:X2} {e.Key:X8} {e.Detail}");
        sb.AppendLine($"(Lumina probe function = {ModuleInfo.Describe(CallbackProbe.CallbackAddress)})");
        sb.AppendLine();

        sb.AppendLine("== Threads ==");
        foreach (var (name, id) in threads)
            sb.AppendLine($"{name}: {id}");
        sb.AppendLine($"probe recorded on thread {probe.RecordThreadId}; pushed {probe.Pushed}, skipped {probe.Skipped}");
        sb.AppendLine();

        sb.AppendLine("== Probe hits (render-thread side) ==");
        var dev = Device.Instance();
        sb.AppendLine($"Device+0xE0AB0 context = 0x{(nint)dev->D3D11DeviceContext:X} vtable {ModuleInfo.DescribeVtable((nint)dev->D3D11DeviceContext)}");
        sb.AppendLine($"Device+0xE0AA8 device  = 0x{(nint)dev->D3D11Forwarder:X} vtable {ModuleInfo.DescribeVtable((nint)dev->D3D11Forwarder)}");
        var hits = probe.TakeHits();
        foreach (var h in hits.OrderBy(h => h.Frame).ThenBy(h => h.Timestamp))
        {
            var rts = new List<string>();
            for (var i = 0; i < 5; i++)
                rts.Add(labels.Target((nint)h.RenderTargets[i]));
            sb.AppendLine($"frame {h.Frame} point {h.Point} [{CallbackProbe.Points[h.Point].Name}] thread {h.ThreadId} " +
                          $"ctx 0x{h.D3DContext:X} ({ModuleInfo.DescribeVtable(h.D3DContext)}) RT [{string.Join(", ", rts)}] DS {labels.Target(h.Depth)}");
        }
        sb.AppendLine(hits.Length == 0 ? "no probe hits (callbacks did not run, or not yet)" : $"{hits.Length} hits");
        sb.AppendLine();

        sb.AppendLine($"== Label tables: {labels.ShaderCount} shaders ({labels.ShaderCodeCount} from .shcd), {labels.TargetCount} target pointers ==");
        sb.AppendLine(string.Join(", ", labels.Packages));

        var summaryPath = Path.Combine(directory, $"frame-{stamp}.summary.txt");
        File.WriteAllText(summaryPath, sb.ToString());
        return (tsvPath, summaryPath);
    }

    private static string TypeName(int type) => type >= 0 && type < TypeNames.Length ? TypeNames[type] : $"type{type}";

    private static string PackageOf(string detail)
    {
        var ps = detail.IndexOf("PS=", StringComparison.Ordinal);
        if (ps < 0)
            return "?";
        var rest = detail[(ps + 3)..];
        var space = rest.IndexOf(' ');
        if (space >= 0)
            rest = rest[..space];
        if (rest.StartsWith('?'))
            return "unknown";
        var slash = rest.IndexOf('/');
        return slash > 0 ? rest[..slash] : rest; // .shcd draws group by file name
    }

    /// <summary>
    /// The GS and HS/DS fields of a draw's state block point at a small block whose layout is not mapped yet. Label it
    /// if it is a shader itself, else show which of its first 4 pointer slots are known shaders.
    /// </summary>
    private static string Block(nint block, PointerLabels labels)
    {
        if (labels.TryShader(block, out var direct))
            return direct;
        var slots = stackalloc nint[4];
        if (!ModuleInfo.TryReadPointers(block, 4, slots))
            return $"?{block:X}(unreadable)";
        var parts = new List<string>();
        for (var i = 0; i < 4; i++)
            parts.Add(labels.TryShader(slots[i], out var name) ? $"[{i}]{name}" : $"[{i}]{slots[i]:X}");
        return "{" + string.Join(" ", parts) + "}";
    }

    /// <summary>
    /// Pairs the pixel shader's CB descriptors with the draw's snapshot list and prints the recorded vec4s. The name id
    /// of each snapshot entry must equal the descriptor's, otherwise the list layout is wrong and nothing is trusted.
    /// </summary>
    private static string PsConstants(byte* state, int seq, Dictionary<nint, int> printedSources)
    {
        var entries = CommandLists.PsConstants(state);
        if (entries == null)
            return "      (pixel shader or its CB list unreadable / implausible)";
        if (entries.Count == 0)
            return "      (no constant buffers)";
        var sb = new StringBuilder();
        foreach (var (slot, declared, id, src, recorded, recordedId) in entries)
        {
            if (recordedId != id)
            {
                sb.AppendLine($"      cb{slot} id mismatch (shader 0x{id:X8}, draw 0x{recordedId:X8}) src 0x{src:X} size {recorded}");
                continue;
            }
            if (printedSources.TryGetValue(src, out var firstSeq))
            {
                sb.AppendLine($"      cb{slot} id 0x{id:X8}: same source as seq {firstSeq}");
                continue;
            }
            printedSources[src] = seq;
            var n = Math.Min(Math.Min(declared, recorded), 64);
            var values = new float[n * 4];
            fixed (float* v = values)
                if (n == 0 || !ModuleInfo.TryRead(src, n * 16, v))
                {
                    sb.AppendLine($"      cb{slot} id 0x{id:X8} src 0x{src:X} ({recorded} vec4): unreadable");
                    continue;
                }
            sb.Append($"      cb{slot} id 0x{id:X8} ({declared} vec4 declared, {recorded} recorded):");
            for (var r = 0; r < n; r++)
                sb.Append($" [{values[r * 4]:G5}, {values[r * 4 + 1]:G5}, {values[r * 4 + 2]:G5}, {values[r * 4 + 3]:G5}]");
            sb.AppendLine();
        }
        return sb.ToString().TrimEnd();
    }

    private static void AppendColorFilter(StringBuilder sb)
    {
        sb.AppendLine("== Colour filter parameters (EnvManager: EnvState.ColorFilter = zone/weather, ColorFilterOverride = event/GPose) ==");
        var env = EnvManager.Instance();
        if (env == null)
        {
            sb.AppendLine("EnvManager null");
            sb.AppendLine();
            return;
        }
        static string Line(in EnvColorFilterParameters p) =>
            $"Curve {p.Curve} Hue {p.Hue:G4} Saturation {p.Saturation:G4} Brightness {p.Brightness:G4} Contrast {p.Contrast:G4} " +
            $"Tint {p.TintColor} x{p.TintStrength:G4} Sepia {p.Sepia:G4} Monochrome {p.Monochrome:G4} Invert {p.Invert:G4} " +
            $"DarkSaturation {p.DarkSaturation:G4} DarkTint {p.DarkTintColor} x{p.DarkTintStrength:G4} DarkThreshold {p.DarkThreshold:G4} " +
            $"DarkRange {p.DarkRange:G4} Strength {p.Strength:G4}";
        sb.AppendLine($"EnvState.ColorFilter:  {Line(env->EnvState.ColorFilter)}");
        sb.AppendLine($"ColorFilterOverride:   {Line(env->ColorFilterOverride)}");
        sb.AppendLine();
    }

    private static string Describe(byte* cmd, int type, PointerLabels labels)
    {
        switch (type)
        {
            case 0:
            {
                var c = (RenderCommandSetTarget*)cmd;
                var n = c->RenderTargetCount;
                var rts = new List<string>();
                for (var i = 0; i < 5; i++)
                {
                    var p = (nint)c->RenderTargets[i].Value;
                    if (p != 0 || i < n)
                        rts.Add(labels.Target(p));
                }
                return $"n={n} RT=[{string.Join(", ", rts)}] DS={labels.Target((nint)c->DepthBuffer)}";
            }
            case 1:
                return $"rect=({*(int*)(cmd + 4)},{*(int*)(cmd + 8)},{*(int*)(cmd + 12)},{*(int*)(cmd + 16)})";
            case 4:
            {
                var c = (RenderCommandClear*)cmd;
                return $"flags={(uint)c->ClearFlags} color=({c->ColorR:0.###},{c->ColorG:0.###},{c->ColorB:0.###},{c->ColorA:0.###}) depth={c->ClearDepth}";
            }
            case 5:
            case 6:
            case 7:
            {
                var state = cmd + (type == 5 ? KernelOffsets.DrawState : KernelOffsets.DrawIndexedState);
                var vs = *(nint*)(state + KernelOffsets.DrawStateVs);
                var ps = *(nint*)(state + KernelOffsets.DrawStatePs);
                var gs = *(nint*)(state + KernelOffsets.DrawStateGsBlock);
                var hsds = *(nint*)(state + KernelOffsets.DrawStateHsDsBlock);
                var extra = "";
                if (gs != 0)
                    extra += $" GS={Block(gs, labels)}";
                if (hsds != 0)
                    extra += $" HSDS={Block(hsds, labels)}";
                return $"VS={labels.Shader(vs)} PS={labels.Shader(ps)}{extra}";
            }
            case 0xB:
            case 0xC:
            case 0xD:
                return $"+08={labels.Target(*(nint*)(cmd + 8))} +10={labels.Target(*(nint*)(cmd + 0x10))} +18={labels.Target(*(nint*)(cmd + 0x18))} +20={labels.Target(*(nint*)(cmd + 0x20))}";
            case 0xE:
            {
                var c = (RenderCommandCallback*)cmd;
                return $"fn={ModuleInfo.Describe((nint)c->Function)} arg=0x{(nint)c->Argument:X} flags={c->Flags}";
            }
            case 0x13:
                return $"list=0x{((RenderCommandExecuteSubCommandList*)cmd)->ListIndex:X}";
            default:
                return $"raw={*(ulong*)(cmd + 0):X16} {*(ulong*)(cmd + 8):X16} {*(ulong*)(cmd + 0x10):X16}";
        }
    }
}
