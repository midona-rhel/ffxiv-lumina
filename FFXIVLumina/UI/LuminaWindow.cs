using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using Dalamud.Bindings.ImGui;
using Dalamud.Interface.Utility;
using Dalamud.Interface.Utility.Raii;
using FFXIVLumina.Core;
using FFXIVLumina.Shaders;

namespace FFXIVLumina.UI;

/// <summary>
/// The Lumina window (/lumina): the features on the left (switch them there), the selected one's state and a slider per
/// tunable of its shader files on the right.
/// A value is applied when a slider is let go (what is replaced recompiles, a fraction of a second) and kept in the
/// plugin configuration.
/// </summary>
internal sealed partial class LuminaWindow(FeatureManager features, Dalamud.Plugin.Services.IPluginLog? log = null)
{
    private string message = "";
    private bool details;       // the GPU details window open
#if DEBUG
    private bool frametimeGraph;
    private const int FrameHistoryCapacity = 1500; // 5 s at up to 300 fps
    private const double FrameHistorySeconds = 5.0;
    private readonly float[] frameMs = new float[FrameHistoryCapacity];
    private readonly long[] frameTicks = new long[FrameHistoryCapacity];
    private readonly float[] scratchSort = new float[FrameHistoryCapacity];
    private int frameHead, frameCount;
    private long lastFrameTick;
#endif

    // a draw over SlowDrawMs is logged with the time of each part (begin, header, list, feature, details), like the
    // feature manager's slow-call log
    private const double SlowDrawMs = 50;
    private readonly long[] marks = new long[6];

    private void Mark(int part) => marks[part] = System.Diagnostics.Stopwatch.GetTimestamp();

    private void LogIfSlow()
    {
        var total = Ms(marks[0], marks[5]);
        if (total < SlowDrawMs || log == null)
            return;
        log.Warning($"window draw {total:0.0} ms: begin {Ms(marks[0], marks[1]):0.0}, header {Ms(marks[1], marks[2]):0.0}, " +
                    $"feature list {Ms(marks[2], marks[3]):0.0}, feature '{features.SelectedFeature ?? "(first)"}' {Ms(marks[3], marks[4]):0.0}, " +
                    $"details {Ms(marks[4], marks[5]):0.0}; message '{message.Split('\n')[0]}'");
    }

    private static double Ms(long from, long to) =>
        to <= from ? 0 : (to - from) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;

    public bool IsOpen = true;   // open when the plugin loads

    public void Draw()
    {
#if DEBUG
        RecordFrameTime();
        if (frametimeGraph)
            DrawFrametimeGraph();
#endif
        if (!IsOpen)
            return;
        Array.Clear(marks);
        Mark(0);
        ImGui.SetNextWindowSize(new Vector2(540, 680), ImGuiCond.FirstUseEver);
        List<(string Name, double Ms)>? results;
        // ImRaii (Dalamud 15) has no window scope: End in a finally, so a throw cannot leave the window open
        try
        {
            if (!ImGui.Begin("Lumina", ref IsOpen))
                return;
            Mark(1);
            results = DrawMain();
        }
        finally
        {
            ImGui.End();
        }

        if (results != null && details)
            DrawDetails(results);
        Mark(5);
        LogIfSlow();
    }

    // the main window's contents; returns the profiler results while timing (null otherwise)
    private List<(string Name, double Ms)>? DrawMain()
    {
        var master = features.LuminaOn;
        if (ImGui.Checkbox("Lumina", ref master))
            message = features.SetLuminaOn(master);
        if (ImGui.IsItemHovered())
            Tooltip("Turns all of Lumina on or off.");   // off: the game renders as vanilla; each feature keeps its own switch
        ImGui.SameLine();
        var timing = features.Profiler.Enabled;
        if (ImGui.Checkbox("GPU time", ref timing))
            features.Profiler.Enabled = timing;
#if DEBUG
        ImGui.SameLine();
        ImGui.Checkbox("Frametime", ref frametimeGraph);
        if (ImGui.IsItemHovered())
            Tooltip("Opens a 5-second frametime graph overlay to spot CPU/GPU spikes (no GPU query overhead).");
#endif
        ImGui.SameLine();
        if (ImGui.Button("Reload shader files"))
            message = features.Reload();
        if (ImGui.IsItemHovered())
            Tooltip("Reloads the shader files.");   // re-reads every feature's shader files (tunables and code) and recompiles
        if (message.Length > 0)
        {
            ImGui.SameLine();
            ImGui.TextDisabled(message.Split('\n')[0]);
        }
        var results = features.Profiler.Enabled ? features.Profiler.Results() : null;
        if (results != null)
        {
            ImGui.SameLine();
            ImGui.Checkbox("Details", ref details);
            // one line: the frame's GPU time and how much of it is in Lumina's own passes
            double total = 0, lumina = 0;
            foreach (var (name, ms) in results)
            {
                if (name == "main view total")
                    total = ms;
                else if (!IsCpu(name) && features.Profiler.OwnerOf(name) != null)
                    lumina += ms;
            }
            ImGui.TextDisabled($"GPU {total:0.00} ms per frame, {lumina:0.00} ms of it in Lumina's passes");
        }
        ImGui.Separator();
        Mark(2);

        // master: every feature with its switch (and, while timing, the GPU ms of its own passes)
        var current = features.Find(features.SelectedFeature ?? "") ?? features.Features.FirstOrDefault();
        using (var list = ImRaii.Child("list", new Vector2(results != null ? 215 : 160, 0), true))
        {
            if (list.Success)
            {
                // the features that change the engine itself are added last, under their own heading
                var engineHeading = false;
                foreach (var f in features.Features)
                {
                    if (f.ChangesEngine && !engineHeading)
                    {
                        engineHeading = true;
                        ImGui.Separator();
                        ImGui.TextDisabled("Core engine");
                    }
                    using var id = ImRaii.PushId(f.Id);
                    var on = f.Enabled;
                    if (ImGui.Checkbox("##on", ref on))
                        message = features.SetEnabled(f, on);
                    ImGui.SameLine();
                    if (ImGui.Selectable(f.Title, f == current))
                        features.SelectedFeature = f.Id;
                    if (results != null)
                        DrawFeatureTime(f, results);
                }
            }
        }
        ImGui.SameLine();
        Mark(3);

        // detail: the selected feature
        using (var detail = ImRaii.Child("detail", Vector2.Zero, false))
        {
            if (detail.Success && current != null)
                DrawFeature(current);
        }
        Mark(4);
        return results;
    }

    private static bool IsCpu(string name) => name.StartsWith("CPU ", StringComparison.Ordinal);

    // right-aligned GPU ms of the feature's own passes (nothing while it is off); the hover lists them and its CPU time
    private void DrawFeatureTime(Feature f, List<(string Name, double Ms)> results)
    {
        if (!f.Enabled)
            return;
        double gpu = 0;
        var any = false;
        foreach (var (name, ms) in results)
            if (!IsCpu(name) && features.Profiler.OwnerOf(name) == f.Id)
            {
                gpu += ms;
                any = true;
            }
        if (!any)
            return;
        var text = $"{gpu:0.00}";
        ImGui.SameLine(ImGui.GetWindowContentRegionMax().X - ImGui.CalcTextSize(text).X);
        ImGui.TextDisabled(text);
        if (!ImGui.IsItemHovered())
            return;
        var tip = new System.Text.StringBuilder();
        foreach (var (name, ms) in results)
            if (features.Profiler.OwnerOf(name) == f.Id || name == "CPU update " + f.Id || name == "CPU record " + f.Id)
                tip.AppendLine($"{ms,7:0.000} ms  {name}");
        if (f.ChangesGameDraws)
            tip.AppendLine("Also changes the game's own drawing, which this number doesn't include.");
        Tooltip(tip.ToString().TrimEnd());
    }

    // the full list (game stages, Lumina's passes, main-thread timings) in its own window
    private void DrawDetails(List<(string Name, double Ms)> results)
    {
        ImGui.SetNextWindowSize(new Vector2(380, 520), ImGuiCond.FirstUseEver);
        try
        {
            if (ImGui.Begin("Lumina GPU details", ref details))
                foreach (var (name, ms) in results)
                    ImGui.TextDisabled($"{ms,7:0.000} ms  {name}");
        }
        finally
        {
            ImGui.End();
        }
    }

    private void DrawFeature(Feature f)
    {
        var tunables = features.Tunables(f);
        ImGui.TextUnformatted(f.Title);
        if (tunables.Count > 0)
        {
            const string resetLabel = "Reset to defaults";
            var buttonWidth = ImGui.CalcTextSize(resetLabel).X + ImGui.GetStyle().FramePadding.X * 2;
            var rightX = ImGui.GetWindowContentRegionMax().X - buttonWidth;
            if (rightX > ImGui.GetItemRectMax().X - ImGui.GetWindowPos().X + ImGui.GetStyle().ItemSpacing.X)
                ImGui.SameLine(rightX);
            else
                ImGui.SameLine();
            if (ImGui.Button(resetLabel))
                features.Reset(f);
        }
        ImGui.TextDisabled(f.Status);
        ImGui.TextWrapped(f.Summary);
        Action<string, string> set = (name, value) =>
            message = features.ApplySetting(f, name, value) ?? $"{f.Id}: {name} = {value}";
        f.DrawSettings(set);
        ImGui.Separator();

        if (features.LoadError(f) is { } error)
            ImGui.TextWrapped($"Cannot read {error}");
        foreach (var section in tunables.Where(t => !IsDebug(t)).GroupBy(t => t.Section))
        {
            if (!ImGui.CollapsingHeader(section.Key.Length > 0 ? section.Key : "Other", ImGuiTreeNodeFlags.DefaultOpen))
                continue;
            using var disabled = ImRaii.Disabled(!f.TunablesEditable);
            foreach (var t in section)
                DrawTunable(f, t);
        }

        // all debug views and controls go in one Debug section, last and closed by default
        var debug = tunables.Where(IsDebug).ToList();
        if ((debug.Count == 0 && !f.HasDebugControls) || !ImGui.CollapsingHeader("Debug"))
            return;
        foreach (var t in debug)
            DrawTunable(f, t);
        // indent to line up with the tunables, which start after their reset button
        using var align = ImRaii.PushIndent(22f + ImGui.GetStyle().ItemSpacing.X, false);
        f.DrawDebug(set);
    }

    private static bool IsDebug(ShaderTunables.Tunable t) => t.DebugOnly || t.Section == "Debug";

    private const float TooltipWidth = 450f;

    /// <summary>A tooltip wrapped at <see cref="TooltipWidth"/> (help texts are one sentence; long ones must not span
    /// the screen).</summary>
    private static void Tooltip(string text)
    {
        using var tip = ImRaii.Tooltip();
        using var wrap = ImRaii.TextWrapPos(TooltipWidth * ImGuiHelpers.GlobalScale);
        ImGui.TextUnformatted(text);
    }

    /// <summary>
    /// A debug-view tunable (whole, *_DEBUG or *_VIEW) whose help lists every value as "N Name: sentence;" (the sentence
    /// optional): its views by value, for a combo. Null when the help does not list exactly Min..Max (then a slider).
    /// </summary>
    private static List<(int Value, string Name, string Text)>? DebugViews(ShaderTunables.Tunable t)
    {
        if (DebugViewCache.TryGetValue(t, out var cached))
            return cached;
        List<(int Value, string Name, string Text)>? views = null;
        if (t.DebugOnly && !t.Toggle)
        {
            views = new List<(int Value, string Name, string Text)>();
            foreach (var part in t.Help.Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                var m = DebugViewEntry().Match(part);
                if (!m.Success)
                {
                    views = null;
                    break;
                }
                views.Add((int.Parse(m.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture),
                           m.Groups[2].Value.Trim(), m.Groups[3].Value.Trim()));
            }
            if (views != null && !views.Select(v => v.Value).SequenceEqual(Enumerable.Range((int)t.Min, (int)t.Max - (int)t.Min + 1)))
                views = null;
        }
        DebugViewCache[t] = views;
        return views;
    }

    private static readonly Dictionary<ShaderTunables.Tunable, List<(int Value, string Name, string Text)>?> DebugViewCache = new();

    [System.Text.RegularExpressions.GeneratedRegex(@"^(\d+)\s+([^:]+?)(?::\s*(.*))?$")]
    private static partial System.Text.RegularExpressions.Regex DebugViewEntry();

    private void DrawTunable(Feature f, ShaderTunables.Tunable t)
    {
        var value = features.Value(f, t);
        var changed = value != t.Default;
        using var id = ImRaii.PushId(t.Name);
        if (ImGui.Button(changed ? "↺" : " ", new Vector2(22, 0)) && changed)
            features.Set(f, t, t.Default, commit: true);
        if (ImGui.IsItemHovered() && changed)
            Tooltip($"Resets to {t.Default.ToString(System.Globalization.CultureInfo.InvariantCulture)}.");
        ImGui.SameLine();
        ImGui.SetNextItemWidth(220);
        if (DebugViews(t) is { } views)
        {
            // a combo of the views by name; the selected one's sentence wrapped under it
            var current = (int)MathF.Round(value);
            var selectedView = views.FirstOrDefault(v => v.Value == current);
            using (var combo = ImRaii.Combo(t.Label, selectedView.Name ?? current.ToString(System.Globalization.CultureInfo.InvariantCulture)))
            {
                if (combo)
                    foreach (var v in views)
                        if (ImGui.Selectable(v.Name, v.Value == current) && v.Value != current)
                            features.Set(f, t, v.Value, commit: true);
            }
            if (!string.IsNullOrEmpty(selectedView.Text))
            {
                using var indent = ImRaii.PushIndent(30f);
                using var colour = ImRaii.PushColor(ImGuiCol.Text, ImGui.GetColorU32(ImGuiCol.TextDisabled));
                using var wrap = ImRaii.TextWrapPos(ImGui.GetCursorPosX() + TooltipWidth * ImGuiHelpers.GlobalScale);
                ImGui.TextUnformatted(selectedView.Text);
            }
            return;
        }
        if (t.Toggle)
        {
            var b = value >= 0.5f;
            if (ImGui.Checkbox(t.Label, ref b))
                features.Set(f, t, b ? 1 : 0, commit: true);
        }
        else if (t.Whole)
        {
            var i = (int)MathF.Round(value);
            if (ImGui.SliderInt(t.Label, ref i, (int)t.Min, (int)t.Max))
                features.Set(f, t, i, commit: false);
            if (ImGui.IsItemDeactivatedAfterEdit())
                features.Commit();
        }
        else
        {
            var v = value;
            if (ImGui.SliderFloat(t.Label, ref v, t.Min, t.Max, "%.4g"))
                features.Set(f, t, v, commit: false);   // live: a runtime parameter, no recompile
            if (ImGui.IsItemDeactivatedAfterEdit())
                features.Commit(recompile: !features.ParamLayout.ContainsKey(t.Name));
        }
        if (ImGui.IsItemHovered() && t.Help.Length > 0)
            Tooltip(t.Help);
    }

#if DEBUG
    private void RecordFrameTime()
    {
        var now = System.Diagnostics.Stopwatch.GetTimestamp();
        if (lastFrameTick != 0 && now > lastFrameTick)
        {
            var ms = (float)((now - lastFrameTick) * 1000.0 / System.Diagnostics.Stopwatch.Frequency);
            frameMs[frameHead] = ms;
            frameTicks[frameHead] = now;
            frameHead = (frameHead + 1) % FrameHistoryCapacity;
            if (frameCount < FrameHistoryCapacity)
                frameCount++;
        }
        lastFrameTick = now;
    }

    private void DrawFrametimeGraph()
    {
        ImGui.SetNextWindowSize(new Vector2(420, 170), ImGuiCond.FirstUseEver);
        ImGui.SetNextWindowBgAlpha(0.82f);
        try
        {
            if (!ImGui.Begin("Lumina Frametime (5 s)", ref frametimeGraph, ImGuiWindowFlags.NoCollapse))
                return;

            var now = System.Diagnostics.Stopwatch.GetTimestamp();
            var windowTicks = (long)(FrameHistorySeconds * System.Diagnostics.Stopwatch.Frequency);
            var cutoff = now - windowTicks;

            // Gather samples from the last 5 seconds
            int n = 0;
            double sum = 0;
            float maxMs = 0;
            for (var i = 0; i < frameCount; i++)
            {
                var idx = (frameHead - 1 - i + FrameHistoryCapacity) % FrameHistoryCapacity;
                if (frameTicks[idx] < cutoff)
                    break;
                var ms = frameMs[idx];
                scratchSort[n++] = ms;
                sum += ms;
                if (ms > maxMs)
                    maxMs = ms;
            }

            if (n < 2)
            {
                ImGui.TextDisabled("Collecting samples...");
                return;
            }

            var avgMs = (float)(sum / n);
            var fps = avgMs > 0 ? 1000f / avgMs : 0f;
            Array.Sort(scratchSort, 0, n);
            var p99Ms = scratchSort[Math.Clamp((int)(n * 0.99f), 0, n - 1)];
            var p99Fps = p99Ms > 0 ? 1000f / p99Ms : 0f;
            var mode = features.LuminaOn ? "ON" : "OFF";
            ImGui.TextUnformatted($"Lumina {mode} | {fps:0.0} fps ({avgMs:0.00} ms) | 1% low {p99Fps:0.0} ({p99Ms:0.00} ms) | max {maxMs:0.00} ms");

            var avail = ImGui.GetContentRegionAvail();
            var size = new Vector2(MathF.Max(avail.X, 120f), MathF.Max(avail.Y, 64f));
            var p0 = ImGui.GetCursorScreenPos();
            var p1 = p0 + size;
            var dl = ImGui.GetWindowDrawList();

            dl.AddRectFilled(p0, p1, 0xCC121418);
            dl.AddRect(p0, p1, 0xFF3A404D);

            // Auto-scale Y ceiling cleanly (minimum 20 ms, snapping up for large spikes)
            var scaleMax = MathF.Max(20f, MathF.Ceiling(maxMs / 5f) * 5f);
            float YFor(float ms) => p1.Y - Math.Clamp(ms / scaleMax, 0f, 1f) * size.Y;

            // Reference lines: 8.33 ms (120 fps), 16.67 ms (60 fps), and 33.33 ms (30 fps) if in range
            DrawRefLine(dl, p0.X, p1.X, YFor(8.333f), "8.3ms (120)", 0x5544CC66);
            DrawRefLine(dl, p0.X, p1.X, YFor(16.667f), "16.7ms (60)", 0x5544AADD);
            if (scaleMax >= 35f)
                DrawRefLine(dl, p0.X, p1.X, YFor(33.333f), "33.3ms (30)", 0x554455DD);

            // Plot chronological polyline over the 5-second X axis
            var invWindow = 1.0 / windowTicks;
            Vector2 prev = default;
            var hasPrev = false;
            for (var i = n - 1; i >= 0; i--)
            {
                var idx = (frameHead - 1 - i + FrameHistoryCapacity) % FrameHistoryCapacity;
                var ms = frameMs[idx];
                var t = (float)Math.Clamp((frameTicks[idx] - cutoff) * invWindow, 0.0, 1.0);
                var pt = new Vector2(p0.X + t * size.X, YFor(ms));
                if (hasPrev)
                {
                    // Green normally, amber on >1.5x avg spike, red on >2x avg or >20 ms spike
                    uint col = ms > MathF.Max(avgMs * 2f, 20f) ? 0xFF4444FFu
                             : ms > MathF.Max(avgMs * 1.5f, 14f) ? 0xFF33BBFFu
                             : 0xFF66EE88u;
                    dl.AddLine(prev, pt, col, 1.5f);
                }
                prev = pt;
                hasPrev = true;
            }

            ImGui.Dummy(size);
        }
        finally
        {
            ImGui.End();
        }
    }

    private static void DrawRefLine(ImDrawListPtr dl, float x0, float x1, float y, string label, uint color)
    {
        dl.AddLine(new Vector2(x0, y), new Vector2(x1, y), color, 1f);
        dl.AddText(new Vector2(x0 + 4, y - 13), color | 0xAA000000u, label);
    }
#endif
}
