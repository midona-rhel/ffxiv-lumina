using System;
using System.Collections.Generic;
using System.Linq;
using Dalamud.Bindings.ImGui;
using FFXIVClientStructs.FFXIV.Client.Graphics;
using FFXIVLumina.Core;
using FFXIVLumina.Native;
using GameFramework = FFXIVClientStructs.FFXIV.Client.System.Framework.Framework;

namespace FFXIVLumina.Features.Engine;

/// <summary>
/// Faster versions of some of the game's own per-frame CPU work, giving the same results (NativeHelper/*.c). Each can
/// be switched alone, checks the game's code before changing it and puts it back when switched off.
/// </summary>
internal sealed unsafe class EngineFeature : Feature
{
    // the game build the patches were made for; on any other they stay off
    private const string GameVersion = "2026.11.25.0000.0000";

    private sealed class Patch
    {
        public required string Name { get; init; }       // setting, and the native helper's lp_<Name>_* exports
        public required string Label { get; init; }
        public required string Tooltip { get; init; }
        public required string[] Counters { get; init; } // what lp_<Name>_stats writes
        public Func<int>? Install { get; init; }         // when lp_<Name>_install needs more than the game's address
        public bool Wanted = true;
        public NativeHelper.Controls Controls;
        public bool Active;
        public bool Removing;                            // switched off, but not all of it is back yet
        public string? Error;
        public bool Retry;                               // the install failed only because the game was busy
    }

    private readonly List<Patch> patches =
    [
        new()
        {
            Name = "resources", Label = "Faster resource upkeep",
            Tooltip = "Cuts the time the game spends each frame visiting every texture and buffer: only the few " +
                      "that can need it are visited.",
            Counters = ["full walks", "mismatches", "missed", "stale"],
        },
        new()
        {
            Name = "memory", Label = "Less waiting for scratch memory",
            Tooltip = "Lets game threads take scratch memory with less waiting on each other.",
            Counters = ["changed while cached", "double frees", "caching stopped"],
            Install = InstallMemory,
        },
        new()
        {
            Name = "pacing", Label = "Even frame pacing (G-SYNC, FreeSync)",
            Tooltip = "With V-Sync on, shows frames at even intervals just under the display's refresh rate or at " +
                      "the frame rate limit.",
            Counters = ["held", "late"],
            Wanted = false,
        },
    ];

    private bool verify;
    private string? startError;   // why the last switch-on failed (unsupported game version, helper missing)

    public override string Id => "engine";
    public override string Title => "Engine speed-ups";
    public override string Summary =>
        "Runs some of the game's own per-frame CPU work faster, with the same picture.";
    public override bool ChangesEngine => true;

    public override IReadOnlyDictionary<string, string>? Settings
    {
        get
        {
            var settings = patches.ToDictionary(p => p.Name, p => p.Wanted ? "1" : "0");
            settings["verify"] = verify ? "1" : "0";
            return settings;
        }
    }

    public override bool IsDebugSetting(string name) => name == "verify";

    public override string? SetSetting(string name, string value)
    {
        var on = value is "1" or "on" or "true";
        if (name == "verify")
        {
            verify = on;
            foreach (var p in patches.Where(p => p.Active))
                p.Controls.SetVerify(on);
            return null;
        }
        if (patches.FirstOrDefault(p => p.Name == name) is not { } patch)
            return $"{Id} has no setting {name}";
        patch.Wanted = on;
        if (Enabled && on)
            Apply(patch);
        else if (!on)
            Remove(patch);
        return null;
    }

    protected override string? OnEnable()
    {
        startError = NativeHelper.Error ?? (GameFramework.Instance()->GameVersionString != GameVersion
            ? "this game version is not supported" : null);
        if (startError != null)
            return startError;
        var wanted = patches.Where(p => p.Wanted).ToList();
        foreach (var p in wanted)
            Apply(p);
        return wanted.Count > 0 && wanted.All(p => !p.Active && !p.Retry)
            ? string.Join("; ", wanted.Select(p => $"{p.Name}: {p.Error}"))
            : null;
    }

    protected override void OnDisable()
    {
        foreach (var p in patches)
            Remove(p);
    }

    // Once a second: a removal or install the game was too busy for is tried again.
    private long nextRetry;

    public override void Update()
    {
        var retry = Environment.TickCount64 >= nextRetry;
        if (retry)
            nextRetry = Environment.TickCount64 + 1000;
        foreach (var p in patches)
        {
            if (p.Active)
                p.Controls.Tick();
            else if (retry && p.Removing)
                Remove(p);
            else if (retry && Enabled && p.Wanted && p.Retry)
                Apply(p);
        }
    }

    private void Apply(Patch p)
    {
        if (p.Active)
            return;
        p.Controls = new NativeHelper.Controls(p.Name);
        p.Controls.SetVerify(verify);
        var result = p.Install != null ? p.Install() : p.Controls.Install();
        var error = NativeHelper.Describe(result);
        if (error != null && error != p.Error)
            Log.Warning($"{Id}: {p.Name} not applied: {error}");
        p.Error = error;
        p.Retry = result == NativeHelper.Busy;
        p.Active = error == null;
        p.Removing &= !p.Active;
    }

    // A removal the game is too busy for is tried again (Update); until then the patch passes everything on to the
    // game's own code.
    private void Remove(Patch p)
    {
        if (!p.Active && !p.Removing)
            return;
        p.Active = false;
        var result = p.Controls.Uninstall();
        if (result == NativeHelper.Busy && !p.Removing)
            Log.Warning($"{Id}: {p.Name} could not be removed yet; trying again every second");
        else if (result != 0 && result != NativeHelper.Busy)
            Log.Warning($"{Id}: {p.Name} not fully removed: {NativeHelper.Describe(result)}");
        p.Removing = result == NativeHelper.Busy;
    }

    private static int InstallMemory()
    {
        var manager = AllocatorManager.Instance();
        if (manager == null || manager->TempAllocator == null || manager->CommonAllocator == null)
            return NativeHelper.Busy;   // not made yet
        var install = (delegate* unmanaged<byte*, byte*, int>)NativeHelper.Export("lp_memory_install");
        return install((byte*)manager->TempAllocator, (byte*)manager->CommonAllocator);
    }

    // On unload there is no later frame to try again in, so a busy removal is tried a few more times now: a change left
    // in place stays until the game restarts.
    public override void Dispose()
    {
        for (var i = 0; i < 10 && patches.Any(p => p.Removing); i++)
            foreach (var p in patches)
                if (p.Removing)
                    Remove(p);
        foreach (var p in patches.Where(p => p.Removing))
            Log.Error($"{Id}: {p.Name} is still in the game until it restarts");
    }

    public override string Status => !Enabled
        ? startError != null ? $"off: {startError}" : "off"
        : string.Join(", ", patches.Select(p => p.Active ? p.Name
                                              : p.Wanted ? $"{p.Name} failed: {p.Error}"
                                              : $"{p.Name} off"));

    public override void DrawSettings(Action<string, string> set)
    {
        foreach (var p in patches)
        {
            var on = p.Wanted;
            if (ImGui.Checkbox(p.Label, ref on))
                set(p.Name, on ? "1" : "0");
            if (ImGui.IsItemHovered())
                ImGui.SetTooltip(p.Tooltip);
            if (Enabled && p.Wanted && !p.Active && p.Error != null)
            {
                ImGui.SameLine();
                ImGui.TextDisabled(p.Error);
            }
        }
    }

    public override bool HasDebugControls => true;

    public override void DrawDebug(Action<string, string> set)
    {
        var on = verify;
        if (ImGui.Checkbox("Verify", ref on))
            set("verify", on ? "1" : "0");
        if (ImGui.IsItemHovered())
            ImGui.SetTooltip("Also runs the game's code where a patch skips it, and counts any difference. Slower.");
        foreach (var p in patches.Where(p => p.Active))
            ImGui.TextDisabled($"{p.Name}: {string.Join(", ", Counters(p).Select(c => $"{c.Key} {c.Value}"))}");
    }

    private static Dictionary<string, long> Counters(Patch p)
    {
        var values = stackalloc long[8];   // every lp_<name>_stats writes at most 8
        p.Controls.Stats(values);
        var result = new Dictionary<string, long>();
        for (var i = 0; i < p.Counters.Length; i++)
            result[p.Counters[i]] = values[i];
        return result;
    }

    public override object? DebugState => new
    {
        verify,
        native = NativeHelper.Error ?? "loaded",
        patches = patches.Select(p => new
        {
            p.Name,
            p.Wanted,
            p.Active,
            p.Removing,
            p.Error,
            counters = p.Active ? Counters(p) : null,
        }).ToList(),
    };
}
