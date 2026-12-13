using System.Collections.Generic;
using System.Linq;
using System.ComponentModel;
using System.Numerics;
using System.Threading.Tasks;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using ModelContextProtocol.Protocol;
using ModelContextProtocol.Server;

namespace FFXIVLumina.MapEditor.Viewer;

/// <summary>The editor's MCP tools, served over HTTP on localhost while the window is open.</summary>
[McpServerToolType]
internal sealed class EditorTools(ViewerApp app)
{
    private static int port;

    public static WebApplication Start(ViewerApp app, int port)
    {
        EditorTools.port = port;
        var builder = WebApplication.CreateSlimBuilder();
        builder.Logging.ClearProviders();
        builder.WebHost.UseUrls($"http://127.0.0.1:{port}");
        builder.Services.AddSingleton(app);
        builder.Services.AddMcpServer().WithHttpTransport(o => o.Stateless = true).WithTools<EditorTools>();
        var web = builder.Build();
        web.MapMcp("/mcp");
        _ = web.StartAsync();
        return web;
    }

    [McpServerTool(Name = "zone_open"), Description("Load another zone by TerritoryType id, replacing the current one. Takes a few seconds.")]
    public Task<string> ZoneOpen(int territory) => app.Invoke(() =>
    {
        app.OpenZone((uint)territory);
        return app.ZoneSummary();
    });

    [McpServerTool(Name = "zone_summary"), Description("The open zone: light counts by shape and placement, clipping boxes, load problems.")]
    public Task<string> ZoneSummary() => app.Invoke(app.ZoneSummary);

    [McpServerTool(Name = "lights_list"), Description("List active lights, one line each. Placement: Attached, GroupWithoutFixture or TopLevel. "
                                                       + "Shape: point, spot, flat, line, world, spec. With x/y/z, only lights within radius, closest first.")]
    public Task<string> LightsList(string? placement = null, string? shape = null, float? x = null, float? y = null, float? z = null,
                                   float radius = 10f, int offset = 0, int limit = 100) =>
        app.Invoke(() => app.ListLights(placement, shape, x != null && y != null && z != null ? new Vector3(x.Value, y.Value, z.Value) : null,
                                        radius, offset, limit));

    [McpServerTool(Name = "light_get"), Description("Everything about one light: data, derived range and falloff, clipping box, its fixture "
                                                     + "group's meshes and effects with the light's offset from each mesh's bounds, and lights stacked within 0.5 m.")]
    public Task<string> LightGet([Description("Light key as listed, XXXXXXXX.XXXXXXXX")] string key) => app.Invoke(() => app.LightText(key));

    [McpServerTool(Name = "light_nearby"), Description("Meshes and effects near a light, closest first (meshes by distance to their bounds).")]
    public Task<string> LightNearby(string key, float radius = 3f, int limit = 12) => app.Invoke(() => app.Nearby(key, radius, limit));

    [McpServerTool(Name = "camera_set"), Description("Place the camera. Yaw 0 looks along -Z, 90 along -X; pitch is up positive.")]
    public Task<string> CameraSet(float x, float y, float z, float? yaw_deg = null, float? pitch_deg = null) =>
        app.Invoke(() => app.SetCamera(new Vector3(x, y, z), yaw_deg, pitch_deg));

    [McpServerTool(Name = "camera_focus"), Description("Select a light and put the camera `distance` metres from it, looking at it; yaw/pitch orbit around it "
                                                        + "(yaw 0 views from +Z, 90 from +X, pitch -30 looks down from above). "
                                                        + "solo: draw only this light (and only its marker).")]
    public Task<string> CameraFocus(string key, float distance = 6f, float? yaw_deg = null, float? pitch_deg = null, bool solo = false) =>
        app.Invoke(() => app.FocusLight(key, distance, yaw_deg, pitch_deg, solo));

    [McpServerTool(Name = "camera_auto"), Description("Select a light and put the camera where the view of it is open: on the side with the most "
                                                       + "free space (in front of a wall lamp, not behind the wall), a little above, as far back as its range "
                                                       + "suggests and the space allows. review_show already does this.")]
    public Task<string> CameraAuto(string key) => app.Invoke(() => app.CameraAuto(key));

    [McpServerTool(Name = "view_set"), Description("Viewer settings; omitted values stay. sun/ambient are viewer-only fill light (0 = night). "
                                                    + "solo: a light key to draw alone, \"\" for all. clips: apply clipping boxes.")]
    public Task<string> ViewSet(float? sun = null, float? ambient = null, float? exposure = null, bool? lights = null, bool? markers = null,
                                bool? attached = null, bool? floating = null, bool? panel = null, float? marker_distance = null, string? solo = null, bool? clips = null) =>
        app.Invoke(() => app.SetView(sun, ambient, exposure, lights, markers, attached, floating, panel, marker_distance, solo, clips));

    [McpServerTool(Name = "screenshot"), Description("The current view as PNG. The selected light shows its range circles (cyan), "
                                                      + "clipping box and line segment (yellow) and lines to its fixture's meshes and effects (white).")]
    public async Task<IEnumerable<ContentBlock>> Screenshot(bool panel = false, [Description("1 full size, 2 half, 3 a third")] int shrink = 1)
    {
        var png = await app.Capture(panel, shrink);
        var camera = await app.Invoke(app.CameraText);
        return [ImageContentBlock.FromBytes(png, "image/png"), new TextContentBlock { Text = camera }];
    }

    [McpServerTool(Name = "review_status"), Description("Review progress in the open zone: light sources, whose turn each is, how many are ok, moved, hidden.")]
    public Task<string> ReviewStatus() => app.Invoke(app.ReviewStatus);

    [McpServerTool(Name = "review_brief"), Description("The instructions for a review agent in this zone, filled in: role 'first' (simple sources) or "
                                                        + "'second' (merges, splits, doubts), and the agent's name. Start each agent with this text.")]
    public Task<string> ReviewBrief(string role, string name) => app.Invoke(() => app.ReviewBrief(role, name, port));

    [McpServerTool(Name = "review_claim"), Description("Claim the next light source waiting for an agent (each agent gets a different one; a claim lasts "
                                                        + "10 minutes or until your verdict). Returns its data, nearby meshes/effects, other lights nearby with "
                                                        + "their sources, the thread, and ONE image of four views of it, its lights drawn alone: 1 best view, "
                                                        + "2 and 3 from 90 degrees to either side, 4 close-up. Does not move the window's camera.")]
    public async Task<IEnumerable<ContentBlock>> ReviewClaim([Description("Your name, e.g. agent-1")] string agent,
                                                             [Description("false: simple sources (one light, one physical thing). true: sources for the "
                                                                          + "second reviewer (several lights, a lamp that already carries a light, or handed on); "
                                                                          + "adds a leak check.")] bool second = false)
    {
        var (text, png) = await app.Invoke(() => app.ReviewClaim(agent, second));
        return png == null ? [new TextContentBlock { Text = text }] : [ImageContentBlock.FromBytes(png, "image/png"), new TextContentBlock { Text = text }];
    }

    [McpServerTool(Name = "review_views"), Description("The same four views of a source again (e.g. after review_move: the moved light, with a grey dot "
                                                        + "where the layout had it), or of another copy of it. Does not move the window's camera.")]
    public async Task<IEnumerable<ContentBlock>> ReviewViews(string source_key, int copy = 0)
    {
        var (text, png) = await app.Invoke(() => app.ReviewViews(source_key, copy));
        return [ImageContentBlock.FromBytes(png, "image/png"), new TextContentBlock { Text = text }];
    }

    [McpServerTool(Name = "review_show"), Description("Show a light source by its source key, optionally another copy of it.")]
    public Task<string> ReviewShow(string source_key, int copy = 0) => app.Invoke(() => app.ReviewShow(source_key, copy));

    [McpServerTool(Name = "review_move"), Description("Move a source's lights, every copy: x/y/z metres; world=true: world axes (+Y up), applied in each "
                                                       + "light's own frame so rotated copies move alike; world=false: the light's own right/up/forward. "
                                                       + "relative=true adds to the current move, false replaces it; all zero with relative=false undoes it. "
                                                       + "The editor draws the moved light and a grey dot where the layout had it. copy: the copy the offsets were measured on (default 0, the one review_claim describes).")]
    public Task<string> ReviewMove(string source_key, float x, float y, float z, bool world = true, bool relative = true, int copy = 0) =>
        app.Invoke(() => app.ReviewMove(source_key, copy, new Vector3(x, y, z), world, relative));

    [McpServerTool(Name = "review_verdict"), Description("Settle a light source, with a note the user can read. ok: it sits on a physical source "
                                                          + "(lamp, flame, brazier, crystal, lit window, glowing effect), after review_move if it was off it; done, "
                                                          + "the user never sees it. hide: no physical source near it; done: normal mode keeps it out of atmosphere, "
                                                          + "real-light mode turns it off. question: you are not sure; ask the user in the note. It goes to the "
                                                          + "user's queue. To answer a user comment, give a new verdict or use review_comment.")]
    public Task<string> ReviewVerdict(string source_key, string verdict, string note) =>
        app.Invoke(() => app.ReviewVerdict(source_key, verdict, note));

    [McpServerTool(Name = "review_merge"), Description("Second reviewer: fold several lights on ONE physical source into one. keep: the light key that stays; "
                                                        + "merge: the light keys folded into it (no longer drawn; within 1.5 m of it; snap them onto the same glowing "
                                                        + "part first if needed). Two lamps that each carry a light, with lights between or on them: keep \"A,B\"; "
                                                        + "the summed energy of all of them is shared equally by A and B (merged lights within 1.5 m of a kept light "
                                                        + "or of the line between them). Otherwise the kept light carries the summed energy of all of them unless energy (a factor on its "
                                                        + "own layout energy) is given; shape 'point' turns it into a point light. Lights of one source change in every "
                                                        + "copy, lights of different sources only here. Returns a leak check. merge = [] undoes this source's merge.")]
    public Task<string> ReviewMerge(string source_key, string keep, string[] merge, string? shape = null, float? energy = null) =>
        app.Invoke(() => app.ReviewMerge(source_key, keep, merge, shape, energy));

    [McpServerTool(Name = "review_leak"), Description("Leak check for one light as it is drawn now: in what share of its output it lights surfaces it cannot "
                                                       + "see (through walls, inside its range and clipping box), and the same as a point light. 0% is no leak.")]
    public Task<string> ReviewLeak(string light_key) => app.Invoke(() => app.ReviewLeak(light_key));

    [McpServerTool(Name = "review_escalate"), Description("First reviewer: hand a source to the second reviewer instead of settling it: several lights on one "
                                                           + "thing, a lamp that already carries a light, a light standing in for two lamps, or a real doubt. Say why.")]
    public Task<string> ReviewEscalate(string source_key, string why) => app.Invoke(() => app.ReviewEscalate(source_key, why));

    [McpServerTool(Name = "review_reopen"), Description("Organizer: send a settled source back for review (escalate: to the second reviewer).")]
    public Task<string> ReviewReopen(string source_key, string why, bool escalate = false) =>
        app.Invoke(() => app.ReviewReopen(source_key, why, escalate));

    [McpServerTool(Name = "review_snap"), Description("Move a source's light onto one of the glowing parts listed for it: into a lamp's middle, or "
                                                       + "onto the nearest glowing point of a pane or bigger surface (part_key: the key in parentheses after the part name, "
                                                       + "material: its material name when a part has several). All copies move, staying inside their clipping box. "
                                                       + "Returns the measured distance after the move. copy: the copy the offsets were measured on (default 0, the one review_claim describes).")]
    public Task<string> ReviewSnap(string source_key, string part_key, string? material = null, int copy = 0) =>
        app.Invoke(() => app.ReviewSnap(source_key, copy, part_key, material));

    [McpServerTool(Name = "review_split"), Description("One light standing in for several physical sources (e.g. between two lamp posts): split it into "
                                                        + "one light per source. offsets: one [x, y, z] per source, world metres from where the light is now "
                                                        + "(e.g. the 'its centre is' offsets of the glowing parts). Every copy of the source splits alike. Each part "
                                                        + "gets energy_each of the light's energy (default 1/n, total unchanged). An empty list undoes it. copy: the copy the offsets were measured on (default 0, the one review_claim describes).")]
    public Task<string> ReviewSplit(string source_key, float[][] offsets, float? energy_each = null, int copy = 0) =>
        app.Invoke(() => app.ReviewSplit(source_key, copy, offsets.Select(o => new Vector3(o[0], o[1], o[2])).ToArray(), energy_each));

    [McpServerTool(Name = "review_comment"), Description("Add a comment to a source's thread without changing its verdict, e.g. to answer the user.")]
    public Task<string> ReviewComment(string source_key, string text) => app.Invoke(() => app.ReviewComment(source_key, text));

    [McpServerTool(Name = "editor_close"), Description("Close the editor window and stop this server.")]
    public Task<string> EditorClose() => app.Invoke(() =>
    {
        app.Close();
        return "closing";
    });
}
