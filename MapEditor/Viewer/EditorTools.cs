using System.Collections.Generic;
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
    public static WebApplication Start(ViewerApp app, int port)
    {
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

    [McpServerTool(Name = "view_set"), Description("Viewer settings; omitted values stay. sun/ambient are viewer-only fill light (0 = night). "
                                                    + "solo: a light key to draw alone, \"\" for all. clips: apply clipping boxes.")]
    public Task<string> ViewSet(float? sun = null, float? ambient = null, float? exposure = null, bool? lights = null, bool? markers = null,
                                bool? attached = null, bool? floating = null, bool? panel = null, float? marker_distance = null, string? solo = null, bool? clips = null) =>
        app.Invoke(() => app.SetView(sun, ambient, exposure, lights, markers, attached, floating, panel, marker_distance, solo, clips));

    [McpServerTool(Name = "screenshot"), Description("The current view as PNG. The selected light shows its range circles (cyan), "
                                                      + "clipping box and line segment (yellow) and lines to its fixture's meshes and effects (white).")]
    public async Task<IEnumerable<ContentBlock>> Screenshot(bool panel = false)
    {
        var png = await app.Capture(panel);
        var camera = await app.Invoke(app.CameraText);
        return [ImageContentBlock.FromBytes(png, "image/png"), new TextContentBlock { Text = camera }];
    }

    [McpServerTool(Name = "editor_close"), Description("Close the editor window and stop this server.")]
    public Task<string> EditorClose() => app.Invoke(() =>
    {
        app.Close();
        return "closing";
    });
}
