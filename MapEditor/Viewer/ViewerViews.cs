using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using Hexa.NET.ImGui;
using Vortice.Direct3D11;
using Vortice.DXGI;

namespace FFXIVLumina.MapEditor.Viewer;

/// <summary>
/// Several views of one light source, rendered off screen so the window's own camera never moves, for agents that
/// review in parallel. Each agent claims a source first so no two get the same one.
/// </summary>
internal sealed unsafe partial class ViewerApp
{
    private static readonly TimeSpan ClaimTime = TimeSpan.FromMinutes(10);

    private ID3D11Texture2D? offTexture;
    private ID3D11RenderTargetView? off, offSrgb;
    private string? viewCaption;
    private readonly Dictionary<string, (string Agent, DateTime Until)> claims = new();

    private void EnsureOffscreen()
    {
        if (offTexture != null)
            return;
        offTexture = device.CreateTexture2D(new Texture2DDescription(Format.R8G8B8A8_Typeless, (uint)width, (uint)height, 1, 1, BindFlags.RenderTarget));
        off = device.CreateRenderTargetView(offTexture, new RenderTargetViewDescription(RenderTargetViewDimension.Texture2D, Format.R8G8B8A8_UNorm));
        offSrgb = device.CreateRenderTargetView(offTexture, new RenderTargetViewDescription(RenderTargetViewDimension.Texture2D, Format.R8G8B8A8_UNorm_SRgb));
    }

    private void DrawCaption()
    {
        if (viewCaption == null)
            return;
        var draw = ImGui.GetForegroundDrawList();
        var size = ImGui.CalcTextSize(viewCaption);
        draw.AddRectFilled(new Vector2(0, 0), size + new Vector2(24, 14), ImGui.ColorConvertFloat4ToU32(new Vector4(0, 0, 0, 0.75f)));
        draw.AddText(new Vector2(12, 7), ImGui.ColorConvertFloat4ToU32(new Vector4(1, 1, 1, 1)), viewCaption);
    }

    /// <summary>Four views of one copy of a source, its lights alone, tiled 2x2 into one PNG. Render thread only.</summary>
    private byte[] RenderSourceViews(int s, int copy)
    {
        EnsureOffscreen();
        var shown = sources[s].Copies[Math.Clamp(copy, 0, sources[s].Copies.Count - 1)];
        var saved = (cameraPos, yaw, pitch, selected, solo, soloGroup, stack);
        try
        {
            soloGroup = shown.ToHashSet();
            solo = -1;
            selected = shown[0];
            stack = new List<int>();
            var spots = PlanViews(shown[0]);
            const int shrink = 2;
            int tw = width / shrink, th = height / shrink;
            var sheet = new byte[tw * 2 * th * 2 * 4];
            for (var k = 0; k < spots.Count && k < 4; k++)
            {
                Apply(spots[k], lights[shown[0]].Position);
                viewCaption = $"{k + 1}: {spots[k].Name}, {spots[k].Distance:0.0} m";
                RenderTo(offSrgb!, off!, false);
                var (rgba, w, h) = ReadBack(offTexture!, shrink);
                int ox = k % 2 * tw, oy = k / 2 * th;
                for (var y = 0; y < Math.Min(h, th); y++)
                    rgba.AsSpan(y * w * 4, Math.Min(w, tw) * 4).CopyTo(sheet.AsSpan(((oy + y) * tw * 2 + ox) * 4));
            }
            for (var y = 0; y < th * 2; y++)
                for (var x = 0; x < tw * 2; x++)
                    if (Math.Abs(x - tw) < 2 || Math.Abs(y - th) < 2)
                        sheet.AsSpan((y * tw * 2 + x) * 4, 3).Clear();
            return Png.Encode(sheet, tw * 2, th * 2);
        }
        finally
        {
            viewCaption = null;
            (cameraPos, yaw, pitch, selected, solo, soloGroup, stack) = saved;
        }
    }

    /// <summary>Claims the next source waiting for the agent for <paramref name="agent"/>, with its text and views.</summary>
    public (string Text, byte[]? Png) ReviewClaim(string agent, bool second)
    {
        var now = DateTime.UtcNow;
        foreach (var k in claims.Where(c => c.Value.Until < now || c.Value.Agent == agent).Select(c => c.Key).ToList())
            claims.Remove(k);
        var s = Enumerable.Range(0, sources.Count)
            .FirstOrDefault(i => Entry(sources[i]).State == ReviewState.Agent && !claims.ContainsKey(sources[i].Key) && Hard(i) == second, -1);
        if (s < 0)
            return ("nothing left to claim in this zone. " + ReviewStatus(), null);
        claims[sources[s].Key] = (agent, now + ClaimTime);
        var text = SourceText(s, 0);
        if (second)
            text += "\n" + LeakText(sources[s].Copies[0][0]);
        return (text, RenderSourceViews(s, 0));
    }

    public (string Text, byte[] Png) ReviewViews(string key, int copy)
    {
        var s = FindSource(key);
        return ($"source {key}, copy {copy}: 4 views (1 best, 2 and 3 from 90 degrees either side, 4 close-up). " + Entry(sources[s]).Outcome,
                RenderSourceViews(s, copy));
    }

    private void ReleaseClaim(string key) => claims.Remove(key);
}
