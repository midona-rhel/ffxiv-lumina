using System;
using System.Numerics;
using FFXIVLumina.Native;
using RenderManager = FFXIVClientStructs.FFXIV.Client.Graphics.Render.Manager;

namespace FFXIVLumina.Features.Rain;

/// <summary>
/// How the game's own rain falls, read from its own draws: weather.shpk vs0, the rain's lines in view 0x56 (drawn while
/// it rains; GameRainSwitch drops their pixels, the draws and their constants stay). Its g_GeometryParam (VS b3,
/// 4 float4) is read from the last published frame's first rain draw. Main thread.
/// What the values mean (weather.shpk vs0, read from its decompiled code; semantics only):
/// - a drop's line sits at its vertex position P plus D · frac(G0.w + G3.w - P.w), so it moves along D once per
///   cycle and wraps (P.w: the drop's own phase);
/// - D = G0.xyz + G2.w (n.x G1.xyz + n.z G2.xyz): G0.xyz is the fall over one cycle, G1.xyz and G2.xyz two axes the
///   drops are spread along, G2.w how far (n: the drop's own random values, its vertex NORMAL);
/// - the line runs back along D for (1 + 0.1 n.y) · lerp(G3.x, G3.y, saturate(view depth / G3.z)) of it.
/// So the fall direction is G0.xyz normalised, the spread G2.w relative to |G0.xyz|, and the speed |G0.xyz| times how
/// fast the cycle phase advances (measured here from successive frames).
/// </summary>
internal sealed unsafe class GameRainGeometry
{
    private const int WeatherView = 0x56;
    // g_GeometryParam is vs0's b3 (4 float4). The draw's descriptors carry the kernel's constant-buffer ids (small
    // numbers such as 0x05, 0x49, 0x4C, 0x4A), not the package's name CRCs, so it is found by its slot.
    private const int GeometryParamSlot = 3;
    private const int WorldViewSlot = 0;       // g_WorldViewMatrix, b0 (3 float4): the rain volume's scale
    private const string PackageName = "weather.shpk";
    private const int ReadEvery = 30;          // frames between reads (two consecutive frames each time: the rate)
    private const int RetryEvery = 300;        // frames between tries while the read fails
    private const int StaleAfter = 120;        // frames after the last good read that it is still used

    private nint rainVs;          // weather.shpk's vs0 (Kernel shader), found from the resident package
    private long searchFrame = -1000, nextRead, goodFrame = -1000, pairFrame = -1;
    private double pairTime, pairPhase0, pairPhase3;

    /// <summary>True while a read of the last <see cref="StaleAfter"/> frames is held.</summary>
    public bool Valid { get; private set; }
    /// <summary>G0..G3 as read.</summary>
    public Vector4 G0 { get; private set; }
    public Vector4 G1 { get; private set; }
    public Vector4 G2 { get; private set; }
    public Vector4 G3 { get; private set; }
    /// <summary>The rain volume's scale per axis (the column lengths of g_WorldViewMatrix's 3 × 3; the view's
    /// rotation keeps lengths).</summary>
    public Vector3 Scale { get; private set; } = Vector3.One;
    /// <summary>G0.xyz, G1.xyz and G2.xyz taken to world space: through g_WorldViewMatrix to view space, then back
    /// through the main camera's view rotation of the same frame (whatever the volume's own rotation and scale).</summary>
    public Vector3 FallWorld { get; private set; }
    public Vector3 Axis1World { get; private set; }
    public Vector3 Axis2World { get; private set; }
    /// <summary>Cycles per second of G0.w and of G3.w (each measured; the cycle phase is their sum); NaN until known.</summary>
    public float Rate0 { get; private set; } = float.NaN;
    public float Rate3 { get; private set; } = float.NaN;
    public string State { get; private set; } = "not read";

    /// <summary>The direction the game's rain falls (world, unit); Valid only when <see cref="Valid"/>.</summary>
    public Vector3 Direction => Vector3.Normalize(FallWorld);

    /// <summary>The game's rain speed (world units/s): the fall over one cycle times the cycles per second; NaN until
    /// measured.</summary>
    public float Speed => FallWorld.Length() * (float)(Rate0 + (float.IsNaN(Rate3) ? 0 : Rate3));

    /// <summary>The spread of the drops' directions, relative to the fall (G2.w / |G0.xyz|).</summary>
    public float Spread => G2.W / MathF.Max(new Vector3(G0.X, G0.Y, G0.Z).Length(), 1e-6f);

    /// <summary>Main thread, while it rains. Reads on two consecutive frames every <see cref="ReadEvery"/> (every
    /// <see cref="RetryEvery"/> while it fails); other frames cost a compare.</summary>
    public void Update(long frame, double time)
    {
        Valid = frame - goodFrame <= StaleAfter;
        if (frame < nextRead && frame != pairFrame + 1)
            return;
        // found again now and then: a graphics setting change reloads the package (only the pointer is compared)
        if (rainVs == 0 && frame - searchFrame >= 60 || frame - searchFrame >= 600)
        {
            searchFrame = frame;
            rainVs = FindRainVs();
        }
        if (rainVs == 0)
        {
            State = "weather.shpk not resident";
            nextRead = frame + RetryEvery;
            return;
        }
        if (!Read(out var draws, out var entries))
        {
            State = draws == 0 ? "no rain draws in the last frame" : $"{draws} rain draws, g_GeometryParam not readable (VS CBs: {entries})";
            nextRead = frame + RetryEvery;
            pairFrame = -1;
            return;
        }
        goodFrame = frame;
        Valid = new Vector3(G0.X, G0.Y, G0.Z).LengthSquared() > 1e-8f;
        // the rate: the phase step between this frame and the one before (taken modulo 1, unwrapped)
        if (frame == pairFrame + 1 && time > pairTime)
        {
            Rate0 = (float)(Wrap(G0.W - pairPhase0) / (time - pairTime));
            Rate3 = (float)(Wrap(G3.W - pairPhase3) / (time - pairTime));
            pairFrame = -1;
            nextRead = frame + ReadEvery;
        }
        else
        {
            pairFrame = frame;
            pairTime = time;
            pairPhase0 = G0.W;
            pairPhase3 = G3.W;
        }
        State = $"{draws} rain draws read (VS CBs: {entries})";
    }

    // the first rain draw's g_GeometryParam and g_WorldViewMatrix, inside a read scope (each guarded read outside one
    // costs a VirtualQuery, tens of µs)
    private bool Read(out int draws, out string? entries)
    {
        draws = 0;
        entries = null;
        if (!CommandLists.Range(WeatherView, 0, uint.MaxValue, out var list, out var first, out var end))
        {
            entries = "no weather view published";
            return false;
        }
        var found = false;
        var haveWv = false;
        Vector3 wv0 = default, wv1 = default, wv2 = default;
        var v = stackalloc Vector4[4];
        ModuleInfo.BeginReadScope();
        try
        {
            for (var i = first; i < end; i++)
            {
                var cmd = CommandLists.Command(list, i);
                if (cmd == 0)
                    continue;
                var s = CommandLists.DrawState(cmd);
                if (s == null || *(nint*)(s + KernelOffsets.DrawStateVs) != rainVs)
                    continue;
                if (draws++ > 0)
                    continue;
                var cbs = CommandLists.VsConstants(s);
                if (cbs == null)
                {
                    entries = "no VS constant list";
                    continue;
                }
                entries = string.Join(", ", cbs.ConvertAll(e => $"b{e.Slot} {e.Id:X}/{e.RecordedId:X}×{e.DeclaredVec4}/{e.RecordedVec4}"));
                foreach (var e in cbs)
                {
                    if (e.RecordedId != e.Id)
                        continue;
                    if (e.Slot == WorldViewSlot && e.RecordedVec4 >= 3 && ModuleInfo.TryRead(e.Source, 48, v)
                        && Finite(v[0]) && Finite(v[1]) && Finite(v[2]))
                    {
                        wv0 = new Vector3(v[0].X, v[0].Y, v[0].Z);
                        wv1 = new Vector3(v[1].X, v[1].Y, v[1].Z);
                        wv2 = new Vector3(v[2].X, v[2].Y, v[2].Z);
                        haveWv = true;
                    }
                    if (e.Slot != GeometryParamSlot || e.DeclaredVec4 < 4 || e.RecordedVec4 < 4)
                        continue;
                    if (!ModuleInfo.TryRead(e.Source, 64, v))
                        continue;
                    if (!Finite(v[0]) || !Finite(v[1]) || !Finite(v[2]) || !Finite(v[3]))
                        continue;
                    G0 = v[0]; G1 = v[1]; G2 = v[2]; G3 = v[3];
                    found = true;
                }
            }
        }
        finally
        {
            ModuleInfo.EndReadScope();
        }
        if (!found)
            return false;
        var g0 = new Vector3(G0.X, G0.Y, G0.Z);
        var g1 = new Vector3(G1.X, G1.Y, G1.Z);
        var g2 = new Vector3(G2.X, G2.Y, G2.Z);
        var camera = RenderManager.Instance() == null ? null : RenderManager.Instance()->MainCamera;
        if (!haveWv || camera == null)
        {
            // no volume transform: taken as world-aligned, unscaled
            Scale = Vector3.One;
            (FallWorld, Axis1World, Axis2World) = (g0, g1, g2);
            return true;
        }
        Scale = new Vector3(new Vector3(wv0.X, wv1.X, wv2.X).Length(), new Vector3(wv0.Y, wv1.Y, wv2.Y).Length(),
                            new Vector3(wv0.Z, wv1.Z, wv2.Z).Length());
        // view space u = M g (rows of g_WorldViewMatrix); the camera's view maps world row vectors p to p V, so the
        // world vector is w_i = sum_j V_ij u_j
        var view = *(Matrix4x4*)&camera->ViewMatrix;
        Vector3 ToWorld(Vector3 g)
        {
            var u = new Vector3(Vector3.Dot(wv0, g), Vector3.Dot(wv1, g), Vector3.Dot(wv2, g));
            return new Vector3(view.M11 * u.X + view.M12 * u.Y + view.M13 * u.Z,
                               view.M21 * u.X + view.M22 * u.Y + view.M23 * u.Z,
                               view.M31 * u.X + view.M32 * u.Y + view.M33 * u.Z);
        }
        (FallWorld, Axis1World, Axis2World) = (ToWorld(g0), ToWorld(g1), ToWorld(g2));
        return true;
    }

    private static double Wrap(double d) => d - Math.Floor(d + 0.5);

    private static bool Finite(Vector4 v) =>
        float.IsFinite(v.X) && float.IsFinite(v.Y) && float.IsFinite(v.Z) && float.IsFinite(v.W);

    /// <summary>vs0 of the resident weather.shpk (its VS vector's first entry), or 0.</summary>
    private static nint FindRainVs()
    {
        var m = RenderManager.Instance();
        if (m == null)
            return 0;
        var handles = m->ShaderManager.ShaderPackageResourceHandles;
        for (var i = 0; i < handles.Length; i++)
        {
            var handle = handles[i].Value;
            if (handle == null || handle->ShaderPackage == null || !handle->FileName.ToString().EndsWith("/" + PackageName))
                continue;
            var vector = (byte*)handle->ShaderPackage + KernelOffsets.PackageVs;
            var begin = *(nint**)(vector + 8);
            var end = *(nint**)(vector + 0x10);
            if (begin == null || end <= begin || end - begin > 256)
                return 0;
            return begin[0];
        }
        return 0;
    }
}
