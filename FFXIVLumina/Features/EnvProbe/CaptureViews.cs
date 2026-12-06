using System;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using Dalamud.Hooking;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVClientStructs.FFXIV.Client.System.Framework;
using FFXIVClientStructs.Interop;
using FFXIVLumina.Native;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;
using RenderCamera = FFXIVClientStructs.FFXIV.Client.Graphics.Render.Camera;

namespace FFXIVLumina.Features.EnvProbe;

/// <summary>
/// Rasterizes cube faces through the game's own renderer: view slots the game never uses (0x18, 0x1B, 0x1D) are given a
/// camera each and are then culled and recorded by Render::Manager::Render like any view, drawing BG and terrain into
/// a small G-buffer of ours (no lighting, water, sky, fog, VFX or characters run in such a view).
/// Every game function and table used here is found by a byte signature that must match exactly once, and the layouts
/// are checked before use; if any signature or check fails, no capture view is enabled.
///
/// Guards: (1) the scene-colour getter returns null for these views and RendererUtility::RenderView reads
/// through it: hooked to return our RT0. (2) SubView[12].Camera must be set. (3) only SubView 12 carries visibility.
/// (4) the category mask is written: 1 = static objects only (BG, terrain, fog plates, decals), so no character, mount
/// or NPC is ever captured, and the character-only roof pass and character LOD writes never happen. (5) the roof pass
/// still gets a camera at SubView[5] and a 1×1 sink target. (6) the render-callback dispatcher is given the main
/// camera's position for these views, so BG LOD is chosen as in the main view. (7) vertical-fog plates queued from
/// these views are dropped (they would be drawn again in the main view).
/// Main thread only, except the detours (recording threads) and the render thread reading textures by Kernel pointer.
/// </summary>
internal sealed unsafe class CaptureViews : IDisposable
{
    /// <summary>Unused views walked before the main view 0x1E: culled together in one batch.</summary>
    public static readonly uint[] ViewIds = [0x18, 0x1B, 0x1D];
    public const int MaxSlots = 3;
    public const int Targets = 5;   // G0..G4 as the main G-buffer

    private const int ViewStride = 0x190, ViewBase = 0x08, SubViewBase = 0x10, SubViewStride = 0x18;
    private const int MainCameraSlot = 0x3028;   // view 0x1E SubView[12].Camera (checked in Start)
    // Render::Camera fields beyond ClientStructs (checked on the main camera before use)
    private const int CamReferenceView = 0x1E0, CamReferenceSubView = 0x1E4, CamJitter = 0x206, CamOrigin = 0x90;
    private const int CamOrthoHeight = 0x1FC;
    private const uint FlagRenderTarget = 0x100008, FlagDepth = 0x200008;
    private const uint FormatBgra8 = 0x1450, FormatRgba16F = 0x2460, FormatD24S8 = 0x8250;

    // Signatures (each must match exactly once; see the class comment)
    private const string SigSceneColour =
        "48 89 5C 24 08 57 48 83 EC 20 65 48 8B 04 25 58 00 00 00 0F B6 DA 8B 0D ?? ?? ?? ?? 48 8B 3C C8 B8 C4 03 02 00 80 3C 38 00 75 05 E8 ?? ?? ?? ?? BA 38 02 00";
    private const string SigCallbackDispatch =
        "48 89 5C 24 10 48 89 74 24 18 48 89 7C 24 20 55 41 54 41 55 41 56 41 57 48 8D AC 24 90 40 FC FF";
    private const string SigFogPlate = "41 F7 C0 00 00 00 03 0F 84 ?? ?? ?? ?? 41 54 48";
    private const string SigCreateCamera = "40 53 48 83 EC 20 48 8B 05 ?? ?? ?? ?? BA 90 02";
    private const string SigSetMatrices =
        "48 89 5C 24 10 57 48 81 EC E0 00 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 84 24 D0 00 00 00 0F";
    // Manager::Render's view walk: `lea r8, [mask table]` at +6 (disp32 at +9, instruction ends at +13)
    private const string SigMaskTable =
        "41 BE 01 00 00 00 4C 8D 05 ?? ?? ?? ?? 66 66 0F 1F 84 00 00 00 00 00 8D 5D 18 B8 03 99 14 2F";

    private delegate nint SceneColourDelegate(nint a1, byte a2);
    private delegate nint DispatchDelegate(nint cm, nint slot, float* origin, nint a4);
    private delegate nint FogPlateDelegate(nint a1, nint a2, nint a3, nint a4);
    private delegate void RenderViewDelegate(Manager* manager, byte enabled, uint view);
    private delegate void RenderDelegate(Manager* manager);

    public struct Slot
    {
        public RenderCamera* Camera;
        public KernelTexture* Dummy, Depth;
        public fixed long Gbuffer[Targets];   // KernelTexture*
        public uint SavedViewFlags, SavedSub12Flags, SavedSub5Flags, SavedMask;
        public long RecordedFrame;
        // what this slot captures this frame
        public int Face;
        public Vector3 Centre, Right, Up, Forward;
        public Vector4 DepthTerms;   // P33, P43, P34, P44 of the camera's projection (row vectors)
    }

    // Not readonly: the detours read them with Volatile.Read (Await). Dalamud's Reloaded backend makes a detour live
    // for a moment inside HookFromAddress (ReloadedHook's ctor: Activate(), then Disable()), before the hook object is
    // returned and assigned here, so a call in that window would find its field still null.
    private Hook<SceneColourDelegate>? sceneColourHook;
    private Hook<DispatchDelegate>? dispatchHook;
    private Hook<FogPlateDelegate>? fogPlateHook;
    private Hook<RenderViewDelegate>? renderViewHook;
    private Hook<RenderDelegate>? renderHook;
    private volatile bool disposed;   // set first in Dispose: the detours only pass through from then on
    private int loggedFault;          // a detour's exception is logged once
    private readonly delegate* unmanaged<Manager*, RenderCamera*> createCamera;
    private readonly delegate* unmanaged<RenderCamera*, Matrix4x4*, void> setMatrices;
    private readonly uint* maskTable;

    private readonly Slot* slots;
    private readonly int firstView;   // slot i uses view ViewIds[firstView + i] (EnvProbe: 0; Skylighting's TopDownCapture: 2)
    private int active;       // slots installed in their views (0: nothing enabled in the game)
    private int retiredCount; // slots Stop left for Release
    private uint size;
    private long frame;
    private readonly Stopwatch watch = new();

    /// <summary>Main-thread milliseconds of Manager::Render (whole) and of recording the capture views (EMA).</summary>
    public double RenderMs { get; private set; }
    public double CaptureRecordMs { get; private set; }
    /// <summary>Main-thread milliseconds of the last Manager::Render (not averaged).</summary>
    public double LastRenderMs { get; private set; }
    private double captureAccum;

    public int Active => active;
    public uint Size => size;
    public long Frame => frame;
    public Slot* Slots => slots;

    private CaptureViews(nint sceneColour, nint dispatch, nint fogPlate, nint camera, nint matrices, uint* mask,
                         int firstView)
    {
        this.firstView = firstView;
        createCamera = (delegate* unmanaged<Manager*, RenderCamera*>)camera;
        setMatrices = (delegate* unmanaged<RenderCamera*, Matrix4x4*, void>)matrices;
        maskTable = mask;
        slots = (Slot*)NativeMemory.AllocZeroed((nuint)(sizeof(Slot) * MaxSlots));
        var interop = Plugin.Interop;
        sceneColourHook = interop.HookFromAddress<SceneColourDelegate>(sceneColour, SceneColourDetour);
        dispatchHook = interop.HookFromAddress<DispatchDelegate>(dispatch, DispatchDetour);
        fogPlateHook = interop.HookFromAddress<FogPlateDelegate>(fogPlate, FogPlateDetour);
        renderViewHook = interop.HookFromAddress<RenderViewDelegate>(
            (nint)Manager.MemberFunctionPointers.RenderView, RenderViewDetour);
        renderHook = interop.HookFromAddress<RenderDelegate>((nint)Manager.MemberFunctionPointers.Render, RenderDetour);
        sceneColourHook.Enable();
        dispatchHook.Enable();
        fogPlateHook.Enable();
        renderViewHook.Enable();
        renderHook.Enable();
    }

    /// <summary>Finds everything and installs the (pass-through) hooks; null and an error when anything is missing.</summary>
    public static CaptureViews? Create(out string error, int firstView = 0)
    {
        try
        {
            var sceneColour = SigScan.FindUnique(SigSceneColour);
            var dispatch = SigScan.FindUnique(SigCallbackDispatch);
            var fog = SigScan.FindUnique(SigFogPlate);
            var camera = SigScan.FindUnique(SigCreateCamera);
            var matrices = SigScan.FindUnique(SigSetMatrices);
            var maskSite = SigScan.FindUnique(SigMaskTable);
            var missing = (sceneColour == 0 ? " scene-colour getter" : "") + (dispatch == 0 ? " callback dispatcher" : "")
                          + (fog == 0 ? " fog-plate queue" : "") + (camera == 0 ? " CreateCamera" : "")
                          + (matrices == 0 ? " SetMatrices" : "") + (maskSite == 0 ? " mask table" : "");
            if (missing.Length > 0)
            {
                error = "game code not found (patched?):" + missing;
                return null;
            }
            var mask = (uint*)(maskSite + 13 + SigScan.ReadInt32(maskSite + 9));
            // the table as the game has it: 3 for the omni views, 2 for 0x14-0x17, 7 from 0x18
            if (!ModuleInfo.IsWritable((nint)mask, 0x20 * 4) || mask[0] != 3 || mask[0x14] != 2 || mask[0x18] != 7)
            {
                error = "mask table not as expected";
                return null;
            }
            error = "";
            return new CaptureViews(sceneColour, dispatch, fog, camera, matrices, mask, Math.Clamp(firstView, 0, MaxSlots - 1));
        }
        catch (Exception e)
        {
            error = $"hooks failed: {e.Message}";
            return null;
        }
    }

    private static byte* View(Manager* m, uint v) => (byte*)m + ViewBase + v * ViewStride;
    private static uint* ViewFlags(Manager* m, uint v) => (uint*)(View(m, v) + 0x8);
    private static uint* SubFlags(Manager* m, uint v, int s) => (uint*)(View(m, v) + SubViewBase + s * SubViewStride + 0x8);
    private static RenderCamera** SubCamera(Manager* m, uint v, int s) =>
        (RenderCamera**)(View(m, v) + SubViewBase + s * SubViewStride + 0x10);

    /// <summary>
    /// Creates <paramref name="count"/> cameras and G-buffers of <paramref name="resolution"/>² and enables their views.
    /// Null when started, else why not (nothing is left enabled then).
    /// </summary>
    public string? Start(int count, uint resolution, float near, float far)
    {
        if (active != 0)
            return "already started";
        if (count < 1 || firstView + count > MaxSlots)
            return $"{count} slots from view index {firstView}: only {MaxSlots} capture views exist";
        var m = Manager.Instance();
        if (m == null || m->MainCamera == null)
            return "no render manager";
        var main = (byte*)m->MainCamera;
        // layout checks on the main camera: the slot formula, the reference view fields and the projection fields
        if (*(nint*)((byte*)m + MainCameraSlot) != (nint)main || *(int*)(main + CamReferenceView) != 0x1E
            || *(int*)(main + CamReferenceSubView) != 12 || m->MainCamera->AspectRatio is < 0.3f or > 6f
            || m->MainCamera->FoV is < 0.2f or > 2.5f)
            return "render manager or camera layout not as expected";
        for (var i = 0; i < count; i++)
        {
            var v = ViewIds[firstView + i];
            if ((*ViewFlags(m, v) & 1) != 0 || *SubCamera(m, v, 12) != null || *SubCamera(m, v, 5) != null)
                return $"view 0x{v:X} is in use (another plugin?)";
        }
        size = resolution;
        var dims = stackalloc int[2];
        var one = stackalloc int[2];
        for (var i = 0; i < count; i++)
        {
            var s = &slots[i];
            *s = default;
            s->Camera = createCamera(m);
            if (s->Camera == null)
            {
                ReleaseSlots(i);
                return "CreateCamera failed";
            }
            var c = (byte*)s->Camera;
            s->Camera->FoV = MathF.PI / 2;
            s->Camera->AspectRatio = 1;
            s->Camera->NearPlane = near;
            s->Camera->FarPlane = far;
            s->Camera->FiniteFarPlane = true;
            s->Camera->StandardZ = false;   // reverse Z, as the G-buffer clear (depth 0) expects
            s->Camera->IsOrtho = false;
            *(c + CamJitter) = 0;           // no TAA/DLSS jitter (CharaView does the same)
            *(int*)(c + CamReferenceView) = (int)ViewIds[firstView + i];   // its own reference: no main-camera history
            *(int*)(c + CamReferenceSubView) = 12;
            dims[0] = dims[1] = (int)resolution;
            one[0] = one[1] = 1;
            for (var t = 0; t < Targets; t++)
                s->Gbuffer[t] = (long)KernelTexture.CreateTexture2D(dims, 1,
                    (TextureFormat)(t == 3 ? FormatRgba16F : FormatBgra8), (TextureFlags)FlagRenderTarget, 3);
            s->Depth = KernelTexture.CreateTexture2D(dims, 1, (TextureFormat)FormatD24S8, (TextureFlags)FlagDepth, 3);
            s->Dummy = KernelTexture.CreateTexture2D(one, 1, (TextureFormat)FormatBgra8, (TextureFlags)FlagRenderTarget, 3);
            var ok = s->Depth != null && s->Dummy != null;
            for (var t = 0; t < Targets; t++)
                ok &= s->Gbuffer[t] != 0;
            if (!ok)
            {
                ReleaseSlots(i + 1);
                return "could not create the capture targets";
            }
        }
        // enable: the category mask and the subview cameras first
        for (var i = 0; i < count; i++)
        {
            var v = ViewIds[firstView + i];
            var s = &slots[i];
            s->SavedMask = maskTable[v];
            s->SavedViewFlags = *ViewFlags(m, v);
            s->SavedSub12Flags = *SubFlags(m, v, 12);
            s->SavedSub5Flags = *SubFlags(m, v, 5);
            maskTable[v] = 1;
            *SubCamera(m, v, 12) = s->Camera;
            *SubFlags(m, v, 12) |= 3;
            *SubCamera(m, v, 5) = s->Camera;
            *SubFlags(m, v, 5) = (*SubFlags(m, v, 5) | 1) & ~2u;
            s->RecordedFrame = -1;
        }
        active = count;
        // views last: once View.Flags has bits 0 and 1, the next Manager::Render walks it
        for (var i = 0; i < count; i++)
            *ViewFlags(m, ViewIds[firstView + i]) |= 3;
        return null;
    }

    /// <summary>
    /// Points slot i's camera at <paramref name="faces"/>[i] for this frame and lets the game walk only those views;
    /// slots beyond the list are switched off (View.Flags bits 0 and 1), so an empty list captures nothing: no culling,
    /// recording or drawing for them. Main thread, before the game's render update; call once per frame.
    /// </summary>
    public void SetFaces(Vector3 centre, ReadOnlySpan<int> faces)
    {
        frame++;
        var m = Manager.Instance();
        for (var i = 0; i < active; i++)
        {
            var on = i < faces.Length;
            if (m != null)
            {
                var flags = ViewFlags(m, ViewIds[firstView + i]);
                *flags = on ? *flags | 3 : *flags & ~3u;
            }
            if (!on)
                continue;
            var s = &slots[i];
            var face = faces[i];
            FaceBasis(face, out var forward, out var up);
            // a right-handed camera looking down -Z: right × up = -forward
            var right = Vector3.Cross(forward, up);
            var view = new Matrix4x4(
                right.X, up.X, -forward.X, 0,
                right.Y, up.Y, -forward.Y, 0,
                right.Z, up.Z, -forward.Z, 0,
                -Vector3.Dot(centre, right), -Vector3.Dot(centre, up), Vector3.Dot(centre, forward), 1);
            setMatrices(s->Camera, &view);
            var p = (float*)&s->Camera->ProjectionMatrix2;
            s->Face = face;
            s->Centre = centre;
            s->Right = right;
            s->Up = up;
            s->Forward = forward;
            s->DepthTerms = new Vector4(p[10], p[14], p[11], p[15]);
        }
    }

    /// <summary>
    /// Points slot <paramref name="slot"/>'s camera orthographically along <paramref name="forward"/> from
    /// <paramref name="eye"/>, covering ±<paramref name="halfSize"/> around the eye's axis (used by Skylighting's
    /// TopDownCapture). Counts as this frame's aim like <see cref="SetFaces"/>: call one of the two once per frame.
    /// The projection is read back from the camera (ProjectionMatrix2), so the caller maps with what the game built.
    /// </summary>
    public void SetOrtho(int slot, Vector3 eye, Vector3 forward, Vector3 up, float halfSize)
    {
        frame++;
        if (slot < 0 || slot >= active)
            return;
        var s = &slots[slot];
        var c = (byte*)s->Camera;
        s->Camera->IsOrtho = true;
        *(float*)(c + CamOrthoHeight) = 2 * halfSize;   // Render::Camera +0x1FC: ortho height
        s->Camera->AspectRatio = 1;
        var right = Vector3.Normalize(Vector3.Cross(forward, up));
        up = Vector3.Cross(right, forward);
        var view = new Matrix4x4(
            right.X, up.X, -forward.X, 0,
            right.Y, up.Y, -forward.Y, 0,
            right.Z, up.Z, -forward.Z, 0,
            -Vector3.Dot(eye, right), -Vector3.Dot(eye, up), Vector3.Dot(eye, forward), 1);
        setMatrices(s->Camera, &view);
        var p = (float*)&s->Camera->ProjectionMatrix2;
        s->Face = -1;
        s->Centre = eye;
        s->Right = right;
        s->Up = up;
        s->Forward = forward;
        s->DepthTerms = new Vector4(p[10], p[14], p[11], p[15]);
    }

    /// <summary>
    /// Lets the game walk the started views this frame or not (View.Flags bits 0 and 1, as <see cref="Start"/> sets
    /// them), so a capture can be skipped on frames that need none without releasing anything (used by
    /// Skylighting's TopDownCapture).
    /// </summary>
    public void SetViewsEnabled(bool on)
    {
        var m = Manager.Instance();
        if (m == null)
            return;
        for (var i = 0; i < active; i++)
        {
            var flags = ViewFlags(m, ViewIds[firstView + i]);
            *flags = on ? *flags | 3 : *flags & ~3u;
        }
    }

    /// <summary>The D3D cube faces' forward axis and screen-up (the texel convention of EnvProbe/probe.hlsli).</summary>
    private static void FaceBasis(int face, out Vector3 forward, out Vector3 up)
    {
        (forward, up) = face switch
        {
            0 => (Vector3.UnitX, Vector3.UnitY),
            1 => (-Vector3.UnitX, Vector3.UnitY),
            2 => (Vector3.UnitY, -Vector3.UnitZ),
            3 => (-Vector3.UnitY, Vector3.UnitZ),
            4 => (Vector3.UnitZ, Vector3.UnitY),
            _ => (-Vector3.UnitZ, Vector3.UnitY),
        };
    }

    /// <summary>
    /// Disables the views and gives the game back what it had. The cameras and targets are only released by
    /// <see cref="Release"/>, later: commands already recorded may still reference them.
    /// </summary>
    public void Stop()
    {
        var m = Manager.Instance();
        for (var i = 0; i < active; i++)
        {
            var v = ViewIds[firstView + i];
            var s = &slots[i];
            if (m != null)
            {
                *ViewFlags(m, v) = s->SavedViewFlags;
                *SubFlags(m, v, 12) = s->SavedSub12Flags;
                *SubFlags(m, v, 5) = s->SavedSub5Flags;
                if (*SubCamera(m, v, 12) == s->Camera)
                    *SubCamera(m, v, 12) = null;
                if (*SubCamera(m, v, 5) == s->Camera)
                    *SubCamera(m, v, 5) = null;
            }
            maskTable[v] = s->SavedMask;
        }
        retiredCount = active;
        active = 0;
    }

    /// <summary>Releases what <see cref="Stop"/> left (call once the recorded commands have run: about 500 ms).</summary>
    public void Release() => ReleaseSlots(retiredCount);

    private void ReleaseSlots(int count)
    {
        for (var i = 0; i < count; i++)
        {
            var s = &slots[i];
            for (var t = 0; t < Targets; t++)
                if (s->Gbuffer[t] != 0)
                    ((KernelTexture*)s->Gbuffer[t])->DecRef();
            if (s->Depth != null)
                s->Depth->DecRef();
            if (s->Dummy != null)
                s->Dummy->DecRef();
            if (s->Camera != null)
                s->Camera->DecRef();
            *s = default;
        }
        retiredCount = 0;
    }

    private int SlotOf(uint view)
    {
        for (var i = 0; i < active; i++)
            if (ViewIds[firstView + i] == view)
                return i;
        return -1;
    }

    private static int CurrentView()
    {
        var tls = ThreadLocals.ThreadLocalInstance();
        return tls == null || !tls->IsInitialized || tls->GraphicsKernelContext == null
            ? -1 : tls->GraphicsKernelContext->ViewIndex;
    }

    // ---- detours (recording threads) ----
    // Each one passes through to the original exactly once whatever happens in its own code: an exception there is
    // caught and logged (one escaping a detour unwinds through the game's native frames and ends the process).

    // the hook in field h, waiting out the moment inside HookFromAddress in which the detour is live but h unassigned
    private static Hook<T> Await<T>(ref Hook<T>? h) where T : Delegate
    {
        var spin = new SpinWait();
        Hook<T>? hook;
        while ((hook = Volatile.Read(ref h)) == null)
            spin.SpinOnce();
        return hook;
    }

    private void Fault(string detour, Exception e)
    {
        if (Interlocked.Exchange(ref loggedFault, 1) == 0)
            Plugin.Log.Error($"capture views: {detour} failed, passing through: {e}");
    }

    // Guard 1: RT0 of the capture view, so RendererUtility::RenderView sizes g_CommonParameter to it
    private nint SceneColourDetour(nint a1, byte a2)
    {
        try
        {
            if (!disposed && active > 0)
            {
                var view = CurrentView();
                var slot = view < 0 ? -1 : SlotOf((uint)view);
                if (slot >= 0)
                    return (nint)slots[slot].Gbuffer[0];
            }
        }
        catch (Exception e)
        {
            Fault(nameof(SceneColourDetour), e);
        }
        return Await(ref sceneColourHook).Original(a1, a2);
    }

    // Guard 6: the LOD distance origin of a capture view (its SubView[12] camera's position) → the main camera's
    private nint DispatchDetour(nint cm, nint slot, float* origin, nint a4)
    {
        try
        {
            if (!disposed && active > 0 && origin != null)
            {
                for (var i = 0; i < active; i++)
                {
                    if (origin != (float*)((byte*)slots[i].Camera + CamOrigin))
                        continue;
                    var m = Manager.Instance();
                    var main = m == null ? null : *(byte**)((byte*)m + MainCameraSlot);
                    if (main != null)
                        origin = (float*)(main + CamOrigin);
                    break;
                }
            }
        }
        catch (Exception e)
        {
            Fault(nameof(DispatchDetour), e);
        }
        return Await(ref dispatchHook).Original(cm, slot, origin, a4);
    }

    // Guard 7: fog plates are only consumed by full views; queued from a capture view they would be drawn twice
    private nint FogPlateDetour(nint a1, nint a2, nint a3, nint a4)
    {
        try
        {
            if (!disposed && active > 0)
            {
                var view = CurrentView();
                if (view >= 0 && SlotOf((uint)view) >= 0)
                    return 0;
            }
        }
        catch (Exception e)
        {
            Fault(nameof(FogPlateDetour), e);
        }
        return Await(ref fogPlateHook).Original(a1, a2, a3, a4);
    }

    private void RenderDetour(Manager* manager)
    {
        var start = Stopwatch.GetTimestamp();
        captureAccum = 0;
        Await(ref renderHook).Original(manager);
        try
        {
            var ms = (Stopwatch.GetTimestamp() - start) * 1000.0 / Stopwatch.Frequency;
            LastRenderMs = ms;
            RenderMs = RenderMs == 0 ? ms : RenderMs * 0.95 + ms * 0.05;
            CaptureRecordMs = CaptureRecordMs * 0.95 + captureAccum * 0.05;
        }
        catch (Exception e)
        {
            Fault(nameof(RenderDetour), e);
        }
    }

    // nothing binds targets for these views, so record our own at the view's lowest keys
    private void RenderViewDetour(Manager* manager, byte enabled, uint view)
    {
        var slot = -1;
        try
        {
            slot = !disposed && active > 0 ? SlotOf(view) : -1;
        }
        catch (Exception e)
        {
            Fault(nameof(RenderViewDetour), e);
        }
        if (slot < 0)
        {
            Await(ref renderViewHook).Original(manager, enabled, view);
            return;
        }
        var start = Stopwatch.GetTimestamp();
        Await(ref renderViewHook).Original(manager, enabled, view);
        try
        {
            RecordView(view, slot);
        }
        catch (Exception e)
        {
            Fault(nameof(RenderViewDetour), e);
        }
        captureAccum += (Stopwatch.GetTimestamp() - start) * 1000.0 / Stopwatch.Frequency;
    }

    // RenderViewDetour's own commands for a capture view, after the game's (the context's view and key restored
    // whatever happens)
    private void RecordView(uint view, int slot)
    {
        var tls = ThreadLocals.ThreadLocalInstance();
        var ctx = tls == null || !tls->IsInitialized ? null : tls->GraphicsKernelContext;
        if (ctx != null && *((byte*)ctx + 0x2F70) == 0)   // CharaView's subview lock: never record under it
        {
            var oldView = ctx->ViewIndex;
            var oldKey = ctx->SortKey;
            try
            {
                ctx->ViewIndex = (int)view;
                var s = &slots[slot];
                var dummy = s->Dummy;
                // a sink below subview C (nothing should draw there; it keeps strays out of the omni-shadow atlas) and
                // for the roof pass at 5/1/… (guard 5)
                ctx->SortKey = 0x00000000;
                ctx->SetRenderTargets(1, &dummy, null, 0, 0, 0, 0);
                ctx->SortKey = 0x50000000;
                ctx->SetRenderTargets(1, &dummy, null, 0, 0, 0, 0);
                // C/0/0 (stage 0 of subview C is unused): the G-buffer + depth, cleared (reverse Z: depth 0)
                ctx->SortKey = 0xC0000000;
                var rts = stackalloc KernelTexture*[Targets];
                for (var t = 0; t < Targets; t++)
                    rts[t] = (KernelTexture*)s->Gbuffer[t];
                ctx->SetRenderTargets(Targets, rts, s->Depth, 0, 0, 0, 0);
                var clear = (byte*)ctx->AllocateCommand(0x38);
                if (clear != null)
                {
                    NativeMemory.Clear(clear, 0x38);
                    *(uint*)clear = 4;          // type 4: clear
                    *(uint*)(clear + 4) = 7;    // colour, depth, stencil
                    *(float*)(clear + 0x18) = 0;
                    *(clear + 0x1D) = 0xFF;     // with +0x20 null: a native full clear
                    ctx->PushBackCommand(clear);
                }
                s->RecordedFrame = frame;
            }
            finally
            {
                ctx->SortKey = oldKey;
                ctx->ViewIndex = oldView;
            }
        }
    }

    public void Dispose()
    {
        // the views are off (Stop) and released by the owner before this; the hooks are pass-through by then, and the
        // detours stop reading any state of ours from here on
        disposed = true;
        sceneColourHook?.Dispose();
        dispatchHook?.Dispose();
        fogPlateHook?.Dispose();
        renderViewHook?.Dispose();
        renderHook?.Dispose();
        NativeMemory.Free(slots);
    }
}
