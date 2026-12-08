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
using CameraLayout = FFXIVLumina.Native.KernelOffsets.Camera;
using TextureLayout = FFXIVLumina.Native.KernelOffsets.Texture;
using ViewLayout = FFXIVLumina.Native.KernelOffsets.Views;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;
using RenderCamera = FFXIVClientStructs.FFXIV.Client.Graphics.Render.Camera;

namespace FFXIVLumina.Features.EnvProbe;

/// <summary>
/// Renders scenery into separate targets for environment and depth captures.
/// The game runs scenery callbacks for every visible view. The fog and light-shaft
/// callbacks share draw queues with the main view, so capture views skip those submissions.
/// </summary>
internal sealed unsafe class CaptureViews : IDisposable
{
    private const uint CaptureFlags = ViewLayout.Enabled | ViewLayout.IncludeInCulling;

    private delegate nint SceneColourDelegate(nint a1, byte a2);
    private delegate nint DispatchDelegate(nint cm, nint slot, float* origin, nint a4);
    private delegate nint FogPlateDelegate(nint a1, nint a2, nint a3, nint a4);
    private delegate void LightShaftSubmitDelegate(nint shaft, uint visibility, float opacity, byte flags, nint transform);
    private delegate void RenderViewDelegate(Manager* manager, byte enabled, uint view);
    private delegate void RenderDelegate(Manager* manager);

    public struct Slot
    {
        public RenderCamera* Camera;
        public KernelTexture* Dummy, Depth;
        public fixed long Gbuffer[ViewLayout.GBufferTargets];   // KernelTexture*
        public uint SavedViewFlags, SavedSceneryFlags, SavedRoofFlags, SavedMask;
        public long RecordedFrame;
        // what this slot captures this frame
        public int Face;
        public Vector3 Centre, Right, Up, Forward;
        public Vector4 DepthTerms;   // P33, P43, P34, P44 of the camera's projection (row vectors)
    }

    private Hook<SceneColourDelegate>? sceneColourHook;
    private Hook<DispatchDelegate>? dispatchHook;
    private Hook<RenderViewDelegate>? renderViewHook;
    private Hook<RenderDelegate>? renderHook;
    // Both capture services share the submission hooks and publish their view ownership to the render workers.
    private static Hook<FogPlateDelegate>? fogPlateHook;
    private static Hook<LightShaftSubmitDelegate>? lightShaftHook;
    private static uint ownedCaptureViews;
    private static int submissionUsers, submissionFault;
    private bool hasSubmissionHooks;
    private uint ownedViews;
    private volatile bool disposed;   // set first in Dispose: the detours only pass through from then on
    private int loggedFault;          // a detour's exception is logged once
    private readonly delegate* unmanaged<Manager*, RenderCamera*> createCamera;
    private readonly delegate* unmanaged<RenderCamera*, Matrix4x4*, void> setMatrices;
    private readonly uint* maskTable;

    private readonly Slot* slots;
    private readonly int firstView;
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
    public bool RenderMainRoof { get; set; }
    public uint Size => size;
    public long Frame => frame;
    public Slot* Slots => slots;

    private CaptureViews(nint sceneColour, nint dispatch, nint fogPlate, nint lightShaft, nint camera, nint matrices, uint* mask,
                         int firstView)
    {
        this.firstView = firstView;
        createCamera = (delegate* unmanaged<Manager*, RenderCamera*>)camera;
        setMatrices = (delegate* unmanaged<RenderCamera*, Matrix4x4*, void>)matrices;
        maskTable = mask;
        slots = (Slot*)NativeMemory.AllocZeroed((nuint)(sizeof(Slot) * ViewLayout.CaptureCount));
        try
        {
            var interop = Plugin.Interop;
            sceneColourHook = interop.HookFromAddress<SceneColourDelegate>(sceneColour, SceneColourDetour);
            dispatchHook = interop.HookFromAddress<DispatchDelegate>(dispatch, DispatchDetour);
            renderViewHook = interop.HookFromAddress<RenderViewDelegate>(
                (nint)Manager.MemberFunctionPointers.RenderView, RenderViewDetour);
            renderHook = interop.HookFromAddress<RenderDelegate>((nint)Manager.MemberFunctionPointers.Render, RenderDetour);
            AcquireSubmissionHooks(fogPlate, lightShaft);
            hasSubmissionHooks = true;
            sceneColourHook.Enable();
            dispatchHook.Enable();
            renderViewHook.Enable();
            renderHook.Enable();
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Installs capture hooks after checking the renderer layout.</summary>
    public static CaptureViews? Create(out string error, int firstView = 0)
    {
        try
        {
            var sceneColour = SigScan.FindUnique(KernelOffsets.Signatures.CaptureSceneColor);
            var dispatch = SigScan.FindUnique(KernelOffsets.Signatures.CaptureCallbackDispatch);
            var fog = SigScan.FindUnique(KernelOffsets.Signatures.SubmitFogPlate);
            var lightShaft = SigScan.FindUnique(KernelOffsets.Signatures.SubmitLightShaft);
            var camera = SigScan.FindUnique(KernelOffsets.Signatures.CreateCamera);
            var matrices = SigScan.FindUnique(KernelOffsets.Signatures.SetCameraMatrices);
            var maskSite = SigScan.FindUnique(KernelOffsets.Signatures.ViewMaskTable);
            var missing = (sceneColour == 0 ? " scene-colour getter" : "") + (dispatch == 0 ? " callback dispatcher" : "")
                          + (fog == 0 ? " fog-plate queue" : "") + (lightShaft == 0 ? " light-shaft submission" : "")
                          + (camera == 0 ? " CreateCamera" : "")
                          + (matrices == 0 ? " SetMatrices" : "") + (maskSite == 0 ? " mask table" : "");
            if (missing.Length > 0)
            {
                error = "game code not found (patched?):" + missing;
                return null;
            }
            var mask = (uint*)(maskSite + KernelOffsets.Signatures.ViewMaskInstructionEnd
                               + SigScan.ReadInt32(maskSite + KernelOffsets.Signatures.ViewMaskDisplacement));
            // the table as the game has it: 3 for the omni views, 2 for 0x14-0x17, 7 from 0x18
            if (!ModuleInfo.IsWritable((nint)mask, ViewLayout.MaskTableLength * sizeof(uint))
                || mask[0] != 3 || mask[0x14] != 2 || mask[KernelOffsets.MainView] != ViewLayout.DefaultCaptureMask)
            {
                error = "mask table not as expected";
                return null;
            }
            error = "";
            return new CaptureViews(sceneColour, dispatch, fog, lightShaft, camera, matrices, mask, Math.Clamp(firstView, 0, ViewLayout.CaptureCount - 1));
        }
        catch (Exception e)
        {
            error = $"hooks failed: {e.Message}";
            return null;
        }
    }

    private static byte* View(Manager* m, uint v) => (byte*)m + ViewLayout.First + v * ViewLayout.Stride;
    private static uint* ViewFlags(Manager* m, uint v) => (uint*)(View(m, v) + ViewLayout.Flags);
    private static uint* SubFlags(Manager* m, uint v, int s) => (uint*)(View(m, v) + ViewLayout.FirstSubView + s * ViewLayout.SubViewStride + ViewLayout.SubViewFlags);
    private static RenderCamera** SubCamera(Manager* m, uint v, int s) =>
        (RenderCamera**)(View(m, v) + ViewLayout.FirstSubView + s * ViewLayout.SubViewStride + ViewLayout.SubViewCamera);

    /// <summary>Creates the capture cameras and targets, then enables their views.</summary>
    public string? Start(int count, uint resolution, float near, float far)
    {
        if (disposed || !hasSubmissionHooks)
            return "capture hooks unavailable";
        if (active != 0 || retiredCount != 0)
            return "previous capture views are still allocated";
        if (count < 1 || count > ViewLayout.CaptureCount - firstView)
            return $"{count} slots from view index {firstView}: only {ViewLayout.CaptureCount} capture views exist";
        if (resolution == 0 || resolution > int.MaxValue)
            return "invalid capture resolution";
        var m = Manager.Instance();
        if (m == null || m->MainCamera == null)
            return "no render manager";
        var main = (byte*)m->MainCamera;
        if (!ModuleInfo.IsWritable((nint)View(m, KernelOffsets.MainView), ViewLayout.Stride)
            || !ModuleInfo.IsWritable((nint)main, CameraLayout.Jitter + sizeof(byte))
            || *SubCamera(m, KernelOffsets.MainView, ViewLayout.Scenery) != m->MainCamera
            || *(nint*)((byte*)m + ViewLayout.MainCamera) != (nint)main
            || *(int*)(main + CameraLayout.ReferenceView) != KernelOffsets.MainView
            || *(int*)(main + CameraLayout.ReferenceSubView) != ViewLayout.Scenery
            || m->MainCamera->AspectRatio is < 0.3f or > 6f
            || m->MainCamera->FoV is < 0.2f or > 2.5f)
            return "render manager or camera layout not as expected";
        uint requestedViews = 0;
        for (var i = 0; i < count; i++)
        {
            var v = ViewLayout.CaptureIds[firstView + i];
            if (!ModuleInfo.IsWritable((nint)View(m, v), ViewLayout.Stride))
                return $"view 0x{v:X} layout not available";
            uint bit = 1u << (int)v;
            if ((Volatile.Read(ref ownedCaptureViews) & bit) != 0
                || (*ViewFlags(m, v) & ViewLayout.Enabled) != 0
                || *SubCamera(m, v, ViewLayout.Scenery) != null || *SubCamera(m, v, ViewLayout.Roof) != null)
                return $"view 0x{v:X} is in use";
            if (maskTable[v] != ViewLayout.DefaultCaptureMask)
                return $"view 0x{v:X} has an unexpected culling mask";
            requestedViews |= bit;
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
            *(c + CameraLayout.Jitter) = 0;           // no TAA/DLSS jitter (CharaView does the same)
            *(int*)(c + CameraLayout.ReferenceView) = (int)ViewLayout.CaptureIds[firstView + i];   // its own reference: no main-camera history
            *(int*)(c + CameraLayout.ReferenceSubView) = ViewLayout.Scenery;
            dims[0] = dims[1] = (int)resolution;
            one[0] = one[1] = 1;
            for (var t = 0; t < ViewLayout.GBufferTargets; t++)
                s->Gbuffer[t] = (long)KernelTexture.CreateTexture2D(dims, 1,
                    (TextureFormat)(t == 3 ? TextureLayout.Rgba16Float : TextureLayout.Bgra8), (TextureFlags)TextureLayout.ColorTargetFlags, 3);
            s->Depth = KernelTexture.CreateTexture2D(dims, 1, (TextureFormat)TextureLayout.D24S8, (TextureFlags)TextureLayout.DepthTargetFlags, 3);
            s->Dummy = KernelTexture.CreateTexture2D(one, 1, (TextureFormat)TextureLayout.Bgra8, (TextureFlags)TextureLayout.ColorTargetFlags, 3);
            var ok = s->Depth != null && s->Dummy != null;
            for (var t = 0; t < ViewLayout.GBufferTargets; t++)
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
            var v = ViewLayout.CaptureIds[firstView + i];
            var s = &slots[i];
            s->SavedMask = maskTable[v];
            s->SavedViewFlags = *ViewFlags(m, v);
            s->SavedSceneryFlags = *SubFlags(m, v, ViewLayout.Scenery);
            s->SavedRoofFlags = *SubFlags(m, v, ViewLayout.Roof);
            maskTable[v] = ViewLayout.StaticObjects;
            *SubCamera(m, v, ViewLayout.Scenery) = s->Camera;
            *SubFlags(m, v, ViewLayout.Scenery) |= CaptureFlags;
            *SubCamera(m, v, ViewLayout.Roof) = s->Camera;
            *SubFlags(m, v, ViewLayout.Roof) = (*SubFlags(m, v, ViewLayout.Roof) | ViewLayout.Enabled) & ~ViewLayout.IncludeInCulling;
            s->RecordedFrame = -1;
        }
        ownedViews = requestedViews;
        Volatile.Write(ref ownedCaptureViews, ownedCaptureViews | ownedViews);
        active = count;
        // views last: once View.Flags has bits 0 and 1, the next Manager::Render walks it
        for (var i = 0; i < count; i++)
            *ViewFlags(m, ViewLayout.CaptureIds[firstView + i]) |= CaptureFlags;
        return null;
    }

    /// <summary>Aims and enables one view per cube face in the list for this frame.</summary>
    public void SetFaces(Vector3 centre, ReadOnlySpan<int> faces)
    {
        frame++;
        var m = Manager.Instance();
        for (var i = 0; i < active; i++)
        {
            var on = i < faces.Length;
            if (m != null)
            {
                var flags = ViewFlags(m, ViewLayout.CaptureIds[firstView + i]);
                *flags = on ? *flags | CaptureFlags : *flags & ~CaptureFlags;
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

    /// <summary>Aims the orthographic capture and stores the projection built by the game.</summary>
    public void SetOrtho(int slot, Vector3 eye, Vector3 forward, Vector3 up, float halfSize, bool snapToTexels = false)
    {
        frame++;
        if (slot < 0 || slot >= active)
            return;
        var s = &slots[slot];
        var c = (byte*)s->Camera;
        s->Camera->IsOrtho = true;
        *(float*)(c + CameraLayout.OrthoHeight) = 2 * halfSize;
        s->Camera->AspectRatio = 1;
        var right = Vector3.Normalize(Vector3.Cross(forward, up));
        up = Vector3.Cross(right, forward);
        if (snapToTexels)
        {
            float texel = 2 * halfSize / size;
            float x = Vector3.Dot(eye, right), y = Vector3.Dot(eye, up);
            eye += (texel * MathF.Round(x / texel) - x) * right
                 + (texel * MathF.Round(y / texel) - y) * up;
        }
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

    /// <summary>Toggles capture views while keeping their cameras and targets allocated.</summary>
    public void SetViewsEnabled(bool on)
    {
        var m = Manager.Instance();
        if (m == null)
            return;
        for (var i = 0; i < active; i++)
        {
            var flags = ViewFlags(m, ViewLayout.CaptureIds[firstView + i]);
            *flags = on ? *flags | CaptureFlags : *flags & ~CaptureFlags;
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

    /// <summary>Restores the game's view settings. Queued draws can still reference the cameras and targets.</summary>
    public void Stop()
    {
        if (active == 0)
            return;
        var m = Manager.Instance();
        for (var i = 0; i < active; i++)
        {
            var v = ViewLayout.CaptureIds[firstView + i];
            var s = &slots[i];
            if (m != null)
            {
                *ViewFlags(m, v) = s->SavedViewFlags;
                *SubFlags(m, v, ViewLayout.Scenery) = s->SavedSceneryFlags;
                *SubFlags(m, v, ViewLayout.Roof) = s->SavedRoofFlags;
                if (*SubCamera(m, v, ViewLayout.Scenery) == s->Camera)
                    *SubCamera(m, v, ViewLayout.Scenery) = null;
                if (*SubCamera(m, v, ViewLayout.Roof) == s->Camera)
                    *SubCamera(m, v, ViewLayout.Roof) = null;
            }
            maskTable[v] = s->SavedMask;
        }
        retiredCount = active;
        active = 0;
        Volatile.Write(ref ownedCaptureViews, ownedCaptureViews & ~ownedViews);
        ownedViews = 0;
    }

    /// <summary>Releases what <see cref="Stop"/> left (call once the recorded commands have run: about 500 ms).</summary>
    public void Release() => ReleaseSlots(retiredCount);

    private void ReleaseSlots(int count)
    {
        for (var i = 0; i < count; i++)
        {
            var s = &slots[i];
            for (var t = 0; t < ViewLayout.GBufferTargets; t++)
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
            if (ViewLayout.CaptureIds[firstView + i] == view)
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
    private void Fault(string detour, Exception e)
    {
        if (Interlocked.Exchange(ref loggedFault, 1) == 0)
            Plugin.Log.Error($"capture views: {detour} failed, passing through: {e}");
    }

    // The game reads the scene target size when it sets up the view.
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
        return sceneColourHook!.OriginalDisposeSafe(a1, a2);
    }

    // Use the main camera's position for scenery LOD in captures.
    private nint DispatchDetour(nint cm, nint slot, float* origin, nint a4)
    {
        try
        {
            if (!disposed && active > 0 && origin != null)
            {
                for (var i = 0; i < active; i++)
                {
                    if (origin != (float*)((byte*)slots[i].Camera + CameraLayout.Origin))
                        continue;
                    var m = Manager.Instance();
                    var main = m == null ? null : *(byte**)((byte*)m + ViewLayout.MainCamera);
                    if (main != null)
                        origin = (float*)(main + CameraLayout.Origin);
                    break;
                }
            }
        }
        catch (Exception e)
        {
            Fault(nameof(DispatchDetour), e);
        }
        return dispatchHook!.OriginalDisposeSafe(cm, slot, origin, a4);
    }

    private static void AcquireSubmissionHooks(nint fogPlate, nint lightShaft)
    {
        if (submissionUsers == 0)
        {
            Hook<FogPlateDelegate>? fog = null;
            Hook<LightShaftSubmitDelegate>? shaft = null;
            try
            {
                var interop = Plugin.Interop;
                fog = interop.HookFromAddress<FogPlateDelegate>(fogPlate, FogPlateDetour);
                shaft = interop.HookFromAddress<LightShaftSubmitDelegate>(lightShaft, LightShaftSubmitDetour);
                fogPlateHook = fog;
                lightShaftHook = shaft;
                fog.Enable();
                shaft.Enable();
                submissionFault = 0;
            }
            catch
            {
                fog?.Dispose();
                shaft?.Dispose();
                throw;
            }
        }
        submissionUsers++;
    }

    private static void UninstallSubmissionHooks()
    {
        fogPlateHook?.Dispose();
        lightShaftHook?.Dispose();
    }

    private static nint FogPlateDetour(nint a1, nint a2, nint a3, nint a4) =>
        SkipWorldSubmission() ? 0 : fogPlateHook!.OriginalDisposeSafe(a1, a2, a3, a4);

    // Skip before the game writes camera-dependent constants or queues the shaft.
    private static void LightShaftSubmitDetour(nint shaft, uint visibility, float opacity, byte flags, nint transform)
    {
        if (!SkipWorldSubmission())
            lightShaftHook!.OriginalDisposeSafe(shaft, visibility, opacity, flags, transform);
    }

    // Apply this check at submission time for effects that use a shared queue.
    private static bool SkipWorldSubmission()
    {
        uint views = Volatile.Read(ref ownedCaptureViews);
        if (views == 0)
            return false;
        try
        {
            int view = CurrentView();
            return (uint)view < ViewLayout.MaskTableLength && (views & (1u << view)) != 0;
        }
        catch (Exception e)
        {
            if (Interlocked.Exchange(ref submissionFault, 1) == 0)
                Plugin.Log.Error($"capture views: could not identify the view for a world effect: {e}");
            return false;
        }
    }

    private void RenderDetour(Manager* manager)
    {
        var start = Stopwatch.GetTimestamp();
        captureAccum = 0;
        var roofFlags = (uint*)((byte*)manager + ViewLayout.MainRoofFlags);
        var savedRoofFlags = *roofFlags;
        var renderRoof = RenderMainRoof;
        if (renderRoof)
            *roofFlags = savedRoofFlags | ViewLayout.Enabled | ViewLayout.IncludeInCulling;
        try
        {
            renderHook!.OriginalDisposeSafe(manager);
        }
        finally
        {
            if (renderRoof)
                *roofFlags = savedRoofFlags;
        }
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

    // Bind capture targets before the game's draw commands run.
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
            renderViewHook!.OriginalDisposeSafe(manager, enabled, view);
            return;
        }
        var start = Stopwatch.GetTimestamp();
        renderViewHook!.OriginalDisposeSafe(manager, enabled, view);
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

    private void RecordView(uint view, int slot)
    {
        var tls = ThreadLocals.ThreadLocalInstance();
        var ctx = tls == null || !tls->IsInitialized ? null : tls->GraphicsKernelContext;
        if (ctx != null && *((byte*)ctx + ViewLayout.ContextSubViewLock) == 0)   // CharaView's subview lock: never record under it
        {
            var oldView = ctx->ViewIndex;
            var oldKey = ctx->SortKey;
            try
            {
                ctx->ViewIndex = (int)view;
                var s = &slots[slot];
                var dummy = s->Dummy;
                // Route stray shadow and roof draws to a 1×1 target.
                ctx->SortKey = 0x00000000;
                ctx->SetRenderTargets(1, &dummy, null, 0, 0, 0, 0);
                ctx->SortKey = 0x50000000;
                ctx->SetRenderTargets(1, &dummy, null, 0, 0, 0, 0);
                // Bind and clear the capture targets before the scenery passes.
                ctx->SortKey = 0xC0000000;
                var rts = stackalloc KernelTexture*[ViewLayout.GBufferTargets];
                for (var t = 0; t < ViewLayout.GBufferTargets; t++)
                    rts[t] = (KernelTexture*)s->Gbuffer[t];
                ctx->SetRenderTargets(ViewLayout.GBufferTargets, rts, s->Depth, 0, 0, 0, 0);
                var clear = (byte*)ctx->AllocateCommand(KernelOffsets.ClearCommand.Size);
                if (clear != null)
                {
                    NativeMemory.Clear(clear, KernelOffsets.ClearCommand.Size);
                    *(RenderCommandType*)clear = RenderCommandType.Clear;
                    *(uint*)(clear + KernelOffsets.ClearCommand.Flags) = KernelOffsets.ClearCommand.AllBuffers;
                    *(float*)(clear + KernelOffsets.ClearCommand.Depth) = 0;
                    *(clear + KernelOffsets.ClearCommand.StencilMask) = byte.MaxValue;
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
        if (disposed)
            return;
        // The owner stops the views and drains queued draws before disposing the hooks.
        disposed = true;
        sceneColourHook?.Dispose();
        dispatchHook?.Dispose();
        renderViewHook?.Dispose();
        renderHook?.Dispose();
        if (hasSubmissionHooks && --submissionUsers == 0)
            UninstallSubmissionHooks();
        NativeMemory.Free(slots);
    }
}
