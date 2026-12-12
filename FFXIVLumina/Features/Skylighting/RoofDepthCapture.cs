using System;
using System.Numerics;
using System.Runtime.InteropServices;
using Dalamud.Hooking;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVClientStructs.FFXIV.Client.Graphics.Render;
using FFXIVLumina.Core;
using FFXIVLumina.Features.EnvProbe;
using FFXIVLumina.Native;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;
using RenderCamera = FFXIVClientStructs.FFXIV.Client.Graphics.Render.Camera;

namespace FFXIVLumina.Features.Skylighting;

internal sealed unsafe class RoofDepthCapture : IDisposable
{
    private const uint MaskKey = 0x51000000;
    private const uint DepthKey = MaskKey + 1;
    private const uint RoofEnd = 0x52000000;
    private const int Size = 256;
    private const uint DepthStateMask = 0x1F;
    private const uint WriteLessEqual = 0x0F, WriteGreaterEqual = 0x1B;
    private delegate void SetDepthStencilState(nint context, uint depthState, ulong stencilState);
    private Hook<SetDepthStencilState>? depthStateHook;
    private KernelTexture* depth;
    private bool triedHook;
    private volatile bool reverse;

    public int DrawCount { get; private set; }
    public bool Attached { get; private set; }
    public uint Flags { get; private set; }

    public bool Enable()
    {
        if (!triedHook)
        {
            triedHook = true;
            var address = SigScan.FindUnique(KernelOffsets.Signatures.SetDepthStencilState);
            if (address != 0)
            {
                depthStateHook = Plugin.Interop.HookFromAddress<SetDepthStencilState>(address, SetDepthState);
                depthStateHook.Enable();
            }
        }
        return depthStateHook != null;
    }

    private void SetDepthState(nint context, uint depthState, ulong stencilState)
    {
        if (depth != null && ((ImmediateContext*)context)->CurrentDepthStencilBuffer == depth)
        {
            bool nativeReverse = *(byte*)(context + KernelOffsets.IcReverseDepth) != 0;
            depthState = (depthState & ~DepthStateMask) | (nativeReverse == reverse ? WriteLessEqual : WriteGreaterEqual);
        }
        depthStateHook!.OriginalDisposeSafe(context, depthState, stencilState);
    }

    public nint Record(nint context, FrameTargets targets, out Matrix4x4 viewProjection, out bool reverseZ)
    {
        viewProjection = default;
        reverseZ = false;
        Attached = false;
        DrawCount = 0;
        var manager = Manager.Instance();
        if (manager == null || depthStateHook == null)
            return 0;
        ref var roof = ref manager->Views[KernelOffsets.MainView].SubViews[KernelOffsets.Views.Roof];
        Flags = roof.Flags;
        var camera = roof.Camera;
        var mask = targets.RoofMask;
        if (camera == null || !camera->IsOrtho || mask == null
            || mask->AllocatedWidth != Size || mask->AllocatedHeight != Size)
            return 0;

        if (CommandLists.Range(KernelOffsets.MainView, MaskKey, RoofEnd, out var list, out var first, out var end))
        {
            for (int i = first; i < end; i++)
            {
                var command = CommandLists.Command(list, i);
                if (command != 0 && CommandLists.DrawState(command) != null)
                    DrawCount++;
            }
        }

        if (depth == null)
        {
            var dimensions = stackalloc int[2] { Size, Size };
            depth = KernelTexture.CreateTexture2D(dimensions, 1, TextureFormat.D24_UNORM_S8_UINT_3,
                TextureFlags.TextureDepthStencil | TextureFlags.UserManaged, 3);
        }
        var held = GameTextures.Hold(depth);   // the caller's callback reads its view
        var srv = held == null ? 0 : (nint)held->D3D11ShaderResourceView;
        if (srv == 0)
            return 0;
        var ctx = (Context*)context;
        reverseZ = !camera->StandardZ;
        reverse = reverseZ;
        viewProjection = *(Matrix4x4*)&camera->ViewMatrix * *(Matrix4x4*)&camera->ProjectionMatrix2;

        // The game clears the colour mask at MaskKey. Attach depth before the roof draws.
        var clear = (float*)ctx->AllocateCommand(sizeof(float));
        var callback = (RenderCommandCallback*)ctx->AllocateCommand((ulong)sizeof(RenderCommandCallback));
        if (clear == null || callback == null)
            return 0;
        *clear = reverseZ ? 0f : 1f;
        ctx->SortKey = DepthKey;
        var maskTexture = HeldTexture.Identity(mask);
        ctx->SetRenderTargets(1, &maskTexture, depth, 0, 0, 0, 0);
        RenderHook.PushCallback(ctx, DepthKey + 1, callback, &ClearDepth, clear, resetState: false);
        Attached = true;
        return srv;
    }

    [UnmanagedCallersOnly]
    private static void ClearDepth(void* argument)
    {
        var context = RenderHook.D3DContext();
        if (context == 0)
            return;
        var table = *(void***)context;
        nint view = 0;
        ((delegate* unmanaged<nint, uint, nint*, nint*, void>)table[89])(context, 0, null, &view);
        if (view == 0)
            return;
        ((delegate* unmanaged<nint, nint, uint, float, byte, void>)table[53])(context, view, 1, *(float*)argument, 0);
        D3DCompiler.Release(view);
    }

    public void Dispose()
    {
        depthStateHook?.Dispose();
        if (depth != null)
            depth->DecRef();
        depth = null;
    }
}
