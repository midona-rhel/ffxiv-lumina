using System;
using System.Runtime.InteropServices;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVLumina.Native;
using KernelTexture = FFXIVClientStructs.FFXIV.Client.Graphics.Kernel.Texture;

namespace FFXIVLumina.Core;

/// <summary>
/// A game texture as it was when Lumina recorded work that uses it. Render-thread callbacks read this, never a
/// Kernel::Texture. The member names match Kernel::Texture's.
/// </summary>
/// <remarks>
/// The game frees and remakes its render targets when the render size changes (resolution, DLSS, Lumina's own switch),
/// and a callback recorded on the main thread runs on the render thread a frame later. Lumina holds a reference on
/// each off-screen D3D object through callback retirement. For the swap chain, D3D11Texture2D is only an identity.
/// Callbacks must acquire the current buffer via <see cref="BackBuffer"/> before using it.
/// A <c>HeldTexture*</c> is valid in the frame it was taken and in the callbacks recorded then. Don't keep it in a
/// field for a later frame: hold the texture again in that frame.
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct HeldTexture
{
    public void* D3D11Texture2D;
    public void* D3D11ShaderResourceView;

    /// <summary>The render target view of mip 0 (Kernel::Texture's MipRenderTargets[0]), or null.</summary>
    public void* RenderTargetView;

    /// <summary>The Kernel::Texture it was taken from, to compare with textures in the game's commands. Never read
    /// through it: the game may have freed it.</summary>
    public nint Kernel;

    public uint ActualWidth, ActualHeight, AllocatedWidth, AllocatedHeight;
    public TextureFormat TextureFormat;

    /// <summary>False for a swap-chain buffer. Only its identity and dimensions are available to callbacks.</summary>
    public bool Referenced;

    /// <summary>True when <paramref name="held"/> was taken from <paramref name="texture"/> (both may be null).</summary>
    public static bool Is(HeldTexture* held, KernelTexture* texture) =>
        held == null ? texture == null : held->Kernel == (nint)texture;

    /// <summary>The Kernel::Texture <paramref name="held"/> was taken from, for the main thread in the same frame: to
    /// compare with or put into the game's own commands, which the game resolves itself. Never into a callback.</summary>
    public static KernelTexture* Identity(HeldTexture* held) => held == null ? null : (KernelTexture*)held->Kernel;
}

/// <summary>
/// Holds game textures for the callbacks recorded this frame (main thread). <see cref="FrameTargets"/> hands out only
/// held textures; a texture found elsewhere (in the game's commands or state) goes through <see cref="Hold"/> before
/// its pointers go into a callback argument.
/// </summary>
/// <remarks>
/// <list type="bullet">
/// <item>Each texture is held once a frame: the first Hold takes a reference on its texture, view and render target
/// view, later ones in the same frame return the same copy.</item>
/// <item>At the next frame the frame's copies go to <see cref="GpuRetirement"/>, which releases them on the main
/// thread once the render thread is done with that frame (four frames and half a second). The release does not
/// depend on the callback running, so a skipped or faulted callback releases what it held too.</item>
/// <item>DXGI refuses to resize a swap chain while any buffer or view is held. When the game composites directly
/// into the back buffer, keep its identity and leave the views empty. Reacquire it inside the callback.</item>
/// </list>
/// </remarks>
internal static unsafe class GameTextures
{
    private const int ChunkEntries = 64, MaxChunks = 8;   // up to 512 textures a frame

    private static readonly nint[] Chunks = new nint[MaxChunks];   // this frame's: an int count, then the entries
    private static readonly Action<nint> ReleaseChunkAction = ReleaseChunk;
    private const int EntriesOffset = 16;   // the chunk's count, padded
    private static GpuRetirement? retirement;
    private static long frame;
    private static int chunkCount, ownerThread;

    /// <summary>The feature manager, at load: holds work from its first frame on.</summary>
    public static void Start(GpuRetirement into) => retirement = into;

    /// <summary>The feature manager, at the start of each frame (main thread): the last frame's holds start their wait.</summary>
    public static void NextFrame(long next)
    {
        RetireChunks();
        frame = next;
        ownerThread = Environment.CurrentManagedThreadId;
    }

    /// <summary>The feature manager, at unload, before it drains the retirement: holds nothing more.</summary>
    public static void Stop()
    {
        RetireChunks();
        retirement = null;
    }

    /// <summary>The texture as it is now, held for this frame's callbacks; null if <paramref name="texture"/> is null,
    /// or this frame already holds 512 textures, and before the first frame. The swap chain's back buffer is
    /// identified by address without holding a reference.</summary>
    /// <exception cref="InvalidOperationException">Called off the main thread.</exception>
    public static HeldTexture* Hold(KernelTexture* texture)
    {
        if (texture == null || retirement == null || ownerThread == 0)
            return null;
        if (Environment.CurrentManagedThreadId != ownerThread)
            throw new InvalidOperationException("game textures are held on the main thread, where callbacks are recorded");
        var d3d = texture->D3D11Texture2D;
        var referenced = !IsBackBuffer(texture);
        var srv = referenced ? texture->D3D11ShaderResourceView : null;
        for (var c = 0; c < chunkCount; c++)
        {
            var count = *(int*)Chunks[c];
            var entries = (HeldTexture*)(Chunks[c] + EntriesOffset);
            for (var i = 0; i < count; i++)
            {
                var e = entries + i;
                if (e->Kernel == (nint)texture && e->D3D11Texture2D == d3d && e->D3D11ShaderResourceView == srv && e->Referenced == referenced)
                    return e;
            }
        }
        var held = Allocate();
        if (held == null)
            return null;
        var rtvs = referenced ? (nint*)texture->MipRenderTargets : null;
        *held = new HeldTexture
        {
            D3D11Texture2D = d3d,
            D3D11ShaderResourceView = srv,
            RenderTargetView = rtvs == null ? null : (void*)rtvs[0],
            Kernel = (nint)texture,
            ActualWidth = texture->ActualWidth,
            ActualHeight = texture->ActualHeight,
            AllocatedWidth = texture->AllocatedWidth,
            AllocatedHeight = texture->AllocatedHeight,
            TextureFormat = texture->TextureFormat,
            Referenced = referenced,
        };
        if (!referenced)
            return held;
        D3DCompiler.AddRef((nint)held->D3D11Texture2D);
        D3DCompiler.AddRef((nint)held->D3D11ShaderResourceView);
        D3DCompiler.AddRef((nint)held->RenderTargetView);
        return held;
    }

    private static bool IsBackBuffer(KernelTexture* texture)
    {
        var device = Device.Instance();
        return device != null && device->SwapChain != null && device->SwapChain->BackBuffer == texture;
    }

    private static HeldTexture* Allocate()
    {
        if (chunkCount == 0 || *(int*)Chunks[chunkCount - 1] == ChunkEntries)
        {
            if (chunkCount == MaxChunks)
                return null;
            var chunk = (nint)NativeMemory.Alloc((nuint)(EntriesOffset + ChunkEntries * sizeof(HeldTexture)));
            *(int*)chunk = 0;
            Chunks[chunkCount++] = chunk;
        }
        var last = Chunks[chunkCount - 1];
        return (HeldTexture*)(last + EntriesOffset) + (*(int*)last)++;
    }

    private static void RetireChunks()
    {
        for (var c = 0; c < chunkCount; c++)
        {
            if (retirement != null)
                retirement.Add(Chunks[c], ReleaseChunkAction, frame);
            else
                ReleaseChunk(Chunks[c]);
            Chunks[c] = 0;
        }
        chunkCount = 0;
    }

    private static void ReleaseChunk(nint chunk)
    {
        var count = *(int*)chunk;
        var entries = (HeldTexture*)(chunk + EntriesOffset);
        for (var i = 0; i < count; i++)
        {
            if (!entries[i].Referenced)
                continue;
            D3DCompiler.Release((nint)entries[i].RenderTargetView);
            D3DCompiler.Release((nint)entries[i].D3D11ShaderResourceView);
            D3DCompiler.Release((nint)entries[i].D3D11Texture2D);
        }
        NativeMemory.Free((void*)chunk);
    }
}
