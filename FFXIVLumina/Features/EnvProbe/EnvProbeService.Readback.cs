using System;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using FFXIVClientStructs.FFXIV.Client.Graphics.Kernel;
using FFXIVLumina.Native;

namespace FFXIVLumina.Features.EnvProbe;

// The debug readback of the cube's faces (bridge /cubefaces): a request on the main thread, filled by the render
// thread in the frame callback (OnFrameBody) it was attached to.
internal sealed unsafe partial class EnvProbeService
{
    /// <summary>A /cubefaces request (debug): the render thread copies a cube resource into Pixels as RGBA8.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct Readback
    {
        public int What;      // 0 radiance, 1 albedo, 2 normal, 3 distance, 4 visibility
        public int Done;      // 1 done, -1 failed
        public uint Size;     // texels per face edge
        public byte* Pixels;  // 6 faces × Size² × 4, face after face
    }

    private Readback* readback;                         // a pending /cubefaces request
    // main thread: the request went to exactly one recorded frame (attached to a second, the first frame's Done would
    // let TakeReadback free it while the second still writes it)
    private bool readbackAttached;

    /// <summary>
    /// Asks for the cube's six faces as RGBA8 (debug, /cubefaces): <paramref name="what"/> 0 radiance, 1 albedo,
    /// 2 normal, 3 distance, 4 visibility. Poll <see cref="TakeReadback"/> on the main thread.
    /// </summary>
    public bool RequestReadback(int what)
    {
        if (readback != null || cube == null)
            return false;
        var n = cube->Resolution;
        var r = (Readback*)NativeMemory.AllocZeroed((nuint)sizeof(Readback));
        r->What = what;
        r->Size = n;
        r->Pixels = (byte*)NativeMemory.AllocZeroed((nuint)(6 * n * n * 4));
        readback = r;
        readbackAttached = false;
        return true;
    }

    /// <summary>The faces once the render thread copied them (null while pending); frees the request.</summary>
    public byte[]? TakeReadback(out uint size, out bool failed)
    {
        size = 0;
        failed = false;
        var r = readback;
        if (r == null)
        {
            failed = true;
            return null;
        }
        var done = Volatile.Read(ref r->Done);
        if (done == 0)
            return null;
        size = r->Size;
        byte[]? pixels = null;
        if (done > 0)
            pixels = new ReadOnlySpan<byte>(r->Pixels, (int)(6 * size * size * 4)).ToArray();
        failed = done < 0;
        readback = null;
        // the render thread is done with it (Done is its last write)
        NativeMemory.Free(r->Pixels);
        NativeMemory.Free(r);
        return pixels;
    }

    // ---- render thread ----

    // debug: the requested resource → staging → RGBA8 faces (Map waits for the GPU)
    private static void CopyOut(nint ctx, Cube* t, Readback* r)
    {
        var source = r->What switch { 1 or 4 => t->Albedo, 2 or 3 => t->Geometry, _ => t->Radiance };
        var vt = *(void***)ctx;
        var dev = Device.Instance() == null ? 0 : (nint)Device.Instance()->D3D11Forwarder;
        var format = r->What is 1 or 4 ? FormatRgba8 : D3D11Views.FormatR16G16B16A16Float;
        var n = r->Size;
        var staging = dev == 0 ? 0 : CreateStaging(dev, n, format);
        if (staging == 0)
        {
            Volatile.Write(ref r->Done, -1);
            return;
        }
        try
        {
            ((delegate* unmanaged<nint, nint, nint, void>)vt[47])(ctx, staging, source);   // CopyResource
            for (uint face = 0; face < 6; face++)
            {
                MappedSubresource mapped;
                var hr = ((delegate* unmanaged<nint, nint, uint, uint, uint, MappedSubresource*, int>)vt[14])(
                    ctx, staging, face, 1 /* READ */, 0, &mapped);
                if (hr < 0)
                {
                    Volatile.Write(ref r->Done, -1);
                    return;
                }
                for (uint y = 0; y < n; y++)
                {
                    var row = (byte*)mapped.Data + y * mapped.RowPitch;
                    var o = r->Pixels + ((face * n + y) * n) * 4;
                    for (uint x = 0; x < n; x++, o += 4)
                        Texel(r->What, row, x, o);
                }
                ((delegate* unmanaged<nint, nint, uint, void>)vt[15])(ctx, staging, face);
            }
            Volatile.Write(ref r->Done, 1);
        }
        finally
        {
            ((delegate* unmanaged<nint, uint>)(*(void***)staging)[2])(staging);
        }
    }

    private static void Texel(int what, byte* row, uint x, byte* o)
    {
        static byte U8(float v) => (byte)Math.Clamp(v * 255f + 0.5f, 0f, 255f);
        if (what is 1 or 4)
        {
            var s = row + x * 4;
            if (what == 1)
            {
                o[0] = s[0]; o[1] = s[1]; o[2] = s[2];
            }
            else
            {
                o[0] = o[1] = o[2] = s[3];
            }
            o[3] = 255;
            return;
        }
        var h = (Half*)(row + x * 8);
        float r = (float)h[0], g = (float)h[1], b = (float)h[2], a = (float)h[3];
        switch (what)
        {
            case 2:   // normal (octahedral → world, ·0.5+0.5); nothing seen: black
            {
                if (a <= 0)
                {
                    o[0] = o[1] = o[2] = 0;
                    break;
                }
                var nv = new Vector3(r, g, 1 - MathF.Abs(r) - MathF.Abs(g));
                var k = Math.Clamp(-nv.Z, 0f, 1f);
                nv.X += nv.X >= 0 ? -k : k;
                nv.Y += nv.Y >= 0 ? -k : k;
                nv = Vector3.Normalize(nv) * 0.5f + new Vector3(0.5f);
                o[0] = U8(nv.X); o[1] = U8(nv.Y); o[2] = U8(nv.Z);
                break;
            }
            case 3:   // distance: grey sqrt(d / far); water plane blue; nothing black
                if (a < 0)
                {
                    o[0] = 0; o[1] = 0; o[2] = U8(MathF.Sqrt(-a / CubeFar));
                }
                else
                {
                    o[0] = o[1] = o[2] = U8(MathF.Sqrt(a / CubeFar));
                }
                break;
            default:  // radiance, Reinhard and √ for viewing; water plane dark blue
                if (a < 0)
                {
                    o[0] = 0; o[1] = 0; o[2] = 60;
                    break;
                }
                o[0] = U8(MathF.Sqrt(r / (1 + r))); o[1] = U8(MathF.Sqrt(g / (1 + g))); o[2] = U8(MathF.Sqrt(b / (1 + b)));
                break;
        }
        o[3] = 255;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MappedSubresource
    {
        public void* Data;
        public uint RowPitch, DepthPitch;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct StagingDesc
    {
        public uint Width, Height, MipLevels, ArraySize, Format, SampleCount, SampleQuality, Usage, BindFlags, CpuAccessFlags, MiscFlags;
    }

    private static nint CreateStaging(nint device, uint n, uint format)
    {
        var desc = new StagingDesc
        {
            Width = n, Height = n, MipLevels = 1, ArraySize = 6, Format = format, SampleCount = 1, Usage = 3 /* STAGING */,
            CpuAccessFlags = 0x20000 /* READ */, MiscFlags = 0,
        };
        nint texture = 0;
        var hr = ((delegate* unmanaged<nint, StagingDesc*, void*, nint*, int>)(*(void***)device)[5])(device, &desc, null, &texture);
        return hr < 0 ? 0 : texture;
    }
}
