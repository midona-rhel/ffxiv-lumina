using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;

namespace FFXIVLumina.Features.Water;

/// <summary>
/// The caustic animation (Shaders/Water/Caustics/caustics.hlsli): sunlight straight down through a moving random ripple
/// surface that tiles, onto a plane below, made by tracing light, at <see cref="Frames"/> moments of a loop of
/// <see cref="Period"/> seconds. Every point of a fine grid on the surface sends its light down the refracted ray
/// (sideways by depth × the slope × (1 - 1/n), small slopes) and adds it bilinearly into the frame; each frame's mean
/// is then 1. Where neighbouring rays converge the light piles up into the bright lines, and as the ripples run the
/// lines change shape: the animation is the light itself, not a scrolled picture.
/// Surface: cosines of whole-number wave vectors (so it tiles), |k| 3..14 per tile, amplitude ∝ |k|^-2.5 (random
/// Rayleigh factor and phase, fixed seed), more of them running along +x (the wind: the shader turns +x downwind) than
/// across or against it, (1 + cos θ)² / 4 in power. Each runs at deep water's ω = √(g k) for a tile of
/// <see cref="TileYalms"/>, rounded to a whole number of cycles per loop (so the loop has no seam).
/// The plane is where the rms of depth × (1 - 1/n) × the surface's Laplacian is 1: the pattern in focus.
/// Peaks are clipped at <see cref="Clip"/> (a real sun's disc blurs them), mips are 2×2 means.
/// Runs once on a worker at below-normal priority on at most two cores (a few seconds; the game must not hitch).
/// </summary>
internal static class CausticMap
{
    public const int Size = 256;
    public const int Frames = 64;
    public const double Period = 4.0;        // seconds per loop at TileYalms
    public const double TileYalms = 4.0;     // the tile the frequencies are worked out for (CausticsPart's CausticSize)
    private const int Photons = 768;         // per side
    private const int KMin = 3, KMax = 14;
    private const double Exponent = 2.5;
    private const float Clip = 8f;
    private const double Gravity = 9.81 / 0.9144;   // yalms / s²

    /// <summary>Per frame, its mip chain (R16F, mip 0 first): [frame][mip].</summary>
    public static Half[][][] Build(CancellationToken cancel)
    {
        Thread.CurrentThread.Priority = ThreadPriority.BelowNormal;
        var rng = new Random(7);
        // the waves: (kx, ky) over the whole plane (each runs its own way), amplitude, phase, angular speed
        var waves = new List<(int Kx, int Ky, double A, double Phase, double Omega)>();
        for (var kx = -KMax; kx <= KMax; kx++)
        for (var ky = -KMax; ky <= KMax; ky++)
        {
            var k = Math.Sqrt(kx * kx + ky * ky);
            if (k < KMin || k > KMax)
                continue;
            var cos = kx / k;
            var spread = 0.25 * (1 + cos) * (1 + cos);   // power, (1 + cos θ)² / 4: along the wind 1, across ¼, against 0
            var rayleigh = Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble()));
            var a = Math.Pow(k, -Exponent) * rayleigh * Math.Sqrt(spread);
            var phase = rng.NextDouble() * 2 * Math.PI;
            var omega = Math.Sqrt(Gravity * 2 * Math.PI * k / TileYalms);
            var cycles = Math.Max(1, Math.Round(omega * Period / (2 * Math.PI)));
            if (a > 1e-6)
                waves.Add((kx, ky, a, phase, 2 * Math.PI * cycles / Period));
        }

        const int n = Photons;
        const int span = 2 * KMax + 1;
        var colRe = new double[span * n];
        var colIm = new double[span * n];
        for (var k = 0; k < span; k++)
        for (var x = 0; x < n; x++)
        {
            var t = 2 * Math.PI * (k - KMax) * (x + 0.5) / n;
            colRe[k * n + x] = Math.Cos(t);
            colIm[k * n + x] = Math.Sin(t);
        }
        var options = new ParallelOptions { MaxDegreeOfParallelism = 2, CancellationToken = cancel };
        var gx = new float[n * n];
        var gy = new float[n * n];
        var lap = new float[n * n];
        var frames = new Half[Frames][][];
        double focus = 0;
        for (var f = 0; f < Frames; f++)
        {
            var time = f * Period / Frames;
            Surface(waves, time, colRe, colIm, gx, gy, lap, options);
            if (f == 0)
            {
                double sum2 = 0;
                foreach (var v in lap)
                    sum2 += (double)v * v;
                focus = 1.0 / Math.Sqrt(sum2 / lap.Length);   // depth × (1 - 1/n) in tiles, the same for every frame
            }
            frames[f] = Mips(Splat(gx, gy, focus));
        }
        return frames;
    }

    /// <summary>h = Re Σ a e^{i(2π k·x + φ - ω t)}: its gradient and Laplacian on the photon grid (tiles), row by row.</summary>
    private static void Surface(List<(int Kx, int Ky, double A, double Phase, double Omega)> waves, double time,
                                double[] colRe, double[] colIm, float[] gx, float[] gy, float[] lap, ParallelOptions options)
    {
        const int n = Photons;
        const int span = 2 * KMax + 1;
        Parallel.For(0, n, options, y =>
        {
            var rowX = new double[span * 2];
            var rowY = new double[span * 2];
            var rowL = new double[span * 2];
            var yy = (y + 0.5) / n;
            foreach (var w in waves)
            {
                var t = 2 * Math.PI * w.Ky * yy + w.Phase - w.Omega * time;
                var re = w.A * Math.Cos(t);
                var im = w.A * Math.Sin(t);
                var i = (w.Kx + KMax) * 2;
                rowX[i] += re * w.Kx; rowX[i + 1] += im * w.Kx;
                rowY[i] += re * w.Ky; rowY[i + 1] += im * w.Ky;
                var k2 = w.Kx * w.Kx + w.Ky * w.Ky;
                rowL[i] += re * k2; rowL[i + 1] += im * k2;
            }
            for (var x = 0; x < n; x++)
            {
                double sx = 0, sy = 0, sl = 0;
                for (var k = 0; k < span; k++)
                {
                    double cr = colRe[k * n + x], ci = colIm[k * n + x];
                    // Re(i (a + ib)(cr + i ci)) = -(a ci + b cr)
                    sx -= rowX[2 * k] * ci + rowX[2 * k + 1] * cr;
                    sy -= rowY[2 * k] * ci + rowY[2 * k + 1] * cr;
                    sl += rowL[2 * k] * cr - rowL[2 * k + 1] * ci;
                }
                gx[y * n + x] = (float)(2 * Math.PI * sx);
                gy[y * n + x] = (float)(2 * Math.PI * sy);
                lap[y * n + x] = (float)(-4 * Math.PI * Math.PI * sl);
            }
        });
    }

    /// <summary>Every photon down its refracted ray onto the plane at the focus, bilinearly; mean 1, clipped.</summary>
    private static float[] Splat(float[] gx, float[] gy, double focus)
    {
        const int n = Photons;
        const int m = Size;
        var h = new float[m * m];
        for (var y = 0; y < n; y++)
        for (var x = 0; x < n; x++)
        {
            var i = y * n + x;
            var px = ((x + 0.5) / n - focus * gx[i]) * m - 0.5;
            var py = ((y + 0.5) / n - focus * gy[i]) * m - 0.5;
            var x0 = (int)Math.Floor(px);
            var y0 = (int)Math.Floor(py);
            var fx = (float)(px - x0);
            var fy = (float)(py - y0);
            int xa = Wrap(x0), xb = Wrap(x0 + 1), ya = Wrap(y0), yb = Wrap(y0 + 1);
            h[ya * m + xa] += (1 - fx) * (1 - fy);
            h[ya * m + xb] += fx * (1 - fy);
            h[yb * m + xa] += (1 - fx) * fy;
            h[yb * m + xb] += fx * fy;
        }
        Normalise(h);
        for (var i = 0; i < h.Length; i++)
            h[i] = Math.Min(h[i], Clip);
        Normalise(h);
        return h;
    }

    private static Half[][] Mips(float[] level0)
    {
        var mips = new List<Half[]>();
        var size = Size;
        var cur = level0;
        while (true)
        {
            var level = new Half[size * size];
            for (var i = 0; i < level.Length; i++)
                level[i] = (Half)cur[i];
            mips.Add(level);
            if (size == 1)
                break;
            var half = size / 2;
            var next = new float[half * half];
            for (var y = 0; y < half; y++)
            for (var x = 0; x < half; x++)
                next[y * half + x] = 0.25f * (cur[2 * y * size + 2 * x] + cur[2 * y * size + 2 * x + 1]
                                              + cur[(2 * y + 1) * size + 2 * x] + cur[(2 * y + 1) * size + 2 * x + 1]);
            cur = next;
            size = half;
        }
        return mips.ToArray();
    }

    private static int Wrap(int i) => ((i % Size) + Size) % Size;

    private static void Normalise(float[] h)
    {
        double s = 0;
        foreach (var v in h)
            s += v;
        var k = (float)(h.Length / Math.Max(s, 1e-9));
        for (var i = 0; i < h.Length; i++)
            h[i] *= k;
    }
}
