using System;
using System.Runtime.CompilerServices;

namespace FFXIVLumina.Core;

/// <summary>A row-vector transform kept in double precision until it is sent to a shader.</summary>
[InlineArray(16)]
internal struct CameraMatrix
{
    private double first;

    public static unsafe CameraMatrix Read(byte* source, bool affine = false)
    {
        CameraMatrix result = default;
        Read(source, result, affine);
        return result;
    }

    public static CameraMatrix Multiply(in CameraMatrix left, in CameraMatrix right)
    {
        CameraMatrix result = default;
        Multiply(left, right, result);
        return result;
    }

    public static CameraMatrix InverseOrIdentity(in CameraMatrix source)
    {
        CameraMatrix result = default;
        if (!TryInvert(source, result))
        {
            result = default;
            result[0] = result[5] = result[10] = result[15] = 1;
        }
        return result;
    }

    public static unsafe void Read(byte* p, Span<double> m, bool affine)
    {
        var f = (float*)p;
        for (var i = 0; i < 16; i++)
            m[i] = f[i];
        if (affine)
        {
            m[3] = m[7] = m[11] = 0;
            m[15] = 1;
        }
    }

    public static void Multiply(ReadOnlySpan<double> a, ReadOnlySpan<double> b, Span<double> result)
    {
        Span<double> product = stackalloc double[16];
        for (var i = 0; i < 4; i++)
        for (var j = 0; j < 4; j++)
        {
            double sum = 0;
            for (var k = 0; k < 4; k++)
                sum += a[i * 4 + k] * b[k * 4 + j];
            product[i * 4 + j] = sum;
        }
        product.CopyTo(result);
    }

    public static bool TryInvert(ReadOnlySpan<double> a, Span<double> inv)
    {
        Span<double> m = stackalloc double[16];
        for (var i = 0; i < 16; i++)
        {
            m[i] = a[i];
            inv[i] = i % 5 == 0 ? 1 : 0;
        }
        for (var c = 0; c < 4; c++)
        {
            var pivot = c;
            for (var r = c + 1; r < 4; r++)
                if (Math.Abs(m[r * 4 + c]) > Math.Abs(m[pivot * 4 + c]))
                    pivot = r;
            if (Math.Abs(m[pivot * 4 + c]) < 1e-12)
                return false;
            if (pivot != c)
                for (var k = 0; k < 4; k++)
                {
                    (m[c * 4 + k], m[pivot * 4 + k]) = (m[pivot * 4 + k], m[c * 4 + k]);
                    (inv[c * 4 + k], inv[pivot * 4 + k]) = (inv[pivot * 4 + k], inv[c * 4 + k]);
                }
            var d = m[c * 4 + c];
            for (var k = 0; k < 4; k++)
            {
                m[c * 4 + k] /= d;
                inv[c * 4 + k] /= d;
            }
            for (var r = 0; r < 4; r++)
            {
                if (r == c)
                    continue;
                var factor = m[r * 4 + c];
                if (factor == 0)
                    continue;
                for (var k = 0; k < 4; k++)
                {
                    m[r * 4 + k] -= factor * m[c * 4 + k];
                    inv[r * 4 + k] -= factor * inv[c * 4 + k];
                }
            }
        }
        return true;
    }
}
