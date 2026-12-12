using System;
using System.Buffers.Binary;
using System.Numerics;

namespace FFXIVLumina.Features.Parallax;

/// <summary>
/// Rewrites the game's parallax occlusion in a bg.shpk or terrain.shpk pixel shader's DXBC, in place (no instruction
/// added or removed). In game build 2026.10.06: 1280 of bg.shpk's 3850 pixel shaders (256 one layer, 1024 two) and 160
/// of terrain.shpk's 486 (32, 128). Per layer, as compiled:
/// <list type="bullet">
/// <item>gate: <c>lt r, l(0.0), r</c> one or two instructions after a mul/mad reading the layer's height depth
/// (g_MaterialParameter[14].w, layer 1 [15].w), then <c>if_nz r</c> around the march;</item>
/// <item>steps: <c>mad r, (1 − NdotV)², l(42.0), l(8.0)</c>, divided by (mip + 1) from <c>add r, mip, l(…, 1.0, −0.5, …)</c>;</item>
/// <item>shift: <c>div r, sqrt(1 − NdotV²), NdotV</c> (tan of the view angle, unbounded) × the view direction × depth.</item>
/// </list>
/// Off: each gate's 0.0 becomes FLT_MAX (never taken). On: the step constants become base·f and grazing·f and the
/// mip divisor (mip + f), so the count at mip 0 stays base + grazing·(1 − NdotV)² while farther mips keep more of it;
/// with <see cref="Settings.Clamp"/> the tan division saturates (shift ≤ 1 × depth: no grazing smear).
/// The DXBC checksum is recomputed (D3D11 refuses a wrong one).
/// </summary>
internal static class ParallaxPatch
{
    public readonly record struct Settings(bool On, float Steps, float GrazingSteps, float Falloff, bool Clamp);

    private const int OpAdd = 0x00, OpDiv = 0x0E, OpLt = 0x31, OpMad = 0x32, OpMul = 0x38, OpSqrt = 0x4B, OpCustomData = 0x35;
    private const uint FltMax = 0x7F7FFFFF, One = 0x3F800000, MinusHalf = 0xBF000000, F42 = 0x42280000, F8 = 0x41000000;
    private const uint Saturate = 0x2000;

    /// <summary>The rewritten copy, or null when the shader has no parallax (or its layout is not the expected one).</summary>
    public static byte[]? Apply(ReadOnlySpan<byte> dxbc, Settings settings, uint materialSlot = 0)
    {
        var d = dxbc.ToArray();
        if (!Chunk(d, "SHEX"u8, out var o, out var size) && !Chunk(d, "SHDR"u8, out o, out size))
            return null;
        int p = o + 8, end = Math.Min(o + size, d.Length);
        int gates = 0, steps = 0, mips = 0, tans = 0, previousOp = -1;
        bool prev1 = false, prev2 = false;   // did the last two instructions read a height depth?
        while (p + 4 <= end)
        {
            var token = U32(d, p);
            var op = (int)(token & 0x7FF);
            var length = op == OpCustomData ? (int)U32(d, p + 4) : (int)((token >> 24) & 0x7F);
            if (length <= 0 || p + length * 4 > end)
                return null;
            if (op == OpLt && (prev1 || prev2) && Gate(d, p, length, settings.On ? null : FltMax))
                gates++;
            else if (op == OpMad && Find(d, p, length, F42, F8) is var k and > 0)
            {
                steps++;
                if (settings.On)
                {
                    Write(d, p + k * 4, settings.GrazingSteps * settings.Falloff);
                    Write(d, p + (k + 2) * 4, settings.Steps * settings.Falloff);
                }
            }
            else if (op == OpAdd && Find(d, p, length, One, MinusHalf, adjacent: true) is var m and > 0)
            {
                mips++;
                if (settings.On)
                    Write(d, p + m * 4, settings.Falloff);
            }
            else if (op == OpDiv && previousOp == OpSqrt)
            {
                tans++;
                if (settings.On && settings.Clamp)
                    BinaryPrimitives.WriteUInt32LittleEndian(d.AsSpan(p), token | Saturate);
            }
            var readsDepth = op is OpMul or OpMad && ReadsDepth(d, p, length, materialSlot);
            (prev2, prev1) = (prev1, readsDepth);
            previousOp = op;
            p += length * 4;
        }
        // every layer has exactly one of each; anything else is a layout we do not know: leave the shader alone
        if (gates == 0 || steps != gates || mips != gates || tans != gates)
            return null;
        Checksum(d).CopyTo(d.AsSpan(4, 16));
        return d;
    }

    // lt dst, l(0.0), src: the first source a scalar immediate 0 (written over when replace is set). False otherwise.
    private static bool Gate(byte[] d, int p, int length, uint? replace)
    {
        var j = 1 + (int)(U32(d, p) >> 31);           // past the opcode (and its extended token)
        var dst = U32(d, p + j * 4);
        j += 1 + (int)((dst >> 20) & 3) + (int)(dst >> 31);   // a temp register: its token and one index
        if (j + 1 >= length)
            return false;
        var src = U32(d, p + j * 4);
        if (((src >> 12) & 0xFF) != 4 || (src & 3) != 1 || U32(d, p + (j + 1) * 4) != 0)   // immediate32, one component, 0
            return false;
        if (replace is { } value)
            BinaryPrimitives.WriteUInt32LittleEndian(d.AsSpan(p + (j + 1) * 4), value);
        return true;
    }

    // the dword index (within the instruction) of immediate a, followed by b: as the next component (adjacent) or as
    // the next scalar immediate operand (one token between); 0 if not there
    private static int Find(byte[] d, int p, int length, uint a, uint b, bool adjacent = false)
    {
        var next = adjacent ? 1 : 2;
        for (var j = 1; j + next < length; j++)
            if (U32(d, p + j * 4) == a && U32(d, p + (j + next) * 4) == b)
                return j;
        return 0;
    }

    // an operand of type constant buffer (8), two immediate indices [slot][14 or 15], reading .w (select-1 or .wwww)
    private static bool ReadsDepth(byte[] d, int p, int length, uint slot)
    {
        for (var j = 1; j + 2 < length; j++)
        {
            var t = U32(d, p + j * 4);
            if (((t >> 12) & 0xFF) != 8 || ((t >> 20) & 3) != 2 || ((t >> 22) & 7) != 0 || ((t >> 25) & 7) != 0 || (t >> 31) != 0)
                continue;
            if (U32(d, p + (j + 1) * 4) != slot || U32(d, p + (j + 2) * 4) is not (14 or 15))
                continue;
            var mode = (t >> 2) & 3;
            if (mode == 2 && ((t >> 4) & 3) == 3 || mode == 1 && ((t >> 4) & 0xFF) == 0xFF)
                return true;
        }
        return false;
    }

    private static void Write(byte[] d, int at, float value) =>
        BinaryPrimitives.WriteSingleLittleEndian(d.AsSpan(at, 4), value);

    private static bool Chunk(byte[] d, ReadOnlySpan<byte> tag, out int offset, out int size)
    {
        offset = size = 0;
        if (d.Length < 32)
            return false;
        var count = (int)U32(d, 28);
        for (var i = 0; i < count && 32 + i * 4 + 4 <= d.Length; i++)
        {
            var o = (int)U32(d, 32 + i * 4);
            if (o < 0 || o + 8 > d.Length || !d.AsSpan(o, 4).SequenceEqual(tag))
                continue;
            offset = o + 8;
            size = (int)U32(d, o + 4);
            return true;
        }
        return false;
    }

    private static uint U32(byte[] d, int o) => BinaryPrimitives.ReadUInt32LittleEndian(d.AsSpan(o, 4));

    /// <summary>The DXBC checksum: MD5's rounds over everything after the 20-byte header, with its own padding (the bit
    /// count first in the last block, and (bits >> 2) | 1 last).</summary>
    public static byte[] Checksum(ReadOnlySpan<byte> dxbc)
    {
        var data = dxbc[20..];
        Span<uint> state = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476];
        var full = data.Length / 64 * 64;
        for (var o = 0; o < full; o += 64)
            Transform(state, data.Slice(o, 64));
        var rest = data[full..];
        var bits = (uint)(data.Length * 8);
        var last = (bits >> 2) | 1;
        Span<byte> block = stackalloc byte[64];
        block.Clear();
        if (rest.Length >= 56)
        {
            rest.CopyTo(block);
            block[rest.Length] = 0x80;
            Transform(state, block);
            block.Clear();
            BinaryPrimitives.WriteUInt32LittleEndian(block, bits);
            BinaryPrimitives.WriteUInt32LittleEndian(block[60..], last);
        }
        else
        {
            BinaryPrimitives.WriteUInt32LittleEndian(block, bits);
            rest.CopyTo(block[4..]);
            block[4 + rest.Length] = 0x80;
            BinaryPrimitives.WriteUInt32LittleEndian(block[60..], last);
        }
        Transform(state, block);
        var hash = new byte[16];
        for (var i = 0; i < 4; i++)
            BinaryPrimitives.WriteUInt32LittleEndian(hash.AsSpan(i * 4), state[i]);
        return hash;
    }

    private static readonly int[] Shift = [7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21];
    private static readonly uint[] K = BuildK();

    private static uint[] BuildK()
    {
        var k = new uint[64];
        for (var i = 0; i < 64; i++)
            k[i] = (uint)(long)Math.Floor(Math.Abs(Math.Sin(i + 1)) * 4294967296.0);
        return k;
    }

    private static void Transform(Span<uint> state, ReadOnlySpan<byte> block)
    {
        Span<uint> m = stackalloc uint[16];
        for (var i = 0; i < 16; i++)
            m[i] = BinaryPrimitives.ReadUInt32LittleEndian(block.Slice(i * 4, 4));
        uint a = state[0], b = state[1], c = state[2], d = state[3];
        for (var i = 0; i < 64; i++)
        {
            uint f;
            int g;
            switch (i >> 4)
            {
                case 0: f = (b & c) | (~b & d); g = i; break;
                case 1: f = (b & d) | (c & ~d); g = (5 * i + 1) & 15; break;
                case 2: f = b ^ c ^ d; g = (3 * i + 5) & 15; break;
                default: f = c ^ (b | ~d); g = (7 * i) & 15; break;
            }
            f += a + K[i] + m[g];
            a = d;
            d = c;
            c = b;
            b += BitOperations.RotateLeft(f, Shift[(i >> 4) * 4 + (i & 3)]);
        }
        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
    }
}
