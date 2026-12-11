using KC = FFXIVLumina.Native.KernelOffsets.ViewCommands;

namespace FFXIVLumina.Native;

/// <summary>
/// A view's commands as recorded this frame on a Kernel::Context, before PostTick sorts them: chunks of
/// {u32 key, u32 pad, cmd*} entries in record order (<see cref="KernelOffsets.ViewCommands"/>), walked in place.
/// Each entry is given as its key's address, so a caller can read the key and command (at key + 2) or re-key it.
/// </summary>
internal static unsafe class RecordedCommands
{
    /// <summary>The view's recorded entries. False when its header is unreadable (<paramref name="guarded"/> reads it
    /// through <see cref="ModuleInfo.TryRead"/>) or implausible.</summary>
    public static bool TryOpen(nint context, int view, bool guarded, out Entries entries)
    {
        entries = default;
        var at = context + view * KC.ViewStride;
        const int size = KC.ChunkCount + 4 - KC.First;
        var header = stackalloc byte[size];
        if (guarded)
        {
            if (!ModuleInfo.TryRead(at + KC.First, size, header))
                return false;
            at = (nint)header - KC.First;
        }
        byte* head = *(byte**)(at + KC.First), write = *(byte**)(at + KC.Write);
        var chunks = *(int*)(at + KC.ChunkCount);
        if (head == null || write == null || chunks <= 0 || chunks > 4096)
            return false;
        entries = new Entries(head, write, chunks);
        return true;
    }

    private static byte* Next(byte* chunk) => *(byte**)(chunk + KC.NextChunk);

    private static bool HoldsWrite(byte* chunk, byte* write) => write >= chunk && write < chunk + KC.ChunkBytes;

    public readonly ref struct Entries
    {
        private readonly byte* head, write;
        private readonly int chunks;

        public Entries(byte* head, byte* write, int chunks)
        {
            this.head = head;
            this.write = write;
            this.chunks = chunks;
        }

        /// <summary>Only the last <paramref name="count"/> chunks; <paramref name="whole"/> when that is all of them.</summary>
        public Entries Tail(int count, out bool whole)
        {
            var total = 0;
            for (var c = head; total < chunks && c != null; c = Next(c))
            {
                total++;
                if (HoldsWrite(c, write))
                    break;
            }
            var start = head;
            for (var skip = total - count; skip > 0; skip--)
                start = Next(start);
            whole = total <= count;
            return new Entries(start, write, System.Math.Min(count, total));
        }

        public Enumerator GetEnumerator() => new(head, write, chunks);
    }

    public ref struct Enumerator
    {
        private readonly byte* write;
        private byte* chunk;
        private int chunksLeft, i, end;

        public Enumerator(byte* head, byte* write, int chunks)
        {
            this.write = write;
            chunk = null;
            chunksLeft = chunks;
            i = end = 0;
            Enter(head);
        }

        private void Enter(byte* next)
        {
            if (chunksLeft-- <= 0 || next == null)
            {
                chunk = null;
                return;
            }
            chunk = next;
            i = -1;
            end = HoldsWrite(chunk, write) ? (int)((write - chunk) / KC.EntrySize) : KC.EntriesPerChunk;
        }

        public bool MoveNext()
        {
            while (chunk != null)
            {
                if (++i < end)
                    return true;
                if (HoldsWrite(chunk, write))
                    chunk = null;
                else
                    Enter(Next(chunk));
            }
            return false;
        }

        public uint* Current => (uint*)(chunk + i * KC.EntrySize);
    }
}
