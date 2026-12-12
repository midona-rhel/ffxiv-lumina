// Memory for staging copies, outside the game's allocator and its locks: each thread takes them from its own chunk of a
// reserved range by moving a pointer, and a free only marks the block. A chunk is reused two frames after its last
// block is freed, so a late write into a freed copy lands in memory no one else holds yet. A second free of a block
// before its chunk is reused does nothing. Blocks are recognised by address, so any free, size query or reallocation
// of one comes here.
#include "lumina_native.h"

#define ARENA_BYTES (1024ull << 20)
#define CHUNK_BYTES (1u << 20)
#define CHUNKS ((uint32_t)(ARENA_BYTES / CHUNK_BYTES))
#define MAX_BLOCK (CHUNK_BYTES / 4)          // larger copies go to the game
#define HEADER 16
#define MAGIC 0x4C535441u
#define WAIT_LISTS 4                          // freed chunks by frame, reused two to three frames later

typedef struct Header { uint32_t size; volatile LONG alive; uint32_t chunk; uint32_t magic; } Header;
typedef struct Node { SLIST_ENTRY entry; uint32_t index; } Node;

static uint8_t* base;
static volatile LONG* live;                   // per chunk: blocks not yet freed, plus 1 while its thread allocates in it
static Node* nodes;
static SLIST_HEADER free_chunks;
static SLIST_HEADER waiting[WAIT_LISTS];
static volatile LONG next_unused, frame;
static volatile LONG64 double_frees;
static DWORD fls_index = FLS_OUT_OF_INDEXES;   // gives a thread's chunk back when the thread exits

static __declspec(thread) uint32_t my_chunk;  // index + 1; 0: none
static __declspec(thread) uint32_t my_offset;
static volatile LONG64 outstanding;          // blocks handed out and not yet freed

static void release(uint32_t chunk);

static void WINAPI thread_exit(void* unused)
{
    (void)unused;
    if (my_chunk)
    {
        release(my_chunk - 1);
        my_chunk = 0;
    }
}

int arena_init(void)
{
    if (base)
        return 1;
    if (fls_index == FLS_OUT_OF_INDEXES && (fls_index = FlsAlloc(thread_exit)) == FLS_OUT_OF_INDEXES)
        return 0;
    uint8_t* range = (uint8_t*)VirtualAlloc(NULL, ARENA_BYTES, MEM_RESERVE, PAGE_READWRITE);
    LONG* counts = (LONG*)VirtualAlloc(NULL, CHUNKS * sizeof(LONG), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    Node* list = (Node*)VirtualAlloc(NULL, CHUNKS * sizeof(Node), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!range || !counts || !list)
    {
        if (range)
            VirtualFree(range, 0, MEM_RELEASE);
        if (counts)
            VirtualFree(counts, 0, MEM_RELEASE);
        if (list)
            VirtualFree(list, 0, MEM_RELEASE);
        return 0;
    }
    for (uint32_t i = 0; i < CHUNKS; i++)
        list[i].index = i;
    InitializeSListHead(&free_chunks);
    for (int i = 0; i < WAIT_LISTS; i++)
        InitializeSListHead(&waiting[i]);
    live = counts;
    nodes = list;
    _InterlockedExchangePointer((void* volatile*)&base, range);
    return 1;
}

int arena_owns(const void* p) { return base && (uintptr_t)p - (uintptr_t)base < ARENA_BYTES; }

static void release(uint32_t chunk)
{
    if (_InterlockedDecrement(&live[chunk]) == 0)
        InterlockedPushEntrySList(&waiting[frame & (WAIT_LISTS - 1)], &nodes[chunk].entry);
}

// The thread's next chunk: a reused one if any is ready, else one never used yet.
static int next_chunk(void)
{
    thread_exit(NULL);
    uint32_t index;
    Node* n = (Node*)InterlockedPopEntrySList(&free_chunks);
    if (n)
        index = n->index;
    else
    {
        LONG i = next_unused;
        while (i < (LONG)CHUNKS && _InterlockedCompareExchange(&next_unused, i + 1, i) != i)
            i = next_unused;
        if (i >= (LONG)CHUNKS || !VirtualAlloc(base + (size_t)i * CHUNK_BYTES, CHUNK_BYTES, MEM_COMMIT, PAGE_READWRITE))
            return 0;
        index = (uint32_t)i;
    }
    live[index] = 1;
    my_chunk = index + 1;
    my_offset = 0;
    FlsSetValue(fls_index, (void*)1);   // the callback runs only for a thread with a value
    return 1;
}

void* arena_alloc(size_t size, size_t align)
{
    if (!base || align > 16 || size == 0)
        return NULL;
    size_t need = HEADER + ((size + 15) & ~(size_t)15);
    if (need > MAX_BLOCK)
        return NULL;
    if ((!my_chunk || my_offset + need > CHUNK_BYTES) && !next_chunk())
        return NULL;
    uint32_t chunk = my_chunk - 1;
    Header* h = (Header*)(base + (size_t)chunk * CHUNK_BYTES + my_offset);
    my_offset += (uint32_t)need;
    h->size = (uint32_t)size;
    h->chunk = chunk;
    h->magic = MAGIC;
    _InterlockedIncrement(&live[chunk]);
    _InterlockedExchange(&h->alive, 1);
    _InterlockedIncrement64(&outstanding);
    return h + 1;
}

void arena_free(void* p)
{
    Header* h = (Header*)p - 1;
    if (((uintptr_t)p & 15) || h->magic != MAGIC || _InterlockedExchange(&h->alive, 0) != 1)
    {
        _InterlockedIncrement64(&double_frees);   // freed before, or not a block's start: nothing to do
        return;
    }
    release(h->chunk);
    _InterlockedDecrement64(&outstanding);
}

size_t arena_size(const void* p)
{
    const Header* h = (const Header*)p - 1;
    return ((uintptr_t)p & 15) || h->magic != MAGIC ? 0 : ((size_t)h->size + 15) & ~(size_t)15;
}

int64_t arena_outstanding(void) { return outstanding; }

// Main thread, once a frame: chunks freed two frames ago may be used again.
void arena_tick(void)
{
    if (!base)
        return;
    LONG f = _InterlockedIncrement(&frame);
    SLIST_ENTRY* e = InterlockedFlushSList(&waiting[(f + 1) & (WAIT_LISTS - 1)]);
    while (e)
    {
        SLIST_ENTRY* next = e->Next;
        InterlockedPushEntrySList(&free_chunks, e);
        e = next;
    }
}

int64_t arena_double_frees(void) { return double_frees; }
