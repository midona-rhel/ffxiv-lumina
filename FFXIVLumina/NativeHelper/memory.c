// Less waiting for scratch memory: a small per-thread cache of freed blocks in front of the graphics temp allocator
// (AllocatorManager.TempAllocator), so most allocations and frees skip its locks and the rest go in batches under one
// hold. Cached addresses are kept in tables, never inside the blocks, so a block freed twice is caught. Every block is
// still the game's own, and switching off returns every cached block.
//
// Staging copies are never cached: their frees always go to the game. They are allocated from staging_arena.c, so our
// table stays in place until the last arena block is freed.
//
// While this is on, the allocator's two locks spin briefly before they sleep.
#include "lumina_native.h"

typedef void* (*AllocFn)(uint8_t* self, size_t size, size_t align);
typedef void* (*ReallocFn)(uint8_t* self, void* p, size_t size, size_t align);
typedef void (*FreeFn)(uint8_t* self, void* p);
typedef size_t (*SizeFn)(uint8_t* self, void* p);
typedef void (*CleanupFn)(uint8_t* self);

#define HYBRID_HEAP 0x08
#define HYBRID_POOL 0x90
#define HYBRID_COUNT 0x210
#define HEAP_LOCK 0x60
#define POOL_LOCK 0x158
#define SLOT_CLEANUP 1
#define SLOT_ALLOCATE 2
#define SLOT_REALLOCATE 3
#define SLOT_FREE 4
#define SLOT_SIZE 9
#define SLOTS 12

#define MAX_CACHED 4096                  // larger blocks always go to the game
#define BINS (MAX_CACHED / 8 + 1)        // by usable size in 8-byte steps
#define THREAD_BYTES (256 * 1024)        // per-thread cap
#define LOCK_SPIN 4000

typedef struct Bin { void** slots; uint32_t count, cap; } Bin;   // slots: cap addresses, made on first use

typedef struct Cache
{
    volatile LONG lock;                  // the owner, or the main thread emptying it
    LONG enabled;                        // may cache
    volatile LONG dead;                  // the thread has exited
    size_t bytes;
    struct Cache* next;
    int64_t mismatches, double_frees;
    Bin bins[2][BINS];                   // [block is 16-byte aligned][usable size / 8]
} Cache;

static uint8_t* object;
static void** game_vtable;
static void* our_vtable[1 + SLOTS];      // [0]: the game's type information pointer, then the slots
static uint8_t* pool;
static CRITICAL_SECTION* pool_lock;
static CRITICAL_SECTION* heap_lock;
static DWORD pool_spin, heap_spin;       // the game's spin counts, put back when switched off
static int spinning;
static AllocFn pool_allocate;
static FreeFn pool_free;
static SizeFn block_size;
static volatile LONG on, verify, tripped;
enum { STATE_OFF, STATE_ON, STATE_LEAVING };   // leaving: off, the table stays until the last arena block is freed
static volatile LONG state;
static volatile LONG staging_in_flight;  // staging allocations between their look at on and the arena

// Return addresses (game build 2026.11.25) of the frees of staging copies and of the allocations that make them,
// in ascending order.
static const uint32_t staging_frees[] = {
    0x216F10, 0x216F3D, 0x21739D, 0x2174E0, 0x217641, 0x217796, 0x217922, 0x217A8E, 0x217C6D, 0x217DD3, 0x217FB4,
    0x218119, 0x2182F6, 0x2183BA, 0x218407, 0x21845A, 0x2191DD, 0x21AA29, 0x21DBAC, 0x21DD27, 0x21DDE7, 0x21E48E,
    0x21E58D, 0x21E741, 0x21EC06, 0x21ED30, 0x21EE31, 0x222A6A, 0x222A89, 0x23215D, 0x2321ED, 0x23238D, 0x232851,
};
static const uint32_t staging_allocs[] = {
    0x2173C3, 0x217501, 0x217667, 0x2177B9, 0x217948, 0x217AAF, 0x217C93, 0x217DF4, 0x217FDA, 0x21813A,
    0x21DD4B, 0x21E5AE, 0x21ED51,
};
#define STAGING_FREES (sizeof staging_frees / sizeof *staging_frees)
#define STAGING_ALLOCS (sizeof staging_allocs / sizeof *staging_allocs)
static uintptr_t staging_free_at[STAGING_FREES], staging_alloc_at[STAGING_ALLOCS];

static int listed(const uintptr_t* at, uint32_t n, void* caller)
{
    uintptr_t c = (uintptr_t)caller;
    if (c < at[0] || c > at[n - 1])
        return 0;
    for (uint32_t i = 0; i < n; i++)
        if (c == at[i])
            return 1;
    return 0;
}

static __declspec(thread) Cache* my_cache;
static DWORD fls_index = FLS_OUT_OF_INDEXES;
static HANDLE cache_heap;
static SRWLOCK caches_lock = SRWLOCK_INIT;
static Cache* caches;

static void WINAPI thread_exit(void* cache)
{
    if (cache)
        InterlockedExchange(&((Cache*)cache)->dead, 1);
}

static Cache* get_cache(void)
{
    Cache* c = my_cache;
    if (c)
        return c;
    AcquireSRWLockExclusive(&caches_lock);
    // an exited thread's cache, once emptied by the main thread, serves a new thread
    for (c = caches; c; c = c->next)
        if (c->dead && !c->enabled && c->bytes == 0 && !c->lock)
            break;
    if (c)
        c->dead = 0;
    else if ((c = (Cache*)HeapAlloc(cache_heap, HEAP_ZERO_MEMORY, sizeof(Cache))) != NULL)
    {
        c->next = caches;
        caches = c;
    }
    if (c)
        c->enabled = on;
    ReleaseSRWLockExclusive(&caches_lock);
    if (!c)
        return NULL;
    FlsSetValue(fls_index, c);
    my_cache = c;
    return c;
}

static int try_lock(Cache* c) { return _InterlockedExchange(&c->lock, 1) == 0; }
static void unlock(Cache* c) { _InterlockedExchange(&c->lock, 0); }
static void lock_wait(Cache* c)
{
    while (!try_lock(c))
        while (c->lock)
            _mm_pause();
}

static uint32_t bin_limit(uint32_t bin)
{
    uint32_t n = 16384 / (bin * 8);
    return n < 4 ? 4 : n > 64 ? 64 : n;
}

// the game's allocation counter, counted per call as the game does
static void count_allocation(void) { _InterlockedIncrement((volatile LONG*)(object + HYBRID_COUNT)); }

// A cached block's first bytes are filled with a pattern, which must be intact when it is handed out again. A block
// changed while cached means something still writes into blocks after freeing them, so a cached block could reach a
// new owner before that write lands: the first one stops all caching (tripped) until the patch is switched on again.
// Verify mode also checks that the game reports a usable size of at least the request.
#define GUARD 0xA5
static size_t guard_bytes(size_t usable) { return usable < 64 ? usable : 64; }

static Bin* bin_of(Cache* c, void* p, size_t usable) { return &c->bins[((uintptr_t)p & 15) == 0][usable >> 3]; }

// Room for one more address in b (its table made on first use); 0 if there is none.
static int bin_room(Bin* b, uint32_t bin)
{
    if (!b->slots)
    {
        uint32_t cap = bin_limit(bin);
        if (!(b->slots = (void**)HeapAlloc(cache_heap, 0, cap * sizeof(void*))))
            return 0;
        b->cap = cap;
    }
    return b->count < b->cap;
}

static void push(Cache* c, Bin* b, void* p, size_t usable)
{
    memset(p, GUARD, guard_bytes(usable));
    b->slots[b->count++] = p;
    c->bytes += usable;
}

static void* pop(Cache* c, uint32_t bin, size_t align, size_t need)
{
    Bin* b = align <= 8 && c->bins[0][bin].count ? &c->bins[0][bin] : &c->bins[1][bin];
    if (!b->count)
        return NULL;
    void* p = b->slots[--b->count];
    c->bytes -= (size_t)bin * 8;
    const uint8_t* g = (const uint8_t*)p;
    int bad = 0;
    for (size_t i = 0, n = guard_bytes((size_t)bin * 8); i < n; i++)
        bad |= g[i] != GUARD;
    if (verify && block_size(pool, p) < need)
        bad = 1;
    if (bad)
    {
        c->mismatches++;
        if (!_InterlockedExchange(&tripped, 1))
            _InterlockedExchange(&on, 0);   // every call goes to the game; the main thread's tick empties the caches
    }
    return p;
}

// Returns up to n blocks of a bin to the game, under one hold of its locks (in the game's order).
static void return_blocks(Cache* c, Bin* b, uint32_t n, size_t usable)
{
    EnterCriticalSection(pool_lock);
    EnterCriticalSection(heap_lock);
    for (; n && b->count; n--)
    {
        pool_free(pool, b->slots[--b->count]);
        c->bytes -= usable;
    }
    LeaveCriticalSection(heap_lock);
    LeaveCriticalSection(pool_lock);
}

// Main thread: stops a cache and returns its blocks to the game.
static void empty(Cache* c)
{
    lock_wait(c);
    c->enabled = 0;
    for (int a = 0; a < 2; a++)
        for (uint32_t bin = 1; bin < BINS; bin++)
            if (c->bins[a][bin].count)
                return_blocks(c, &c->bins[a][bin], UINT32_MAX, (size_t)bin * 8);
    unlock(c);
}

// A miss: the game's block for this request, plus a few more of the same request for the next ones.
static void* refill(Cache* c, size_t size, size_t align, size_t need)
{
    uint32_t extra = need <= 256 ? 7 : need <= 1024 ? 3 : 1;
    EnterCriticalSection(pool_lock);
    EnterCriticalSection(heap_lock);
    void* result = pool_allocate(pool, size, align);
    for (; result && extra; extra--)
    {
        if (c->bytes + need > THREAD_BYTES)
            break;
        void* p = pool_allocate(pool, size, align);
        if (!p)
            break;
        size_t usable = block_size(pool, p) & ~(size_t)7;
        Bin* b;
        if (usable < 8 || usable > MAX_CACHED || !bin_room(b = bin_of(c, p, usable), (uint32_t)(usable >> 3)))
        {
            pool_free(pool, p);
            break;
        }
        push(c, b, p, usable);
    }
    LeaveCriticalSection(heap_lock);
    LeaveCriticalSection(pool_lock);
    return result;
}

static size_t rounded(size_t size, size_t align)
{
    size_t need = size ? size : 1;
    if (need < align)
        need = align;
    return (need + 7) & ~(size_t)7;
}

static void* cached_allocate(size_t size, size_t align)
{
    size_t need = rounded(size, align);
    Cache* c;
    if (need > MAX_CACHED || align > 16 || (align & (align - 1)) || !(c = get_cache()) || !try_lock(c))
        return NULL;
    void* p = NULL;
    if (c->enabled && ((p = pop(c, (uint32_t)(need >> 3), align, need)) != NULL
                       || (p = refill(c, size, align, need)) != NULL))
        count_allocation();
    unlock(c);
    return p;
}

static void* game_allocate(uint8_t* self, size_t size, size_t align)
{
    return ((AllocFn)game_vtable[SLOT_ALLOCATE])(self, size, align);
}

static void* __fastcall our_allocate(uint8_t* self, size_t size, size_t align)
{
    void* p = NULL;
    if (self == object && listed(staging_alloc_at, STAGING_ALLOCS, _ReturnAddress()))
    {
        _InterlockedIncrement(&staging_in_flight);
        if (on && (p = arena_alloc(size, align)) != NULL)
            count_allocation();
        _InterlockedDecrement(&staging_in_flight);
    }
    if (!p && on && self == object)
        p = cached_allocate(size, align);
    return p ? p : game_allocate(self, size, align);
}

static int cached_free(void* p)
{
    Cache* c = get_cache();
    if (!c || !try_lock(c))
        return 0;
    int done = 0;
    size_t usable = c->enabled ? block_size(pool, p) & ~(size_t)7 : 0;
    if (usable >= 8 && usable <= MAX_CACHED)
    {
        uint32_t bin = (uint32_t)(usable >> 3);
        Bin* b = bin_of(c, p, usable);
        for (uint32_t i = 0; i < b->count && !done; i++)
            if (b->slots[i] == p)
            {
                // freed twice: it is already cached, and handing it out twice would give it two owners
                c->double_frees++;
                done = 1;
            }
        if (!done && b->slots && (b->count >= b->cap || c->bytes + usable > THREAD_BYTES))
            return_blocks(c, b, b->count / 2 + 1, usable);
        if (!done && c->bytes + usable <= THREAD_BYTES && bin_room(b, bin))
        {
            push(c, b, p, usable);
            done = 1;
        }
    }
    unlock(c);
    return done;
}

static void leave_if_done(void);

static void free_from(uint8_t* self, void* p, void* caller)
{
    if (!p)
        return;
    if (arena_owns(p))
    {
        arena_free(p);
        if (state == STATE_LEAVING)
            leave_if_done();
    }
    else if (!on || self != object || listed(staging_free_at, STAGING_FREES, caller) || !cached_free(p))
        ((FreeFn)game_vtable[SLOT_FREE])(self, p);
}

static void __fastcall our_free(uint8_t* self, void* p) { free_from(self, p, _ReturnAddress()); }

static size_t __fastcall our_size(uint8_t* self, void* p)
{
    if (p && arena_owns(p))
        return arena_size(p);
    return ((SizeFn)game_vtable[SLOT_SIZE])(self, p);
}

// As the game reallocates: a new block, the old contents copied, the old block freed; a zero size only frees.
static void* __fastcall our_reallocate(uint8_t* self, void* p, size_t size, size_t align)
{
    int arena = p && arena_owns(p);
    if (!arena && (!on || self != object))
        return ((ReallocFn)game_vtable[SLOT_REALLOCATE])(self, p, size, align);
    void* q = NULL;
    if (size)
    {
        q = arena ? NULL : cached_allocate(size, align);
        if (!q)
            q = game_allocate(self, size, align);
    }
    if (q && p)
    {
        size_t old = arena ? arena_size(p) : block_size(pool, p);
        memcpy(q, p, size < old ? size : old);
    }
    free_from(self, p, _ReturnAddress());
    return q;
}

// The allocator is torn down, cached blocks with it.
static void __fastcall our_cleanup(uint8_t* self)
{
    if (self == object)
    {
        InterlockedExchange(&on, 0);
        AcquireSRWLockShared(&caches_lock);
        for (Cache* c = caches; c; c = c->next)
        {
            lock_wait(c);
            for (int a = 0; a < 2; a++)
                for (uint32_t bin = 0; bin < BINS; bin++)
                    c->bins[a][bin].count = 0;
            c->bytes = 0;
            c->enabled = 0;
            unlock(c);
        }
        ReleaseSRWLockShared(&caches_lock);
        spinning = 0;        // its locks go with it
        state = STATE_OFF;   // the allocator is gone with this call: nothing to put back
    }
    ((CleanupFn)game_vtable[SLOT_CLEANUP])(self);
}

// The game's allocator functions this relies on (game build 2026.11.25).
typedef struct Expected { uint32_t slot; LpCode code; } Expected;
static const Expected hybrid_code[] = {
    { SLOT_CLEANUP, { 0x27, 0xDBE56674D737086Full, { 0 } } },
    { SLOT_ALLOCATE, { 0x1B, 0x48B7DA91C9E722A0ull, { 0 } } },
    { SLOT_REALLOCATE, { 0x20, 0xBEEF36F769143C09ull, { 0 } } },
    { SLOT_FREE, { 0x0E, 0x7BF365E5B25C4E12ull, { 0 } } },
    { SLOT_SIZE, { 0x0E, 0x7BF38DE5B25C920Aull, { 0 } } },
};
static const Expected pool_code[] = {
    { SLOT_ALLOCATE, { 0x1F9, 0x79E299188F913D49ull, { 0x5C, 0x72, 0x7A, 0x86, 0x1DD } } },
    { SLOT_REALLOCATE, { 0xB7, 0x06B78BCB7667D38Bull, { 0x3E, 0x7B, 0x95 } } },
    { SLOT_FREE, { 0x1C0, 0x388D9EEE6B8C574Eull, { 0x5, 0x27, 0x41, 0x5D, 0x6F, 0xD0, 0x1AC } } },
    { SLOT_SIZE, { 0x4F, 0xCB8DE972AE74AE26ull, { 0 } } },
};
static const Expected heap_code[] = {
    { SLOT_ALLOCATE, { 0x1CB, 0x68596D01D767F981ull,
      { 0x32, 0x55, 0x7B, 0xA8, 0xD3, 0x150, 0x16E, 0x1B7, 0x1C0, 0x1C7 } } },
    { SLOT_REALLOCATE, { 0xA6, 0xB7B5D489B0FC555Cull, { 0x2C, 0x6D, 0x84 } } },
    { SLOT_FREE, { 0x1EB, 0x3AD992DE45255EC8ull,
      { 0x5, 0x2C, 0x3D, 0x52, 0x60, 0x8D, 0x98, 0xD7, 0xF6, 0x101, 0x1D2 } } },
};

static int matches(void** vtable, const Expected* code, uint32_t count)
{
    for (uint32_t i = 0; i < count; i++)
        if (!lp_code_is(vtable[code[i].slot], &code[i].code))
            return 0;
    return 1;
}

static void switch_on(void)
{
    InterlockedExchange(&tripped, 0);
    AcquireSRWLockShared(&caches_lock);
    for (Cache* c = caches; c; c = c->next)
    {
        lock_wait(c);
        c->enabled = !c->dead;
        unlock(c);
    }
    ReleaseSRWLockShared(&caches_lock);
    if (!spinning)
    {
        pool_spin = SetCriticalSectionSpinCount(pool_lock, LOCK_SPIN);
        heap_spin = SetCriticalSectionSpinCount(heap_lock, LOCK_SPIN);
        spinning = 1;
    }
    InterlockedExchange(&on, 1);
}

static void switch_off(void)
{
    InterlockedExchange(&on, 0);
    AcquireSRWLockShared(&caches_lock);
    for (Cache* c = caches; c; c = c->next)
        empty(c);
    ReleaseSRWLockShared(&caches_lock);
    if (spinning)
    {
        SetCriticalSectionSpinCount(pool_lock, pool_spin);
        SetCriticalSectionSpinCount(heap_lock, heap_spin);
        spinning = 0;
    }
}

// The table below ours goes back once no arena block is out: their frees must find the arena. Some arena blocks live
// for minutes, so until then a switched-off patch passes everything on. The lock keeps an install from switching on
// between the count and the table going back.
static SRWLOCK state_lock = SRWLOCK_INIT;

static void leave_if_done(void)
{
    AcquireSRWLockExclusive(&state_lock);
    if (state == STATE_LEAVING && arena_outstanding() == 0)
    {
        state = STATE_OFF;
        InterlockedCompareExchangePointer((void* volatile*)object, game_vtable, &our_vtable[1]);   // unless wrapped
    }
    ReleaseSRWLockExclusive(&state_lock);
}

// A plugin reload of another build loads a new copy of this helper while the earlier one stays loaded, switched off
// and still in the allocator while its arena blocks are out. A new copy installs on top of it and passes through it.
// True when the allocator's table is such a copy's: every entry it does not replace is the game's.
static int earlier_copy(uint8_t* allocator, void** game_table)
{
    HMODULE owner = NULL, self = NULL;
    void** table = *(void***)allocator;
    DWORD flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    if (!GetModuleHandleExW(flags, (LPCWSTR)table[SLOT_ALLOCATE], &owner)
        || !GetModuleHandleExW(flags, (LPCWSTR)earlier_copy, &self) || owner == self)
        return 0;
    wchar_t path[MAX_PATH];
    DWORD n = GetModuleFileNameW(owner, path, MAX_PATH);
    const wchar_t* name = path + n;
    while (name > path && name[-1] != L'\\')
        name--;
    if (n == 0 || _wcsnicmp(name, L"lumina_native", 13) != 0 || table[-1] != game_table[-1])
        return 0;   // another tool's table
    for (int i = 0; i < SLOTS; i++)
        if (i != SLOT_CLEANUP && i != SLOT_ALLOCATE && i != SLOT_REALLOCATE && i != SLOT_FREE && i != SLOT_SIZE
            && table[i] != game_table[i])
            return 0;
    return 1;
}

// allocator: the temp allocator; sibling: another allocator of the same kind, whose table the temp one must share
// (another tool that replaced it is left alone).
LP_API int lp_memory_install(uint8_t* allocator, uint8_t* sibling)
{
    AcquireSRWLockExclusive(&state_lock);
    LONG was = state;
    if (was != STATE_OFF && allocator == object)
    {
        switch_on();   // still in place: switched off, or from a reload of the same build
        state = STATE_ON;
    }
    ReleaseSRWLockExclusive(&state_lock);
    if (was != STATE_OFF)
        return allocator == object ? LP_OK : LP_ERR_STATE;
    void** vtable = *(void***)sibling;
    void** below = *(void***)allocator;   // the game's table, or an earlier copy's
    if (below != vtable && !earlier_copy(allocator, vtable))
        return LP_ERR_STATE;
    const uint8_t* game = (const uint8_t*)GetModuleHandleW(NULL);
    for (uint32_t i = 0; i < STAGING_FREES; i++)
    {
        if (!lp_bytes_match(game + staging_frees[i] - 3, "FF 50 20"))
            return LP_ERR_BYTES;
        staging_free_at[i] = (uintptr_t)(game + staging_frees[i]);
    }
    for (uint32_t i = 0; i < STAGING_ALLOCS; i++)
    {
        if (!lp_bytes_match(game + staging_allocs[i] - 3, "FF 50 10"))
            return LP_ERR_BYTES;
        staging_alloc_at[i] = (uintptr_t)(game + staging_allocs[i]);
    }
    if (!matches(vtable, hybrid_code, sizeof hybrid_code / sizeof *hybrid_code)
        || !matches(*(void***)(allocator + HYBRID_POOL), pool_code, sizeof pool_code / sizeof *pool_code)
        || !matches(*(void***)(allocator + HYBRID_HEAP), heap_code, sizeof heap_code / sizeof *heap_code))
        return LP_ERR_BYTES;
    if (!arena_init() || (fls_index == FLS_OUT_OF_INDEXES && (fls_index = FlsAlloc(thread_exit)) == FLS_OUT_OF_INDEXES)
        || (!cache_heap && !(cache_heap = HeapCreate(0, 0, 0))))
        return LP_ERR_MEMORY;
    object = allocator;
    game_vtable = below;
    pool = allocator + HYBRID_POOL;
    pool_lock = (CRITICAL_SECTION*)(pool + POOL_LOCK);
    heap_lock = (CRITICAL_SECTION*)(allocator + HYBRID_HEAP + HEAP_LOCK);
    void** pool_vtable = *(void***)pool;
    pool_allocate = (AllocFn)pool_vtable[SLOT_ALLOCATE];
    pool_free = (FreeFn)pool_vtable[SLOT_FREE];
    block_size = (SizeFn)pool_vtable[SLOT_SIZE];
    our_vtable[0] = vtable[-1];
    for (int i = 0; i < SLOTS; i++)
        our_vtable[1 + i] = vtable[i];
    our_vtable[1 + SLOT_CLEANUP] = (void*)our_cleanup;
    our_vtable[1 + SLOT_ALLOCATE] = (void*)our_allocate;
    our_vtable[1 + SLOT_REALLOCATE] = (void*)our_reallocate;
    our_vtable[1 + SLOT_FREE] = (void*)our_free;
    our_vtable[1 + SLOT_SIZE] = (void*)our_size;
    switch_on();
    if (InterlockedCompareExchangePointer((void* volatile*)allocator, &our_vtable[1], below) != below)
    {
        switch_off();
        return LP_ERR_STATE;
    }
    state = STATE_ON;
    return LP_OK;
}

// Returns every cached block to the game; from then on everything passes to the game. Calls already inside ours, or
// made through a stale read of our table, work the same way: the helper never unloads.
LP_API int lp_memory_uninstall(void)
{
    if (state != STATE_ON)
        return LP_OK;
    switch_off();
    while (staging_in_flight)   // a staging allocation that saw on just before it was cleared
        _mm_pause();
    AcquireSRWLockExclusive(&state_lock);
    state = STATE_LEAVING;
    ReleaseSRWLockExclusive(&state_lock);
    leave_if_done();
    return LP_OK;
}

// Main thread, once a frame: the caches of threads that have exited, or all of them once tripped, go back to the game.
LP_API void lp_memory_tick(void)
{
    if (state != STATE_ON)
        return;
    arena_tick();
    int all = tripped && !on;
    AcquireSRWLockShared(&caches_lock);
    for (Cache* c = caches; c; c = c->next)
        if ((c->dead || all) && c->enabled)
            empty(c);
    ReleaseSRWLockShared(&caches_lock);
}

LP_API void lp_memory_set_verify(int enable) { InterlockedExchange(&verify, enable != 0); }

// blocks changed while cached, double frees caught, whether caching has stopped after a change
LP_API void lp_memory_stats(int64_t* out)
{
    out[0] = 0;
    out[1] = arena_double_frees();
    out[2] = tripped;
    AcquireSRWLockShared(&caches_lock);
    for (Cache* c = caches; c; c = c->next)
    {
        out[0] += c->mismatches;
        out[1] += c->double_frees;
    }
    ReleaseSRWLockShared(&caches_lock);
}
