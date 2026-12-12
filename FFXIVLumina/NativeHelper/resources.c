// Faster resource upkeep: the game's per-frame BeginFrame and EndFrame calls on every graphics resource. This walk
// makes the same calls in the same order, but skips a call that a known callee would return from at once, and once
// tracking is on visits only the resources that can ever need one. Tracking relies on every change to the list going
// through Link and Unlink; when the list's head is not where those left it, the next walk visits every node again. A
// callee it does not know is always called.
#include "lumina_native.h"

typedef void (*NotifyFn)(uint8_t* node);

#define RVA_END_WALK 0x227108     // the walks: EndFrame, EndFrame, BeginFrame
#define RVA_END_WALK2 0x22718C
#define RVA_BEGIN_WALK 0x227522
#define RVA_LINK 0x216890
#define RVA_UNLINK 0x2168F0

// What a known callee checks before it does anything.
enum Kind
{
    KIND_CALL = 0, KIND_EMPTY, KIND_BUFFER, KIND_INDEX, KIND_CONSTANT_END, KIND_TEXTURE_BEGIN, KIND_TEXTURE_END
};

// Known callees (game build 2026.11.25).
static const struct { uint32_t kind; LpCode code; } known[] = {
    { KIND_BUFFER, { 0x80, 0x2C58D92EA652A7E4ull, { 0x8, 0x4C } } },              // buffer BeginFrame
    { KIND_BUFFER, { 0x4B, 0xB4A507461508F926ull, { 0x8, 0x29 } } },              // buffer EndFrame
    { KIND_BUFFER, { 0x80, 0x8131EF41C23D35B4ull, { 0x8, 0x4C } } },              // vertex buffer BeginFrame
    { KIND_BUFFER, { 0x4B, 0xA3785E18544A48E6ull, { 0x8, 0x29 } } },              // vertex buffer EndFrame
    { KIND_INDEX, { 0x88, 0x832B853D32DD3787ull, { 0x8, 0x54 } } },               // index buffer BeginFrame
    { KIND_INDEX, { 0x50, 0x3249EA8DDDB9B8B5ull, { 0x8, 0x2E } } },               // index buffer EndFrame
    { KIND_CONSTANT_END, { 0xA4, 0xBAAC094541436ADAull, { 0xC, 0x30, 0x79 } } },  // constant buffer EndFrame
    { KIND_TEXTURE_BEGIN, { 0x108, 0x9152E35EFB43EEEEull, { 0x18, 0x34, 0x57, 0x63, 0x78, 0xEA } } },
    { KIND_TEXTURE_END, { 0x21F, 0xF915903570A54D2Bull,
      { 0x12, 0x3A, 0x49, 0x86, 0x8C, 0xD0, 0xFA, 0x109, 0x12E, 0x14A, 0x18C, 0x1CB, 0x1EF } } },
};

#define CACHE_SIZE 64           // distinct callees seen (a handful in practice)

static uint8_t** list_head;
static volatile LONG verify;

static struct { NotifyFn fn; uint32_t kind; } cache[CACHE_SIZE];
static uint32_t walks_since_check;

static int64_t stat_full_walks, stat_mismatches, stat_missed, stat_stale;

// Tracking. All of it is read and written with the game's list lock held: by Link and Unlink, and by the walk.
enum { TRACK_OFF, TRACK_SETTLING, TRACK_ON };
#define MAX_ACTIVE 4096
#define MAX_PENDING 65536
#define SETTLE_MS 1000          // after the patch, for any Link or Unlink that entered the lock the game's way
static volatile LONG track_state;
static ULONGLONG settle_since;
static CRITICAL_SECTION* list_lock;
static void (WINAPI* real_enter)(CRITICAL_SECTION*);
static uint32_t list_changes;   // Link and Unlink calls
static uint8_t* expected_head;  // where the list head is if every change went through Link or Unlink
static int needs_rebuild, walking;
static uint8_t* active[MAX_ACTIVE];   // the nodes that can do work, in list order
static uint32_t active_count, active_holes;
static uint8_t** pending;       // linked since the last walk, oldest first
static uint32_t pending_count;
static uint64_t filter[1024];   // bit per node hash: set if the node may be in active or pending

static uint32_t classify_uncached(NotifyFn fn)
{
    uint8_t code[3];
    if (!lp_safe_copy(code, (const void*)fn, 3))
        return KIND_CALL;
    if (code[0] == 0xC3 || (code[0] == 0xC2 && code[1] == 0 && code[2] == 0))
        return KIND_EMPTY;
    for (uint32_t k = 0; k < sizeof known / sizeof *known; k++)
        if (lp_code_is((const void*)fn, &known[k].code))
            return known[k].kind;
    return KIND_CALL;
}

static uint32_t classify(NotifyFn fn)
{
    uint32_t slot = ((uint32_t)((uintptr_t)fn >> 4) * 0x9E3779B1u) >> 26;   // 32-bit product: the top 6 bits
    for (uint32_t probe = 0; probe < CACHE_SIZE; probe++, slot = (slot + 1) & (CACHE_SIZE - 1))
    {
        if (cache[slot].fn == fn)
            return cache[slot].kind;
        if (!cache[slot].fn)
        {
            cache[slot].fn = fn;
            return cache[slot].kind = classify_uncached(fn);
        }
    }
    return KIND_CALL;
}

// Another plugin may hook a recognised function later: every 256 walks each one is checked again. Returns whether any
// changed.
static int recheck_cache(void)
{
    int changed = 0;
    for (uint32_t i = 0; i < CACHE_SIZE; i++)
        if (cache[i].fn && cache[i].kind != KIND_CALL)
        {
            uint32_t kind = classify_uncached(cache[i].fn);
            changed |= kind != cache[i].kind;
            cache[i].kind = kind;
        }
    return changed;
}

// Whether the callee can never act on the node: decided by what the game set when it created the resource.
static int idle_for_good(uint32_t kind, const uint8_t* node)
{
    uint32_t flags;
    switch (kind)
    {
    case KIND_EMPTY:
        return 1;
    case KIND_BUFFER:
        return (*(const uint32_t*)(node + 0x1C) & 0x11) == 0;
    case KIND_INDEX:
        flags = *(const uint32_t*)(node + 0x20);
        return (flags & 0x11) == 0 || (flags & 0x40) != 0;
    case KIND_CONSTANT_END:
        return (*(const uint32_t*)(node - 0x14) & 0x4000) == 0;
    case KIND_TEXTURE_BEGIN:
        return (*(const uint32_t*)(node + 0x3C) & 0x100010) != 0x100010;
    case KIND_TEXTURE_END:
        flags = *(const uint32_t*)(node + 0x3C);
        return (flags & 0x100010) != 0x100010 && (flags & 0x2000) == 0;
    default:
        return 0;
    }
}

// Whether the callee would return at once for the node now.
static int idle(uint32_t kind, const uint8_t* node)
{
    return idle_for_good(kind, node) || (kind == KIND_CONSTANT_END && *(const uint64_t*)(node + 0x30) == 0)
           || (kind == KIND_TEXTURE_END && *(const uint64_t*)(node + 0x48) == 0);
}

// Whether the node's BeginFrame (vtable +8) or EndFrame (+0x10) can ever do anything.
static int can_act(const uint8_t* node)
{
    NotifyFn* vtable = *(NotifyFn* const*)node;
    return !idle_for_good(classify(vtable[1]), node) || !idle_for_good(classify(vtable[2]), node);
}

static uint32_t filter_bit(const uint8_t* node)
{
    return (uint32_t)(((uintptr_t)node >> 4) * 0x9E3779B97F4A7C15ull >> 48);
}
static void filter_set(const uint8_t* node) { uint32_t b = filter_bit(node); filter[b >> 6] |= 1ull << (b & 63); }
static int filter_has(const uint8_t* node) { uint32_t b = filter_bit(node); return (filter[b >> 6] >> (b & 63)) & 1; }

static void filter_rebuild(void)
{
    memset(filter, 0, sizeof filter);
    for (uint32_t i = 0; i < active_count; i++)
        if (active[i])
            filter_set(active[i]);
    for (uint32_t i = 0; i < pending_count; i++)
        filter_set(pending[i]);
}

static void compact_active(void)
{
    uint32_t kept = 0;
    for (uint32_t i = 0; i < active_count; i++)
        if (active[i])
            active[kept++] = active[i];
    active_count = kept;
    active_holes = 0;
}

static int is_active(const uint8_t* node)
{
    if (!filter_has(node))
        return 0;
    for (uint32_t i = 0; i < active_count; i++)
        if (active[i] == node)
            return 1;
    return 0;
}

// An unlinked node leaves tracking. During a walk a callee may unlink one: its slot is emptied, not moved.
static void forget(const uint8_t* node)
{
    if (!filter_has(node))
        return;
    for (uint32_t i = pending_count; i-- > 0;)
        if (pending[i] == node)
        {
            memmove(pending + i, pending + i + 1, (size_t)(pending_count - i - 1) * sizeof *pending);
            pending_count--;
            return;
        }
    for (uint32_t i = 0; i < active_count; i++)
        if (active[i] == node)
        {
            if (walking)
            {
                active[i] = NULL;
                active_holes++;
            }
            else
            {
                memmove(active + i, active + i + 1, (size_t)(active_count - i - 1) * sizeof *active);
                active_count--;
            }
            return;
        }
}

// Link and Unlink come here in place of entering the list lock, with the node, before they change the list.
static void track_link(CRITICAL_SECTION* lock, uint8_t* node)
{
    real_enter(lock);
    list_changes++;
    if (track_state != TRACK_ON)
        return;
    if (*list_head != expected_head)
        needs_rebuild = 1;
    expected_head = node;
    if (needs_rebuild)
        return;
    if (pending_count >= MAX_PENDING)
    {
        needs_rebuild = 1;
        return;
    }
    pending[pending_count++] = node;
    filter_set(node);
}

static void track_unlink(CRITICAL_SECTION* lock, uint8_t* node)
{
    real_enter(lock);
    list_changes++;
    if (track_state != TRACK_ON)
        return;
    uint8_t* head = *list_head;
    if (head != expected_head)
        needs_rebuild = 1;
    // the head Unlink leaves
    if (*(uint8_t**)(node + 8) == NULL && (*(uint8_t**)(node + 0x10) != NULL || head == node))
        head = *(uint8_t**)(node + 0x10);
    expected_head = head;
    if (!needs_rebuild)
        forget(node);
}

// Classifies the nodes linked since the last walk. Newer nodes are nearer the head, so they go first, newest first.
static void drain_pending(void)
{
    if (pending_count == 0)
        return;
    uint32_t acting = 0;
    for (uint32_t i = 0; i < pending_count; i++)
        if (can_act(pending[i]))
            pending[acting++] = pending[i];
    if (active_count + acting > MAX_ACTIVE)
        needs_rebuild = 1;
    else if (acting)
    {
        memmove(active + acting, active, (size_t)active_count * sizeof *active);
        for (uint32_t i = 0; i < acting; i++)
            active[i] = pending[acting - 1 - i];
        active_count += acting;
    }
    pending_count = 0;
    filter_rebuild();
}

// Verify mode: every callee runs, and a call this walk would skip must leave the node's fields unchanged.
#define SNAP_BEFORE 0x20
#define SNAP_BYTES 0xA0
static void call_and_compare(NotifyFn fn, uint32_t kind, uint8_t* node)
{
    uint8_t before[SNAP_BYTES], tables[2][32];
    const uint8_t* table[2] = { NULL, NULL };
    uint8_t* from = kind == KIND_CONSTANT_END ? node - SNAP_BEFORE : node;
    size_t length = kind == KIND_CONSTANT_END ? SNAP_BYTES : SNAP_BYTES - SNAP_BEFORE;
    memcpy(before, from, length);
    if (kind == KIND_TEXTURE_BEGIN || kind == KIND_TEXTURE_END)
        for (int t = 0; t < 2; t++)
            if ((table[t] = *(const uint8_t**)(node + 0x90 + t * 8)) != NULL)
                memcpy(tables[t], table[t], 32);
    fn(node);
    int changed = memcmp(before, from, length) != 0;
    for (int t = 0; t < 2; t++)
        changed |= table[t] && memcmp(tables[t], table[t], 32) != 0;
    if (changed)
        stat_mismatches++;
}

// Called from the patched site with the game's list lock held; slot is the vtable byte offset (8 BeginFrame,
// 0x10 EndFrame). Follows node->next after each call, as the game does.
static void walk_tracked(uint32_t index)
{
    walking = 1;
    for (uint32_t i = 0; i < active_count; i++)
    {
        uint8_t* node = active[i];
        if (!node)
            continue;
        NotifyFn fn = (*(NotifyFn**)node)[index];
        if (!idle(classify(fn), node))
            fn(node);
    }
    walking = 0;
    if (active_holes)
        compact_active();
}

static void walk(uint32_t slot)
{
    if (++walks_since_check >= 256)
    {
        walks_since_check = 0;
        if (recheck_cache())
            needs_rebuild = 1;
    }
    const uint32_t index = slot / 8;
    const int checking = verify;
    if (track_state == TRACK_ON && !needs_rebuild && *list_head == expected_head)
    {
        drain_pending();
        if (!needs_rebuild && !checking)
        {
            walk_tracked(index);
            return;
        }
    }
    // Every node is visited. Tracking (re)starts from this walk when it is due; in verify mode it is checked instead.
    const int auditing = checking && track_state == TRACK_ON && !needs_rebuild && *list_head == expected_head;
    const int rebuilding = !auditing
        && ((track_state == TRACK_SETTLING && GetTickCount64() - settle_since >= SETTLE_MS)
            || (track_state == TRACK_ON && (needs_rebuild || *list_head != expected_head)));
    int overflow = 0;
    uint32_t seen = 0, changes = list_changes;
    if (rebuilding)
    {
        active_count = 0;
        active_holes = 0;
        pending_count = 0;
        needs_rebuild = 1;      // tracking ignores a Link or Unlink from a callee during this walk
    }
    walking = auditing;
    for (uint8_t* node = *list_head; node; node = *(uint8_t**)(node + 0x10))
    {
        if (rebuilding && can_act(node))
        {
            if (active_count < MAX_ACTIVE)
                active[active_count++] = node;
            else
                overflow = 1;
        }
        else if (auditing)
        {
            if (is_active(node))
                seen++;
            else if (can_act(node))
                stat_missed++;
        }
        NotifyFn fn = (*(NotifyFn**)node)[index];
        uint32_t kind = classify(fn);
        if (!idle(kind, node))
            fn(node);
        else if (checking)
            call_and_compare(fn, kind, node);
    }
    walking = 0;
    if (auditing)
    {
        if (active_holes)
            compact_active();
        if (seen < active_count)
            stat_stale++;       // a tracked node is no longer in the list
    }
    if (rebuilding)
    {
        filter_rebuild();
        expected_head = *list_head;
        needs_rebuild = overflow || list_changes != changes;   // a node a callee unlinked may still be in active
        track_state = TRACK_ON;
    }
    stat_full_walks++;
}

// The walks: a jmp to a stub replaces the loop's first instruction, or its test and je, whichever lies in one aligned
// word; the stub walks and goes on after the loop with rbx = 0, as the loop leaves it. Link and Unlink: their call
// into the list lock is pointed at a stub that passes the node on to track_link or track_unlink.
#define SITES 5
static LpSite sites[SITES];

static const char WALK[] = "48 8B 1D ?? ?? ?? ?? 48 85 DB 74";
static const char ENTER_LOCK[] = "40 53 48 83 EC 20 48 8B D9 48 8D 0D ?? ?? ?? ?? FF 15";
static const char LINK_BODY[] = "48 8B 05";                                 // mov rax, [head]
static const char UNLINK_BODY[] = "48 8B 4B 08 33 D2 48 8B 43 10";

static int is_walk(const uint8_t* at)
{
    return lp_bytes_match(at, WALK) && (uint8_t**)(at + 7 + *(const int32_t*)(at + 3)) == list_head;
}

static int prepare_walk(LpSite* site, uint8_t* at, uint32_t slot, LpAsm* a)
{
    uint8_t* stub = a->at;
    lp_emit(a, "B9"); lp_emit_u32(a, slot);                                    // mov ecx, slot
    lp_emit(a, "48 B8"); lp_emit_u64(a, (uint64_t)(uintptr_t)walk);           // mov rax, walk
    lp_emit(a, "FF D0 31 DB E9");                                              // call rax; xor ebx, ebx; jmp
    lp_emit_rel32(a, at + 12 + (int8_t)at[11]);                                // after the loop
    uint8_t* jump = ((uintptr_t)at & 7) == 0 ? at : at + 7;
    uint8_t bytes[7] = { 0xE9, 0, 0, 0, 0, 0xCC, 0xCC };   // over the mov, its last bytes are never reached
    *(int32_t*)(bytes + 1) = (int32_t)(stub - (jump + 5));
    return lp_site(site, jump, bytes, jump == at ? 7 : 5);
}

static int prepare_enter(LpSite* site, uint8_t* fn, void* track, LpAsm* a, uint8_t** slot)
{
    CRITICAL_SECTION* lock = (CRITICAL_SECTION*)(fn + 0x10 + *(const int32_t*)(fn + 0x0C));
    void (WINAPI* enter)(CRITICAL_SECTION*) =
        *(void (WINAPI**)(CRITICAL_SECTION*))(fn + 0x16 + *(const int32_t*)(fn + 0x12));
    if ((list_lock && lock != list_lock) || (real_enter && enter != real_enter))
        return LP_ERR_BYTES;
    list_lock = lock;
    real_enter = enter;
    uint8_t* stub = a->at;
    lp_emit(a, "48 89 DA 48 B8");                                              // mov rdx, rbx; mov rax, track
    lp_emit_u64(a, (uint64_t)(uintptr_t)track);
    lp_emit(a, "FF E0");                                                       // jmp rax
    *(uint8_t**)*slot = stub;
    int32_t disp = (int32_t)(*slot - (fn + 0x16));
    *slot += 8;
    return lp_site(site, fn + 0x12, &disp, 4);
}

static int prepare(uint8_t* game)
{
    uint8_t* link = game + RVA_LINK;
    uint8_t* unlink = game + RVA_UNLINK;
    uint8_t* load = game + RVA_END_WALK;
    list_head = (uint8_t**)(load + 7 + *(const int32_t*)(load + 3));
    if (!is_walk(load) || !is_walk(game + RVA_END_WALK2) || !is_walk(game + RVA_BEGIN_WALK)
        || !lp_bytes_match(link, ENTER_LOCK) || !lp_bytes_match(unlink, ENTER_LOCK)
        || !lp_bytes_match(link + 0x16, LINK_BODY)
        || (uint8_t**)(link + 0x1D + *(const int32_t*)(link + 0x19)) != list_head
        || !lp_bytes_match(unlink + 0x16, UNLINK_BODY))
    {
        list_head = NULL;
        return LP_ERR_BYTES;
    }
    if (!pending && !(pending = (uint8_t**)VirtualAlloc(NULL, (size_t)MAX_PENDING * sizeof *pending,
                                                        MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)))
        return LP_ERR_MEMORY;
    uint8_t* page = lp_stub_page(load);
    if (!page)
        return LP_ERR_MEMORY;
    LpAsm a = { page, page };
    uint8_t* slot = page + 0x800;   // the stubs' addresses for the redirected calls
    int result = prepare_walk(&sites[0], load, 0x10, &a);
    if (result == LP_OK)
        result = prepare_walk(&sites[1], game + RVA_END_WALK2, 0x10, &a);
    if (result == LP_OK)
        result = prepare_walk(&sites[2], game + RVA_BEGIN_WALK, 0x08, &a);
    if (result == LP_OK)
        result = prepare_enter(&sites[3], link, (void*)(uintptr_t)track_link, &a, &slot);
    if (result == LP_OK)
        result = prepare_enter(&sites[4], unlink, (void*)(uintptr_t)track_unlink, &a, &slot);
    lp_stub_seal(page);
    if (result != LP_OK)
    {
        list_head = NULL;   // prepared again on the next try
        memset(sites, 0, sizeof sites);
    }
    return result;
}

LP_API int lp_resources_install(uint8_t* game)
{
    int result = list_head ? LP_OK : prepare(game);
    if (result == LP_OK)
        result = lp_sites_apply(sites, SITES);
    if (result != LP_OK)
        return result;
    // A Link or Unlink that read the call's old address is not seen: tracking starts from a walk a second from now.
    real_enter(list_lock);
    track_state = TRACK_SETTLING;
    settle_since = GetTickCount64();
    LeaveCriticalSection(list_lock);
    return LP_OK;
}

// With tracking off the patched code does what the game's does, so a site that is not back yet does no harm.
LP_API int lp_resources_uninstall(void)
{
    if (list_lock)
    {
        real_enter(list_lock);
        track_state = TRACK_OFF;
        LeaveCriticalSection(list_lock);
    }
    return lp_sites_revert(sites, SITES);
}

LP_API void lp_resources_set_verify(int on) { verify = on != 0; }

// walks of every node, then from verify mode: calls that changed what a skipped call would not, nodes tracking
// missed, walks that found a tracked node gone from the list
LP_API void lp_resources_stats(int64_t* out)
{
    out[0] = stat_full_walks;
    out[1] = stat_mismatches;
    out[2] = stat_missed;
    out[3] = stat_stale;
}
