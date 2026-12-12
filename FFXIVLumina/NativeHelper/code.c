// Shared tools: matching the game's code, writing to it, and small executable stubs next to it.
#include "lumina_native.h"

LP_API int lp_version(void) { return LP_ABI_VERSION; }

// ---- stubs near the game's code ----

#define REGION_SIZE 0x10000
#define PAGE 0x1000

static SRWLOCK stub_lock = SRWLOCK_INIT;
static uint8_t* stub_region;
static uint32_t stub_used;   // pages handed out from stub_region

#define GRANULE_DOWN(x) ((uintptr_t)(x) & ~(uintptr_t)(REGION_SIZE - 1))
#define GRANULE_UP(x) GRANULE_DOWN((uintptr_t)(x) + REGION_SIZE - 1)

// The lowest free 64 KiB granule within rel32 reach of close_to.
static uint8_t* reserve_near(uintptr_t close_to)
{
    const uintptr_t reach = 0x7FF00000;
    MEMORY_BASIC_INFORMATION mbi;
    const uintptr_t end = close_to + reach;
    for (uintptr_t at = GRANULE_UP(close_to > reach ? close_to - reach : REGION_SIZE); at + REGION_SIZE < end;)
    {
        if (!VirtualQuery((void*)at, &mbi, sizeof mbi))
            return NULL;
        uintptr_t region_end = (uintptr_t)mbi.BaseAddress + mbi.RegionSize;
        if (mbi.State == MEM_FREE && region_end - at >= REGION_SIZE)
        {
            void* p = VirtualAlloc((void*)at, REGION_SIZE, MEM_RESERVE, PAGE_NOACCESS);
            if (p)
                return (uint8_t*)p;
        }
        at = GRANULE_UP(region_end);
    }
    return NULL;
}

uint8_t* lp_stub_page(const void* close_to)
{
    uint8_t* page = NULL;
    AcquireSRWLockExclusive(&stub_lock);
    intptr_t distance = stub_region ? (intptr_t)(stub_region - (const uint8_t*)close_to) : 0;
    if (!stub_region || stub_used == REGION_SIZE / PAGE || distance > 0x7FF00000 || distance < -0x7FF00000)
    {
        stub_region = reserve_near((uintptr_t)close_to);
        stub_used = 0;
    }
    if (stub_region)
    {
        page = (uint8_t*)VirtualAlloc(stub_region + stub_used * PAGE, PAGE, MEM_COMMIT, PAGE_READWRITE);
        if (page)
        {
            stub_used++;
            memset(page, 0xCC, PAGE);
        }
    }
    ReleaseSRWLockExclusive(&stub_lock);
    return page;
}

void lp_stub_seal(uint8_t* page)
{
    DWORD old;
    VirtualProtect(page, PAGE, PAGE_EXECUTE_READ, &old);
    FlushInstructionCache(GetCurrentProcess(), page, PAGE);
}

// ---- writing the game's code ----

// Every write stops the process's other threads first and happens only while none of them is stopped inside the bytes
// being changed: a thread stopped there would resume in the middle of an instruction that no longer exists, whatever
// the old and new instructions are. Return addresses are not checked: a patch that redirects a call must keep the
// call's length, so the game's return address stays an instruction boundary (lumina_native.h).
#define MAX_THREADS 1024

typedef struct Quiet { HANDLE threads[MAX_THREADS]; uint32_t count; } Quiet;

static void resume_all(Quiet* q)
{
    for (uint32_t i = 0; i < q->count; i++)
    {
        ResumeThread(q->threads[i]);
        CloseHandle(q->threads[i]);
    }
    q->count = 0;
}

typedef LONG (NTAPI* NextThreadFn)(HANDLE process, HANDLE thread, ACCESS_MASK access, ULONG attributes, ULONG flags,
                                    HANDLE* next);
typedef LONG (NTAPI* QueryThreadFn)(HANDLE thread, ULONG what, void* out, ULONG size, ULONG* written);

// SYSTEM_THREAD_INFORMATION (NtQueryInformationThread class 40): the thread's scheduling state and why it waits.
typedef struct ThreadState
{
    LARGE_INTEGER times[3];
    ULONG wait_time;
    void* start;
    void* ids[2];
    LONG priority, base_priority;
    ULONG switches, state, wait_reason;
} ThreadState;
#define STATE_WAITING 5
#define WAIT_FREE_PAGE 1
#define WAIT_PAGE_IN 2
#define WAIT_SUSPENDED 5
#define WAIT_WR_FREE_PAGE 8
#define WAIT_WR_PAGE_IN 9
#define STATUS_NO_MORE_ENTRIES ((LONG)0x8000001AL)

// A suspended thread stops only once it is back in user mode. One that waits in the kernel stays there until it is
// resumed and cannot run any code of the process before then, and the place it returns to is the system call it made,
// never the game's code; graphics driver threads often wait like this for seconds. A page fault is the exception: the
// thread returns to the faulting instruction, which may be one being changed. So a suspended thread is outside the
// changed bytes if it waits in the kernel for anything but a page; once it has stopped, its instruction pointer
// decides. If every thread is not one or the other within STOP_WAIT_MS, the attempt fails (all threads run again) and
// the write is retried, for at most WRITE_WAIT_MS.
#define STOP_WAIT_MS 50
#define WRITE_WAIT_MS 100

static int waits_for_page(ULONG reason)
{
    return reason == WAIT_FREE_PAGE || reason == WAIT_PAGE_IN || reason == WAIT_WR_FREE_PAGE || reason == WAIT_WR_PAGE_IN;
}

static BOOL suspended_outside(QueryThreadFn query, HANDLE thread, const LpSite* sites, int n, ULONGLONG deadline)
{
    do
    {
        ThreadState t;
        if (query(thread, 40, &t, sizeof t, NULL) >= 0 && t.state == STATE_WAITING)
        {
            if (t.wait_reason == WAIT_SUSPENDED)
            {
                CONTEXT c;
                c.ContextFlags = CONTEXT_CONTROL;
                if (!GetThreadContext(thread, &c))
                    return FALSE;
                for (int i = 0; i < n; i++)
                    if (c.Rip - (DWORD64)(uintptr_t)sites[i].word < 8)
                        return FALSE;
                return TRUE;
            }
            if (!waits_for_page(t.wait_reason))
                return TRUE;
        }
        SwitchToThread();
    } while (GetTickCount64() < deadline);
    return FALSE;
}

// Stops every other thread of the process; TRUE if none of them is inside a site's word. On FALSE all are
// running again. Threads are walked with NtGetNextThread (only this process's threads, no system-wide snapshot).
static BOOL stop_outside(Quiet* q, const LpSite* sites, int n)
{
    static NextThreadFn next_thread;
    static QueryThreadFn query;
    if (!next_thread)
    {
        HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
        next_thread = (NextThreadFn)(void*)GetProcAddress(ntdll, "NtGetNextThread");
        query = (QueryThreadFn)(void*)GetProcAddress(ntdll, "NtQueryInformationThread");
    }
    if (!next_thread || !query)
        return FALSE;
    q->count = 0;
    DWORD self = GetCurrentThreadId();
    BOOL clear = TRUE;
    ULONGLONG deadline = GetTickCount64() + STOP_WAIT_MS;
    HANDLE h = NULL, next;
    while (clear)
    {
        LONG status = next_thread(GetCurrentProcess(), h, THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT
                                      | THREAD_QUERY_INFORMATION, 0, 0, &next);
        if (status < 0)
        {
            clear = status == STATUS_NO_MORE_ENTRIES;   // any other failure may have left threads unwalked
            break;
        }
        // the previous handle is kept while the thread it names is stopped, closed otherwise
        if (h && (q->count == 0 || q->threads[q->count - 1] != h))
            CloseHandle(h);
        h = next;
        DWORD id = GetThreadId(h);
        if (id == self)
            continue;
        if (q->count == MAX_THREADS || SuspendThread(h) == (DWORD)-1)
        {
            clear = q->count < MAX_THREADS;
            continue;
        }
        q->threads[q->count++] = h;
        clear = suspended_outside(query, h, sites, n, deadline);
    }
    if (h && (q->count == 0 || q->threads[q->count - 1] != h))
        CloseHandle(h);
    if (!clear)
        resume_all(q);
    return clear;
}

// Whether every site holds its original or patched bytes: no other tool has changed one.
static int held_by_us(const LpSite* sites, int n)
{
    for (int i = 0; i < n; i++)
    {
        uint64_t now = *(volatile uint64_t*)sites[i].word;
        if (now != sites[i].original && now != sites[i].patched)
            return 0;
    }
    return 1;
}

// Writes every site's patched bytes (on) or original bytes, all under one stop of the other threads: every site or,
// when one holds neither (another tool changed it), none.
static int write_sites(LpSite* sites, int n, int on)
{
    static Quiet q;   // large: one write at a time, under the lock
    static SRWLOCK lock = SRWLOCK_INIT;
    DWORD old[8];
    if (n > 8)
        return LP_ERR_STATE;
    AcquireSRWLockExclusive(&lock);   // also keeps two writes to one page from setting its protection under each other
    int result = held_by_us(sites, n) ? LP_OK : LP_ERR_STATE, protected_ = 0;
    while (result == LP_OK && protected_ < n)
        if (VirtualProtect(sites[protected_].word, 8, PAGE_EXECUTE_READWRITE, &old[protected_]))
            protected_++;
        else
            result = LP_ERR_STATE;
    if (result == LP_OK)
    {
        result = LP_ERR_BUSY;
        ULONGLONG start = GetTickCount64();
        for (int attempt = 0; GetTickCount64() - start < WRITE_WAIT_MS; attempt++)
        {
            if (stop_outside(&q, sites, n))
            {
                result = held_by_us(sites, n) ? LP_OK : LP_ERR_STATE;   // again: it may have changed since
                for (int i = 0; i < n && result == LP_OK; i++)
                {
                    *(volatile uint64_t*)sites[i].word = on ? sites[i].patched : sites[i].original;   // one store
                    FlushInstructionCache(GetCurrentProcess(), sites[i].word, 8);
                }
                resume_all(&q);
                break;
            }
            Sleep(attempt < 20 ? 0 : 1);
        }
    }
    while (protected_ > 0)   // in reverse, so a page shared by two sites gets its first protection back
    {
        protected_--;
        VirtualProtect(sites[protected_].word, 8, old[protected_], &old[protected_]);
    }
    ReleaseSRWLockExclusive(&lock);
    return result;
}

int lp_site(LpSite* site, uint8_t* at, const void* bytes, size_t n)
{
    uint8_t* word = (uint8_t*)((uintptr_t)at & ~(uintptr_t)7);
    if (at + n > word + 8)
        return LP_ERR_ALIGN;
    uint8_t patched[8];
    memcpy(patched, word, 8);
    memcpy(patched + (at - word), bytes, n);
    site->word = word;
    memcpy(&site->original, word, 8);
    memcpy(&site->patched, patched, 8);
    return LP_OK;
}

int lp_sites_apply(LpSite* sites, int n) { return write_sites(sites, n, 1); }
int lp_sites_revert(LpSite* sites, int n) { return sites[0].word ? write_sites(sites, n, 0) : LP_OK; }

// ---- matching and assembling code ----

static int hexval(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

// The next byte of "48 8B ?? ..." at *s: 0-255, ANY_BYTE for ??, or -1 at the end.
#define ANY_BYTE 256
static int next_byte(const char** s)
{
    while (**s == ' ')
        (*s)++;
    if (!(*s)[0] || !(*s)[1])
        return -1;
    int value = (*s)[0] == '?' ? ANY_BYTE : hexval((*s)[0]) << 4 | hexval((*s)[1]);
    *s += 2;
    return value;
}

int lp_bytes_match(const uint8_t* p, const char* hex)
{
    for (int b; (b = next_byte(&hex)) >= 0; p++)
        if (b != ANY_BYTE && *p != b)
            return 0;
    return 1;
}

int lp_code_is(const void* fn, const LpCode* code)
{
    uint8_t p[0x220];
    if (code->length > sizeof p || !lp_safe_copy(p, fn, code->length))
        return 0;
    uint64_t h = 0xcbf29ce484222325ull;   // FNV-1a 64
    for (uint32_t i = 0; i < code->length; i++)
    {
        uint8_t b = p[i];
        for (int m = 0; m < 14 && code->masks[m]; m++)
            if (i >= code->masks[m] && i < code->masks[m] + 4u)
                b = 0;
        h = (h ^ b) * 0x100000001b3ull;
    }
    return h == code->hash;
}

void lp_emit(LpAsm* a, const char* hex)
{
    for (int b; (b = next_byte(&hex)) >= 0;)
        *a->at++ = (uint8_t)b;
}

void lp_emit_u32(LpAsm* a, uint32_t v)
{
    memcpy(a->at, &v, 4);
    a->at += 4;
}

void lp_emit_u64(LpAsm* a, uint64_t v)
{
    memcpy(a->at, &v, 8);
    a->at += 8;
}

void lp_emit_rel32(LpAsm* a, const void* target)
{
    lp_emit_u32(a, (uint32_t)(int32_t)((const uint8_t*)target - (a->at + 4)));
}
