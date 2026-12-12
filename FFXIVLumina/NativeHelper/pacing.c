// Even frame pacing with V-Sync on, for G-SYNC and FreeSync displays: each present is held to a fixed schedule, at the
// game's frame rate limit when it is below the refresh rate, else a few frames per second under the refresh rate
// (refresh - refresh^2 / 3600, as NVIDIA Reflex does), so every frame stays inside the display's variable refresh
// range. The game's own limiter is skipped. The wait is a high-resolution timer and a short spin. V-Sync off is left
// alone.
#include "lumina_native.h"

#define RVA_PRESENT 0x21B750        // the game's present
#define RVA_LIMIT_CHECK 0x21B7D8    // the game's frame rate limiter: whether it runs
#define DEVICE_SWAPCHAIN 0x70
#define DEVICE_MODE 0xA4            // 1: V-Sync
#define DEVICE_LIMIT 0xAC           // frame rate limit (u16), 0 for none
#define DEVICE_FULLSCREEN 0x9C8
#define DEVICE_MODE_INDEX 0x9E0
#define DEVICE_WINDOW_REFRESH 0x9F0
#define DEVICE_MODES 0x9F8          // display modes: begin, end; 0x2C bytes each, refresh numerator, denominator at +8
#define MODE_SIZE 0x2C

// The start of the present, up to its load of the device; and the limit check (from 13 bytes before it).
static const char present_bytes[] =
    "4C 8B DC 53 57 41 57 48 81 EC 90 00 00 00 48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 84 24 80 00 00 00 4C 8B 05";
static const uint8_t CMP_R14D_R14D[] = { 0x45, 0x39, 0xF6 };   // in place of test r14d, r14d
static const char limit_bytes[] = "45 0F B7 B0 AC 00 00 00 BF 01 00 00 00 45 85 F6 0F 84 42 01 00 00";

static uint8_t* const* device_at;   // the graphics device singleton, as the present loads it
static uint8_t* stub;
static LpSite sites[2];             // the present's entry, the limit check
static volatile LONG pacing;
static HANDLE timer;
static LONGLONG frequency, spin_ticks, next_present;
static volatile LONG64 held, late;

static LONGLONG now(void)
{
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return t.QuadPart;
}

// The refresh rate the game's own limit compares against: the display mode's in exclusive fullscreen, else the
// window's.
static uint32_t refresh_rate(const uint8_t* device)
{
    if (!device[DEVICE_FULLSCREEN])
        return *(const uint32_t*)(device + DEVICE_WINDOW_REFRESH);
    const uint8_t* begin = *(uint8_t* const*)(device + DEVICE_MODES);
    const uint8_t* end = *(uint8_t* const*)(device + DEVICE_MODES + 8);
    uint64_t index = (uint64_t)(int64_t) * (const int32_t*)(device + DEVICE_MODE_INDEX);
    if (!begin || end < begin || index >= (uint64_t)(end - begin) / MODE_SIZE)
        return 0;
    uint32_t numerator = *(const uint32_t*)(begin + index * MODE_SIZE + 8);
    uint32_t denominator = *(const uint32_t*)(begin + index * MODE_SIZE + 12);
    return denominator ? numerator / denominator : 0;
}

static void wait_until(LONGLONG deadline)
{
    for (LONGLONG left; (left = deadline - now()) > 0;)
    {
        if (timer && left > spin_ticks)
        {
            LARGE_INTEGER due;   // relative, in 100 ns units
            due.QuadPart = -((left - spin_ticks) * 10000000 / frequency);
            if (due.QuadPart < 0 && SetWaitableTimerEx(timer, &due, 0, NULL, NULL, NULL, 0))
            {
                WaitForSingleObject(timer, INFINITE);
                continue;
            }
        }
        _mm_pause();
    }
}

// Called by the stub at the start of the game's present, on the thread that presents.
static void pace(const uint8_t* swapchain)
{
    if (!pacing)
        return;
    const uint8_t* device = *(uint8_t* const volatile*)device_at;
    if (!device || *(uint8_t* const*)(device + DEVICE_SWAPCHAIN) != swapchain)
        return;
    uint32_t refresh = refresh_rate(device);
    if (*(const int32_t*)(device + DEVICE_MODE) != 1 || refresh == 0 || refresh > 1000)   // not a refresh rate
    {
        next_present = 0;
        return;
    }
    uint32_t limit = *(const uint16_t*)(device + DEVICE_LIMIT);
    uint64_t millihertz = limit && limit < refresh ? limit * 1000ull
                                                   : refresh * 1000ull - refresh * refresh * 1000ull / 3600;
    LONGLONG period = (LONGLONG)(frequency * 1000 / (LONGLONG)millihertz);
    LONGLONG t = now();
    // a late frame starts a new schedule rather than shortening the next ones, which would make them uneven
    if (next_present == 0 || t >= next_present || next_present - t > period)
    {
        if (next_present && t >= next_present)
            late++;
        next_present = t;
    }
    else
    {
        wait_until(next_present);
        held++;
    }
    next_present += period;
}

// The game's limiter only acts with V-Sync on, where pace() holds the game's presents to the limit instead.
LP_API int lp_pacing_install(uint8_t* game)
{
    uint8_t* entry = game + RVA_PRESENT;
    uint8_t* limit = game + RVA_LIMIT_CHECK;
    if (!stub)
    {
        if (!lp_bytes_match(entry, present_bytes) || !lp_bytes_match(limit - 13, limit_bytes))
            return LP_ERR_BYTES;
        device_at = (uint8_t* const*)(entry + 39 + *(const int32_t*)(entry + 35));
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        frequency = f.QuadPart;
        spin_ticks = frequency / 2000;   // the timer wakes up to about half a millisecond late; spin the rest
        timer = CreateWaitableTimerExW(NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        if (!timer)
            timer = CreateWaitableTimerExW(NULL, NULL, 0, TIMER_ALL_ACCESS);
        // the stub: pace() with rcx (the present's only argument) kept, then the five bytes the jump replaces, and back
        // after them
        uint8_t* page = lp_stub_page(entry);
        if (!page)
            return LP_ERR_MEMORY;
        LpAsm a = {page};
        lp_emit(&a, "51 48 83 EC 20 48 B8");
        lp_emit_u64(&a, (uint64_t)(uintptr_t)pace);
        lp_emit(&a, "FF D0 48 83 C4 20 59 4C 8B DC 53 57 E9");
        lp_emit_rel32(&a, entry + 5);
        lp_stub_seal(page);
        // a jump to the stub over those five bytes, and the limit check made to always skip the game's limiter
        uint8_t jump[5] = {0xE9};
        *(int32_t*)(jump + 1) = (int32_t)(page - (entry + 5));
        int result = lp_site(&sites[0], entry, jump, 5);
        if (result == LP_OK)
            result = lp_site(&sites[1], limit, CMP_R14D_R14D, 3);
        if (result != LP_OK)
            return result;
        stub = page;
    }
    next_present = 0;
    _InterlockedExchange(&pacing, 1);
    int result = lp_sites_apply(sites, 2);
    if (result != LP_OK)
        _InterlockedExchange(&pacing, 0);
    return result;
}

// A thread inside the stub finishes normally: the stub and this DLL are never freed, and pace does nothing once pacing
// is 0.
LP_API int lp_pacing_uninstall(void)
{
    _InterlockedExchange(&pacing, 0);
    return lp_sites_revert(sites, 2);
}

// presents held back, presents that came after their slot
LP_API void lp_pacing_stats(int64_t* out)
{
    out[0] = held;
    out[1] = late;
}
