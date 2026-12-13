// Copies memory that may not be readable, for the plugin's guarded reads of game objects (ModuleInfo.TryRead).
// Asking Windows first (VirtualQuery) costs tens of microseconds a call in the game; here the copy just runs, and a bad
// address is caught when it faults. The copying instruction is inline in this module, so the crash handlers that only
// look at faults in the game's own code leave the fault to the handler below.
#include "lumina_native.h"

static int filter(const EXCEPTION_RECORD* r, uintptr_t* guard_page)
{
    if (r->ExceptionCode == STATUS_GUARD_PAGE_VIOLATION && r->NumberParameters >= 2)
    {
        *guard_page = r->ExceptionInformation[1];
        return EXCEPTION_EXECUTE_HANDLER;
    }
    return r->ExceptionCode == EXCEPTION_ACCESS_VIOLATION || r->ExceptionCode == EXCEPTION_IN_PAGE_ERROR
        ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH;
}

// 1 if all n bytes were copied; 0 if the range is not readable (dst may then hold part of it).
LP_API int lp_safe_copy(void* dst, const void* src, size_t n)
{
    uintptr_t guard = 0;
    __try
    {
        __movsb((unsigned char*)dst, (const unsigned char*)src, n);
        return 1;
    }
    __except (filter((GetExceptionInformation())->ExceptionRecord, &guard))
    {
        // touching a guard page clears its guard (a thread stack's growth marker): set it again
        MEMORY_BASIC_INFORMATION info;
        DWORD old;
        if (guard && VirtualQuery((void*)guard, &info, sizeof info) && info.State == MEM_COMMIT
            && !(info.Protect & PAGE_GUARD))
            VirtualProtect((void*)(guard & ~(uintptr_t)0xFFF), 1, info.Protect | PAGE_GUARD, &old);
        return 0;
    }
}
