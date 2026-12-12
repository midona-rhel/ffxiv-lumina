// Lumina's native helper: replacements for a few of the game's hot engine paths that game threads call directly, so no
// managed code (and no .NET GC pause) is ever on those paths. Every replacement gives the same result as the game's
// code. The plugin loads this DLL once per process and never frees it: game threads may still be inside it after a
// patch is removed.
//
// Each patch <name> exports lp_<name>_install, lp_<name>_uninstall() and lp_<name>_stats(out), and may export
// lp_<name>_set_verify(on) and lp_<name>_tick() (main thread, once a frame).
#pragma once
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <intrin.h>
#include <stdint.h>

#define LP_API __declspec(dllexport)

// Bumped whenever an export or a struct below changes; the plugin refuses a DLL with another version.
#define LP_ABI_VERSION 2

// Results. A failed install changes nothing; an uninstall that returns LP_ERR_BUSY is tried again later.
#define LP_OK 0
#define LP_ERR_BYTES (-1)      // the code at a patch site is not what this build expects
#define LP_ERR_MEMORY (-2)     // no memory for a stub or a table
#define LP_ERR_ALIGN (-3)      // a site that must be written atomically is not 8-byte aligned
#define LP_ERR_STATE (-4)      // changed by another tool
#define LP_ERR_BUSY (-5)       // the game's threads did not stop in time, or still use what would be removed

// ---- safe_copy.c ----

// Copies n bytes if the whole range is readable: 1, else 0 (dst may then hold part of it).
LP_API int lp_safe_copy(void* dst, const void* src, size_t n);

// ---- code.c ----

// Whether the bytes at p match hex, such as "48 8B 05 ?? ?? ?? ??" (?? matches any byte).
int lp_bytes_match(const uint8_t* p, const char* hex);

// A function known by a hash of its first length bytes (at most 0x220, read safely), with the 4-byte field at each
// offset in masks hashed as zeros (addresses that differ between builds). masks ends at its first 0.
typedef struct LpCode { uint32_t length; uint64_t hash; uint16_t masks[14]; } LpCode;
int lp_code_is(const void* fn, const LpCode* code);

// Executable memory within +-2 GB of close_to, for stubs reached by rel32 jumps. Each call returns a fresh page that the
// caller fills once (lp_stub_seal) and never changes again.
uint8_t* lp_stub_page(const void* close_to);
void lp_stub_seal(uint8_t* page);

// One change to the game's code: 8 aligned bytes, written atomically while no other thread is stopped inside them. A
// patch that redirects one of the game's calls must keep that call's length (a 5-byte call stays 5 bytes, a 6-byte
// call [x] becomes a 6-byte call [rip+x]): a thread inside the patch returns to the game's return address, which must
// stay an instruction boundary after the game's bytes are put back.
typedef struct LpSite { uint8_t* word; uint64_t original, patched; } LpSite;
// Prepares a site that puts n bytes at at; they must lie in one aligned 8-byte word.
int lp_site(LpSite* site, uint8_t* at, const void* bytes, size_t n);
// Writes every site, or none; at most 8 sites.
int lp_sites_apply(LpSite* sites, int n);
// Puts every site back, or none (LP_ERR_BUSY: try again later); nothing to do before the first lp_site.
int lp_sites_revert(LpSite* sites, int n);

// Builds machine code into a buffer.
typedef struct LpAsm { uint8_t* p; uint8_t* at; } LpAsm;
void lp_emit(LpAsm* a, const char* hex);           // "48 81 EC B8 00 00 00"
void lp_emit_u32(LpAsm* a, uint32_t v);
void lp_emit_u64(LpAsm* a, uint64_t v);
void lp_emit_rel32(LpAsm* a, const void* target);  // rel32 to target, measured from the end of the field

// ---- staging_arena.c: memory for staging copies ----
int arena_init(void);
int arena_owns(const void* p);
void* arena_alloc(size_t size, size_t align);
void arena_free(void* p);
size_t arena_size(const void* p);
int64_t arena_outstanding(void);
void arena_tick(void);
int64_t arena_double_frees(void);
