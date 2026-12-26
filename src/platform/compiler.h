/* compiler.h: the compiler surface of the C sources, in one place. Everything the core, toks_par and the tests need
 * beyond ISO C11 is spelled here once per compiler family: gcc and clang (clang-cl included: it defines __clang__),
 * MSVC's cl, and a plain ISO C fallback that any other compiler takes. Nothing here changes a result: every
 * definition is the same function of its arguments on every branch (docs/portable.md). */
#ifndef TOKS_COMPILER_H
#define TOKS_COMPILER_H

#include <stdint.h>

/* The table formats, the hashes and every unaligned load (toks_ld32) are little-endian by definition, and the code
 * reads them through the host's byte order. A big-endian build would compile and return other ids, so it is refused. */
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#  error "toks: big-endian targets are not supported (the table formats and loads are little-endian)"
#endif
/* layout.h pins the offsets of the tables and argument structs for 8-byte pointers (c and asm share them) */
#if UINTPTR_MAX != UINT64_MAX
#  error "toks: 32-bit targets are not supported (layout.h's struct offsets are for 8-byte pointers)"
#endif

/* TOKS_CC_ISO (a build may define it): take the ISO C spelling of everything below whatever the compiler is, so the
 * fallback every unknown compiler gets can be built and tested with a known one. */
#if defined(TOKS_CC_ISO)
#elif defined(__GNUC__) || defined(__clang__)
#  define TOKS_CC_GNU 1                    /* gcc, clang, clang-cl: __attribute__, __builtin_*, gnu inline asm */
#elif defined(_MSC_VER)
#  define TOKS_CC_MSVC 1                   /* cl: __forceinline, __declspec, <intrin.h> */
#  include <intrin.h>
#endif

/* static TOKS_INLINE_ALWAYS T f(...): inlined at every call site; static TOKS_NOINLINE T f(...): never. Both are
 * speed only. */
#if defined(TOKS_CC_GNU)
#  define TOKS_INLINE_ALWAYS inline __attribute__((always_inline))
#  define TOKS_NOINLINE      __attribute__((noinline))
#elif defined(TOKS_CC_MSVC)
#  define TOKS_INLINE_ALWAYS __forceinline
#  define TOKS_NOINLINE      __declspec(noinline)
#else
#  define TOKS_INLINE_ALWAYS inline
#  define TOKS_NOINLINE
#endif

/* the index of the lowest / the count of zeros above the highest set bit of x; x != 0 (as the builtins require).
 * Under gcc and clang these expand directly to the builtins so pre-inlining passes see the intrinsics: a static
 * inline wrapper hides ctz / clz from clang's early SimplifyCFG and loop-strength-reduction passes (adding a branch
 * and csel in api.c run8 and extra ALU instructions inside norm.c toks_k2's 64-byte scan loop). */
#if defined(TOKS_CC_GNU)
#  define toks_ctz64(x)    __builtin_ctzll((uint64_t)(x))
#  define toks_clz64(x)    __builtin_clzll((uint64_t)(x))
#  define toks_prefetch(p) __builtin_prefetch(p)
#else
static inline int toks_ctz64(uint64_t x)
{
#if defined(TOKS_CC_MSVC) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long i;
    _BitScanForward64(&i, x);
    return (int)i;
#else
    int n = 0;
    for (; (x & 1u) == 0u; x >>= 1) { n++; }            /* bound: 63 */
    return n;
#endif
}

static inline int toks_clz64(uint64_t x)
{
#if defined(TOKS_CC_MSVC) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long i;
    _BitScanReverse64(&i, x);
    return 63 - (int)i;
#else
    int n = 0;
    for (; (x >> 63) == 0u; x <<= 1) { n++; }           /* bound: 63 */
    return n;
#endif
}

/* a read prefetch of p's line into every cache level: a hint (p may be any address), a no-op where there is none */
static inline void toks_prefetch(const void *p)
{
#if defined(TOKS_CC_MSVC) && defined(_M_X64)
    _mm_prefetch((const char *)p, _MM_HINT_T0);
#elif defined(TOKS_CC_MSVC) && defined(_M_ARM64)
    __prefetch(p);
#else
    (void)p;
#endif
}
#endif

/* one step of a spin loop (toks_par): the cpu's pause / yield hint, nothing on an isa without one */
static inline void toks_cpu_relax(void)
{
#if defined(TOKS_CC_GNU) && (defined(__x86_64__) || defined(__i386__))
    __builtin_ia32_pause();
#elif defined(TOKS_CC_GNU) && defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(TOKS_CC_MSVC) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(TOKS_CC_MSVC) && defined(_M_ARM64)
    __yield();
#endif
}

#endif /* TOKS_COMPILER_H */
