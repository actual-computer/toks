/* atomic.h: the atomics of toks_par (par.c; the core has none; tests/c/test_alloc.c borrows them). Two spellings:
 *   - C11 <stdatomic.h>: gcc, clang and clang-cl;
 *   - cl (its <stdatomic.h> is behind /experimental:c11atomics, which a vendoring build should not need): the
 *     Interlocked intrinsics of <intrin.h> on volatile words.
 * toks_a32 / toks_a64 are an atomic uint32_t / uint64_t. Every operation is sequentially consistent unless its name
 * says otherwise: _relaxed, _acquire (a load), _release (a store or an add). The Interlocked spelling is at least as
 * strong everywhere: an Interlocked operation is a full barrier on x64 and arm64, a load on x64 is a plain load (TSO),
 * and a load on arm64 is followed by a full barrier unless it is _relaxed. */
#ifndef TOKS_ATOMIC_H
#define TOKS_ATOMIC_H

#include <stdint.h>

#if defined(_MSC_VER) && !defined(__clang__)
#  define TOKS_ATOMIC_INTERLOCKED 1
#endif

#if !defined(TOKS_ATOMIC_INTERLOCKED)

#include <stdatomic.h>

typedef _Atomic uint32_t toks_a32;
typedef _Atomic uint64_t toks_a64;

#define toks_a32_load(a)              atomic_load(a)
#define toks_a32_load_relaxed(a)      atomic_load_explicit((a), memory_order_relaxed)
#define toks_a32_load_acquire(a)      atomic_load_explicit((a), memory_order_acquire)
#define toks_a32_store(a, v)          atomic_store((a), (v))
#define toks_a32_store_relaxed(a, v)  atomic_store_explicit((a), (v), memory_order_relaxed)
#define toks_a32_store_release(a, v)  atomic_store_explicit((a), (v), memory_order_release)
#define toks_a32_add(a, v)            atomic_fetch_add((a), (v))             /* the value before */
#define toks_a32_sub(a, v)            atomic_fetch_sub((a), (v))
/* *a == *expect: *a = v, 1; else *expect = *a, 0 (may fail spuriously: callers loop) */
#define toks_a32_cas_weak(a, expect, v) atomic_compare_exchange_weak((a), (expect), (v))

#define toks_a64_load(a)              atomic_load(a)
#define toks_a64_load_relaxed(a)      atomic_load_explicit((a), memory_order_relaxed)
#define toks_a64_load_acquire(a)      atomic_load_explicit((a), memory_order_acquire)
#define toks_a64_store(a, v)          atomic_store((a), (v))
#define toks_a64_store_relaxed(a, v)  atomic_store_explicit((a), (v), memory_order_relaxed)
#define toks_a64_add_relaxed(a, v)    atomic_fetch_add_explicit((a), (v), memory_order_relaxed)
#define toks_a64_add_release(a, v)    atomic_fetch_add_explicit((a), (v), memory_order_release)

#else /* cl */

#include <intrin.h>

typedef volatile uint32_t toks_a32;
typedef volatile uint64_t toks_a64;

/* A volatile read is one plain load on both isas (cl's /volatile:iso, and /volatile:ms adds nothing a reader here
 * needs on x64). arm64 orders it against later accesses with a full barrier; x64's loads are ordered already. */
#if defined(_M_ARM64)
#  define TOKS_A_BARRIER() __dmb(0xB)     /* _ARM64_BARRIER_ISH */
#else
#  define TOKS_A_BARRIER() ((void)0)
#endif

static inline uint32_t toks_a32_load_relaxed(const toks_a32 *a) { return *a; }
static inline uint32_t toks_a32_load(const toks_a32 *a) { uint32_t v = *a; TOKS_A_BARRIER(); return v; }
static inline uint32_t toks_a32_load_acquire(const toks_a32 *a) { return toks_a32_load(a); }
static inline void toks_a32_store(toks_a32 *a, uint32_t v) { (void)_InterlockedExchange((volatile long *)a, (long)v); }
static inline void toks_a32_store_relaxed(toks_a32 *a, uint32_t v) { toks_a32_store(a, v); }
static inline void toks_a32_store_release(toks_a32 *a, uint32_t v) { toks_a32_store(a, v); }
static inline uint32_t toks_a32_add(toks_a32 *a, uint32_t v)
{
    return (uint32_t)_InterlockedExchangeAdd((volatile long *)a, (long)v);
}
static inline uint32_t toks_a32_sub(toks_a32 *a, uint32_t v) { return toks_a32_add(a, 0u - v); }
static inline int toks_a32_cas_weak(toks_a32 *a, uint32_t *expect, uint32_t v)
{
    uint32_t e = *expect;
    uint32_t was = (uint32_t)_InterlockedCompareExchange((volatile long *)a, (long)v, (long)e);
    *expect = was;
    return was == e;
}

static inline uint64_t toks_a64_load_relaxed(const toks_a64 *a) { return *a; }
static inline uint64_t toks_a64_load(const toks_a64 *a) { uint64_t v = *a; TOKS_A_BARRIER(); return v; }
static inline uint64_t toks_a64_load_acquire(const toks_a64 *a) { return toks_a64_load(a); }
static inline void toks_a64_store(toks_a64 *a, uint64_t v)
{
    (void)_InterlockedExchange64((volatile __int64 *)a, (__int64)v);
}
static inline void toks_a64_store_relaxed(toks_a64 *a, uint64_t v) { toks_a64_store(a, v); }
static inline uint64_t toks_a64_add_relaxed(toks_a64 *a, uint64_t v)
{
    return (uint64_t)_InterlockedExchangeAdd64((volatile __int64 *)a, (__int64)v);
}
static inline uint64_t toks_a64_add_release(toks_a64 *a, uint64_t v) { return toks_a64_add_relaxed(a, v); }

#endif

#endif /* TOKS_ATOMIC_H */
