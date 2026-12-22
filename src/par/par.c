/*
 * par.c: toks_par (SPEC §0.3, §2.4, §4.10, §22), the companion layer: a small persistent worker pool with a
 * load balancer, used only where it beats one core. Threads live here and nowhere else; the core stays
 * thread-free. No semantics of its own: every id comes from toks_encode on the caller's bytes, every cut from
 * toks_split_points, the post-processor from the core (split.h). docs/usage.md (threads) is the user's view.
 *
 * The pool: n participants share one read-only context. The calling thread is participant 0 and n - 1 threads
 * are the rest, created once: n is the caller's cap (default min(8, the fast cores), never more than the cpus
 * the process may run on). Workers prefer the fast cores: on linux a worker is confined to the cpus of the
 * highest capacity class (cpu_capacity, else the highest max frequency) when the process may run on several
 * classes (a GB10's X925s, not its A725s); on apple it takes the caller's QoS class. Each participant owns a
 * scratch it grows to the longest unit it meets and keeps, so its piece caches stay warm across calls.
 *
 * A call is a batch of items (toks_par_encode is a batch of one):
 *   1. k, the participants: 1 when the call has fewer than PAR_MIN_BYTES (no clock read, no thread touched);
 *      else the cost model: est = the call's serial time (its bytes x the pool's measured cost a byte, the
 *      lower of its units' and its serial calls': c_dec), the participants' time k T(k) = est (1 + eps) + the
 *      workers' join delays + half a last unit for all but one (the idle tail) + PAR_UNIT_NS a unit, and k =
 *      the most participants that keep est / (k T(k)) >= 75%. A join delay is measured per state (5.): a
 *      worker spinning after its last job joins in about a microsecond, a sleeping one costs a kernel wake
 *      (2-250 us measured: deep idle states are slow to leave), unless calls come back to back (the last one
 *      ended within a spin): one wake then buys workers that spin for the calls after it. Compute is spent
 *      only where it pays.
 *   2. units, planned by the caller: whole items grouped to about T bytes (T = bytes / (k x PAR_UNITS_PER),
 *      within [PAR_MIN_UNIT, PAR_MAX_UNIT]), an item of >= 2 T split at toks_split_points' cuts into parts of
 *      about T (an item without cuts stays whole); over the last quarter of the bytes, units of T / 4, so the
 *      participant that runs out of work last waits for a small unit (longest first, as LPT scheduling).
 *   3. the caller wakes exactly workers 1 .. k - 1 (each sleeps on its own word: no wake-all; the rest stay
 *      asleep) and works too; every participant claims units in order from one atomic cursor (dynamic
 *      balancing: equal bytes are not equal time across scripts, cache misses and big / little cores).
 *   4. a whole item is one toks_encode straight into its own out: zero copies. A split item's first part goes
 *      straight to out + its pre-ids; part i >= 1 into a slab of the pool's staging, room b_i + 4 ids (bpe
 *      gives at most one id per byte, so K5 writes there directly and never through its bounce, and slabs are
 *      disjoint, so K5's 4-id overstore cannot touch a neighbour). The participant that encoded a part copies
 *      it once to out + P_i (P_i = the pre-ids + the item's earlier parts' counts) as soon as every earlier
 *      part of the item is done (its ids still in that core's cache), else in order after its last claim.
 *      Copies run in parallel: sources (staging) and destinations (out) never overlap, and every copy waits
 *      for part 0, whose toks_encode may overwrite out past its own ids. A part whose count passes its slab
 *      (impossible for bpe; future models) or that fails sends its item back to a serial encode.
 *   5. the caller folds what it measured into the model: the units' encode time per byte; then the
 *      participants' time the model did not foresee (k x the wall time - the rest of the model): a call of
 *      >= 2 ms of encodes files it under eps, a shorter one per worker under the state worker 1 was in (the
 *      join delay plus what a woken core costs beyond it: caches and clocks that start cold).
 *      toks_par_create seeds the per-worker costs with this host's own join delays (empty jobs, the workers
 *      spinning, then asleep): the threshold is measured per host from the first call on.
 * An idle worker spins about as long as a wake costs (the measured sleeping join delay, within [PAR_SPIN_LO,
 * PAR_SPIN_HI]), then sleeps in the kernel on its word (futex / ulock / WaitOnAddress): ski rental between
 * burning a core and paying a wake. A worker checks into a job (active += 1, then open must still be 1 and the
 * job must be the one it was asked into), so a call returns once its work is done and no straggler is inside,
 * without waiting for workers that wake late. env TOKS_PAR_EAGER=1 at toks_par_create skips the model (k = n
 * whenever the units allow): a measurement knob for tests and scaling benches.
 *
 * A binding's call (par.h, toks_par_encode_on) brings its own scratch, and with it the memo of everything it encoded
 * before (SPEC §6). Going wide must not lose that: a conversation of 128 KiB replays in 10-20 us, less than any split
 * of it. So the caller starts alone, as if there were no pool (alone()). At the first text its memo does not hold it looks
 * ahead (toks_memo_news: a gap walk and O(1) a gap, over as soon as it is clear), and only when most of what is left is
 * new does the rest, from there on, become a job. Its participants read the caller's memo, write none and log the text
 * gaps they went through; the fragments a cut left are joined again (the ids are contiguous in out by then), and the
 * caller's memo takes the gaps by its own rules, their bytes copied on the pool.
 */
#if defined(__linux__)
#  define _GNU_SOURCE 1                    /* sched_getaffinity, pthread_attr_setaffinity_np, syscall */
#elif defined(__APPLE__)
#  define _DARWIN_C_SOURCE 1
#endif
#include "core.h"
#include "split.h"
#include "par.h"

#include "atomic.h"                        /* toks_a32 / toks_a64: C11 atomics, or cl's Interlocked intrinsics */
#include <stdio.h>                         /* the cgroup files (toks_par_quota_cpus): /proc's report no size */

#if defined(_WIN32)
#  include <windows.h>
#  if defined(_MSC_VER)
#    pragma comment(lib, "synchronization.lib")
#  endif
#else
#  include <pthread.h>
#  include <sched.h>
#  include <signal.h>
#  include <time.h>
#  include <unistd.h>
#  if defined(__linux__)
#    include <fcntl.h>
#    include <linux/futex.h>
#    include <sys/syscall.h>
#  elif defined(__APPLE__)
#    include <pthread/qos.h>
#    include <sys/sysctl.h>
/* the os's address wait (libc++'s std::atomic::wait uses it); in libSystem since macos 10.12 */
extern int __ulock_wait(uint32_t op, void *addr, uint64_t value, uint32_t timeout_us);
extern int __ulock_wake(uint32_t op, void *addr, uint64_t wake_value);
#    define TOKS_UL_COMPARE_AND_WAIT 1u
#    define TOKS_ULF_NO_ERRNO        0x01000000u
#  endif
#endif

#define PAR_DEFAULT_N  8u                  /* n_threads 0: a few participants (SPEC §0.3) */
#define PAR_MAX_N      1024u
#define PAR_MIN_BYTES  (16u << 10)         /* a call of fewer bytes stays on the caller: no clock, no wake */
#define PAR_MIN_UNIT   (8u << 10)          /* a unit (one claim) holds at least this many bytes */
#define PAR_MAX_UNIT   (1u << 20)          /* and at most this many where cuts allow: bounds a worker's scratch */
#define PAR_UNITS_PER  8u                  /* units per participant: dynamic claiming evens out the rest */
#define PAR_EFF        768u                /* the efficiency floor, of 1024: a participant joins only while the */
                                           /* model keeps every participant >= 75% busy */
#define PAR_EFF_SOON   512u                /* the floor of a started pool (par.h), whose caller wants the result sooner: */
                                           /* each participant half busy, and the call done in 3/4 of the time at most */
#define PAR_UNIT_NS    200u                /* the model's fixed cost of a unit (a claim, two clock reads, a call) */
#define PAR_SCR_MIN    (1u << 20)          /* a participant's first scratch holds texts of this many bytes */
#define PAR_C0         2500u               /* ps per byte before the first measure (400 MB/s) */
#define PAR_EPS0       102u                /* the proportional cost of going wide, of 1024, before the first measure */
#define PAR_WAKE0      30000u              /* ns: a sleeping worker's join delay where create could not measure it */
#define PAR_JOIN0      10000u              /* ns: a spinning worker's cost, and the least create seeds it with: */
                                           /* its join delay is ~1 us, but a short call pays 3-30 us a worker */
                                           /* (measured: cold caches, the split); a pool starts careful and */
                                           /* earns a lower cost from calls that went wide */
#define PAR_SPIN_LO    10000u              /* an idle worker spins as long as a wake costs, within these (ns) */
#define PAR_SPIN_HI    200000u
#define PAR_LINE       128u                /* apple's line; two of x86's (adjacent-line prefetch) */
#define PAR_OVERFLOW   (-1000)             /* internal: a part's ids did not fit its slab */
#define PAR_PART       UINT64_MAX          /* unit.b of a unit that is one part */
#define PAR_COPY       (32u << 10)         /* the memo's records are copied in slices of this many bytes */
#define PAR_OBJS       8192u               /* objects are written in slices of this many */
#define PAR_HEAD       1024u               /* how far past the caller's stop the cut is searched where the parts begin */
#define PAR_KEEP_TEXT  (4u << 20)          /* a started pool keeps scratches for texts of this many bytes between calls */
#define PAR_KEEP_IDS   (16u << 20)         /* and staging for this many ids */

enum { JOB_ENCODE, JOB_COPY, JOB_OBJS };   /* what a job's units are */

typedef struct { _Alignas(PAR_LINE) toks_a32 v; } line32;
typedef struct { _Alignas(PAR_LINE) toks_a64 v; } line64;

#if defined(_WIN32)
typedef HANDLE thr_t;
#else
typedef pthread_t thr_t;
#endif

typedef struct slot {                      /* one participant; slot 0 is the calling thread */
    _Alignas(PAR_LINE) toks_a32 word;      /* the job a worker is asked into: its own wait address */
    toks_a32 asleep;                       /* 1 while it waits in the kernel */
    _Alignas(PAR_LINE) uint8_t *scr;       /* toks_plat_arena'd, bound to the context */
    uint64_t scr_bytes;
    uint64_t scr_len;                      /* the longest text it holds */
    uint64_t t_join;                       /* when it joined its last job (ns) */
    uint64_t busy_ns, busy_bytes;          /* its timed encodes in that job */
    uint32_t grew;                         /* its scratch grew in that job (the job is no sample of the model) */
    toks_a32 joined;                       /* that job's number (written after t_join) */
    uint32_t was_asleep;                   /* the caller's note: asleep when the job asked it in */
    toks_a32 ready;                        /* 1 once it takes jobs: a started pool's worker makes its scratch first */
    struct toks_par *par;
    uint32_t id;
} slot;

typedef struct unit { uint64_t a, b; } unit;    /* whole items [a, b), or part a when b == PAR_PART */

typedef struct part {                      /* a split item's part */
    uint64_t item;
    uint64_t a, len;                       /* the item's bytes [a, a + len) */
    uint64_t slab;                         /* after the item's first part: ids at stage + slab, room len + 4 */
    uint64_t nxt;                          /* its encoder's list of parts waiting to be placed */
    int64_t  cnt;                          /* its toks_encode result */
    toks_gaps log;                         /* the gaps it computed (a call on the caller's memo) */
    uint32_t first;                        /* 1: the item's first part */
    toks_a32 done;                         /* 1 once cnt and the ids are final */
} part;

typedef struct copy { uint8_t *to; const uint8_t *from; uint64_t at; } copy;   /* at: the bytes before it */

struct toks_par {
    line32  busy;                          /* one call at a time */
    line32  open;                          /* 1 while the job takes participants */
    line32  active;                        /* workers inside a job */
    line32  seq;                           /* the job's number: a worker's word takes it when it is asked in */
    line32  quit;
    line64  next;                          /* the claim cursor over units */
    line64  fin;                           /* units finished (a part counts once placed) */
    _Alignas(PAR_LINE) const toks_ctx *ctx;
    uint32_t n;                            /* participants at most */
    uint32_t n_fast;                       /* the fast cpus the process may run on */
    uint32_t eager;                        /* TOKS_PAR_EAGER: k = n whenever the units allow */
    uint32_t last_k;                       /* participants of the last call */
    uint32_t flags;                        /* the job's encode flags */
    uint32_t scr_flags;                    /* every participant's toks_scratch_init flags */
    toks_a64 spin_ns;                      /* an idle worker's spin before it sleeps: o_wake, bounded */
    uint64_t c_ps;                         /* the model: encode ps per byte of the units (any participants) */
    uint64_t c_ser;                        /* and of the caller alone (timed serial calls) */
    uint64_t o_wake, o_join;               /* the model: what a worker costs a call, woken / spinning (ns) */
    uint64_t lat_wake;                     /* a sleeping worker's join delay alone (ns): the spin's length */
    uint64_t wake0, join0;                 /* create's measures: what a cost forgets back to on serial calls */
    uint64_t eps;                          /* the model: going wide's proportional cost (the copies, the caches a */
                                           /* split shares less), of 1024 of the encode time */
    uint64_t tail_len;                     /* the job's smallest units (bytes) */
    uint64_t t_go;                         /* the job's dispatch time */
    uint64_t t_last;                       /* when the last call that read the clock ended */
    slot    *slots;                        /* [n] */
    thr_t   *thr;                          /* [n - 1] */
    uint8_t *mem;                          /* one block: the pool, slots, threads */
    uint64_t mem_bytes;
    toks_par_item *items;                  /* the job */
    uint64_t n_items;
    const uint32_t *pre, *suf;             /* the post-processor's ids under flags */
    uint32_t n_pre, n_suf;
    unit    *units;
    uint64_t n_units, units_cap;
    part    *parts;
    uint64_t n_parts, parts_cap;
    uint64_t *cuts;
    uint64_t cuts_cap;
    uint32_t *stage;                       /* grow-only staging ids */
    uint64_t stage_ids;
    void    *scr0;                         /* toks_par_encode_on's scratch: participant 0's, and the memo's */
    uint32_t logs, learn;                  /* the job's encodes only read scr0's memo; and log their gaps for it */
    uint64_t reach;                        /* toks_reach: a longer document counts as this many bytes */
    toks_ask ask;                          /* how far alone() got with the job's first item */
    uint64_t skip, skip_ids;               /* a job of one item: its parts start here, after this many ids of its text */
    toks_gap head;                         /* with skip: the gap the caller stopped at, up to skip (n 0: none) */
    uint32_t early, raw;                   /* toks_par_start's pool; a job that asked in a worker not ready yet */
    toks_gaps *ilog;                       /* learn: each whole item's log, over gaps[] */
    uint64_t ilog_cap;
    toks_gap *gaps;
    uint64_t gaps_cap;
    toks_rec *recs;
    uint64_t recs_cap;
    copy    *copies;                       /* the memo's records, as bytes to copy: n_copies, and an end */
    uint64_t n_copies, copies_cap;
    toks_par_objs *objs;                   /* toks_par_objects' */
    uint64_t n_objs;
    void *const *objects;
    uint32_t n_objects;
    uint32_t job;                          /* JOB_* */
};

/* ---- platform: relax, clock, sleep / wake on an address, threads, cpus ----------------------------------- */

static void relax(void) { toks_cpu_relax(); }    /* compiler.h: pause / yield, nothing on an isa without one */

static uint64_t now_ns(void)
{
#if defined(_WIN32)
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    uint64_t q = (uint64_t)c.QuadPart, hz = (uint64_t)f.QuadPart;
    return (q / hz) * 1000000000u + (q % hz) * 1000000000u / hz;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
#endif
}

static void addr_wait(toks_a32 *a, uint32_t v)   /* returns when *a != v, or spuriously */
{
#if defined(__linux__)
    syscall(SYS_futex, (uint32_t *)a, FUTEX_WAIT_PRIVATE, v, NULL, NULL, 0);
#elif defined(__APPLE__)
    __ulock_wait(TOKS_UL_COMPARE_AND_WAIT | TOKS_ULF_NO_ERRNO, (void *)a, v, 0u);
#elif defined(_WIN32)
    WaitOnAddress((volatile VOID *)a, &v, sizeof v, INFINITE);
#else
    (void)a; (void)v;
    sched_yield();
#endif
}

static void addr_wake(toks_a32 *a)                /* the one thread waiting on a */
{
#if defined(__linux__)
    syscall(SYS_futex, (uint32_t *)a, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0);
#elif defined(__APPLE__)
    __ulock_wake(TOKS_UL_COMPARE_AND_WAIT | TOKS_ULF_NO_ERRNO, (void *)a, 0u);
#elif defined(_WIN32)
    WakeByAddressSingle((PVOID)a);
#else
    (void)a;
#endif
}

/* the cpus the process may run on (its affinity mask; on linux capped by a cgroup cpu quota) and the fast ones */
typedef struct topo {
    uint32_t n_cpu, n_fast;
#if defined(__linux__)
    int classes;                           /* 1: the fast class is a strict part of the mask (workers pinned to it) */
    cpu_set_t fast;                        /* the fastest class, when the process may run on several */
#endif
} topo;

/* <= cap - 1 bytes of the file at path, NUL-terminated: how many, or -1 (stdio: /proc's files report no size) */
static long file_get(const char *path, char *b, long cap)
{
    FILE *f = fopen(path, "rb");
    long r = f == NULL ? -1 : (long)fread(b, 1u, (size_t)(cap - 1), f);
    if (f != NULL) { fclose(f); }
    b[r > 0 ? r : 0] = 0;
    return r;
}

/* the share of a cpu one cgroup level's quota leaves, in 1/1024 cpu (UINT64_MAX: none), dir[0, n) the level: v2's
 * cpu.max ("<quota> <period>", or "max <period>"), v1's cpu.cfs_quota_us (-1: none) over cpu.cfs_period_us */
static uint64_t level_share(char *dir, long n, int v2)
{
    static const char *const F[3] = { "/cpu.max", "/cpu.cfs_quota_us", "/cpu.cfs_period_us" };
    char b[64];
    uint64_t v[2] = { 0u, 0u };            /* quota, period (us) */
    for (int f = v2 ? 0 : 1; f < (v2 ? 1 : 3); f++) {   /* bound: 1 or 2 files */
        long m = n;
        for (const char *s = F[f]; *s != 0; s++) { dir[m++] = *s; }             /* bound: the name */
        dir[m] = 0;
        if (file_get(dir, b, (long)sizeof b) <= 0 || b[0] < '0' || b[0] > '9') { return UINT64_MAX; }
        const char *s = b;
        for (int k = v2 ? 0 : f - 1; k < (v2 ? 2 : f); k++) {   /* bound: v2 both numbers of one line, v1 one */
            while (*s == ' ') { s++; }                                          /* bound: the spaces */
            for (; *s >= '0' && *s <= '9'; s++) { v[k] = v[k] * 10u + (uint64_t)(*s - '0'); }   /* the digits */
        }
    }
    return v[1] == 0u ? UINT64_MAX : v[0] * 1024u / v[1];
}

/* the participants a cgroup cpu quota leaves the process, 0 when none: the tightest quota / period over its cgroup
 * and every ancestor, from the cgroup file's "<id>:<controllers>:<path>" lines: v2's "0::<path>" under v2_root, v1's
 * cpu controller under v1_root. The walk ends at the root, which a container sees as its own cgroup: a container's
 * quota is read there when its path names the host's hierarchy. A fractional quota adds a participant only while
 * each would get >= 75% of a cpu (the model's line, PAR_EFF): never above ceil(quota / period), never under 1.
 * topo_read passes /proc/self/cgroup, /sys/fs/cgroup and /sys/fs/cgroup/cpu; test_par a fake tree (core.h). */
uint32_t toks_par_quota_cpus(const char *cgroup, const char *v2_root, const char *v1_root)
{
    char cg[4096], dir[1024];
    uint64_t best = UINT64_MAX;
    if (file_get(cgroup, cg, (long)sizeof cg) <= 0) { return 0u; }
    for (long i = 0; cg[i] != 0;) {        /* bound: the file's lines */
        long a = i, c1 = -1, c2 = -1, e;
        for (; cg[i] != 0 && cg[i] != '\n'; i++) {                              /* bound: the line */
            if (cg[i] == ':' && c1 < 0) { c1 = i; } else if (cg[i] == ':' && c2 < 0) { c2 = i; }
        }
        e = i;
        if (cg[i] == '\n') { i++; }
        if (c2 < 0) { continue; }
        int v2 = c1 == a + 1 && cg[a] == '0' && c2 == c1 + 1, v1 = 0;
        for (long s = c1 + 1, t = s; !v2 && s < c2; s = t + 1) {                /* bound: the controllers */
            for (t = s; t < c2 && cg[t] != ','; t++) {}                         /* bound: one name */
            v1 |= t - s == 3 && cg[s] == 'c' && cg[s + 1] == 'p' && cg[s + 2] == 'u';
        }
        if (!v2 && !v1) { continue; }
        long n = 0, r;
        for (const char *s = v2 ? v2_root : v1_root; *s != 0 && n < 512; s++) { dir[n++] = *s; }   /* the root */
        r = n;                             /* the root ends here */
        for (long k = c2 + 1; k < e && n < (long)sizeof dir - 32; k++) { dir[n++] = cg[k]; }   /* bound: the path */
        while (n > r && dir[n - 1] == '/') { n--; }                             /* "0::/": the root itself */
        for (;;) {                         /* bound: the path's levels */
            uint64_t q = level_share(dir, n, v2);
            if (q < best) { best = q; }
            if (n <= r) { break; }
            while (n > r && dir[n - 1] != '/') { n--; }                         /* bound: one level: its parent */
            if (n > r) { n--; }
        }
    }
    if (best == UINT64_MAX) { return 0u; }
    uint64_t c = best / 1024u;
    if (best % 1024u != 0u && (c + 1u) * PAR_EFF <= best) { c++; }   /* a remainder that pays its participant */
    return c < 1u ? 1u : c > PAR_MAX_N ? PAR_MAX_N : (uint32_t)c;
}

#if defined(__linux__)
static uint64_t sys_num(uint32_t cpu, const char *leaf)   /* /sys/devices/system/cpu/cpu<cpu>/<leaf>, 0 if absent */
{
    static const char pfx[] = "/sys/devices/system/cpu/cpu";
    char path[96], b[32];
    uint32_t n = 0u, d = 1u;
    for (const char *q = pfx; *q != 0; q++) { path[n++] = *q; }                 /* bound: the prefix */
    while (d * 10u <= cpu) { d *= 10u; }                                        /* bound: the digits */
    for (; d != 0u; d /= 10u) { path[n++] = (char)('0' + (cpu / d) % 10u); }
    path[n++] = '/';
    for (const char *q = leaf; *q != 0 && n + 1u < sizeof path; q++) { path[n++] = *q; }
    path[n] = 0;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) { return 0u; }
    ssize_t r = read(fd, b, sizeof b - 1u);
    close(fd);
    uint64_t v = 0u;
    for (ssize_t i = 0; i < r && b[i] >= '0' && b[i] <= '9'; i++) { v = v * 10u + (uint64_t)(b[i] - '0'); }
    return v;
}
#endif

static void topo_read(topo *t)
{
    long n = 1;
#if defined(_WIN32)
    n = (long)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    DWORD_PTR pm = 0u, sm = 0u;            /* one processor group: the process's affinity mask (several: every cpu) */
    if (GetActiveProcessorGroupCount() == 1u && GetProcessAffinityMask(GetCurrentProcess(), &pm, &sm) && pm != 0u) {
        long c = 0;
        for (; pm != 0u; pm &= pm - 1u) { c++; }                                /* bound: the mask's bits */
        if (c < n) { n = c; }
    }
    t->n_fast = (uint32_t)(n < 1 ? 1 : n);
#elif defined(__linux__)
    cpu_set_t all;
    CPU_ZERO(&all);
    CPU_ZERO(&t->fast);
    t->classes = 0;
    if (sched_getaffinity(0, sizeof all, &all) != 0) {
        n = sysconf(_SC_NPROCESSORS_ONLN);
        t->n_fast = (uint32_t)(n < 1 ? 1 : n);
    } else {
        static const char *const LEAF[2] = { "cpu_capacity", "cpufreq/cpuinfo_max_freq" };
        n = CPU_COUNT(&all);
        t->n_fast = (uint32_t)n;
        for (uint32_t l = 0u; l < 2u; l++) {   /* bound: 2 sources; the first that tells classes apart decides */
            uint64_t hi = 0u, lo = UINT64_MAX;
            for (uint32_t c = 0u; c < CPU_SETSIZE; c++) {   /* bound: CPU_SETSIZE */
                if (!CPU_ISSET(c, &all)) { continue; }
                uint64_t v = sys_num(c, LEAF[l]);
                if (v > hi) { hi = v; }
                if (v < lo) { lo = v; }
            }
            if (hi == 0u || lo * 10u >= hi * 9u) { continue; }   /* absent, or one class */
            uint32_t f = 0u;
            for (uint32_t c = 0u; c < CPU_SETSIZE; c++) {   /* bound: CPU_SETSIZE */
                if (CPU_ISSET(c, &all) && sys_num(c, LEAF[l]) * 10u >= hi * 9u) { CPU_SET(c, &t->fast); f++; }
            }
            t->n_fast = f;
            t->classes = f < (uint32_t)n;
            break;
        }
    }
    uint32_t qc = toks_par_quota_cpus("/proc/self/cgroup", "/sys/fs/cgroup", "/sys/fs/cgroup/cpu");
    if (qc != 0u && (long)qc < n) { n = (long)qc; }   /* a cgroup cpu quota caps the cpus */
#else
    n = sysconf(_SC_NPROCESSORS_ONLN);
    t->n_fast = (uint32_t)(n < 1 ? 1 : n);
#  if defined(__APPLE__)
    int32_t pc = 0;
    size_t z = sizeof pc;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &pc, &z, NULL, 0) == 0 && pc > 0 && pc < n) {
        t->n_fast = (uint32_t)pc;          /* the performance cores */
    }
#  endif
#endif
    if (n < 1) { n = 1; }
    if (n > (long)PAR_MAX_N) { n = (long)PAR_MAX_N; }
    t->n_cpu = (uint32_t)n;
    if (t->n_fast < 1u || t->n_fast > t->n_cpu) { t->n_fast = t->n_cpu; }
}

static void worker_loop(slot *s);

#if defined(_WIN32)
static DWORD WINAPI thr_main(LPVOID arg) { worker_loop((slot *)arg); return 0; }
static int thr_start(thr_t *t, slot *s, const topo *tp, int fast)
{
    (void)tp; (void)fast;
    *t = CreateThread(NULL, 0, thr_main, s, 0, NULL);
    return *t != NULL ? 0 : -1;
}
static void thr_join(thr_t t) { WaitForSingleObject(t, INFINITE); CloseHandle(t); }
#else
static void *thr_main(void *arg) { worker_loop((slot *)arg); return NULL; }
static int thr_start(thr_t *t, slot *s, const topo *tp, int fast)
{
    pthread_attr_t at;
    if (pthread_attr_init(&at) != 0) { return -1; }
#if defined(__linux__) && defined(__GLIBC__)
    if (fast && tp->classes) { pthread_attr_setaffinity_np(&at, sizeof tp->fast, &tp->fast); }
#elif defined(__APPLE__)
    (void)tp; (void)fast;
    pthread_attr_set_qos_class_np(&at, qos_class_self(), 0);   /* the caller's class: p-cores for p-work */
#else
    (void)tp; (void)fast;
#endif
    /* the host's signals are for the host's threads (a ctrl-c must interrupt its sleep, not a worker's); the ones a
     * fault raises stay deliverable where they happen */
    static const int FAULTS[] = { SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT, SIGTRAP };
    sigset_t none, was;
    sigfillset(&none);
    for (uint32_t i = 0u; i < sizeof FAULTS / sizeof FAULTS[0]; i++) { sigdelset(&none, FAULTS[i]); }   /* bound: 6 */
    pthread_sigmask(SIG_SETMASK, &none, &was);
    int r = pthread_create(t, &at, thr_main, s);
    pthread_sigmask(SIG_SETMASK, &was, NULL);
    pthread_attr_destroy(&at);
    return r;
}
static void thr_join(thr_t t) { pthread_join(t, NULL); }
#endif

/* ---- scratch, grow-only arrays ---------------------------------------------------------------------------- */

/* 0 when s's scratch holds texts of len bytes (grown geometrically when it did not), else TOKS_E_NOMEM; *grew
 * is set when it grew (that unit's time is then not a sample of the encode cost) */
static int64_t scratch_fit(const struct toks_par *p, slot *s, uint64_t len, int *grew)
{
    if ((s->scr != NULL && len <= s->scr_len) || (s->id == 0u && p->scr0 != NULL)) { return 0; }   /* scr0 holds every item */
    uint64_t want = s->scr_len * 2u;
    if (want < len) { want = len; }
    if (want < PAR_SCR_MIN) { want = PAR_SCR_MIN; }
    if (want > TOKS_MAX_TEXT) { want = TOKS_MAX_TEXT; }
    uint64_t bytes = toks_scratch_bytes(p->ctx, want, p->scr_flags);
    uint8_t *m = toks_plat_arena(bytes);
    if (m == NULL) { return TOKS_E_NOMEM; }
    if (toks_scratch_init(p->ctx, m, bytes, p->scr_flags) != 0) { toks_plat_arena_free(m, bytes); return TOKS_E_NOMEM; }
    toks_plat_arena_free(s->scr, s->scr_bytes);
    s->scr = m;
    s->scr_bytes = bytes;
    s->scr_len = want;
    *grew = 1;
    return 0;
}

/* *a holds at least want elements of z bytes (grown by half again, contents kept); 0 or TOKS_E_NOMEM */
static int64_t grow(void **a, uint64_t *cap, uint64_t want, uint64_t z)
{
    if (want <= *cap) { return 0; }
    uint64_t c = want + want / 2u + 64u;
    void *m = toks_plat_alloc(c * z);
    if (m == NULL) { return TOKS_E_NOMEM; }
    if (*a != NULL) {
        memcpy(m, *a, (size_t)(*cap * z));
        toks_plat_free(*a, *cap * z);
    }
    *a = m;
    *cap = c;
    return 0;
}

/* ---- the job: units, encodes, placement -------------------------------------------------------------------- */

static int item_ok(const toks_par_item *it) { return it->len <= TOKS_MAX_TEXT && (it->text != NULL || it->len == 0u); }

/* the bytes item i counts for in the job */
static uint64_t item_bytes(const struct toks_par *p, uint64_t i)
{
    const toks_par_item *it = &p->items[i];
    uint64_t n = item_ok(it) ? it->len - (i == 0u ? p->skip : 0u) : 0u;
    return n < p->reach ? n : p->reach;
}

static void *scr_of(const struct toks_par *p, const slot *s) { return s->id == 0u && p->scr0 != NULL ? p->scr0 : s->scr; }

static const toks_gaps NO_LOG = { NULL, 0u, 0u, 0u, NULL, NULL, NULL, 0u, 0u };

/* one toks_encode of the job's on s; with p->logs scr0's memo is only read, and what the call computed is in *log */
static int64_t encode_one(const struct toks_par *p, const slot *s, const void *text, uint64_t len, uint32_t flags,
                          uint32_t *out, uint64_t cap, toks_gaps *log)
{
    if (p->logs == 0u) { return toks_encode(p->ctx, text, len, flags, out, cap, scr_of(p, s)); }
    log->from = toks_scr_header(p->scr0);
    log->flags = p->flags;
    return toks_encode_log(p->ctx, text, len, flags, out, cap, scr_of(p, s), log);
}

/* whole items [a, b) on s: each one toks_encode straight into its own out */
static void run_group(struct toks_par *p, slot *s, uint64_t a, uint64_t b)
{
    int grew = 0;
    uint64_t t0 = now_ns(), bytes = 0u;
    for (uint64_t i = a; i < b; i++) {     /* bound: the unit's items */
        toks_par_item *it = &p->items[i];
        toks_gaps none = NO_LOG, *log = p->learn != 0u ? &p->ilog[i] : &none;
        int64_t r = item_ok(it) ? scratch_fit(p, s, it->len, &grew) : 0;   /* else toks_encode reports it */
        it->n = (r < 0) ? r : encode_one(p, s, it->text, it->len, p->flags, it->out, it->cap, log);
        bytes += item_bytes(p, i) - log->held;   /* a replay is no sample of an encode */
    }
    if (!grew) {
        s->busy_ns += now_ns() - t0;
        s->busy_bytes += bytes;
    }
    s->grew |= (uint32_t)grew;
}

static void run_part(struct toks_par *p, slot *s, uint64_t i)
{
    part *q = &p->parts[i];
    toks_par_item *it = &p->items[q->item];
    uint32_t fl = p->flags | TOKS_NO_POSTPROCESS | (q->a == 0u ? 0u : TOKS_CONTINUATION);
    const uint8_t *text = (const uint8_t *)it->text + q->a;
    toks_gaps none = NO_LOG, *log = p->learn != 0u ? &q->log : &none;
    int grew = 0;
    int64_t r = scratch_fit(p, s, q->len, &grew);
    uint64_t t0 = now_ns();
    if (r == 0 && q->first) {              /* its final place is known: straight into out */
        uint64_t at = p->n_pre + p->skip_ids, c0 = (it->cap > at) ? it->cap - at : 0u;
        r = encode_one(p, s, text, q->len, fl, c0 != 0u ? it->out + at : NULL, c0, log);
    } else if (r == 0) {
        r = encode_one(p, s, text, q->len, fl, p->stage + q->slab, q->len + 4u, log);
        if (r > (int64_t)(q->len + 4u)) { r = PAR_OVERFLOW; }
    }
    if (!grew) {
        s->busy_ns += now_ns() - t0;
        s->busy_bytes += q->len - log->held;
    }
    s->grew |= (uint32_t)grew;
    q->cnt = r;
    toks_a32_store_release(&q->done, 1u);
}

/* part i's ids from its slab to its item's out + at (clipped to cap); a first part is already there */
static void place(struct toks_par *p, uint64_t i, uint64_t at, int bad)
{
    part *q = &p->parts[i];
    toks_par_item *it = &p->items[q->item];
    if (!q->first && !bad && q->cnt > 0 && at < it->cap) {
        uint64_t m = (uint64_t)q->cnt;
        if (m > it->cap - at) { m = it->cap - at; }
        toks_cpy(it->out + at, p->stage + q->slab, m * 4u);
    }
    toks_a64_add_release(&p->fin.v, 1u);
}

/* a participant's view of the finished prefix of the parts: [0, k) done, sum = the ids of k's item's parts
 * before k, bad = one of them failed; head .. tail = its own parts not placed yet (a list through nxt, written
 * and read by this participant only) */
typedef struct cursor { uint64_t k, sum, head, tail; int bad; } cursor;

static void advance(struct toks_par *p, cursor *c, uint64_t upto, int wait)
{
    while (c->k < upto) {                  /* bound: n_parts; a wait lasts until another participant's part is done */
        part *q = &p->parts[c->k];
        if (toks_a32_load_acquire(&q->done) == 0u) {
            if (!wait) { return; }
            relax();
            continue;
        }
        if (q->first) { c->sum = 0u; c->bad = 0; }
        if (q->cnt < 0) { c->bad = 1; }
        if (c->k == c->head) {
            place(p, c->k, p->n_pre + p->skip_ids + c->sum, c->bad);
            c->head = q->nxt;
        }
        c->sum += (q->cnt > 0) ? (uint64_t)q->cnt : 0u;
        c->k++;
    }
}

static void slice(const struct toks_par *p, uint64_t u);   /* below, with what makes these jobs */

static void run_job(struct toks_par *p, slot *s)
{
    if (p->job != JOB_ENCODE) {
        for (;;) {                         /* bound: n_units claims */
            uint64_t u = toks_a64_add_relaxed(&p->next.v, 1u);
            if (u >= p->n_units) { return; }
            slice(p, u);
            toks_a64_add_release(&p->fin.v, 1u);
        }
    }
    cursor c = { 0u, 0u, UINT64_MAX, UINT64_MAX, 0 };
    for (;;) {                             /* bound: n_units claims */
        uint64_t u = toks_a64_add_relaxed(&p->next.v, 1u);
        if (u >= p->n_units) { break; }
        const unit *x = &p->units[u];
        if (x->b != PAR_PART) {
            run_group(p, s, x->a, x->b);
            toks_a64_add_release(&p->fin.v, 1u);
            continue;
        }
        uint64_t i = x->a;
        run_part(p, s, i);
        p->parts[i].nxt = UINT64_MAX;
        if (c.head == UINT64_MAX) { c.head = i; } else { p->parts[c.tail].nxt = i; }
        c.tail = i;
        advance(p, &c, i + 1u, 0);         /* place it now if every earlier part is done */
    }
    if (c.head != UINT64_MAX) { advance(p, &c, c.tail + 1u, 1); }
}

/* ---- planning ------------------------------------------------------------------------------------------- */

static uint64_t unit_len(uint64_t bytes, uint32_t k);   /* the cost model's (below) */
static uint64_t tail_len(uint64_t t);
static void set_spin(struct toks_par *p);

static int64_t unit_add(struct toks_par *p, uint64_t a, uint64_t b)
{
    if (grow((void **)&p->units, &p->units_cap, p->n_units + 1u, sizeof(unit)) != 0) { return TOKS_E_NOMEM; }
    p->units[p->n_units].a = a;
    p->units[p->n_units].b = b;
    p->n_units++;
    return 0;
}

static int64_t part_add(struct toks_par *p, uint64_t i, uint64_t a, uint64_t b, uint64_t *ids)
{
    if (grow((void **)&p->parts, &p->parts_cap, p->n_parts + 1u, sizeof(part)) != 0 ||
        grow((void **)&p->units, &p->units_cap, p->n_units + 1u, sizeof(unit)) != 0) {
        return TOKS_E_NOMEM;
    }
    part *q = &p->parts[p->n_parts];
    q->item = i;
    q->a = a;
    q->len = b - a;
    q->first = (a == p->skip);
    q->slab = *ids;
    q->cnt = 0;
    toks_a32_store_relaxed(&q->done, 0u);
    if (!q->first) { *ids += q->len + 4u; }   /* a slab holds b_j + 4 ids */
    p->units[p->n_units].a = p->n_parts;
    p->units[p->n_units].b = PAR_PART;
    p->n_units++;
    p->n_parts++;
    return 0;
}

/* item i (len bytes, the call's bytes [at, at + len)) as parts at its certified cuts: about t bytes up to the
 * call's byte `head`, about `tail` after it (the last quarter of the work in small units: whoever runs out of
 * work last waits for a small unit, not a big one); one whole unit when it has no cut */
static int64_t split(struct toks_par *p, uint64_t i, uint64_t len, uint64_t t, uint64_t tail, uint64_t at,
                     uint64_t head, uint64_t *ids)
{
    const toks_par_item *it = &p->items[i];
    uint64_t want = (len + tail - 1u) / tail;
    if (want > 0xFFFFFFFFu) { want = 0xFFFFFFFFu; }
    if (grow((void **)&p->cuts, &p->cuts_cap, want + 1u, 8u) != 0) { return TOKS_E_NOMEM; }
    int64_t nc = toks_split_points(p->ctx, (const uint8_t *)it->text + p->skip, len, p->flags, (uint32_t)want, p->cuts, want - 1u, NULL);
    if (nc <= 0) { return unit_add(p, i, i + 1u); }
    p->cuts[nc] = len;
    uint64_t a = 0u;
    for (uint64_t j = 0u; j <= (uint64_t)nc; j++) {   /* bound: nc + 1 cuts: a part ends at some of them */
        uint64_t b = p->cuts[j];
        if (j < (uint64_t)nc && at + b <= head && b - a < t) { continue; }   /* a head part grows toward t */
        if (part_add(p, i, p->skip + a, p->skip + b, ids) != 0) { return TOKS_E_NOMEM; }
        a = b;
    }
    return 0;
}

/* the job's units for k participants (bytes: the items' total): whole items grouped, big ones split, about t
 * bytes each over the first three quarters of the bytes and about t / 4 over the rest */
static int64_t plan(struct toks_par *p, uint64_t bytes, uint32_t k)
{
    uint64_t t = unit_len(bytes, k), tail = tail_len(t), head = bytes - bytes / 4u, at = 0u, g = 0u, acc = 0u, ids = 0u;
    p->tail_len = tail;
    p->n_units = 0u;
    p->n_parts = 0u;
    for (uint64_t i = 0u; i < p->n_items; i++) {   /* bound: n_items */
        uint64_t len = item_bytes(p, i);
        if (len >= 2u * t) {
            if ((g < i && unit_add(p, g, i) != 0) || split(p, i, len, t, tail, at, head, &ids) != 0) {
                return TOKS_E_NOMEM;
            }
            at += len;
            g = i + 1u;
            acc = 0u;
            continue;
        }
        acc += len;
        at += len;
        if (acc >= (at <= head ? t : tail)) {
            if (unit_add(p, g, i + 1u) != 0) { return TOKS_E_NOMEM; }
            g = i + 1u;
            acc = 0u;
        }
    }
    if (g < p->n_items && unit_add(p, g, p->n_items) != 0) { return TOKS_E_NOMEM; }
    if (ids > p->stage_ids) {              /* grow-only, released with the pool */
        uint64_t z = ids + ids / 2u;
        uint32_t *st = (uint32_t *)(void *)toks_plat_arena(z * 4u);
        if (st == NULL) { return TOKS_E_NOMEM; }
        toks_plat_arena_free((uint8_t *)p->stage, p->stage_ids * 4u);
        p->stage = st;
        p->stage_ids = z;
    }
    return 0;
}

/* item i on the caller, the first one from where alone() left it */
static void on_caller(struct toks_par *p, uint64_t i)
{
    slot *s0 = &p->slots[0];
    toks_par_item *it = &p->items[i];
    int grew = 0;
    int64_t r = item_ok(it) ? scratch_fit(p, s0, it->len, &grew) : 0;
    s0->grew |= (uint32_t)grew;
    it->n = r < 0 ? r
            : i == 0u && p->ask.at != 0u
                  ? toks_encode_ask(p->ctx, it->text, it->len, p->flags, it->out, it->cap, p->scr0, &p->ask)
                  : toks_encode(p->ctx, it->text, it->len, p->flags, it->out, it->cap, scr_of(p, s0));
}

/* after the job: each split item's count and post-processor ids, or its encode on the caller when a part failed */
static void finish_parts(struct toks_par *p)
{
    for (uint64_t j = 0u; j < p->n_parts;) {   /* bound: n_parts, one item's run of parts at a time */
        uint64_t item = p->parts[j].item;
        toks_par_item *it = &p->items[item];
        uint64_t n = p->n_pre + p->skip_ids;
        int bad = 0;
        do {                               /* bound: the item's parts */
            int64_t r = p->parts[j].cnt;
            bad |= r < 0;
            n += (r > 0) ? (uint64_t)r : 0u;
            j++;
        } while (j < p->n_parts && !p->parts[j].first);
        if (!bad) {
            for (uint64_t i = 0u; i < p->n_pre && i < it->cap; i++) { toks_st32(it->out + i, p->pre[i]); }
            for (uint64_t i = 0u; i < p->n_suf && n + i < it->cap; i++) { toks_st32(it->out + n + i, p->suf[i]); }
            it->n = (int64_t)(n + p->n_suf);
        } else {
            on_caller(p, item);
        }
    }
}

/* ---- the caller's memo (toks_par_encode_on) ----------------------------------------------------------------- */

/* a job on the caller's memo: the caller alone, item after item, until it meets text the memo does not hold with enough
 * of it ahead to share. 1: the job is the items from there on now, *bytes of them, and p->ask says how far the first one
 * got; 0: the job is done */
static int alone(struct toks_par *p, uint64_t *bytes)
{
    toks_ask *a = &p->ask;
    uint64_t n = p->n_items;
    a->few = *bytes / 64u;
    a->least = TOKS_PAR_SOON;
    for (uint64_t i = 0u; i < n; i++) {    /* bound: n_items */
        toks_par_item *it = &p->items[i];
        uint64_t len = item_bytes(p, i);
        a->more = *bytes - len;
        a->at = 0u;
        it->n = toks_encode_ask(p->ctx, it->text, it->len, p->flags, it->out, it->cap, p->scr0, a);
        if (it->n == TOKS_STOPPED) {
            toks_news c = { 0u, 0u };
            int share = a->more == 0u;     /* the call looked ahead itself */
            for (uint64_t j = i; j < n && !share; j++) {   /* bound: n_items */
                const toks_par_item *x = &p->items[j];
                share = item_ok(x) && toks_memo_news(p->ctx, x->text, x->len, p->flags, p->scr0, TOKS_PAR_SOON, *bytes, &c);
            }
            a->least = UINT64_MAX;         /* it does not stop again */
            if (share) {
                p->items = it;
                p->n_items = n - i;
                return 1;
            }
            it->n = toks_encode_ask(p->ctx, it->text, it->len, p->flags, it->out, it->cap, p->scr0, a);
        }
        *bytes -= len;
    }
    return 0;
}

/* a job of one text the caller stopped in: where its parts begin, so that what it has done stays done. That is the first
 * certified cut inside the gap it stopped at, never the gap's start: a call that begins there would not see the byte before
 * it, which an added token's rules may ask for. 0: they begin at the text's start */
static uint64_t skip_to(const struct toks_par *p)
{
    const toks_par_item *it = p->items;
    uint64_t c = p->ask.at + 1u;
    toks_cuts k;
    if (p->n_items != 1u || p->ask.at == 0u || !toks_cuts_of(p->ctx, p->flags, &k)) { return 0u; }
    uint64_t e = c + PAR_HEAD < p->ask.u.end ? c + PAR_HEAD : p->ask.u.end;
    while (c < e && !toks_cut_ok(p->ctx, &k, (const uint8_t *)it->text, it->len, c)) { c++; }   /* bound: PAR_HEAD */
    return c < e ? c : 0u;
}

/* with skip: the caller's ids up to it, after those it has. 0, or an error */
static int64_t head(struct toks_par *p)
{
    const toks_par_item *it = p->items;
    if (p->skip == 0u) { return 0; }
    int64_t k = toks_encode_head(p->ctx, it->text, it->len, p->flags, it->out, it->cap, p->scr0, &p->ask, p->skip);
    if (k < 0) { return k; }
    toks_gap g = { (const uint8_t *)it->text + p->ask.at, it->out + p->ask.n, p->skip - p->ask.at, (uint64_t)k, 0u };
    p->head = g;
    p->skip_ids = p->ask.n - p->n_pre + (uint64_t)k;
    return 0;
}

/* room for the job's logs when scr0's memo could hold the job: every whole item's and every part's, over gaps[] */
static int log_plan(struct toks_par *p, uint64_t bytes)
{
    if (2u * bytes > toks_memo_room(p->ctx, p->scr0) || grow((void **)&p->ilog, &p->ilog_cap, p->n_items, sizeof(toks_gaps)) != 0 ||
        grow((void **)&p->gaps, &p->gaps_cap, bytes / 256u + 2u * (p->n_items + p->n_parts), sizeof(toks_gap)) != 0) {
        return 0;
    }
    toks_gap *v = p->gaps;
    uint64_t j = 0u;
    for (uint64_t i = 0u; i < p->n_items; i++) {   /* bound: n_items */
        toks_gaps l = NO_LOG;
        l.v = v;
        l.cap = item_bytes(p, i) / 256u + 2u;
        if (j < p->n_parts && p->parts[j].item == i) {
            for (; j < p->n_parts && p->parts[j].item == i; j++) {   /* bound: the item's parts */
                l.v = v;
                l.cap = p->parts[j].len / 256u + 2u;
                p->parts[j].log = l;
                v += l.cap;
            }
        } else {
            p->ilog[i] = l;
            v += l.cap;
        }
    }
    return 1;
}

/* the gaps of split item *it (parts [j, e)), whole again and with their ids where they are now, in its first part's
 * log: a cut leaves the pieces of a gap (head: the caller's) end to end in the text, and their ids end to end in out */
static toks_gaps rejoin(struct toks_par *p, const toks_par_item *it, uint64_t j, uint64_t e)
{
    toks_gaps w = p->parts[j].log;
    uint64_t at = p->n_pre + p->skip_ids;
    w.n = 0u;
    for (; j < e; j++) {                   /* bound: the item's parts */
        const part *q = &p->parts[j];
        const uint32_t *from = q->first ? it->out + at : p->stage + q->slab;
        w.lost |= q->log.lost | (uint32_t)(q->cnt < 0);
        for (uint64_t g = 0u; w.lost == 0u && g < q->log.n; g++) {   /* bound: the part's gaps */
            toks_gap x = q->log.v[g];
            x.ids = it->out + at + (x.ids - from);
            if (w.n == 0u && p->head.n != 0u && p->head.g + p->head.n == x.g) {
                x.n += p->head.n;
                x.k += p->head.k;
                x.g = p->head.g, x.ids = p->head.ids, x.hash = 0u;
                w.v[w.n++] = x;
            } else if (w.n != 0u && w.v[w.n - 1u].g + w.v[w.n - 1u].n == x.g) {
                w.v[w.n - 1u].n += x.n;
                w.v[w.n - 1u].k += x.k;
                w.v[w.n - 1u].hash = 0u;
            } else {
                w.v[w.n++] = x;            /* never past the logs read so far: they lie end to end in gaps[] */
            }
        }
        at += q->cnt > 0 ? (uint64_t)q->cnt : 0u;
    }
    return w;
}

static void copy_slice(const struct toks_par *p, uint64_t u)    /* bytes [u, u + 1) * PAR_COPY of copies[] end to end */
{
    const copy *c = p->copies;
    uint64_t a = u * PAR_COPY, b = a + PAR_COPY, lo = 0u, hi = p->n_copies;
    while (hi - lo > 1u) {                 /* bound: log2(n_copies): the last copy that starts at or before a */
        uint64_t mid = lo + (hi - lo) / 2u;
        if (c[mid].at <= a) { lo = mid; } else { hi = mid; }
    }
    for (; lo < p->n_copies && c[lo].at < b; lo++) {   /* bound: the slice's copies */
        uint64_t x = c[lo].at < a ? a : c[lo].at, y = c[lo + 1u].at < b ? c[lo + 1u].at : b;
        memcpy(c[lo].to + (x - c[lo].at), c[lo].from + (x - c[lo].at), (size_t)(y - x));
    }
}

static void slices(struct toks_par *p, uint32_t k, uint32_t job, uint64_t n);   /* below */

/* the job's gaps into scr0's memo, by its rules, item after item as serial calls would: each item's records are published
 * at once (a text twice in the job is recorded once), and the bytes of those still alive after the last item are copied
 * before anything can read them (in any order: live records share no byte; a dead one's could land on a live one) */
static void remember(struct toks_par *p, uint32_t k)
{
    uint64_t j = 0u, nr = 0u, ng = 0u, at = 0u;
    for (uint64_t i = 0u; i < p->n_items; i++) {   /* bound: n_items: each item's whole gaps */
        const toks_par_item *it = &p->items[i];
        toks_gaps *l = &p->ilog[i];
        uint64_t e = j;
        while (e < p->n_parts && p->parts[e].item == i) { e++; }                /* bound: the item's parts */
        if (e != j) { *l = rejoin(p, it, j, e); }
        j = e;
        if (it->n < 0 || (uint64_t)it->n > it->cap || (uint64_t)it->n < p->n_pre + p->n_suf) { l->lost = 1u; }
        ng += l->lost == 0u ? l->n + 1u : 0u;
    }
    if (grow((void **)&p->recs, &p->recs_cap, ng, sizeof(toks_rec)) != 0 ||
        grow((void **)&p->copies, &p->copies_cap, 2u * ng + 1u, sizeof(copy)) != 0) {
        return;
    }
    for (uint64_t i = 0u; i < p->n_items; i++) {   /* bound: n_items */
        const toks_par_item *it = &p->items[i];
        const toks_gaps *l = &p->ilog[i];
        if (l->lost != 0u) { continue; }
        uint64_t mark = toks_memo_mark(p->ctx, p->scr0);
        uint64_t n = toks_memo_learn(p->ctx, p->scr0, it->text, it->len, p->flags, l->v, l->n, p->skip != 0u ? p->ask.big : 0u,
                                     it->out + p->n_pre, (uint64_t)it->n - p->n_pre - p->n_suf, p->recs + nr);
        if (n != 0u) { toks_memo_seal(p->ctx, p->scr0, mark); }
        nr += n;
    }
    uint64_t pos = toks_memo_mark(p->ctx, p->scr0), ring = toks_memo_room(p->ctx, p->scr0), nc = 0u;
    for (uint64_t i = 0u; i < nr; i++) {   /* bound: nr: a record is its text, then its ids */
        const toks_rec *r = &p->recs[i];
        if (pos - r->pos > ring) { continue; }
        copy t = { r->at, r->gap.g, at };
        copy d = { r->at + ((r->gap.n + 7u) & ~7ull), (const uint8_t *)(const void *)r->gap.ids, at + r->gap.n };
        p->copies[nc++] = t;
        p->copies[nc++] = d;
        at += r->gap.n + 4u * r->gap.k;
    }
    copy end = { NULL, NULL, at };
    p->copies[nc] = end;
    p->n_copies = nc;
    if (nc != 0u) { slices(p, at < 4u * PAR_COPY ? 1u : k, JOB_COPY, (at + PAR_COPY - 1u) / PAR_COPY); }
}

/* ---- the cost model --------------------------------------------------------------------------------------- */

static void ewma(uint64_t *x, uint64_t v)
{
    uint64_t hi = *x * 4u + 20000u;        /* one outlier (a descheduled worker) moves the estimate boundedly */
    if (v > hi) { v = hi; }
    *x = v >= *x ? *x + (v - *x) / 4u : *x - (*x - v) / 4u;
}

static void ewma_cost(uint64_t *x, uint64_t v)   /* going wide's cost: up fast, down slowly (stay on one core */
{                                                /* until going wide has shown it pays) */
    uint64_t hi = *x * 4u + 20000u;
    if (v > hi) { v = hi; }
    *x = v >= *x ? *x + (v - *x) / 2u : *x - (*x - v) / 8u;
}

/* the units of a call of `bytes` on k participants: about t bytes, t / 4 over the last quarter (plan) */
static uint64_t unit_len(uint64_t bytes, uint32_t k)
{
    uint64_t t = bytes / ((uint64_t)k * PAR_UNITS_PER);
    return t < PAR_MIN_UNIT ? PAR_MIN_UNIT : t > PAR_MAX_UNIT ? PAR_MAX_UNIT : t;
}
static uint64_t tail_len(uint64_t t) { return t / 4u < PAR_MIN_UNIT ? PAR_MIN_UNIT : t / 4u; }

/* participant time (ns) beyond est (ns) when k participants share a call of `bytes` at c ps a byte, the join
 * delays aside: eps of est, the idle tail (all but the last to finish wait half a last unit, on average),
 * PAR_UNIT_NS a unit */
static uint64_t extra(const struct toks_par *p, uint64_t bytes, uint32_t k, uint64_t est, uint64_t c)
{
    uint64_t t = unit_len(bytes, k), tl = tail_len(t);
    uint64_t units = (bytes - bytes / 4u) / t + bytes / 4u / tl + 1u;
    return est / 1024u * p->eps + (uint64_t)(k - 1u) * (tl / 2u * c / 1000u) + units * PAR_UNIT_NS;
}

/* the cost a byte the decision assumes: the lower of the units' and the caller's alone. Units of a split call
 * run slower than one core on the same text (each participant's caches see only its units), so the units'
 * cost alone would make the serial estimate, and the participants, grow with going wide; the lower one keeps
 * a medium call narrow. A call too big for the difference to matter goes wide either way. */
static uint64_t c_dec(const struct toks_par *p) { return p->c_ser < p->c_ps ? p->c_ser : p->c_ps; }

/* participants for a call of `bytes` at time `now`: the most that keep the model's efficiency est / (k T(k)) >=
 * PAR_EFF / 1024, k T(k) = est + extra + the join delays of workers 1 .. k - 1, each by its state: a sleeping
 * worker costs a wake, unless calls come back to back (the last ended within a spin): then the one wake buys
 * workers that stay spinning for the calls after it. A started pool's floor is PAR_EFF_SOON, and a sleeping worker's
 * delay is no cost there (nothing runs while it wakes): it is left asleep only when it would come too late to help */
static uint32_t choose_k(const struct toks_par *p, uint64_t bytes, uint64_t now)
{
    if (p->n == 1u || bytes < (p->early != 0u && !p->eager ? TOKS_PAR_SOON : PAR_MIN_BYTES)) { return 1u; }
    uint64_t kmax = bytes / PAR_MIN_UNIT;
    if (kmax > p->n) { kmax = p->n; }
    if (p->eager) { return (uint32_t)kmax; }
    uint64_t c = c_dec(p), est = bytes / 1000u * c, delays = 0u, work = est, late = 0u;
    int hot = p->t_last != 0u && now - p->t_last < toks_a64_load_relaxed(&p->spin_ns), soon = p->early != 0u;
    uint32_t k = 1u;
    while (k < kmax) {                     /* bound: n */
        int asleep = toks_a32_load_relaxed(&p->slots[k].asleep) != 0u;
        delays += asleep && !hot && !soon ? p->o_wake : p->o_join;
        uint64_t all = est + extra(p, bytes, k + 1u, est, c) + delays;
        if (est / 1024u * 1024u < all / 1024u * (soon ? PAR_EFF_SOON : PAR_EFF)) { break; }
        if (asleep) { late = p->lat_wake; }
        work = all;
        k++;
    }
    if (soon && k > 1u) {                  /* the caller works alone until they are there, then all of them share the rest */
        uint64_t rest = work > late ? work - late : 0u;
        if (late + rest / k > est - est / 4u) { return 1u; }
    }
    return k;
}

static void set_spin(struct toks_par *p)
{
    uint64_t v = p->lat_wake < PAR_SPIN_LO ? PAR_SPIN_LO : p->lat_wake > PAR_SPIN_HI ? PAR_SPIN_HI : p->lat_wake;
    toks_a64_store_relaxed(&p->spin_ns, v);
}

/* after job q of k participants, planned from t0, its units finished at t_end: the encode cost; a sleeping
 * worker's join delay (the spin); and what the model did not foresee. A call of >= 2 ms of encodes files it
 * under eps (as a share of the encodes: the copies, caches a split shares less); a shorter call, per worker,
 * under the state worker 1 was in (o_wake / o_join: the join delay and what a woken core costs beyond it,
 * caches and clocks that start cold) */
static void learn(struct toks_par *p, uint32_t k, uint32_t q, uint64_t t0, uint64_t t_end)
{
    uint64_t ns = 0u, bytes = 0u, delays = 0u;
    uint32_t grew = 0u;
    for (uint32_t j = 0u; j < k; j++) {    /* bound: k */
        slot *s = &p->slots[j];
        if (j != 0u) {
            int in = toks_a32_load_acquire(&s->joined) == q && s->t_join >= p->t_go;
            uint64_t d = (in ? s->t_join : t_end) - p->t_go;
            if (s->was_asleep) { ewma(&p->lat_wake, d); }
            delays += d;
            if (!in) { continue; }
        }
        ns += s->busy_ns;
        bytes += s->busy_bytes;
        grew |= s->grew;
    }
    if (bytes >= PAR_MIN_BYTES) { ewma(&p->c_ps, ns * 1000u / bytes); }
    set_spin(p);
    if (grew) { return; }                  /* a scratch grew: no sample of the costs */
    uint64_t est = bytes / 1000u * p->c_ps, all = (uint64_t)k * (t_end - t0);
    uint64_t idle = (uint64_t)(k - 1u) * (p->tail_len / 2u * p->c_ps / 1000u) + p->n_units * PAR_UNIT_NS;
    if (ns >= 2000000u) {                  /* long: the proportional rest */
        uint64_t fixed = ns + delays + idle;
        uint64_t e = all > fixed ? (all - fixed) * 1024u / ns : 0u;
        ewma_cost(&p->eps, e > 512u ? 512u : e);
    } else {                               /* short: the rest per worker */
        uint64_t fixed = est + est / 1024u * p->eps + idle;
        uint64_t o = all > fixed ? (all - fixed) / (k - 1u) : 0u;
        ewma_cost(p->slots[1].was_asleep ? &p->o_wake : &p->o_join, o < 100u ? 100u : o);
        if (p->o_join > p->o_wake) { p->o_join = p->o_wake; }   /* a spinning worker never costs more */
    }
}

/* ---- dispatch ------------------------------------------------------------------------------------------- */

static void worker_loop(slot *s)
{
    struct toks_par *p = s->par;
    uint32_t seen = 0u;
    int grew = 0;
    if (p->early != 0u && scratch_fit(p, s, PAR_SCR_MIN, &grew) != 0) { /* no memory now: its first unit asks again */ }
    toks_a32_store_release(&s->ready, 1u);
    for (;;) {                             /* bound: one pass per job until quit */
        uint32_t w = toks_a32_load_acquire(&s->word);
        if (w == seen) {
            uint64_t t0 = now_ns();
            for (uint32_t i = 1u; (w = toks_a32_load_acquire(&s->word)) == seen; i++) {
                relax();                   /* spin: a busy caller's next job starts without a wake */
                if ((i & 63u) != 0u || now_ns() - t0 < toks_a64_load_relaxed(&p->spin_ns)) {
                    continue;              /* (re-read: create's calibration ends a spin early) */
                }
                toks_a32_store(&s->asleep, 1u);
                while ((w = toks_a32_load(&s->word)) == seen) { addr_wait(&s->word, seen); }   /* bound: until asked */
                toks_a32_store(&s->asleep, 0u);
                break;
            }
        }
        seen = w;
        if (toks_a32_load(&p->quit.v) != 0u) { return; }
        toks_a32_add(&p->active.v, 1u);
        if (toks_a32_load(&p->open.v) != 0u && toks_a32_load(&p->seq.v) == w) {
            s->t_join = now_ns();
            s->busy_ns = 0u;
            s->busy_bytes = 0u;
            s->grew = 0u;
            toks_a32_store_release(&s->joined, w);
            run_job(p, s);
        }
        toks_a32_sub(&p->active.v, 1u);
    }
}

static void lock(struct toks_par *p)
{
    uint32_t z = 0u;
    while (!toks_a32_cas_weak(&p->busy.v, &z, 1u)) {   /* bound: until the other call returns */
        z = 0u;
#if defined(_WIN32)
        SwitchToThread();
#else
        sched_yield();
#endif
    }
}

static void unlock(struct toks_par *p) { toks_a32_store(&p->busy.v, 0u); }

/* opens job q to workers 1 .. k - 1: exactly the workers it takes, each woken on its own word if asleep (or, with
 * awake, left asleep) */
static uint32_t open_job(struct toks_par *p, uint32_t k, int awake)
{
    uint32_t q = toks_a32_load(&p->seq.v) + 1u;
    if (q == 0u) { q = 1u; }               /* words start at 0: a job's number is never 0 */
    toks_a64_store_relaxed(&p->next.v, 0u);
    toks_a64_store_relaxed(&p->fin.v, 0u);
    toks_a32_store(&p->seq.v, q);
    toks_a32_store(&p->open.v, 1u);
    p->t_go = now_ns();
    p->raw = 0u;
    for (uint32_t j = 1u; j < k; j++) {    /* bound: k */
        slot *s = &p->slots[j];
        if (awake && toks_a32_load(&s->asleep) != 0u) { continue; }
        p->raw |= (uint32_t)(toks_a32_load_acquire(&s->ready) == 0u);
        toks_a32_store(&s->word, q);
        s->was_asleep = toks_a32_load(&s->asleep);
        if (s->was_asleep != 0u) { addr_wake(&s->word); }
    }
    return q;
}

static void close_job(struct toks_par *p)
{
    toks_a32_store(&p->open.v, 0u);
    while (toks_a32_load(&p->active.v) != 0u) { relax(); }    /* stragglers leave before the job is rewritten */
}

/* the planned job (planning began at t0) on participants 0 .. k - 1, this thread being 0, until every unit is
 * finished; then learn */
static void dispatch(struct toks_par *p, uint32_t k, uint64_t t0)
{
    slot *s0 = &p->slots[0];
    s0->busy_ns = 0u;
    s0->busy_bytes = 0u;
    s0->grew = 0u;
    uint32_t q = open_job(p, k, 0);
    run_job(p, s0);
    while (toks_a64_load_acquire(&p->fin.v) < p->n_units) { relax(); }   /* bound: the job */
    uint64_t t_end = now_ns();
    close_job(p);
    if (p->raw == 0u) { learn(p, k, q, t0, t_end); }   /* a worker still being made is no sample */
}

static void objs_slice(const struct toks_par *p, uint64_t u)    /* slots [u, u + 1) * PAR_OBJS of objs[] end to end */
{
    toks_par_objs *v = p->objs;
    uint64_t a = u * PAR_OBJS, b = a + PAR_OBJS, lo = 0u, hi = p->n_objs;
    while (hi - lo > 1u) {                 /* bound: log2(n_objs): the last one that starts at or before a */
        uint64_t mid = lo + (hi - lo) / 2u;
        if (v[mid].at <= a) { lo = mid; } else { hi = mid; }
    }
    for (; lo < p->n_objs && v[lo].at < b; lo++) {   /* bound: the slice's */
        uint64_t x = v[lo].at < a ? a - v[lo].at : 0u, y = v[lo].at + v[lo].n > b ? b - v[lo].at : v[lo].n;
        if (x < y && toks_objs_fill(&v[lo], x, y, p->objects, p->n_objects) != 0u) {
            toks_a32_store_relaxed((toks_a32 *)(void *)&v[lo].missing, 1u);   /* a long one may have several slices */
        }
    }
}

/* slice u of a JOB_COPY or JOB_OBJS. An eager pool (the tests') takes the odd ones first: no result depends on the order */
static void slice(const struct toks_par *p, uint64_t u)
{
    uint64_t odd = p->n_units / 2u;
    if (p->eager) { u = u < odd ? 2u * u + 1u : 2u * (u - odd); }
    if (p->job == JOB_COPY) { copy_slice(p, u); } else { objs_slice(p, u); }
}

/* the n slices of a JOB_COPY or JOB_OBJS on participants 0 .. k - 1; sleeping workers only for >= 4 slices each */
static void slices(struct toks_par *p, uint32_t k, uint32_t job, uint64_t n)
{
    p->job = job;
    p->n_units = n;
    if (k > n) { k = (uint32_t)n; }
    if (k > 1u) {
        (void)open_job(p, k, n < 4u * (uint64_t)k);
        run_job(p, &p->slots[0]);
        while (toks_a64_load_acquire(&p->fin.v) < n) { relax(); }   /* bound: the job */
        close_job(p);
    } else {
        for (uint64_t u = 0u; u < n; u++) { slice(p, u); }   /* bound: n */
    }
    p->job = JOB_ENCODE;
}

/* create's measure of this host: an empty job, open until every worker has joined (or 20 ms): four times with
 * the workers held spinning (the first lets new threads settle on their cpus; the fastest of the other three
 * seeds o_join, never under PAR_JOIN0: a delay only ever grows by noise), then twice after they all fell asleep
 * and sat 2 ms in the kernel (the slower seeds o_wake and the spin: a sporadic call finds its workers in a deep
 * idle state). About 5 ms, once per pool. */
static void calibrate(struct toks_par *p)
{
    uint64_t wake = 0u, join = UINT64_MAX;
    for (uint32_t r = 0u; r < 6u; r++) {   /* bound: 6 pings */
        toks_a64_store_relaxed(&p->spin_ns, r < 4u ? 20000000u : 0u);
        if (r >= 4u) {
            uint64_t t = now_ns();
            for (uint32_t j = 1u; j < p->n && now_ns() - t < 20000000u; ) {   /* bound: 20 ms */
                if (toks_a32_load(&p->slots[j].asleep) != 0u) { j++; } else { relax(); }
            }
            for (t = now_ns(); now_ns() - t < 2000000u; ) { relax(); }   /* bound: 2 ms, deep in the kernel */
        }
        p->n_units = 0u;
        uint32_t q = open_job(p, p->n, 0);
        uint64_t t = p->t_go, sum = 0u, cnt = 0u;
        for (uint32_t j = 1u; j < p->n; j++) {   /* bound: n - 1 workers, 20 ms */
            slot *s = &p->slots[j];
            while (toks_a32_load_acquire(&s->joined) != q && now_ns() - t < 20000000u) { relax(); }
            if (toks_a32_load_acquire(&s->joined) == q && s->t_join >= t) {
                sum += s->t_join - t;
                cnt++;
            }
        }
        close_job(p);
        if (cnt != 0u && r >= 1u && r < 4u && sum / cnt < join) { join = sum / cnt; }
        if (cnt != 0u && r >= 4u && sum / cnt > wake) { wake = sum / cnt; }
    }
    if (wake != 0u) { p->o_wake = p->lat_wake = wake < 1000u ? 1000u : wake; }
    if (join != UINT64_MAX && join > p->o_join) { p->o_join = join; }   /* never under PAR_JOIN0 */
    if (p->o_wake < p->o_join) { p->o_wake = p->o_join; }   /* a woken worker costs at least a spinning one */
    p->wake0 = p->o_wake;
    p->join0 = p->o_join;
    set_spin(p);
}

/* the job's items on the caller alone */
static void serial(struct toks_par *p)
{
    p->slots[0].grew = 0u;
    for (uint64_t i = 0u; i < p->n_items; i++) { on_caller(p, i); }   /* bound: n_items */
}

/* a started pool gives back what only a huge text needed (a worker not ready yet makes its scratch right now) */
static void trim(struct toks_par *p)
{
    for (uint32_t i = 1u; p->early != 0u && i < p->n; i++) {   /* bound: n */
        slot *s = &p->slots[i];
        if (toks_a32_load_acquire(&s->ready) == 0u || s->scr_len <= PAR_KEEP_TEXT) { continue; }
        toks_plat_arena_free(s->scr, s->scr_bytes);
        s->scr = NULL;
        s->scr_bytes = s->scr_len = 0u;
    }
    if (p->early != 0u && p->stage_ids > PAR_KEEP_IDS) {
        toks_plat_arena_free((uint8_t *)p->stage, p->stage_ids * 4u);
        p->stage = NULL;
        p->stage_ids = 0u;
    }
}

/* every item of the job, on as many participants as its bytes justify */
static void run_items(struct toks_par *p, uint64_t bytes)
{
    p->last_k = 1u;
    p->ask.at = p->skip = p->skip_ids = p->head.n = 0u;
    if (p->n == 1u || bytes < PAR_MIN_BYTES) {
        serial(p);
        return;
    }
    if (p->scr0 != NULL && toks_memo_room(p->ctx, p->scr0) != 0u && !alone(p, &bytes)) { return; }
    p->skip = skip_to(p);
    bytes -= p->skip;
    uint64_t t0 = now_ns(), pos, hits = 0u, hits1 = 0u;
    uint32_t k = choose_k(p, bytes, t0);
    if (k > 1u && plan(p, bytes, k) == 0 && p->n_units > 1u && head(p) == 0) {
        if (k > p->n_units) { k = (uint32_t)p->n_units; }
        p->last_k = k;
        p->logs = p->scr0 != NULL;
        p->learn = p->logs != 0u && log_plan(p, bytes);
        dispatch(p, k, t0);
        finish_parts(p);
        if (p->learn != 0u) { remember(p, k); }
        p->logs = p->learn = 0u;
        for (uint64_t i = 0u; i < p->n_items; i++) {   /* bound: n_items: a worker had no memory for it */
            if (p->items[i].n == TOKS_E_NOMEM) { on_caller(p, i); }
        }
        trim(p);
        p->t_last = now_ns();
        return;
    }
    slot *s0 = &p->slots[0];               /* the caller alone: timed for the model, the call could split */
    if (p->scr0 != NULL) { toks_scr_memo_ctr(toks_scr_header(p->scr0), &pos, &hits); }
    serial(p);
    if (p->scr0 != NULL) { toks_scr_memo_ctr(toks_scr_header(p->scr0), &pos, &hits1); }
    p->t_last = now_ns();
    if (s0->grew == 0u && hits1 == hits) {   /* a replayed gap is no sample of an encode */
        ewma(&p->c_ps, (p->t_last - t0) * 1000u / bytes);
        ewma(&p->c_ser, (p->t_last - t0) * 1000u / bytes);
    }
    p->o_wake -= p->o_wake > p->wake0 ? (p->o_wake - p->wake0) / 64u : 0u;   /* forget slowly: a cost */
    p->o_join -= p->o_join > p->join0 ? (p->o_join - p->join0) / 64u : 0u;   /* that kept calls serial */
}                                                                             /* gets measured again */

/* ---- public ------------------------------------------------------------------------------------------- */

static uint64_t up(uint64_t v) { return (v + PAR_LINE - 1u) & ~(uint64_t)(PAR_LINE - 1u); }

static int64_t make(toks_par **out, const toks_ctx *ctx, uint32_t n_threads, uint32_t scratch_flags, uint32_t early)
{
    if (out == NULL) { return TOKS_E_ARG; }
    *out = NULL;
    if (ctx == NULL || n_threads > PAR_MAX_N) { return TOKS_E_ARG; }
    if ((scratch_flags & ~(TOKS_SCRATCH_MEMO_MIB(0xFFFu) | TOKS_SCRATCH_CACHE_MIB(0xFFu))) != 0u ||
        !toks_scr_cache_ok(toks_scr_cache_mib(scratch_flags))) {
        return TOKS_E_ARG;                 /* what toks_scratch_init refuses */
    }
    topo tp;
    topo_read(&tp);
    uint32_t n = n_threads;
    if (n == 0u) { n = tp.n_fast < PAR_DEFAULT_N ? tp.n_fast : PAR_DEFAULT_N; }
    if (n > tp.n_cpu) { n = tp.n_cpu; }    /* more participants than cpus never wins */
    uint64_t o_slots = up(sizeof(struct toks_par));
    uint64_t o_thr = o_slots + up((uint64_t)n * sizeof(slot));
    uint64_t bytes = o_thr + up((uint64_t)n * sizeof(thr_t));
    uint8_t *m = toks_plat_arena(bytes);   /* zeroed pages */
    if (m == NULL) { return TOKS_E_NOMEM; }
    struct toks_par *p = (struct toks_par *)(void *)m;
    p->ctx = ctx;
    p->n = n;
    p->n_fast = tp.n_fast;
    p->scr_flags = scratch_flags;
    p->early = early;
    p->mem = m;
    p->mem_bytes = bytes;
    p->slots = (slot *)(void *)(m + o_slots);
    p->thr = (thr_t *)(void *)(m + o_thr);
    p->c_ps = p->c_ser = PAR_C0;
    p->eps = PAR_EPS0;
    p->o_wake = p->lat_wake = p->wake0 = PAR_WAKE0;
    p->o_join = p->join0 = PAR_JOIN0;
    toks_a64_store(&p->spin_ns, (uint64_t)PAR_WAKE0);
    char ev[8];
    p->eager = toks_plat_getenv("TOKS_PAR_EAGER", ev, sizeof ev) == 1 && ev[0] == '1';
    for (uint32_t i = 0u; i < n; i++) {    /* bound: n */
        p->slots[i].par = p;
        p->slots[i].id = i;
    }
    for (uint32_t i = 1u; i < n; i++) {    /* bound: n - 1: workers 1 .. n_fast - 1 on the fast cores */
        if (thr_start(&p->thr[i - 1u], &p->slots[i], &tp, i < tp.n_fast) != 0) {
            p->n = i;                      /* threads [1, i) run: stop and join them */
            toks_par_destroy(p);
            return TOKS_E_NOMEM;
        }
    }
    if (n > 1u && early == 0u) { calibrate(p); }
    *out = p;
    return 0;
}

int64_t toks_par_create(toks_par **out, const toks_ctx *ctx, uint32_t n_threads, uint32_t scratch_flags)
{
    return make(out, ctx, n_threads, scratch_flags, 0u);
}

int64_t toks_par_start(toks_par **out, const toks_ctx *ctx, uint32_t n_threads, uint32_t scratch_flags)
{
    return make(out, ctx, n_threads, scratch_flags, 1u);
}

void toks_par_destroy(toks_par *p)
{
    if (p == NULL) { return; }
    toks_a32_store(&p->quit.v, 1u);
    for (uint32_t i = 1u; i < p->n; i++) {     /* bound: n - 1 */
        toks_a32_add(&p->slots[i].word, 1u);
        addr_wake(&p->slots[i].word);
    }
    for (uint32_t i = 1u; i < p->n; i++) { thr_join(p->thr[i - 1u]); }   /* bound: n - 1 */
    for (uint32_t i = 0u; i < p->n; i++) { toks_plat_arena_free(p->slots[i].scr, p->slots[i].scr_bytes); }
    toks_plat_arena_free((uint8_t *)p->stage, p->stage_ids * 4u);
    toks_plat_free(p->units, p->units_cap * sizeof(unit));
    toks_plat_free(p->parts, p->parts_cap * sizeof(part));
    toks_plat_free(p->cuts, p->cuts_cap * 8u);
    toks_plat_free(p->ilog, p->ilog_cap * sizeof(toks_gaps));
    toks_plat_free(p->gaps, p->gaps_cap * sizeof(toks_gap));
    toks_plat_free(p->recs, p->recs_cap * sizeof(toks_rec));
    toks_plat_free(p->copies, p->copies_cap * sizeof(copy));
    toks_plat_arena_free(p->mem, p->mem_bytes);
}

static int flags_ok(uint32_t flags)
{
    return (flags & ~(TOKS_ADDED_MASK | TOKS_NO_POSTPROCESS | TOKS_CONTINUATION | TOKS_NO_TRUNCATE | TOKS_NO_PAD)) == 0u &&
           (flags & TOKS_ADDED_MASK) != TOKS_ADDED_MASK;
}

static void job_begin(struct toks_par *p, toks_par_item *items, uint64_t n_items, uint32_t flags, void *scr)
{
    p->flags = flags;
    p->scr0 = scr;
    p->reach = toks_reach(p->ctx, flags);
    p->skip = 0u;
    p->items = items;
    p->n_items = n_items;
    toks_pp_ids(p->ctx, flags, &p->pre, &p->n_pre, &p->suf, &p->n_suf);
    p->n_units = 0u;
    p->n_parts = 0u;
}

static int64_t batch(toks_par *p, void *scr, toks_par_item *items, uint64_t n_items, uint32_t flags)
{
    if (p == NULL || (items == NULL && n_items != 0u) || !flags_ok(flags)) { return TOKS_E_ARG; }
    lock(p);
    uint64_t bytes = 0u;
    job_begin(p, items, n_items, flags, scr);
    for (uint64_t i = 0u; i < n_items; i++) { bytes += item_bytes(p, i); }   /* bound: n_items */
    run_items(p, bytes);
    unlock(p);
    return 0;
}

int64_t toks_par_encode_batch(toks_par *p, toks_par_item *items, uint64_t n_items, uint32_t flags)
{
    return batch(p, NULL, items, n_items, flags);
}

int64_t toks_par_encode_on(toks_par *p, void *scr, toks_par_item *items, uint64_t n_items, uint32_t flags)
{
    return scr == NULL ? TOKS_E_ARG : batch(p, scr, items, n_items, flags);
}

uint32_t toks_par_last(const toks_par *p) { return p->last_k; }
uint64_t toks_par_skipped(const toks_par *p) { return p->last_k > 1u ? p->skip : 0u; }

int toks_par_splits(const toks_ctx *ctx, uint32_t flags)
{
    toks_cuts k;
    return toks_cuts_of(ctx, flags, &k);
}

uint64_t toks_par_reach(const toks_ctx *ctx, uint32_t flags) { return toks_reach(ctx, flags); }

int64_t toks_par_objects(toks_par *p, toks_par_objs *v, uint64_t n, void *const *objects, uint32_t n_objects)
{
    if (p == NULL || (n != 0u && v == NULL) || (n_objects != 0u && objects == NULL)) { return TOKS_E_ARG; }
    lock(p);
    uint64_t at = 0u;
    for (uint64_t i = 0u; i < n; i++) {    /* bound: n */
        v[i].at = at;
        v[i].missing = 0u;
        at += v[i].n;
    }
    p->objs = v;
    p->n_objs = n;
    p->objects = objects;
    p->n_objects = n_objects;
    slices(p, p->last_k, JOB_OBJS, (at + PAR_OBJS - 1u) / PAR_OBJS);
    unlock(p);
    return 0;
}

int64_t toks_par_encode(toks_par *p, const void *text, uint64_t len, uint32_t flags, uint32_t *out, uint64_t cap)
{
    if (p == NULL) { return TOKS_E_ARG; }
    if (!flags_ok(flags) || (out == NULL && cap != 0u)) {
        return toks_encode(p->ctx, text, len, flags, out, cap, NULL);   /* its argument error: no scratch read */
    }
    toks_par_item one = { text, len, out, cap, 0 };
    lock(p);
    job_begin(p, &one, 1u, flags, NULL);
    run_items(p, item_bytes(p, 0u));
    unlock(p);
    return one.n;
}

int64_t toks_par_get_info(const toks_par *par, toks_par_info *out)
{
    if (par == NULL || out == NULL || out->size < sizeof(toks_par_info)) { return TOKS_E_ARG; }
    struct toks_par *p = (struct toks_par *)(uintptr_t)par;
    toks_par_info in;
    memset(&in, 0, sizeof in);
    in.size = sizeof in;
    lock(p);
    in.threads = p->n;
    in.fast = p->n_fast;
    in.last = p->last_k;
    in.ns_per_mib = c_dec(p) * 1048576u / 1000u;
    in.wake_ns = p->o_wake;
    in.join_ns = p->o_join;
    if (p->n > 1u) {                       /* the smallest call that takes worker 1 now */
        uint64_t lo = PAR_MIN_BYTES, hi = TOKS_MAX_TEXT, now = now_ns();
        if (choose_k(p, lo, now) > 1u) { hi = lo; }
        else if (choose_k(p, hi, now) == 1u) { lo = hi = 0u; }   /* never: going wide does not pay here */
        while (lo < hi) {                  /* bound: 30 halvings */
            uint64_t mid = lo + (hi - lo) / 2u;
            if (choose_k(p, mid, now) > 1u) { hi = mid; } else { lo = mid + 1u; }
        }
        in.min_bytes = hi;
    }
    unlock(p);
    memcpy(out, &in, sizeof in);
    return 0;
}
