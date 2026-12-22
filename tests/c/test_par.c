/*
 * test_par.c: toks_par (SPEC §0.3, §2.4, §4.10; src/par/par.c). It has no semantics of its own (T2), so every
 * result is compared with the serial toks_encode call on the same bytes, flags and capacity:
 *
 *   - toks_par_encode on inputs from empty to past one unit's 1 MiB limit (word text that cuts everywhere,
 *     added tokens, CJK and letter runs that cut rarely or never), every mode, post-processing on and off,
 *     capacities 0 (NULL out), short, exact and roomy, with canaries past cap; pools of 1, 2, 3, 8 and the
 *     default number of participants, each both as the pool decides (the cost model) and with every
 *     participant forced (env TOKS_PAR_EAGER=1 at create: the parallel paths on every input that has units);
 *   - toks_par_encode_batch: items of mixed lengths and capacities (0 with NULL out, short, exact, roomy),
 *     invalid items (their toks_encode argument errors), big items that the batch splits at cuts, canaries
 *     past every item's cap;
 *   - the policy: a call under 16 KiB never takes a second participant, no call takes more than the pool's cap,
 *     the default pool is a few (<= 8), toks_par_get_info's fields and argument errors; the floor: the eager
 *     pools of >= 2 participants go wide on the inputs of >= 16 KiB with cuts and on the batches (a toks_par that
 *     never parallelizes fails here even with every id equal; eager skips the cost model, so no load decides it);
 *   - a binding's calls (par.h): toks_par_encode_on over the caller's scratch, on conversations that grow by a turn and
 *     on batches, each again, with memos of 0, 1 and 4 MiB, every result against a serial encode without a memo; what
 *     went wide is then in the caller's memo (toks_encode on that scratch gives the same ids, a replay hits and takes
 *     one participant); toks_par_objects against a plain loop; started pools (toks_par_start) answer from their first call;
 *   - two caller threads sharing one pool, calls separated by sleeps longer than the spin (workers park and
 *     are woken), create / destroy cycles, the argument errors.
 * Tokenizers: the fixtures (tests/data/compile, tests/data/spm) and, when present, the real gpt2, llama3,
 * GLM 5.3, Qwen 3.8 and Gemma 4 files. Run under -fsanitize=thread and =address on the hosts.
 *
 *   test_par [scale]     scale 1 (make test): ~1.3 MiB inputs; larger scales add bigger inputs and more rounds
 */
#if !defined(_WIN32)
#  define _POSIX_C_SOURCE 200809L
#  define _DARWIN_C_SOURCE 1
#endif
#include "toks.h"
#include "core.h"                          /* toks_par_quota_cpus: the cgroup quota rule on a fake tree */
#include "split.h"                         /* toks_memo_news, toks_memo_room */
#include "../../src/par/par.h"             /* a binding's calls */

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#  include <windows.h>
#  include <tlhelp32.h>
#  include <direct.h>
#  include <process.h>
#else
#  include <pthread.h>
#  include <sys/stat.h>
#  include <time.h>
#  include <unistd.h>
#  if defined(__APPLE__)
#    include <mach/mach.h>
#  endif
#endif

static int failures;
static long checks;

#define CHECK(cond, ...) do { checks++; if (!(cond)) { failures++; if (failures < 40) { \
    fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } } } while (0)

static uint64_t rng = 0x243F6A8885A308D3ull;
static uint64_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

static void sleep_ms(unsigned ms)
{
#if defined(_WIN32)
    Sleep(ms);
#else
    struct timespec ts = { (time_t)(ms / 1000u), (long)(ms % 1000u) * 1000000L };
    nanosleep(&ts, NULL);
#endif
}

static void set_eager(int on)            /* toks_par_create reads TOKS_PAR_EAGER */
{
#if defined(_WIN32)
    SetEnvironmentVariableA("TOKS_PAR_EAGER", on ? "1" : NULL);
#else
    if (on) { setenv("TOKS_PAR_EAGER", "1", 1); } else { unsetenv("TOKS_PAR_EAGER"); }
#endif
}

static toks_par *pool(toks_ctx *ctx, uint32_t n, uint32_t flags, int eager)
{
    toks_par *p = NULL;
    set_eager(eager);
    int64_t r = toks_par_create(&p, ctx, n, flags);
    set_eager(0);
    CHECK(r == 0 && p != NULL, "create %u eager %d: %" PRId64, n, eager, r);
    return p;
}

static toks_par_info info(toks_par *p)
{
    toks_par_info in;
    memset(&in, 0, sizeof in);
    in.size = sizeof in;
    CHECK(toks_par_get_info(p, &in) == 0, "get_info");
    return in;
}

static uint8_t *slurp(const char *path, uint64_t *len)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) { return NULL; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = (uint8_t *)malloc((size_t)n + 1u);
    if (b == NULL || fread(b, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(b); return NULL; }
    fclose(f);
    *len = (uint64_t)n;
    return b;
}

static toks_ctx *load(const char *name)
{
    char path[1024];
    if (strchr(name, '/') != NULL) { snprintf(path, sizeof path, "%s", name); }
    else {
        const char *root = getenv("TOKS_TOKENIZER_CACHE");
        if (root != NULL && root[0] != 0) { snprintf(path, sizeof path, "%s/%s", root, name); }
        else { snprintf(path, sizeof path, "%s/.cache/toks/tokenizers/%s", getenv("HOME") ? getenv("HOME") : ".", name); }
    }
    uint64_t n;
    uint8_t *b = slurp(path, &n);
    if (b == NULL) { printf("SKIP %s: %s not found\n", name, path); return NULL; }
    toks_ctx *ctx = NULL;
    int64_t r = toks_load_mem_copy(&ctx, b, n, NULL);
    free(b);
    if (r != 0) { printf("SKIP %s: does not load here (%" PRId64 ")\n", name, r); return NULL; }
    return ctx;
}

/* llama3style.json with added tokens whose rules read the bytes next to them: a match refused for the letter before it, ones
 * that take the spaces around them, one that starts with a space. pad: and a padding of the file's own */
static toks_ctx *neighbours(int pad)
{
    static const char *const ADD[7][2] = {
        { "role_", "\"single_word\": false, \"lstrip\": false, \"rstrip\": false, \"special\": false" },
        { "qzname", "\"single_word\": true, \"lstrip\": false, \"rstrip\": false, \"special\": false" },
        { "<r>", "\"single_word\": false, \"lstrip\": false, \"rstrip\": true, \"special\": false" },
        { " <b>", "\"single_word\": false, \"lstrip\": false, \"rstrip\": false, \"special\": true" },
        { "<b>", "\"single_word\": false, \"lstrip\": false, \"rstrip\": false, \"special\": false" },
        { "<l>", "\"single_word\": false, \"lstrip\": true, \"rstrip\": false, \"special\": false" },
        { "andy", "\"single_word\": true, \"lstrip\": false, \"rstrip\": false, \"special\": true" },
    };
    static const char LIST[] = "\"added_tokens\": [", PAD[] = "\"padding\": null";
    uint64_t n, k = 0;
    char *b = (char *)slurp("tests/data/compile/llama3style.json", &n), *j = (char *)malloc((size_t)n + 4096u);
    if (b != NULL) { b[n] = 0; }
    char *list = b != NULL ? strstr(b, LIST) : NULL, *none = b != NULL ? strstr(b, PAD) : NULL;
    toks_ctx *ctx = NULL;
    CHECK(list != NULL && none != NULL && none < list, "llama3style.json: no added tokens after its padding");
    if (list != NULL && none != NULL && none < list) {
        k = (uint64_t)(none - b);
        memcpy(j, b, (size_t)k);
        k += (uint64_t)sprintf(j + k, "%s", pad ? "\"padding\": {\"strategy\": \"BatchLongest\", \"direction\": \"Right\", \"pad_to_multiple_of\": 16, "
                                                 "\"pad_id\": 5, \"pad_type_id\": 0, \"pad_token\": \"x\"}" : PAD);
        none += sizeof PAD - 1u;
        list += sizeof LIST - 1u;
        memcpy(j + k, none, (size_t)(list - none));
        k += (uint64_t)(list - none);
        for (int i = 0; i < 7; i++) {
            k += (uint64_t)sprintf(j + k, "{\"id\": %d, \"content\": \"%s\", \"normalized\": false, %s},", 273 + i, ADD[i][0], ADD[i][1]);
        }
        memcpy(j + k, list, (size_t)(b + n - list));
        k += (uint64_t)(b + n - list);
        int64_t r = toks_load_mem_copy(&ctx, j, k, NULL);
        CHECK(r == 0, "llama3style.json with seven more tokens: %" PRId64, r);
    }
    free(b); free(j);
    return ctx;
}

/* ================================================================ inputs */

static const char *const WORDS[] = {
    "the", "of", "and", "token", "parallel", "split", "Hello", "world", "it's", "we'll", "x", "1234567",
    "3.14", "foo_bar", "(a, b)", "{", "}", ";", "->", "==", "\xc3\xa9t\xc3\xa9", "na\xc3\xafve", "\xd0\xbc\xd0\xb8\xd1\x80",
    "\xe4\xb8\xad\xe6\x96\x87", "\xe3\x80\x82", "e\xcc\x81", "\xf0\x9f\x98\x80", "<|a|>", "@", "<|endoftext|>",
    "<|im_start|>", "<|eot_id|>", "<bos>", "<|turn>", "\xe2\x96\x81", "  ", "\t", "\xff",
};
#define N_WORDS (sizeof WORDS / sizeof WORDS[0])

/* added tokens of the tokenizer under test, for gen's kind 0 (own_tokens; none: WORDS' alone) */
static struct { const char *p; size_t n; } OWN[32];
static uint32_t n_own;
static void own_tokens(const toks_ctx *ctx)
{
    const void *b;
    uint64_t n;
    uint32_t id;
    n_own = 0;
    for (uint32_t i = 0; ctx != NULL && i < 4000u && n_own < 32u && toks_added(ctx, i, &b, &n, &id) >= 0; i += i < 24u ? 1u : 97u) {
        if (n != 0u && n < 64u) { OWN[n_own].p = (const char *)b; OWN[n_own++].n = (size_t)n; }
    }
}

/* neighbours()'s tokens under test: half the texts start with a token and then bytes another token's rules refuse because of
 * it, and a quarter are tokens and short gaps from the first byte to the last */
static int glue;
static const char *const GLUE[] = { "role_qzname ", "<r>  <b> ", "<r> <b>", "role_andy ", "<b>andy<b> ", "<|a|>qznamex ", "<l>qzname" };

/* n bytes of text of a kind: 0 words and separators (cuts everywhere; with OWN tokens some texts start with one, and one
 * is often followed by another), 1 a long CJK / letter run with rare breaks (few cuts), 2 one letter run (no cut at all) */
static uint64_t gen(uint8_t *t, uint64_t n, int kind)
{
    uint64_t k = 0;
    int own = n_own != 0u && kind == 0 && rnd() % 3u == 0u, dense = glue && kind == 0 && rnd() % 4u == 0u;
    if (glue && kind == 0 && n > 64u && rnd() % 2u == 0u) {
        const char *g = GLUE[rnd() % (sizeof GLUE / sizeof GLUE[0])];
        k = strlen(g);
        memcpy(t, g, (size_t)k);
    }
    while (k < n) {
        const char *w;
        if (kind == 2) { w = "a"; }
        else if (kind == 1) { w = (rnd() % 997u == 0u) ? "\xe3\x80\x82 " : "\xe4\xb8\xad"; }
        else {
            uint64_t r = rnd() % 100u;
            w = r < 55u ? WORDS[rnd() % N_WORDS] : r < 85u ? " " : r < 93u ? "\n" : r < 97u ? ", " : "\n\n";
        }
        size_t l = strlen(w);
        if (own || (n_own != 0u && kind == 0 && rnd() % (dense ? 12u : 400u) == 0u)) {
            uint32_t i = (uint32_t)(rnd() % n_own);
            w = OWN[i].p, l = OWN[i].n;
            own = rnd() % 2u == 0u;
        }
        if (k + l > n) { break; }
        memcpy(t + k, w, l);
        k += l;
    }
    if (dense && k + 3u <= n) { memcpy(t + k, "<b>", 3u); k += 3u; }
    return k;
}

/* ================================================================ one-big-input checks */

typedef struct ref { uint64_t n; uint32_t *ids; } ref;

static ref serial(toks_ctx *ctx, void *scr, const uint8_t *t, uint64_t len, uint32_t flags)
{
    ref r;
    r.ids = (uint32_t *)malloc(4u * (len + 80u));
    int64_t n = toks_encode(ctx, t, len, flags, r.ids, len + 80u, scr);
    CHECK(n >= 0, "serial encode %" PRId64, n);
    r.n = n < 0 ? 0u : (uint64_t)n;
    return r;
}

#define CANARY 0xA5A5A5A5u

/* toks_par_encode at capacity cap against the serial ids: the same count, the same prefix, nothing past cap;
 * the participants it took: <= the pool's cap, 1 under 16 KiB */
static void doc_check(toks_par *p, const char *what, const uint8_t *t, uint64_t len, uint32_t flags, ref *r, uint64_t cap)
{
    uint32_t *o = (uint32_t *)malloc(4u * (cap + 64u));
    for (uint64_t i = 0; i < cap + 64u; i++) { o[i] = CANARY; }
    int64_t n = toks_par_encode(p, t, len, flags, cap != 0u ? o : NULL, cap);
    int same = n == (int64_t)r->n;
    uint64_t m = r->n < cap ? r->n : cap;
    for (uint64_t i = 0; same && i < m; i++) { same = o[i] == r->ids[i]; }
    int clean = 1;
    for (uint64_t i = cap; i < cap + 64u; i++) { clean &= o[i] == CANARY; }
    CHECK(same && clean, "%s: len %" PRIu64 " flags %u cap %" PRIu64 ": n %" PRId64 " want %" PRIu64 " same %d clean %d",
          what, len, flags, cap, n, r->n, same, clean);
    toks_par_info in = info(p);
    CHECK(in.last >= 1u && in.last <= in.threads && (len >= (16u << 10) || in.last == 1u),
          "%s: len %" PRIu64 " took %u of %u participants", what, len, in.last, in.threads);
    free(o);
}

static const uint32_t FLAGS[6] = {
    0u, TOKS_NO_POSTPROCESS, TOKS_ADDED_NONSPECIAL, TOKS_ADDED_NONE | TOKS_NO_POSTPROCESS,
    TOKS_ADDED_NONSPECIAL | TOKS_CONTINUATION, TOKS_ADDED_NONE,
};

static void docs(const char *label, toks_ctx *ctx, int scale, int real)
{
    /* inputs and their serial ids once; then every pool on them */
    uint64_t sizes[] = { 0u, 1u, 100u, 40000u, 300000u, 1300000u, 3000000u };
    uint32_t nsz = scale > 1 ? 7u : (real ? 5u : 6u);
    enum { NF = 2 };
    uint8_t *t[7];
    uint64_t len[7];
    uint32_t fl[7][NF];
    ref r[7][NF];
    uint64_t sb = toks_scratch_bytes(ctx, 3100000u, 0u);
    void *scr = malloc((size_t)sb);
    CHECK(toks_scratch_init(ctx, scr, sb, 0u) == 0, "scratch");
    uint64_t with_cuts = 0, big = 0, runs = 0, wide = 0, ewide = 0;
    uint32_t ethreads = 0;
    for (uint32_t si = 0; si < nsz; si++) {
        int kind = (si >= 3u && rnd() % 4u == 0u) ? (int)(1u + rnd() % 2u) : 0;
        t[si] = (uint8_t *)malloc(sizes[si] + 1u);
        len[si] = gen(t[si], sizes[si], kind);
        for (int fi = 0; fi < NF; fi++) {
            fl[si][fi] = FLAGS[rnd() % 6u];
            r[si][fi] = serial(ctx, scr, t[si], len[si], fl[si][fi]);
            uint64_t offs[4];
            if (toks_split_points(ctx, t[si], len[si], fl[si][fi], 32u, offs, 4u, NULL) > 0) {
                with_cuts++;
                big += len[si] >= (16u << 10);
            }
        }
    }
    uint32_t pools[] = { 1u, 2u, 3u, 8u, 0u };
    for (uint32_t pi = 0; pi < 10u; pi++) {
        int eager = pi % 2u == 0u;
        toks_par *p = pool(ctx, pools[pi / 2u], 0u, eager);
        if (p == NULL) { continue; }
        if (eager && info(p).threads > ethreads) { ethreads = info(p).threads; }
        for (uint32_t si = 0; si < nsz; si++) {
            for (int fi = 0; fi < NF; fi++) {
                uint64_t n = r[si][fi].n, caps[4] = { 0u, n / 2u, n, n + 40u };
                for (int ci = 0; ci < 4; ci++) {
                    if (ci != 3 && len[si] > 200000u && (rnd() % 3u) != 0u) { continue; }
                    doc_check(p, label, t[si], len[si], fl[si][fi], &r[si][fi], caps[ci]);
                    wide += info(p).last > 1u;
                    ewide += eager && info(p).last > 1u;
                    runs++;
                }
            }
            if (pi == 4u && si == 3u) { sleep_ms(30u); }   /* longer than the spin: the workers sleep, then wake */
        }
        toks_par_destroy(p);
    }
    /* the floor: an eager pool of >= 2 participants splits every call of >= 16 KiB with cuts (k = n, no model), so
     * none going wide is a toks_par that never parallelizes, ids still equal; it does not depend on the load */
    CHECK(big == 0u || ethreads < 2u || ewide > 0u, "%s: no eager call went wide (%" PRIu64 " inputs x flags of >= 16 KiB"
          " with cuts, eager pools of up to %u participants)", label, big, ethreads);
    printf("  %-14s toks_par_encode: %" PRIu64 " calls equal serial, %" PRIu64 " of them parallel (%" PRIu64
           " of %u inputs x flags have cuts)\n", label, runs, wide, with_cuts, nsz * NF);
    for (uint32_t si = 0; si < nsz; si++) {
        free(t[si]);
        for (int fi = 0; fi < NF; fi++) { free(r[si][fi].ids); }
    }
    free(scr);
}

/* ================================================================ batches */

static void batches(const char *label, toks_ctx *ctx, int scale)
{
    uint64_t sb = toks_scratch_bytes(ctx, 400000u, 0u);
    void *scr = malloc((size_t)sb);
    CHECK(toks_scratch_init(ctx, scr, sb, 0u) == 0, "scratch");
    uint32_t n_items = 300u * (uint32_t)scale;
    toks_par_item *it = (toks_par_item *)calloc(n_items, sizeof *it);
    uint8_t **txt = (uint8_t **)calloc(n_items, sizeof *txt);
    ref *rf = (ref *)calloc(n_items, sizeof *rf);
    uint32_t **buf = (uint32_t **)calloc(n_items, sizeof *buf);
    uint64_t *cap = (uint64_t *)calloc(n_items, 8u);
    uint32_t pools[] = { 1u, 4u, 0u };
    uint64_t wide = 0, ewide = 0;
    uint32_t ethreads = 0;
    for (int round = 0; round < 6; round++) {
        uint32_t flags = FLAGS[round % 6];
        for (uint32_t i = 0; i < n_items; i++) {
            uint64_t r = rnd() % 30u;          /* 1 in 30 big enough for the batch to split it at its cuts */
            uint64_t want = r == 0u ? 100000u + rnd() % 300000u : r < 4u ? rnd() % 60000u : rnd() % 3000u;
            txt[i] = (uint8_t *)malloc(want + 1u);
            uint64_t len = gen(txt[i], want, rnd() % 10u == 0u ? 1 : 0);
            rf[i] = serial(ctx, scr, txt[i], len, flags);
            uint64_t c[5] = { 0u, rf[i].n / 2u, rf[i].n, rf[i].n + 9u, len + 80u };
            cap[i] = c[rnd() % 5u];
            buf[i] = (uint32_t *)malloc(4u * (cap[i] + 64u));
            it[i].text = txt[i];
            it[i].len = len;
            it[i].cap = cap[i];
            it[i].out = cap[i] != 0u ? buf[i] : NULL;
            it[i].n = 12345;
            if (rnd() % 50u == 0u) { it[i].text = NULL; it[i].len = 5u; }              /* TOKS_E_ARG */
            if (rnd() % 50u == 0u) { it[i].len = (1ull << 29) + 1u; }                  /* TOKS_E_LIMIT */
        }
        toks_par *p = pool(ctx, pools[round % 3], (round & 1u) ? TOKS_SCRATCH_CACHE_MIB(4) : 0u, round < 3);
        if (p != NULL && round < 3 && info(p).threads > ethreads) { ethreads = info(p).threads; }
        for (int rep = 0; rep < 2 && p != NULL; rep++) {
            for (uint32_t i = 0; i < n_items; i++) {
                for (uint64_t k = 0; k < cap[i] + 64u; k++) { buf[i][k] = CANARY; }
                it[i].n = 12345;
            }
            uint64_t from = rep == 0 ? 0u : n_items / 3u;            /* the second pass: a sub-array */
            CHECK(toks_par_encode_batch(p, it + from, n_items - from, flags) == 0, "batch");
            toks_par_info in = info(p);
            CHECK(in.last >= 1u && in.last <= in.threads, "batch took %u of %u", in.last, in.threads);
            wide += in.last > 1u;
            ewide += round < 3 && in.last > 1u;
            for (uint32_t i = (uint32_t)from; i < n_items; i++) {
                int64_t want;
                if (it[i].text == NULL && it[i].len != 0u) { want = TOKS_E_ARG; }
                else if (it[i].len > (1ull << 29)) { want = TOKS_E_LIMIT; }
                else { want = (int64_t)rf[i].n; }
                int same = it[i].n == want;
                uint64_t m = want <= 0 ? 0u : ((uint64_t)want < cap[i] ? (uint64_t)want : cap[i]);
                for (uint64_t k = 0; same && want >= 0 && k < m; k++) { same = buf[i][k] == rf[i].ids[k]; }
                for (uint64_t k = cap[i]; same && k < cap[i] + 64u; k++) { same = buf[i][k] == CANARY; }
                CHECK(same, "%s batch item %u: n %" PRId64 " want %" PRId64 " cap %" PRIu64, label, i, it[i].n, want, cap[i]);
            }
        }
        toks_par_destroy(p);
        for (uint32_t i = 0; i < n_items; i++) { free(txt[i]); free(rf[i].ids); free(buf[i]); }
    }
    CHECK(ethreads < 2u || ewide > 0u, "%s: no eager batch went wide (eager pools of up to %u participants)", label,
          ethreads);                       /* the floor, as docs()': hundreds of items, k = n */
    printf("  %-14s toks_par_encode_batch: 6 rounds x %u items x 2 passes equal serial, %" PRIu64 " passes parallel\n",
           label, n_items, wide);
    free(it); free(txt); free(rf); free(buf); free(cap); free(scr);
}

/* ================================================================ a binding's calls: the caller's scratch and memo */

static uint64_t fresh_of(const toks_ctx *ctx, const void *text, uint64_t len, uint32_t flags, void *scr)
{                                          /* the bytes of text scr's memo does not hold, all of them counted (a few  */
    toks_news c = { 0u, 0u };              /* twice: a space that two tokens take) */
    CHECK(toks_memo_news(ctx, text, len, flags, scr, UINT64_MAX, len, &c) == 0 && c.seen >= len && c.seen <= len + len / 1024u + 8u,
          "news: %" PRIu64 " of %" PRIu64, c.seen, len);
    return c.fresh;
}

static uint64_t memo_hits(void *scr)
{
    uint64_t pos, hits;
    toks_scr_memo_ctr(toks_scr_header(scr), &pos, &hits);
    return hits;
}

/* items on the caller's scratch against serial ids: counts, prefixes, nothing past cap; the participants it took */
static uint32_t on_check(toks_par *p, void *mine, const char *what, toks_par_item *it, ref *r, uint64_t n, uint32_t flags)
{
    for (uint64_t i = 0; i < n; i++) {
        for (uint64_t k = 0; k < it[i].cap + 8u; k++) { it[i].out[k] = CANARY; }
        it[i].n = 12345;
    }
    CHECK(toks_par_encode_on(p, mine, it, n, flags) == 0, "%s: encode_on", what);
    for (uint64_t i = 0; i < n; i++) {
        uint64_t m = r[i].n < it[i].cap ? r[i].n : it[i].cap;
        int same = it[i].n == (int64_t)r[i].n && memcmp(it[i].out, r[i].ids, (size_t)m * 4u) == 0;
        for (uint64_t k = it[i].cap; same && k < it[i].cap + 8u; k++) { same = it[i].out[k] == CANARY; }
        CHECK(same, "%s: item %" PRIu64 " of %" PRIu64 " (%" PRIu64 " B, flags %u): n %" PRId64 " want %" PRIu64, what, i, n,
              it[i].len, flags, it[i].n, r[i].n);
    }
    return info(p).last;
}

/* toks_par_objects: n_v runs of ids (some of one id, some empty, one long) as pointers, some of them missing */
static void objects(toks_par *p, uint32_t n_v)
{
    enum { NO = 3000 };
    static char obj[NO];
    void **table = (void **)calloc(NO, sizeof *table);
    toks_par_objs *v = (toks_par_objs *)calloc(n_v + 1u, sizeof *v);
    for (uint32_t i = 0; i < NO; i++) { table[i] = i % 997u == 5u ? NULL : &obj[i]; }
    for (uint32_t i = 0; i < n_v; i++) {
        uint64_t n = i % 40u == 3u ? 40000u + rnd() % 9000u : rnd() % 7u == 0u ? 0u : rnd() % 1200u;
        uint32_t *ids = (uint32_t *)malloc(4u * n + 4u), some = (uint32_t)(rnd() % 3u);   /* 0: no id is missing */
        for (uint64_t k = 0; k < n; k++) { ids[k] = some != 0u && rnd() % 5000u == 0u ? (rnd() % 2u ? 5u : NO + 7u) : 6u + (uint32_t)(rnd() % 900u); }
        toks_par_objs one = { (void **)malloc((n + 1u) * sizeof(void *)), i % 6u == 5u ? NULL : ids, n, (uint32_t)(i % 12u == 5u ? 5u : 77u), 9u, 9u };
        one.to[n] = &one;                                /* past its end: never written */
        v[i] = one;
        if (one.ids == NULL) { free(ids); }
    }
    CHECK(toks_par_objects(p, v, n_v, table, NO) == 0, "objects");
    for (uint32_t i = 0; i < n_v; i++) {
        uint32_t none = 0, bad = v[i].to[v[i].n] == NULL;
        for (uint64_t k = 0; k < v[i].n; k++) {
            uint32_t id = v[i].ids != NULL ? v[i].ids[k] : v[i].id;
            void *want = id < NO ? table[id] : NULL;
            none |= want == NULL;
            bad |= v[i].to[k] != want;
        }
        CHECK(!bad && v[i].missing == none, "objects %u of %u (%" PRIu64 "): bad %u missing %u want %u", i, n_v, v[i].n, bad, v[i].missing, none);
        free(v[i].to); free((void *)(uintptr_t)v[i].ids);
    }
    free(v); free(table);
}

/* toks_encode_ask: stopped where it says and gone on with, a text's ids are toks_encode's; the caller's memo, when it holds
 * the first half already, is what makes it stop in the middle. So are those of a pool's two halves: up to a certified cut
 * in the gap it stopped at (toks_encode_head), and from there. n_mid: the calls that stopped after their first gap */
static void stops(const char *label, toks_ctx *ctx, void *mine, void *cold, uint32_t flags, uint64_t *n_mid)
{
    enum { MAXT = 60000 };
    uint8_t *t = (uint8_t *)malloc(MAXT + 1u);
    uint32_t *o = (uint32_t *)malloc(4u * (MAXT + 208u)), *ids = (uint32_t *)malloc(4u * (MAXT + 200u));
    for (uint32_t i = 0; i < 24u; i++) {
        uint64_t len = gen(t, rnd() % 4u == 0u ? rnd() % 700u : rnd() % MAXT, rnd() % 8u == 0u ? 1 : 0);
        uint64_t half = rnd() % (len + 1u);
        while (half < len && (t[half] & 0xC0u) == 0x80u) { half++; }
        if (i % 3u != 0u) { (void)toks_encode(ctx, t, half, flags, o, half + 90u, mine); }
        int64_t n = toks_encode(ctx, t, len, flags, ids, len + 90u, cold);
        uint64_t cap = i % 7u == 6u ? rnd() % (len + 1u) : len + 90u, m = (uint64_t)n < cap ? (uint64_t)n : cap;
        for (uint64_t k = 0; k < cap + 8u; k++) { o[k] = CANARY; }
        toks_ask a;
        toks_cuts k;
        memset(&a, 0, sizeof a);
        a.few = rnd() % 2u ? rnd() % 3000u : 0u, a.least = 1u + rnd() % 9000u, a.more = rnd() % 2u ? rnd() % 20000u : 0u;
        int64_t r = toks_encode_ask(ctx, t, len, flags, o, cap, mine, &a);
        if (r == TOKS_STOPPED) {
            CHECK(a.at < len && len - a.at + a.more >= a.least, "%s: stopped at %" PRIu64 " of %" PRIu64, label, a.at, len);
            *n_mid += a.at != 0u;
            uint64_t know = a.n < m ? a.n : m;           /* a prefix is final when the call stops */
            CHECK(a.at == 0u || memcmp(o, ids, (size_t)know * 4u) == 0, "%s: the ids before the stop", label);
            uint32_t left = a.at != 0u && cap >= (uint64_t)n && toks_cuts_of(ctx, flags, &k) ? 3u : 0u;
            for (uint64_t c = a.at + 1u; left != 0u && c < a.u.end; c += 1u + rnd() % 3u) {
                if (!toks_cut_ok(ctx, &k, t, len, c)) { continue; }
                int64_t h = toks_encode_head(ctx, t, len, flags, o, cap, mine, &a, c), at = (int64_t)a.n + h;
                int64_t rest = toks_encode(ctx, t + c, len - c, flags | TOKS_CONTINUATION | TOKS_NO_POSTPROCESS, o + at, cap - (uint64_t)at, cold);
                CHECK(h >= 0 && rest >= 0 && at + rest <= n && memcmp(o, ids, (size_t)(at + rest) * 4u) == 0,
                      "%s: the gap at %" PRIu64 " up to a cut at %" PRIu64 ", and from there (%" PRIu64 " B, flags %u)", label, a.at, c, len, flags);
                left--;
            }
            a.least = UINT64_MAX;
            r = toks_encode_ask(ctx, t, len, flags, o, cap, mine, &a);
        }
        CHECK(r == n && memcmp(o, ids, (size_t)m * 4u) == 0 && o[cap] == CANARY, "%s: ask %" PRId64 " want %" PRId64 " (%" PRIu64 " B, flags %u)",
              label, r, n, len, flags);
        CHECK(toks_encode(ctx, t, len, flags, o, len + 90u, mine) == n && memcmp(o, ids, (size_t)n * 4u) == 0, "%s: replay after ask", label);
    }
    free(t); free(o); free(ids);
}

/* a conversation: every step appends a turn (added tokens in it, short and long gaps) and encodes all of it; a held
 * text takes one participant and hits; toks_encode on the caller's scratch reads what a wide call recorded. n_tail: the
 * calls that did both, replayed what the memo holds and went wide with a long new turn; n_skip: those that shared the new
 * turn alone */
static void talk(const char *label, toks_ctx *ctx, toks_par *p, void *mine, void *cold, uint32_t flags, uint64_t *n_wide,
                 uint64_t *n_held, uint64_t *n_tail, uint64_t *n_skip)
{
    enum { MAXT = 1500000 };
    uint8_t *t = (uint8_t *)malloc(MAXT + 1u);
    uint32_t *o = (uint32_t *)malloc(4u * (MAXT + 200u)), *ids = (uint32_t *)malloc(4u * (MAXT + 200u));
    uint64_t len = 0;
    for (uint32_t turn = 0; turn < 24u; turn++) {
        uint64_t add = turn % 6u == 1u ? 30000u + rnd() % 90000u : rnd() % 4000u;
        len += gen(t + len, len + add > MAXT ? 0u : add, rnd() % 12u == 0u ? 1 : 0);
        ref r = { 0u, ids };
        int64_t n = toks_encode(ctx, t, len, flags, ids, len + 90u, cold);
        CHECK(n >= 0, "serial %" PRId64, n);
        r.n = (uint64_t)n;
        toks_par_item one = { t, len, o, rnd() % 5u == 0u ? rnd() % (len + 1u) : len + 90u, 0 };
        uint64_t h0 = memo_hits(mine);
        uint32_t k = on_check(p, mine, label, &one, &r, 1u, flags);
        *n_wide += k > 1u;
        *n_tail += k > 1u && memo_hits(mine) > h0;
        *n_skip += k > 1u && memo_hits(mine) > h0 && toks_par_skipped(p) != 0u;
        if (turn % 3u != 0u) { continue; }
        uint64_t left = fresh_of(ctx, t, len, flags, mine);
        h0 = memo_hits(mine);
        k = on_check(p, mine, "again", &one, &r, 1u, flags);
        if (left <= len / 8u && len >= (16u << 10)) {
            CHECK(k == 1u && memo_hits(mine) > h0, "%s: a held text of %" PRIu64 " B took %u", label, len, k);
            (*n_held)++;
        }
        memset(o, 0xA5, (size_t)(len + 90u) * 4u);
        CHECK(toks_encode(ctx, t, len, flags, o, len + 90u, mine) == n && memcmp(o, ids, (size_t)n * 4u) == 0,
              "%s: toks_encode on the caller's scratch after the pool (%" PRIu64 " B)", label, len);
    }
    free(t); free(o); free(ids);
}

/* a batch, three times: texts of every size, some twice in it, some with a capacity too small, and then twice more with
 * a third of its texts new, at its end or everywhere in it; the caller's memo then holds what the same serial calls leave
 * in a scratch of its flags (mf), when it can hold all of it (texts and ids: one that laps keeps what came at the right time) */
static void again(const char *label, toks_ctx *ctx, toks_par *p, void *mine, void *cold, uint32_t flags, uint32_t mf,
                  uint64_t *n_wide)
{
    enum { NB = 60 };
    toks_par_item it[NB];
    ref r[NB];
    uint64_t mb = toks_scratch_bytes(ctx, 150000u, mf), a = 0, b = 0, all = 0, need = 0;
    void *serial_scr = malloc((size_t)mb);
    CHECK(toks_scratch_init(ctx, serial_scr, mb, mf) == 0, "scratch");
    for (uint32_t i = 0; i < NB; i++) {
        uint64_t want = i % 20u == 7u ? 60000u + rnd() % 60000u : i % 5u == 0u ? rnd() % 300u : rnd() % 9000u;
        uint8_t *x = (uint8_t *)malloc(want + 1u);
        uint64_t l = gen(x, want, i % 11u == 3u ? 1 : 0);
        if (i % 13u == 12u) { free(x); l = it[i - 5u].len; x = (uint8_t *)malloc(l + 1u); memcpy(x, it[i - 5u].text, l); }
        r[i].ids = (uint32_t *)malloc(4u * (l + 90u));
        r[i].n = (uint64_t)toks_encode(ctx, x, l, flags, r[i].ids, l + 90u, cold);
        uint64_t cap = i % 9u == 4u ? r[i].n / 2u : l + 90u;
        toks_par_item one = { x, l, (uint32_t *)malloc(4u * (cap + 8u)), cap, 0 };
        it[i] = one;
    }
    for (int rep = 0; rep < 3; rep++) {
        *n_wide += on_check(p, mine, "batch", it, r, NB, flags) > 1u;
        for (uint32_t i = 0; i < NB; i++) { (void)toks_encode(ctx, it[i].text, it[i].len, flags, it[i].out, it[i].cap, serial_scr); }
    }
    uint32_t every = rnd() % 2u;                         /* 1: every third text; 0: the last third */
    for (uint32_t i = every ? 2u : 2u * NB / 3u; i < NB; i += every ? 3u : 1u) {
        uint8_t *x = (uint8_t *)(uintptr_t)it[i].text;
        it[i].len = gen(x, it[i].len, 0);
        r[i].n = (uint64_t)toks_encode(ctx, x, it[i].len, flags, r[i].ids, it[i].len + 90u, cold);
    }
    for (int rep = 0; rep < 2; rep++) {
        *n_wide += on_check(p, mine, "mixed", it, r, NB, flags) > 1u;
        for (uint32_t i = 0; i < NB; i++) { (void)toks_encode(ctx, it[i].text, it[i].len, flags, it[i].out, it[i].cap, serial_scr); }
    }
    for (uint32_t i = 0; i < NB; i++) {
        all += it[i].len;
        need += 2u * it[i].len + 4u * r[i].n;            /* a third of it was written twice */
        if (it[i].cap >= r[i].n) {                       /* a text whose ids did not fit is not recorded by the pool */
            a += fresh_of(ctx, it[i].text, it[i].len, flags, mine);
            b += fresh_of(ctx, it[i].text, it[i].len, flags, serial_scr);
        }
        free((void *)(uintptr_t)it[i].text); free(it[i].out); free(r[i].ids);
    }
    toks_info inf;
    memset(&inf, 0, sizeof inf);
    inf.size = sizeof inf;
    int padded = toks_get_info(ctx, &inf) == 0 && inf.pad_on != 0u && (flags & (TOKS_NO_PAD | TOKS_CONTINUATION)) == 0u;   /* never recorded */
    CHECK(a <= b + all / 50u || need + need / 3u > toks_memo_room(ctx, mine) || padded,
          "%s: %" PRIu64 " bytes of a batch are not in the caller's memo, %" PRIu64 " after serial calls", label, a, b);
    free(serial_scr);
}

/* one batch whose own records lap the memo: it fills a 1 MiB ring, is refused, and then holds the refused texts again, which
 * starts the next lap over its first records. Only the records still in the ring may be copied (they are copied in
 * parallel: a dead one's bytes could land on a live one's), and what the memo answers afterwards is right. 1 when the
 * batch's records did lap (a tokenizer with few ids a byte never fills the ring with half its size of text) */
static int laps(const char *label, toks_ctx *ctx, void *cold)
{
    enum { NB = 1480, L = 330, FIRST = 1000, MIB = 1 };
    uint64_t mb = toks_scratch_bytes(ctx, 4096u, TOKS_SCRATCH_MEMO_MIB(MIB));
    void *mine = malloc((size_t)mb);
    uint8_t *t = (uint8_t *)malloc(FIRST * (size_t)L);
    uint32_t *o = (uint32_t *)malloc(4u * NB * (size_t)(L + 98u)), *ids = (uint32_t *)malloc(4u * FIRST * (size_t)(L + 90u));
    toks_par_item *it = (toks_par_item *)calloc(NB, sizeof *it);
    ref *r = (ref *)calloc(NB, sizeof *r);
    toks_par *p = NULL;
    set_eager(1);
    CHECK(toks_scratch_init(ctx, mine, mb, TOKS_SCRATCH_MEMO_MIB(MIB)) == 0 &&
          toks_par_start(&p, ctx, 8u, TOKS_SCRATCH_MEMO_MIB(0)) == 0, "laps: start");
    set_eager(0);
    for (uint32_t i = 0; i < FIRST; i++) {
        for (uint32_t k = 0; k < L; k++) { t[i * L + k] = (uint8_t)"~!@#$%^&*()_+{}|:<>?=-[];,./`QXZ"[rnd() % 32u]; }
        int64_t n = toks_encode(ctx, t + i * L, L, 0u, ids + i * (L + 90u), L + 90u, cold);
        CHECK(n >= 0 && n <= L + 90, "laps: serial %" PRId64, n);
        r[i].n = (uint64_t)n, r[i].ids = ids + i * (L + 90u);
    }
    for (uint32_t i = 0; i < NB; i++) {              /* the last of the first ones, again and again */
        uint32_t of = i < FIRST ? i : FIRST - 1u - (i - FIRST) % 160u;
        toks_par_item one = { t + of * (size_t)L, L, o + i * (size_t)(L + 98u), L + 90u, 0 };
        it[i] = one, r[i] = r[of];
    }
    uint64_t m0 = toks_memo_mark(ctx, mine), ring = toks_memo_room(ctx, mine);
    uint32_t k = p != NULL ? on_check(p, mine, "laps", it, r, NB, 0u) : 0u;
    int lapped = k > 1u && toks_memo_mark(ctx, mine) - m0 > ring;
    for (uint32_t i = 0; i < FIRST; i++) {
        int64_t n = toks_encode(ctx, it[i].text, L, 0u, o, L + 90u, mine);
        CHECK(n == (int64_t)r[i].n && memcmp(o, r[i].ids, (size_t)n * 4u) == 0, "%s: text %u after a batch that lapped the memo", label, i);
    }
    toks_par_destroy(p);
    free(mine); free(t); free(o); free(ids); free(it); free(r);
    return lapped;
}

static void on_caller(const char *label, toks_ctx *ctx, int scale)
{
    static const uint32_t MEMO[3] = { 0u, TOKS_SCRATCH_MEMO_MIB(0), TOKS_SCRATCH_MEMO_MIB(1) };
    uint64_t held = 0, wide = 0, tail = 0, skip = 0, mid = 0, sb = toks_scratch_bytes(ctx, 1500000u, 0u);
    void *cold = malloc((size_t)sb);
    toks_par *p = NULL;
    own_tokens(ctx);
    for (uint32_t round = 0; round < 6u * (uint32_t)scale; round++) {
        uint32_t mf = MEMO[round % 3u], flags = FLAGS[(round * 5u) % 6u] | (round % 4u == 3u ? TOKS_NO_PAD | TOKS_NO_TRUNCATE : 0u);
        uint64_t mb = toks_scratch_bytes(ctx, 1500000u, mf);
        char *block = (char *)malloc((size_t)mb + 64u);
        void *mine = block + 8u * (1u + round % 7u);         /* the caller's scratch at any alignment */
        CHECK(toks_scratch_init(ctx, mine, mb, mf) == 0 && toks_scratch_init(ctx, cold, sb, TOKS_SCRATCH_MEMO_MIB(0)) == 0, "scratch");
        set_eager(round % 2u == 0u);
        CHECK(toks_par_start(&p, ctx, round % 3u == 2u ? 3u : 8u, TOKS_SCRATCH_MEMO_MIB(0)) == 0 && p != NULL, "start");
        set_eager(0);
        if (p == NULL) { free(block); continue; }
        again(label, ctx, p, mine, cold, flags, mf, &wide);
        talk(label, ctx, p, mine, cold, flags, &wide, &held, &tail, &skip);
        stops(label, ctx, mine, cold, flags, &mid);
        for (uint32_t n = 0; n < 900u; n = n * 3u + 1u) { objects(p, n); }
        toks_par_destroy(p);
        free(block);
    }
    int lapped = laps(label, ctx, cold);
    uint32_t o[128];
    const char *t = "a few words";
    toks_par_item one = { t, 11u, o, 100u, 0 };
    p = pool(ctx, 2u, 0u, 0);
    CHECK(toks_par_encode_on(p, NULL, &one, 1u, 0u) == TOKS_E_ARG && toks_par_encode_on(NULL, cold, &one, 1u, 0u) == TOKS_E_ARG &&
          toks_par_encode_on(p, cold, NULL, 1u, 0u) == TOKS_E_ARG && toks_par_encode_on(p, cold, &one, 1u, 3u) == TOKS_E_ARG &&
          toks_par_objects(NULL, NULL, 0u, NULL, 0u) == TOKS_E_ARG && toks_par_objects(p, NULL, 1u, NULL, 0u) == TOKS_E_ARG &&
          toks_par_objects(p, NULL, 0u, NULL, 0u) == 0, "argument errors");
    toks_par_destroy(p);
    for (int k = 0; k < 20; k++) {                       /* a started pool: used at once, or never */
        CHECK(toks_par_start(&p, ctx, 1u + (uint32_t)k % 9u, 0u) == 0, "start");
        if (k % 2 == 0) { CHECK(toks_par_encode_on(p, cold, &one, 1u, 0u) == 0 && one.n > 0, "first call"); }
        toks_par_destroy(p);
    }
    CHECK(skip >= tail - tail / 8u, "%s: %" PRIu64 " of %" PRIu64 " calls encoded what the caller had done again", label, tail - skip, tail);
    printf("  %-14s toks_par_encode_on: %" PRIu64 " wide calls, %" PRIu64 " replays, %" PRIu64 " that did both (%" PRIu64
           " shared the new part alone) and %" PRIu64 " stops equal serial%s\n", label, wide, held, tail, skip, mid,
           lapped ? ", a batch that lapped its memo" : "");
    own_tokens(NULL);
    free(cold);
}

/* ================================================================ shared pool, policy, errors */

typedef struct shared { toks_par *p; const uint8_t *t; uint64_t len; ref *r; int bad; } shared;

#if !defined(_WIN32)
static void *caller(void *arg)
{
    shared *s = (shared *)arg;
    uint32_t *o = (uint32_t *)malloc(4u * (s->r->n + 8u));
    for (int k = 0; k < 6; k++) {
        int64_t n = toks_par_encode(s->p, s->t, s->len, 0u, o, s->r->n + 8u);
        if (n != (int64_t)s->r->n || memcmp(o, s->r->ids, (size_t)s->r->n * 4u) != 0) { s->bad++; }
    }
    free(o);
    return NULL;
}
#endif

static void shared_pool(toks_ctx *ctx)
{
    uint64_t sb = toks_scratch_bytes(ctx, 400000u, 0u);
    void *scr = malloc((size_t)sb);
    CHECK(toks_scratch_init(ctx, scr, sb, 0u) == 0, "scratch");
    uint8_t *t = (uint8_t *)malloc(400000u);
    uint64_t len = gen(t, 400000u, 0);
    ref r = serial(ctx, scr, t, len, 0u);
    toks_par *p = pool(ctx, 4u, 0u, 1);
#if !defined(_WIN32)
    shared a = { p, t, len, &r, 0 }, b = { p, t, len, &r, 0 };
    pthread_t ta, tb;
    int ra = pthread_create(&ta, NULL, caller, &a);
    int rb = pthread_create(&tb, NULL, caller, &b);
    CHECK(ra == 0 && rb == 0, "threads");
    if (ra == 0) { pthread_join(ta, NULL); }
    if (rb == 0) { pthread_join(tb, NULL); }
    CHECK(a.bad == 0 && b.bad == 0, "two callers on one pool: %d / %d bad", a.bad, b.bad);
#endif
    uint32_t *o = (uint32_t *)malloc(4u * (r.n + 8u));
    for (int k = 0; k < 3; k++) {             /* parked workers wake for each call */
        sleep_ms(20u);
        CHECK(toks_par_encode(p, t, len, 0u, o, r.n + 8u) == (int64_t)r.n && memcmp(o, r.ids, (size_t)r.n * 4u) == 0,
              "after a sleep");
        toks_par_info e = info(p);
        CHECK(e.last == e.threads, "an eager pool of %u on 400 KB took %u", e.threads, e.last);
    }
    toks_par_item one = { t, len, o, r.n + 8u, 0 };
    CHECK(toks_par_encode(NULL, t, len, 0u, o, 8u) == TOKS_E_ARG, "pool NULL");
    CHECK(toks_par_encode(p, t, len, 3u, o, 8u) == TOKS_E_ARG, "mode 3");
    CHECK(toks_par_encode(p, t, len, 64u, o, 8u) == TOKS_E_ARG, "unknown flag");
    CHECK(toks_par_encode(p, NULL, len, 0u, o, 8u) == TOKS_E_ARG, "text NULL");
    CHECK(toks_par_encode(p, t, len, 0u, NULL, 8u) == TOKS_E_ARG, "out NULL");
    CHECK(toks_par_encode(p, t, (1ull << 29) + 1u, 0u, o, 8u) == TOKS_E_LIMIT, "limit");
    CHECK(toks_par_encode_batch(NULL, &one, 1u, 0u) == TOKS_E_ARG, "batch pool NULL");
    CHECK(toks_par_encode_batch(p, NULL, 1u, 0u) == TOKS_E_ARG, "batch items NULL");
    CHECK(toks_par_encode_batch(p, &one, 1u, 3u) == TOKS_E_ARG, "batch mode 3");
    {   /* a refused batch touches no item (toks.h): n and out as they were, for mode 3, unknown bits and a NULL pool */
        static const uint32_t BAD[] = { 3u, 64u, 128u, 1u << 31 };
        for (size_t b = 0; b <= sizeof BAD / sizeof BAD[0]; b++) {   /* bound: 5 calls */
            for (uint32_t k = 0; k < 8u; k++) { o[k] = 0xC0DE0000u + k; }
            toks_par_item two[2] = { { t, len, o, 4u, -12345 }, { t, 7u, o + 4, 4u, -54321 } };
            int64_t rb = b < sizeof BAD / sizeof BAD[0] ? toks_par_encode_batch(p, two, 2u, BAD[b])
                                                         : toks_par_encode_batch(NULL, two, 2u, 0u);
            int same = two[0].n == -12345 && two[1].n == -54321;
            for (uint32_t k = 0; k < 8u; k++) { same &= o[k] == 0xC0DE0000u + k; }
            CHECK(rb == TOKS_E_ARG && same, "batch %s 0x%x: %" PRId64 ", items untouched %d",
                  b < sizeof BAD / sizeof BAD[0] ? "flags" : "pool NULL", b < sizeof BAD / sizeof BAD[0] ? BAD[b] : 0u, rb, same);
        }
    }
    CHECK(toks_par_encode_batch(p, NULL, 0u, 0u) == 0, "batch empty");
    CHECK(toks_par_encode_batch(p, &one, 1u, 0u) == 0 && one.n == (int64_t)r.n, "batch of one");
    toks_par_info in;
    memset(&in, 0, sizeof in);
    in.size = sizeof in - 1u;
    CHECK(toks_par_get_info(p, &in) == TOKS_E_ARG, "get_info short size");
    in.size = sizeof in;
    CHECK(toks_par_get_info(NULL, &in) == TOKS_E_ARG && toks_par_get_info(p, NULL) == TOKS_E_ARG, "get_info NULL");
    toks_par_destroy(p);

    /* the policy, as the pool decides: under 16 KiB nobody else; the default pool is a few; a big call
     * spreads only after the model measured it is worth it, and never past the cap */
    p = pool(ctx, 0u, 0u, 0);
    in = info(p);
    CHECK(in.threads >= 1u && in.threads <= 8u && in.fast >= 1u, "default pool: %u threads, %u fast", in.threads, in.fast);
    CHECK(in.ns_per_mib > 0u && in.wake_ns > 0u && in.join_ns > 0u, "a model before the first call");
    CHECK(in.threads == 1u ? in.min_bytes == 0u : in.min_bytes >= (16u << 10), "min_bytes %" PRIu64, in.min_bytes);
    for (int k = 0; k < 4; k++) {
        CHECK(toks_par_encode(p, t, 16000u, 0u, o, r.n + 8u) >= 0 && info(p).last == 1u, "16000 B took %u", info(p).last);
        CHECK(toks_par_encode(p, t, len, 0u, o, r.n + 8u) == (int64_t)r.n && info(p).last <= in.threads, "400 KB");
    }
    toks_par_destroy(p);
    toks_par *q = (toks_par *)1;
    CHECK(toks_par_create(NULL, ctx, 2u, 0u) == TOKS_E_ARG, "create out NULL");
    CHECK(toks_par_create(&q, NULL, 2u, 0u) == TOKS_E_ARG && q == NULL, "create ctx NULL");
    CHECK(toks_par_create(&q, ctx, 5000u, 0u) == TOKS_E_ARG && q == NULL, "create too many");
    CHECK(toks_par_create(&q, ctx, 2u, TOKS_SCRATCH_CACHE_MIB(3)) == TOKS_E_ARG && q == NULL, "create cache 3 MiB");
    q = (toks_par *)1;
    CHECK(toks_par_create(&q, ctx, 2u, 1u << 21) == TOKS_E_ARG && q == NULL, "create scratch flag bit 21");
    q = (toks_par *)1;
    CHECK(toks_par_create(&q, ctx, 2u, 1u << 31) == TOKS_E_ARG && q == NULL, "create scratch flag bit 31");
    toks_par_destroy(NULL);
    static const uint32_t NT[] = { 1u, 2u, 3u, 8u };   /* "at most n_threads participants, the caller included" */
    for (size_t k = 0; k < sizeof NT / sizeof NT[0]; k++) {
        q = pool(ctx, NT[k], 0u, 0);
        if (q == NULL) { continue; }
        toks_par_info qi = info(q);
        CHECK(qi.threads >= 1u && qi.threads <= NT[k], "a pool of at most %u: %u threads", NT[k], qi.threads);
        CHECK(toks_par_encode(q, t, len, 0u, o, r.n + 8u) == (int64_t)r.n && info(q).last <= qi.threads,
              "a pool of at most %u: the call took %u", NT[k], info(q).last);
        toks_par_destroy(q);
    }
    for (int k = 0; k < 20; k++) {            /* create / destroy cycles, some with one call */
        q = pool(ctx, 1u + (uint32_t)(k % 7), 0u, k & 1);
        if (k % 3 == 0) { CHECK(toks_par_encode(q, t, 50000u, 0u, NULL, 0u) >= 0, "cycle call"); }
        toks_par_destroy(q);
    }
    free(o); free(r.ids); free(t); free(scr);
}

/* the cpus this process may run on are at most the online ones; the threads of this process, or -1 with no probe */
static long online_cpus(void)
{
#if defined(_WIN32)
    return (long)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
#else
    return sysconf(_SC_NPROCESSORS_ONLN);
#endif
}

#if defined(__linux__)
/* a cgroup v2 quota on the process's own cgroup, in whole cpus rounded up, or -1: a bound no pool passes (toks_par
 * reads every level, and v1, and rounds by its 75% line, never above this). A process under no quota checks nothing
 * here; a run under one (systemd-run --user --scope -p CPUQuota=200% build/.../test_par) does. */
static long quota_cpus(void)
{
    char line[1024], path[1100];
    long q = -1;
    FILE *f = fopen("/proc/self/cgroup", "r");
    if (f == NULL) { return -1; }
    while (fgets(line, sizeof line, f) != NULL) {
        if (strncmp(line, "0::", 3) != 0) { continue; }
        line[strcspn(line, "\n")] = 0;
        snprintf(path, sizeof path, "/sys/fs/cgroup%s/cpu.max", strcmp(line + 3, "/") == 0 ? "" : line + 3);
        FILE *m = fopen(path, "r");
        unsigned long long a = 0u, b = 0u;
        if (m != NULL) {
            if (fscanf(m, "%llu %llu", &a, &b) == 2 && b != 0u) { q = (long)((a + b - 1u) / b); }   /* "max": none */
            fclose(m);
        }
    }
    fclose(f);
    return q;
}
#endif

/* a fake cgroup tree under build/, one per process (two tiers run at once), for quota_rule */
static void t_mkdir(const char *p)
{
#if defined(_WIN32)
    _mkdir(p);
#else
    mkdir(p, 0755);
#endif
}

static void t_rmdir(const char *p)
{
#if defined(_WIN32)
    _rmdir(p);
#else
    rmdir(p);
#endif
}

static void t_put(const char *path, const char *text)   /* the file's whole content; NULL: no such file */
{
    if (text == NULL) { remove(path); return; }
    FILE *f = fopen(path, "wb");
    if (f != NULL) { fputs(text, f); fclose(f); }
}

/* the cgroup cpu quota rule (usage.md, Threads) through par.c's reader with its roots on a fake tree, on every runner:
 * the tightest quota over a cgroup and its ancestors, v2 and v1; "max", -1 or no file is none; a fractional quota adds
 * a participant only while each gets >= 75% of a cpu, a whole one adds none */
static void quota_rule(void)
{
#if defined(_WIN32)
    long pid = (long)_getpid();
#else
    long pid = (long)getpid();
#endif
    static const char *const DIRS[6] = { "", "/v2", "/v2/a", "/v2/a/b", "/v1", "/v1/a" };
    static const char *const FILES[5] = { "/v2/a/b/cpu.max", "/v2/a/cpu.max", "/v2/cpu.max", "/v1/a/cpu.cfs_quota_us",
                                          "/v1/a/cpu.cfs_period_us" };
    static const struct { const char *cg, *f[5]; uint32_t want; } C[] = {   /* f: v2 leaf, parent, root; v1 */
        { "0::/a/b\n", { "150000 100000\n", "max 100000\n", NULL, NULL, NULL }, 2u },   /* 150%, unlimited parent */
        { "0::/a/b\n", { "120000 100000\n", NULL, NULL, NULL, NULL }, 1u },           /* 2 would get 60% each */
        { "0::/a/b\n", { "250000 100000\n", NULL, NULL, NULL, NULL }, 3u },           /* 3 get 83% each */
        { "0::/a/b\n", { "50000 100000\n", NULL, NULL, NULL, NULL }, 1u },            /* under one cpu: one */
        { "0::/a/b\n", { "300000 100000\n", NULL, NULL, NULL, NULL }, 3u },           /* whole: no extra one */
        { "0::/a/b\n", { "400000 100000\n", "200000 100000\n", NULL, NULL, NULL }, 2u },   /* a tighter parent */
        { "0::/a/b\n", { "max 100000\n", NULL, "150000 100000\n", NULL, NULL }, 2u },   /* the root (a container) */
        { "0::/\n", { NULL, NULL, "200000 100000\n", NULL, NULL }, 2u },               /* "0::/": the root itself */
        { "0::/a/b\n", { NULL, NULL, NULL, NULL, NULL }, 0u },                          /* no file: none */
        { "0::/a/b\n", { "max 100000\n", NULL, NULL, NULL, NULL }, 0u },                /* "max": none */
        { "12:cpu,cpuacct:/a\n", { NULL, NULL, NULL, "150000\n", "100000\n" }, 2u },    /* v1 */
        { "12:cpu,cpuacct:/a\n", { NULL, NULL, NULL, "-1\n", "100000\n" }, 0u },        /* v1 -1: none */
        { "4:cpuset:/a\n", { NULL, NULL, NULL, "150000\n", "100000\n" }, 0u },          /* not the cpu controller */
        { "12:cpu:/a\n0::/a/b\n", { "300000 100000\n", NULL, NULL, "150000\n", "100000\n" }, 2u },   /* the tightest */
    };
    char b[160], d[6][200], f[5][240], cg[200], v2[200], v1[200];
    snprintf(b, sizeof b, "build/test_par-cgroup-%ld", pid);
    for (int i = 0; i < 6; i++) { snprintf(d[i], sizeof d[i], "%s%s", b, DIRS[i]); t_mkdir(d[i]); }
    for (int k = 0; k < 5; k++) { snprintf(f[k], sizeof f[k], "%s%s", b, FILES[k]); }
    snprintf(cg, sizeof cg, "%s/cgroup", b);
    snprintf(v2, sizeof v2, "%s/v2", b);
    snprintf(v1, sizeof v1, "%s/v1", b);
    for (unsigned i = 0u; i < sizeof C / sizeof C[0]; i++) {
        t_put(cg, C[i].cg);
        for (int k = 0; k < 5; k++) { t_put(f[k], C[i].f[k]); }
        uint32_t got = toks_par_quota_cpus(cg, v2, v1);
        CHECK(got == C[i].want, "quota case %u: %u participants, want %u", i, got, C[i].want);
    }
    for (int k = 0; k < 5; k++) { t_put(f[k], NULL); }
    t_put(cg, NULL);
    CHECK(toks_par_quota_cpus(cg, v2, v1) == 0u, "no cgroup file: no quota");
    for (int i = 5; i >= 0; i--) { t_rmdir(d[i]); }
}

static long thread_count(void)
{
#if defined(_WIN32)
    HANDLE h = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (h == INVALID_HANDLE_VALUE) { return -1; }
    THREADENTRY32 te;
    te.dwSize = sizeof te;
    long n = 0;
    DWORD me = GetCurrentProcessId();
    for (BOOL ok = Thread32First(h, &te); ok; ok = Thread32Next(h, &te)) { n += te.th32OwnerProcessID == me; }
    CloseHandle(h);
    return n;
#elif defined(__APPLE__)
    thread_act_array_t list;
    mach_msg_type_number_t n = 0;
    if (task_threads(mach_task_self(), &list, &n) != KERN_SUCCESS) { return -1; }
    for (mach_msg_type_number_t i = 0; i < n; i++) { mach_port_deallocate(mach_task_self(), list[i]); }
    vm_deallocate(mach_task_self(), (vm_address_t)list, n * sizeof list[0]);
    return (long)n;
#elif defined(__linux__)
    FILE *f = fopen("/proc/self/status", "r");
    if (f == NULL) { return -1; }
    char line[256];
    long n = -1;
    while (fgets(line, sizeof line, f) != NULL) {
        if (strncmp(line, "Threads:", 8) == 0) { n = strtol(line + 8, NULL, 10); break; }
    }
    fclose(f);
    return n;
#else
    return -1;
#endif
}

/* toks.h's pool sizes and threads: the default pool is min(8, fast); no more participants than the cpus the process
 * may run on, for any request (1024 here); fast is at most those; a pool's threads exist from create on (no thread
 * per call) and toks_par_destroy joins them (the process's thread count is back where it was); min_bytes is the
 * smallest call that goes wide (an eager pool, whose decision reads no clock) */
static void pool_counts(toks_ctx *ctx)
{
    long cpus = online_cpus();
    toks_par *p = pool(ctx, 0u, 0u, 0);
    if (p == NULL) { return; }
    toks_par_info in = info(p);
    CHECK(in.fast >= 1u && (long)in.fast <= cpus, "fast %u, %ld cpus online", in.fast, cpus);
    CHECK(in.threads == (in.fast < 8u ? in.fast : 8u), "the default pool: %u threads, %u fast (want min(8, fast))", in.threads,
          in.fast);
    toks_par_destroy(p);
    p = pool(ctx, 1024u, 0u, 0);
    if (p == NULL) { return; }
    uint32_t big = info(p).threads;                         /* the cpus the process may run on, as the pool sees them */
    CHECK(info(p).threads >= 1u && (long)info(p).threads <= cpus, "1024 asked: %u threads, %ld cpus online", info(p).threads, cpus);
    long qc = -1;                                           /* a cgroup v2 quota on the process's own cgroup (linux) */
#if defined(__linux__)
    qc = quota_cpus();
    CHECK(qc < 1 || (long)info(p).threads <= qc, "1024 asked: %u threads under a cpu quota of %ld cpus",
          info(p).threads, qc);
#endif
    toks_par_destroy(p);
#if defined(_WIN32)
    /* the process's affinity mask: narrowed to one of its cpus, a pool of 1024 asked has one participant (a runner of
     * two cpus or more checks it) */
    DWORD_PTR pm = 0u, sm = 0u;
    if (GetActiveProcessorGroupCount() == 1u && GetProcessAffinityMask(GetCurrentProcess(), &pm, &sm) &&
        (pm & (pm - 1u)) != 0u) {
        DWORD_PTR lo = pm & (~pm + 1u);
        if (SetProcessAffinityMask(GetCurrentProcess(), lo)) {
            toks_par *q = pool(ctx, 1024u, 0u, 0);
            if (q != NULL) {
                CHECK(info(q).threads == 1u, "1024 asked under a 1-cpu affinity mask: %u threads", info(q).threads);
                toks_par_destroy(q);
            }
            SetProcessAffinityMask(GetCurrentProcess(), pm);
        }
    }
#endif

    sleep_ms(50u);                                          /* the pools above: their joined threads leave the count */
    long t0 = thread_count();
    if (t0 < 0) { printf("  SKIP thread counts: no probe on this os\n"); return; }
    uint64_t len = 1u << 20;
    char *t = (char *)malloc((size_t)len);
    uint32_t *o = (uint32_t *)malloc((size_t)len * 4u);
    if (t == NULL || o == NULL) { CHECK(0, "malloc"); free(t); free(o); return; }
    static const char S[] = "The quick brown fox jumps over the lazy dog; 1234 pack my box with five dozen liquor jugs.\n";
    for (uint64_t i = 0; i < len; i++) { t[i] = S[i % (sizeof S - 1u)]; }
    p = pool(ctx, 4u, 0u, 1);                               /* eager: a call this big goes wide */
    if (p == NULL) { free(t); free(o); return; }
    uint32_t threads = info(p).threads, widest = 0u;
    int64_t n0 = toks_par_encode(p, t, len, 0u, o, len);
    long t1 = thread_count();
    for (int k = 0; k < 20; k++) {                          /* bound: 20 calls */
        CHECK(toks_par_encode(p, t, len, 0u, o, len) == n0, "call %d", k);
        if (info(p).last > widest) { widest = info(p).last; }
    }
    long t2 = thread_count();
    CHECK(n0 > 0 && t2 == t1 && t1 - t0 <= (long)threads - 1, "threads: %ld before create, %ld after a call, %ld after 20 more "
          "(a pool of %u, calls of up to %u)", t0, t1, t2, threads, widest);
    /* min_bytes, "the smallest call that would take a second participant now": on this eager pool (no clock in its
     * decision) a call of min_bytes on text with cuts takes two or more, one byte less runs on the caller alone */
    uint64_t mb = info(p).min_bytes;
    uint32_t at = 0u, below = 0u;
    if (threads > 1u && mb > 1u && mb <= len) {
        CHECK(toks_par_encode(p, t, mb, 0u, o, len) > 0, "a call of min_bytes");
        at = info(p).last;
        CHECK(toks_par_encode(p, t, mb - 1u, 0u, o, len) > 0, "a call of min_bytes - 1");
        below = info(p).last;
        CHECK(at >= 2u && below == 1u, "min_bytes %" PRIu64 ": a call of it took %u participants, one byte less %u", mb, at, below);
    } else {
        CHECK(threads == 1u ? mb == 0u : mb > 1u, "min_bytes %" PRIu64 " for a pool of %u", mb, threads);
    }
    toks_par_destroy(p);
    long t3 = thread_count();
    unsigned waited = 0u;
    while (t3 != t0 && waited < 1000u) { sleep_ms(10u); waited += 10u; t3 = thread_count(); }   /* bound: 100 polls */
    CHECK(t3 == t0, "toks_par_destroy: %ld threads 1 s after, %ld before create", t3, t0);
    printf("  pool counts: default %u of %u fast, %ld cpus (1024 asked: %u; own cgroup's quota %ld cpus, -1: none); threads"
           " %ld -> %ld (a pool of %u, widest call %u) -> %ld after destroy (+%u ms); min_bytes %" PRIu64 ": %u participants,"
           " one byte less %u\n", in.threads, in.fast, cpus, big, qc, t0, t2, threads, widest, t3, waited, mb, at, below);
    free(t);
    free(o);
}

int main(int argc, char **argv)
{
    int scale = argc > 1 ? atoi(argv[1]) : 1;
    if (scale < 1) { scale = 1; }
    quota_rule();
    static const char *const FIX[] = {
        "tests/data/compile/llama3style.json", "tests/data/compile/gpt2style.json",
        "tests/data/compile/qwen35style.json", "tests/data/compile/nosplit.json",
        "tests/data/spm/gemma4like.json", "tests/data/spm/mistrallike.json", "tests/data/spm/meta_always_split.json",
        "tests/data/spm/llamalike.json",
    };
    for (size_t k = 0; k < sizeof FIX / sizeof FIX[0]; k++) {
        toks_ctx *c = load(FIX[k]);
        if (c == NULL) { continue; }
        const char *label = strrchr(FIX[k], '/') + 1;
        docs(label, c, scale, 0);
        on_caller(label, c, scale);
        if (k < 2 || k == 4) { batches(label, c, scale); }
        if (k == 0) { shared_pool(c); pool_counts(c); }
        toks_unload(c);
    }
    for (int pad = 0; pad < 2; pad++) {
        toks_ctx *c = neighbours(pad);
        if (c == NULL) { continue; }
        glue = 1;
        on_caller(pad ? "neighbours, pad" : "neighbours", c, scale);
        glue = 0;
        toks_unload(c);
    }
    static const char *const REAL[] = { "gpt2", "llama3", "glm53", "qwen38", "gemma4" };
    for (size_t k = 0; k < sizeof REAL / sizeof REAL[0]; k++) {
        toks_ctx *c = load(REAL[k]);
        if (c == NULL) { continue; }
        docs(REAL[k], c, scale, 1);
        on_caller(REAL[k], c, scale);
        if (scale > 1 || k == 1) { batches(REAL[k], c, scale); }
        toks_unload(c);
    }
    printf("test_par: %ld checks, %d failures\n", checks, failures);
    return failures != 0;
}
