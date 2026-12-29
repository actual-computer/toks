/* k5_long.c: the long-piece cache behind K5's K6 call, one c file for every tier (kernels.md §6 "Long pieces") */
#include "bpe.h"
#include "kernels.h"

static inline uint32_t lc_hash(const uint8_t *p, uint64_t n)          /* one multiply per 8 bytes, loads inside p */
{
    uint64_t h = 0x9E3779B97F4A7C15ull ^ n, i = 0;
    for (; i + 8u <= n; i += 8u) { h = toks_mix64(h, bpe_load_le(p + i, 8u)); }   /* bound: n / 8 */
    if (i < n) { h = toks_mix64(h, bpe_load_le(p + i, n - i)); }
    return TOKS_TEST_DEGEN((uint32_t)(h ^ (h >> 29)));
}

static inline int lc_same(const uint8_t *a, const uint8_t *b, uint64_t n)             /* every byte of [0, n) */
{
    uint64_t i = 0;
    for (; i + 8u <= n; i += 8u) {                                     /* bound: n / 8 */
        if (bpe_load_le(a + i, 8u) != bpe_load_le(b + i, 8u)) { return 0; }
    }
    return i == n || bpe_load_le(a + i, n - i) == bpe_load_le(b + i, n - i);
}

static inline uint64_t lc_ids_at(uint64_t len) { return (4u + len + 3u) & ~(uint64_t)3u; }      /* in the entry */
static inline uint64_t lc_bytes(uint64_t len, uint64_t n) { return (lc_ids_at(len) + 4u * n + 27u) & ~(uint64_t)15u; }

/* a hit (generation, hash, length, every byte; inside the filled arena, n <= len): its ids at out, 16 bytes at a
 * time (K5's room is len + 4), their count; else 0 */
static TOKS_INLINE_ALWAYS uint64_t lc_get(toks_lcache *lc, toks_k6_args *a, const uint32_t *s,
                                                             uint32_t h)
{
    uint64_t len = a->len, hl = (uint64_t)h | (len << 32), g;
    for (uint32_t w = 0; w < 4u; w++, s += 4) {                        /* bound: 4 slots */
        memcpy(&g, s, 8);                                              /* the slot's hash and length at once */
        if (g != hl || s[3] != (uint32_t)lc->gen || s[2] + lc_bytes(len, 0u) > lc->pos) { continue; }
        const uint8_t *e = lc->arena + s[2];
        uint32_t n;
        memcpy(&n, e, 4);
        if (n == 0u || n > len || s[2] + lc_bytes(len, n) > lc->pos || !lc_same(e + 4, a->piece, len)) { continue; }
        for (uint64_t j = 0; j < 4u * (uint64_t)n; j += 16u) {          /* bound: n / 4 */
            memcpy((uint8_t *)(void *)a->out + j, e + lc_ids_at(len) + j, 16);
        }
        a->n_out = n;
        a->merges = 0u;
        lc->hits += 1u;
        return n;
    }
    return 0u;
}

/* K6's n ids at out: append (n, bytes, ids), 64-aligned when it fits a line, its slot first (the last drops); a full
 * arena starts the next generation */
static void lc_put(toks_lcache *lc, const toks_k6_args *a, uint32_t *s, uint32_t h, uint64_t n)
{
    uint64_t len = a->len, need = lc_bytes(len, n), pos = lc->pos;
    if (need > lc->arena_bytes) { return; }
    if (need <= 64u && (pos & 63u) + need > 64u) { pos = (pos + 63u) & ~(uint64_t)63u; }
    if (pos > lc->arena_bytes - need) {
        lc->gen = lc->gen >= 0xFFFFFFFFu ? 1u : lc->gen + 1u;
        if (lc->gen == 1u) { memset(lc->buckets, 0, (size_t)((lc->mask + 1u) * TOKS_BUCKET)); }
        pos = 0u;
    }
    uint8_t *e = lc->arena + pos;
    uint32_t n32 = (uint32_t)n;
    memcpy(e, &n32, 4);
    for (uint64_t i = 0; i < len; i++) { e[4 + i] = a->piece[i]; }    /* bound: len */
    for (uint64_t j = 0; j < 4u * n; j += 16u) {                       /* bound: n / 4 (the entry has the room) */
        memcpy(e + lc_ids_at(len) + j, (const uint8_t *)(const void *)a->out + j, 16);
    }
    memcpy(s + 12, s + 8, 16);
    memcpy(s + 8, s + 4, 16);
    memcpy(s + 4, s, 16);
    s[0] = h;
    s[1] = (uint32_t)len;
    s[2] = (uint32_t)pos;
    s[3] = (uint32_t)lc->gen;
    lc->pos = pos + need;
}

/* Runs of three-byte characters with no vocabulary token spanning a boundary
 * or containing a whole character. The only possible merges are disjoint
 * two-byte answers after resolving each triple's competing pairs by rank. */
static inline int triple_start(const toks_tables *t, const uint8_t *p)
{
    p += p[0] == 32u;
    if ((p[0] >> 4) != 14u || !t->premerge) { return 0; }
    const uint64_t *blocked = (const uint64_t *)(const void *)(t->premerge + TOKS_PM_STAGE1 * 4u);
    return ((blocked[p[0] & 15u] >> (p[1] & 63u)) & 1u) == 0u;
}

static uint64_t triples(const toks_tables *t, toks_k6_args *a)
{
    const uint8_t *p = a->piece;
    const uint64_t *blocked = (const uint64_t *)(const void *)(t->premerge + TOKS_PM_STAGE1 * 4u);
    const uint32_t *id = t->byte2id, *bp = t->bytepair, *map = t->rank2id;
    uint64_t len = a->len, i = p[0] == 32u, n = 0u;
    if ((len - i) % 3u != 0u) { return 0u; }
    uint32_t sp = i ? bp[(0x20u << 8) | p[1]] : TOKS_PRIO_NONE;
    for (; i < len; i += 3u) {                         /* bound: len / 3 */
        uint32_t x = p[i], y = p[i + 1u], z = p[i + 2u];
        if ((x >> 4) != 14u || (y >> 6) != 2u || (z >> 6) != 2u || ((blocked[x & 15u] >> (y & 63u)) & 1u)) { return 0u; }
        uint32_t l = bp[x * 256u + y], r = bp[y * 256u + z];
        if (i == 1u) {
            if (sp != UINT32_MAX && (sp <= l || r < l)) {
                toks_st32(a->out + n++, map ? map[sp] : sp);
                if (r == UINT32_MAX) { toks_st32(a->out + n++, id[y]); toks_st32(a->out + n++, id[z]); }
                else { toks_st32(a->out + n++, map ? map[r] : r); }
                continue;
            }
            toks_st32(a->out + n++, id[32]);
        }
        if (l <= r && l != UINT32_MAX) {
            toks_st32(a->out + n++, map ? map[l] : l);
        } else {
            toks_st32(a->out + n++, id[x]);
            if (r != UINT32_MAX) { toks_st32(a->out + n++, map ? map[r] : r); continue; }
            toks_st32(a->out + n++, id[y]);
        }
        toks_st32(a->out + n++, id[z]);
    }
    a->n_out = n; a->merges = len - n;
    return n;
}

/* The default cache borrows an aligned pair of short buckets. Short keys end
 * at bytes 15 and 31 of each line. 0xff is not a key length in any family.
 * A short fill always replaces way zero: either line loses its marker. Only
 * aligned pairs are written, so two wide entries cannot overlap partially.
 * Tag at +8: epoch:22 | length-1:5 | count:5. Key at +32. The first eight ids
 * fit at +96; the rest use the gaps between markers (+16, +80, +0). Copies
 * round up by at most three ids (K5 room). Always compare the full key. */
static inline uint8_t *shared_slot(toks_lcache *lc, const uint8_t *p, uint64_t len)
{
    uint64_t first, last, mid;
    memcpy(&first, p, 8); memcpy(&last, p + len - 8, 8); memcpy(&mid, p + (len - 8u) / 2u, 8);
    uint64_t h = toks_mix64(first, last * TOKS_FIB64) ^ toks_mix64(mid, len);
    return lc->buckets + ((h ^ (h >> 29)) & lc->mask & ~1ull) * TOKS_BUCKET;
}

static inline uint64_t shared_get(toks_k6_args *a, const uint8_t *e, uint32_t tag)
{
    uint32_t got = toks_ld32(e + 8), n = got & 31u;
    if ((got & ~31u) != tag || e[15] != 255u || e[79] != 255u || n == 0u || n > 16u || n > a->len) { return 0u; }
    if (memcmp(e + 32, a->piece, (size_t)a->len) != 0) { return 0u; }
    memcpy(a->out, e + 96, 16u);
    if (n > 4u) { memcpy(a->out + 4, e + 112, 16u); }
    if (n > 8u) { memcpy(a->out + 8, e + 16, 12u); }
    if (n > 11u) { memcpy(a->out + 11, e + 80, 12u); }
    if (n > 14u) { memcpy(a->out + 14, e, 8u); }
    a->n_out = n;
    a->merges = 0u;
    return n;
}

static inline void shared_put(const toks_k6_args *a, uint8_t *e, uint32_t tag, uint64_t n)
{
    if (a->len <= 15u) { bpe_key_make(e + 32, a->piece, (uint32_t)a->len); }
    else { memcpy(e + 32, a->piece, (size_t)a->len); }
    e[15] = e[31] = e[79] = e[95] = 255u;
    toks_st32(e + 8, tag | (uint32_t)n);
    memcpy(e + 96, a->out, 16u);
    if (n > 4u) { memcpy(e + 112, a->out + 4, 16u); }
    if (n > 8u) { memcpy(e + 16, a->out + 8, 12u); }
    if (n > 11u) { memcpy(e + 80, a->out + 11, 12u); }
    if (n > 14u) { memcpy(e, a->out + 14, 8u); }
}

/* A stream of unique pieces just evicts short keys. In each K5 round allow
 * 16 unsuccessful shared probes, then eight more per hit. The next round
 * samples again. Explicit cache budgets keep their separate arena policy. */
/* lc NULL, or a piece of < 5 bytes (<= 4 ids: the short cache's): K6 itself */
#define K5_LONG(tier)                                                                                 \
    uint64_t toks_k5_long_##tier(const toks_tables *t, toks_k6_args *a, toks_lcache *lc)              \
    {                                                                                                 \
        if (lc == NULL || a->len < 5u) { return toks_k6_bpe_##tier(t, a); }                           \
        if (a->len >= 6u && triple_start(t, a->piece)) {                                              \
            uint64_t n = triples(t, a);                                                               \
            if (n != 0u) { return n; }                                                                \
        }                                                                                             \
        if (lc->arena_bytes == 0u) {                                                                  \
            if (a->len > 32u || lc->misses >= 16u + 8u * lc->hits) { return toks_k6_bpe_##tier(t, a); }\
            uint8_t *e = a->len <= 15u ? lc->buckets + ((a->rsv >> 6) & lc->mask & ~1ull) * 64u :     \
                                          shared_slot(lc, a->piece, a->len);                          \
            uint32_t tag = (uint32_t)(lc->gen << 10) | ((uint32_t)(a->len - 1u) << 5);                \
            uint64_t n = shared_get(a, e, tag);                                                       \
            if (n != 0u) { lc->hits++; return n; }                                                    \
            lc->misses++; n = toks_k6_bpe_##tier(t, a);                                               \
            if ((a->len > 15u || n > 4u) && n != 0u && n <= 16u) { shared_put(a, e, tag, n); }        \
            return n;                                                                                 \
        }                                                                                             \
        uint32_t h = lc_hash(a->piece, a->len);                                                       \
        uint32_t *s = (uint32_t *)(void *)(lc->buckets + ((uint64_t)h & lc->mask) * TOKS_BUCKET);     \
        uint64_t n = lc_get(lc, a, s, h);                                                             \
        if (n != 0u) { return n; }                                                                    \
        n = toks_k6_bpe_##tier(t, a);                                                                 \
        lc->misses += 1u;                                                                             \
        if ((a->len > 15u || n > 4u) && n != 0u) { lc_put(lc, a, s, h, n); }                          \
        return n;                                                                                     \
    }

K5_LONG(c)
#if TOKS_HAVE_K5_NEON                                       /* the asm K5s call these (and K6 is there with them) */
K5_LONG(neon)
#endif
#if TOKS_HAVE_K5_AVX2
K5_LONG(avx2)
#endif
