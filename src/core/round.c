/* round.c: the cold filters of a K3 round, out of line from api.c's toks_round: dropped-byte compaction (a vocab that
 * lacks byte chars, config.c has_drop) and the post-ByteLevel Digits pass (falcon's chains, config.h bdig) */
#include "core.h"
#include "norm.h"
#include "kernels.h"
#include "bpe.h"

static int dropped(const toks_ctx *ctx, uint8_t c) { return (ctx->drop[c >> 3] >> (c & 7u)) & 1u; }

static uint64_t find_dropped(const toks_ctx *ctx, const uint8_t *p, uint64_t n)
{
    uint64_t i = 0u, lo, hi;
    memcpy(&lo, ctx->drop, 8);
    memcpy(&hi, ctx->drop + 8, 8);
    int mode = (lo | hi) == 0u ? 1 : ((lo >> 32) | hi) == 0u ? 2 : 0;
    while (mode != 0 && i + 8u <= n) {                  /* bound: n / 8 */
        uint64_t w;
        memcpy(&w, p + i, 8);
        int bad = mode == 1 ? (w & 0x8080808080808080ull) != 0u
                            : ((((w & 0x7F7F7F7F7F7F7F7Full) + 0x6060606060606060ull) & ~w & 0x8080808080808080ull) !=
                               0x8080808080808080ull);
        if (bad) {
            for (uint64_t j = 0u; j < 8u; j++) { if (dropped(ctx, p[i + j])) { return i + j; } }
        }
        i += 8u;
    }
    for (; i < n; i++) { if (dropped(ctx, p[i])) { return i; } }   /* bound: n */
    return n;
}

/* the piece p[0, m) by its merges alone, whatever vhash and the words table hold: K6's c twin on the tables with the
 * whole-piece probes off (bpe_build.c certifies its entries the same way), ids into the bounce, then out */
static void k6_merges(const toks_ctx *ctx, toks_scratch *h, const uint8_t *p, uint32_t m, toks_emit *e)
{
    uint8_t *s = (uint8_t *)(uintptr_t)h->base;
    toks_tables t = ctx->t;
    t.flags &= ~(uint32_t)(TOKS_TF_IGNORE_MERGES | TOKS_TF_PROBE_LONG | TOKS_TF_PROBE_ASCII);
    uint32_t *bounce = (uint32_t *)(void *)toks_scr_p(h, s + h->off_bounce);
    toks_k6_args k6 = { p, m, bounce, toks_scr_p(h, s + h->off_work), h->off_bounce - h->off_work - ctx->scr_extra, 0u, 0u, 0u };
    uint64_t n = toks_k6_bpe_c(&t, &k6), left = (e->n < e->cap) ? e->cap - e->n : 0u;
    if (left != 0u) { toks_cpy(e->out + e->n, bounce, (left < n ? left : n) * 4u); }
    e->n += n;
}

/* Under the file's ignore_merges (ctx->drop_im; no unk then, config.c) hf looks a dirty piece up whole first, the
 * dropped bytes' chars in it (a vocab string may hold a char the vocab lacks alone), and only then drops them and
 * merges: the lookup is vhash's (every model token is there under ignore_merges), and the bytes left go through
 * their merges alone (k6_merges: K5 would answer a vocab string's bytes with its id, which hf gives only the piece
 * as it stood). So such a file takes the piece-by-piece loop, never the one-pass compaction of a whole round. */
void toks_run_drop(const toks_ctx *ctx, toks_scratch *h, const uint8_t *seg, uint64_t len, uint64_t pos,
                   const uint32_t *ends, uint64_t n, toks_emit *e)
{
    uint64_t first = find_dropped(ctx, seg + pos, ends[n - 1u] - pos);
    if (first == ends[n - 1u] - pos) { toks_k5_run(ctx, h, seg, len, ends, n, pos, e); return; }
    uint32_t x = ctx->nfc != 0u ? TOKS_NORM_X(ctx->nfc) : TOKS_NFC_X;
    uint8_t *norm = toks_scr_p(h, (uint8_t *)(uintptr_t)h->base + h->off_bounce + toks_scr_bounce(toks_scr_tmax(h->max_len, x)));
    int in_norm = seg >= norm && seg < norm + toks_scr_norm(h->max_len, x);
    if (ctx->drop_unk == 0u && ctx->drop_im == 0u && n <= TOKS_CHUNK_PIECES) {
        uint8_t *dst = in_norm ? (uint8_t *)(uintptr_t)(seg + pos) : norm;
        uint32_t ce[TOKS_CHUNK_PIECES], d = 0u, m = 0u;
        uint64_t lim = ends[n - 1u], p = pos + first, st = pos, i = 0u;
        while (i < n) {                                 /* bound: n pieces */
            uint64_t cs = st, i0 = i;
            while (i < n && ends[i] <= p) { st = ends[i++]; }
            if (i > i0) {
                uint64_t k = st - cs;
                if (!in_norm) { memcpy(dst + d, seg + cs, (size_t)k); }
                else if (dst + d != seg + cs) { for (uint64_t q = 0u; q < k; q++) { dst[d + q] = seg[cs + q]; } }
                uint32_t sh = (uint32_t)(cs - (uint64_t)d);
                for (uint64_t j = i0; j < i; j++) { ce[m++] = ends[j] - sh; }
                d += (uint32_t)k;
            }
            if (i == n) { break; }
            uint32_t d0 = d;
            for (uint64_t q = st; q < ends[i]; q++) { if (!dropped(ctx, seg[q])) { dst[d++] = seg[q]; } }
            if (d > d0) { ce[m++] = d; }
            st = ends[i++];
            p = st < lim ? st + find_dropped(ctx, seg + st, lim - st) : lim;
        }
        if (m != 0u) { toks_k5_run(ctx, h, dst, d, ce, m, 0u, e); }
        return;
    }
    uint64_t i = 0u, st = pos;
    while (i < n) {                                     /* bound: n pieces, >= 1 per pass */
        uint64_t j = i, a = st;
        while (j < n && find_dropped(ctx, seg + a, ends[j] - a) == ends[j] - a) { a = ends[j]; j++; }   /* bound: n */
        if (j > i) {
            toks_k5_run(ctx, h, seg, ends[j - 1u], ends + i, j - i, st, e);
            st = ends[j - 1u];
        }
        if (j == n) { break; }
        uint8_t *dst = in_norm ? (uint8_t *)(uintptr_t)(seg + st) : norm;
        uint32_t m = 0u, unk = 0u, whole = 0u;
        if (ctx->drop_im != 0u && bpe_vhash_find(&ctx->t, seg + st, ends[j] - st, &whole)) {
            if (e->n < e->cap) { toks_st32(e->out + e->n, whole); }
            e->n++;
            st = ends[j];
            i = j + 1u;
            continue;
        }
        for (uint64_t k = st; k < ends[j]; k++) {      /* bound: the piece */
            if (!dropped(ctx, seg[k])) {
                dst[m++] = seg[k];
                unk = 0u;
            } else if (ctx->drop_unk != 0u) {           /* hf's unk symbol: no merge crosses it (config.c) */
                if (m != 0u) { toks_k5_run(ctx, h, dst, m, &m, 1u, 0u, e); }
                if (unk == 0u || ctx->drop_fuse == 0u) {
                    if (e->n < e->cap) { toks_st32(e->out + e->n, ctx->drop_unk - 1u); }
                    e->n++;
                }
                m = 0u;
                unk = 1u;
            }
        }
        if (m != 0u && ctx->drop_im != 0u) { k6_merges(ctx, h, dst, m, e); }
        else if (m != 0u) { toks_k5_run(ctx, h, dst, m, &m, 1u, 0u, e); }
        st = ends[j];
        i = j + 1u;
    }
}

static int is_adig(uint8_t c) { return (uint32_t)(c - 0x30u) < 10u; }
static int is_bdig(uint8_t c)
{
    return is_adig(c) || (c >= 0xB2u && c <= 0xBEu && ((0x1C83u >> (c - 0xB2u)) & 1u) != 0u);
}

static uint64_t find_bdig(const uint8_t *p, uint64_t n)
{
    uint64_t i = 0u;
    for (; i + 8u <= n; i += 8u) {                      /* bound: n / 8 */
        uint64_t w;
        memcpy(&w, p + i, 8);
        if (((w | ((w + 0x5050505050505050ull) ^ (w + 0x4646464646464646ull))) & 0x8080808080808080ull) != 0u) {
            for (uint64_t j = 0u; j < 8u; j++) { if (is_bdig(p[i + j])) { return i + j; } }
        }
    }
    for (; i < n; i++) { if (is_bdig(p[i])) { return i; } }   /* bound: n */
    return n;
}

static void bdig_put(const toks_ctx *ctx, toks_scratch *h, const uint8_t *seg, uint64_t len, uint64_t base,
                     toks_emit *e, int ids, uint32_t ce[TOKS_CHUNK_PIECES], uint64_t *m, uint64_t *cs, uint64_t end)
{
    if (ids == 0) {
        if (e->n < e->cap) { toks_st32(e->out + e->n, (uint32_t)(base + toks_utf8_char_end(seg, len, end))); }
        e->n++;
        return;
    }
    ce[(*m)++] = (uint32_t)end;
    if (*m == TOKS_CHUNK_PIECES) { toks_round(ctx, h, seg, len, *cs, ce, *m, base, e, 1); *cs = end; *m = 0u; }
}

void toks_run_bdig(const toks_ctx *ctx, toks_scratch *h, const uint8_t *seg, uint64_t len, uint64_t pos,
                   const uint32_t *ends, uint64_t n, uint64_t base, toks_emit *e, int ids)
{
    uint64_t lim = ends[n - 1u], f = find_bdig(seg + pos, lim - pos);
    if (f == lim - pos) { toks_round(ctx, h, seg, len, pos, ends, n, base, e, ids); return; }
    uint32_t ce[TOKS_CHUNK_PIECES];
    uint64_t m = 0u, cs = pos, st = pos, p = pos + f;
    for (uint64_t i = 0u; i < n; i++) {                 /* bound: n pieces */
        uint64_t en = ends[i];
        if (en <= p) { bdig_put(ctx, h, seg, len, base, e, ids, ce, &m, &cs, en); st = en; continue; }
        for (uint64_t q = st; q < en;) {                /* bound: en - st */
            if (!is_bdig(seg[q])) { q += find_bdig(seg + q, en - q); bdig_put(ctx, h, seg, len, base, e, ids, ce, &m, &cs, q); }
            else if (ctx->bdig == 1u) { bdig_put(ctx, h, seg, len, base, e, ids, ce, &m, &cs, ++q); }
            else {
                uint64_t r = q;
                while (r < en && is_bdig(seg[r])) { r++; }   /* bound: en - q */
                while (q < r) {                              /* bound: r - q */
                    uint64_t d = q;
                    while (d + 3u <= r && !(is_adig(seg[d]) && is_adig(seg[d + 1u]) && is_adig(seg[d + 2u]))) { d++; }
                    if (d + 3u > r) { q = r; bdig_put(ctx, h, seg, len, base, e, ids, ce, &m, &cs, r); }
                    else {
                        if (d > q) { bdig_put(ctx, h, seg, len, base, e, ids, ce, &m, &cs, d); }
                        q = d + 3u;
                        bdig_put(ctx, h, seg, len, base, e, ids, ce, &m, &cs, q);
                    }
                }
            }
        }
        st = en;
        p = en < lim ? en + find_bdig(seg + en, lim - en) : lim;
    }
    if (m != 0u) { toks_round(ctx, h, seg, len, cs, ce, m, base, e, 1); }
}
