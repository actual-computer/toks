/* SPDX-License-Identifier: Apache-2.0 */
/*
 * test_png_fast.c: the PNG fast source against the exact per-row decoder, byte for byte.
 *
 * dec_png.c decodes a well-formed non-interlaced stream through its fast source (whole-stream inflate, 8-row group
 * unfilter) and falls back to the exact per-row decoder for anything that source does not vouch for. This program
 * links the shipped decoder and a second copy whose fast source never starts (png_exact.c), generates
 * PNGs (every colour type and depth, every filter mix, stored / fixed / dynamic deflate blocks, IDAT split
 * anywhere, late tRNS, interlaced, short and long streams) plus corrupted copies of each, and requires the two to
 * agree exactly: the same return code, the same decoded raster and metadata, the same streamed RGB8 and f32 encode
 * output (and sizing query), on the auto tier and the scalar tier.
 *
 * A wrong inflate would not show there: the fast source checks the Adler-32 and falls back. So every generated zlib
 * stream is also decoded with pinf directly, in one call and paused at random points, and must come out exact.
 */
#include "toks_img.h"
#include "img.h"
#include "pinf.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int64_t timg_dec_png_exact(const toks_img_ctx *ctx, const uint8_t *buf, uint64_t len, toks_img_raw *out);
int64_t timg_png_encode_stream_exact(const toks_img_ctx *ctx, const uint8_t *buf, uint64_t len,
                                     int out_kind, void *out, uint64_t cap, toks_img_geo *geo);
extern unsigned long png_exact_refusals;   /* png_exact.c: times its fast source was refused */

static int g_fail;
static int g_checks;
#define CHECK(c, ...)                                                    \
    do {                                                                 \
        g_checks++;                                                      \
        if (!(c)) {                                                      \
            if (g_fail < 20) {                                           \
                fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);    \
                fprintf(stderr, __VA_ARGS__);                            \
                fprintf(stderr, "\n");                                   \
            }                                                            \
            g_fail++;                                                    \
        }                                                                \
    } while (0)

/* ---- deterministic randomness ---- */
static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void)
{
    rs ^= rs << 13;
    rs ^= rs >> 7;
    rs ^= rs << 17;
    return (uint32_t)(rs >> 16);
}
static uint32_t rn(uint32_t n) { return n != 0u ? rnd() % n : 0u; }

/* ---- growable byte buffer ---- */
typedef struct {
    uint8_t *p;
    size_t n, cap;
} vec;
static void put(vec *v, const void *d, size_t n)
{
    if (v->n + n > v->cap) {
        v->cap = (v->n + n) * 2u + 64u;
        v->p = (uint8_t *)realloc(v->p, v->cap);
        if (v->p == NULL) {
            fprintf(stderr, "out of memory\n");
            exit(1);
        }
    }
    if (n != 0u) {
        memcpy(v->p + v->n, d, n);
    }
    v->n += n;
}
static void put8(vec *v, uint32_t x)
{
    uint8_t b = (uint8_t)x;
    put(v, &b, 1u);
}
static void be32(vec *v, uint32_t x)
{
    uint8_t b[4] = {(uint8_t)(x >> 24), (uint8_t)(x >> 16), (uint8_t)(x >> 8), (uint8_t)x};
    put(v, b, 4u);
}

static uint32_t crc32_ieee(const uint8_t *p, size_t n)
{
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < n; i++) {
        c ^= p[i];
        for (int k = 0; k < 8; k++) {
            c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1u)));
        }
    }
    return ~c;
}
static uint32_t adler32(const uint8_t *p, size_t n)
{
    uint32_t a = 1u, b = 0u;
    for (size_t i = 0; i < n; i++) {
        a = (a + p[i]) % 65521u;
        b = (b + a) % 65521u;
    }
    return (b << 16) | a;
}
static void chunk(vec *v, const char *tag, const uint8_t *d, size_t n)
{
    be32(v, (uint32_t)n);
    size_t s = v->n;
    put(v, tag, 4u);
    put(v, d, n);
    be32(v, crc32_ieee(v->p + s, n + 4u));
}

/* ---- a small deflate encoder: greedy LZ77, stored / fixed / dynamic blocks ---- */
typedef struct {
    vec *v;
    uint32_t acc, nb;
} bitw;
static void bits(bitw *w, uint32_t x, uint32_t n)
{
    w->acc |= x << w->nb;
    w->nb += n;
    while (w->nb >= 8u) {
        put8(w->v, w->acc);
        w->acc >>= 8;
        w->nb -= 8u;
    }
}
static void bits_align(bitw *w)
{
    if (w->nb != 0u) {
        bits(w, 0u, 8u - w->nb);
    }
}
static uint32_t rev(uint32_t c, uint32_t n)
{
    uint32_t r = 0u;
    for (uint32_t i = 0; i < n; i++) {
        r = (r << 1) | ((c >> i) & 1u);
    }
    return r;
}

static const uint16_t k_lbase[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59,
                                     67, 83, 99, 115, 131, 163, 195, 227, 258};
static const uint8_t k_lext[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
static const uint16_t k_dbase[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769,
                                     1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
static const uint8_t k_dext[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11,
                                   12, 12, 13, 13};
static const uint8_t k_clorder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

typedef struct {
    uint16_t lit;   /* literal byte, or 256 + match */
    uint16_t len;
    uint16_t dist;
} tok;

static uint32_t lsym(uint32_t len)
{
    uint32_t s = 0u;
    while (s < 28u && k_lbase[s + 1u] <= len) {
        s++;
    }
    return s;
}
static uint32_t dsym(uint32_t d)
{
    uint32_t s = 0u;
    while (s < 29u && k_dbase[s + 1u] <= d) {
        s++;
    }
    return s;
}

/* Huffman code lengths <= maxlen for n symbols (every symbol with freq > 0 gets a code; at least two do). */
static void huff_lengths(const uint32_t *freq_in, uint32_t n, uint32_t maxlen, uint8_t *len)
{
    uint32_t freq[320];
    memcpy(freq, freq_in, n * sizeof(uint32_t));
    for (;;) {
        uint32_t w[640], par[640];
        int alive[640];
        uint32_t m = 0u, leaf[320];
        for (uint32_t i = 0; i < n; i++) {
            len[i] = 0u;
            if (freq[i] != 0u) {
                leaf[m] = i;
                w[m] = freq[i];
                alive[m] = 1;
                m++;
            }
        }
        uint32_t nodes = m;
        for (uint32_t step = 0; step + 1u < m; step++) {
            uint32_t a = UINT32_MAX, b = UINT32_MAX;
            for (uint32_t i = 0; i < nodes; i++) {
                if (!alive[i]) {
                    continue;
                }
                if (a == UINT32_MAX || w[i] < w[a]) {
                    b = a;
                    a = i;
                } else if (b == UINT32_MAX || w[i] < w[b]) {
                    b = i;
                }
            }
            alive[a] = alive[b] = 0;
            w[nodes] = w[a] + w[b];
            alive[nodes] = 1;
            par[a] = par[b] = nodes;
            nodes++;
        }
        uint32_t worst = 0u;
        for (uint32_t i = 0; i < m; i++) {
            uint32_t d = 0u;
            for (uint32_t k = i; k != nodes - 1u; k = par[k]) {
                d++;
            }
            len[leaf[i]] = (uint8_t)d;
            worst = d > worst ? d : worst;
        }
        if (worst <= maxlen) {
            return;
        }
        for (uint32_t i = 0; i < n; i++) {
            if (freq[i] != 0u) {
                freq[i] = (freq[i] + 1u) / 2u;
            }
        }
    }
}
static void canon(const uint8_t *len, uint32_t n, uint32_t *code)
{
    uint32_t cnt[16] = {0}, next[16] = {0};
    for (uint32_t i = 0; i < n; i++) {
        cnt[len[i]]++;
    }
    cnt[0] = 0u;
    uint32_t c = 0u;
    for (uint32_t b = 1; b < 16u; b++) {
        c = (c + cnt[b - 1u]) << 1;
        next[b] = c;
    }
    for (uint32_t i = 0; i < n; i++) {
        code[i] = len[i] != 0u ? rev(next[len[i]]++, len[i]) : 0u;
    }
}

static void emit_tokens(bitw *w, const tok *t, size_t nt, const uint8_t *ll, const uint32_t *lc, const uint8_t *dl,
                        const uint32_t *dc)
{
    for (size_t i = 0; i < nt; i++) {
        if (t[i].lit < 256u) {
            bits(w, lc[t[i].lit], ll[t[i].lit]);
            continue;
        }
        uint32_t ls = lsym(t[i].len), ds = dsym(t[i].dist);
        bits(w, lc[257u + ls], ll[257u + ls]);
        bits(w, (uint32_t)t[i].len - k_lbase[ls], k_lext[ls]);
        bits(w, dc[ds], dl[ds]);
        bits(w, (uint32_t)t[i].dist - k_dbase[ds], k_dext[ds]);
    }
    bits(w, lc[256], ll[256]);
}

static void block_fixed(bitw *w, const tok *t, size_t nt, int last)
{
    uint8_t ll[288], dl[30];
    uint32_t lc[288], dc[30];
    for (uint32_t i = 0; i < 288u; i++) {
        ll[i] = (uint8_t)(i < 144u ? 8u : i < 256u ? 9u : i < 280u ? 7u : 8u);
    }
    memset(dl, 5, sizeof dl);
    canon(ll, 288u, lc);
    canon(dl, 30u, dc);
    bits(w, (uint32_t)last, 1u);
    bits(w, 1u, 2u);
    emit_tokens(w, t, nt, ll, lc, dl, dc);
}

static void block_dynamic(bitw *w, const tok *t, size_t nt, int last)
{
    uint32_t lf[286] = {0}, df[30] = {0};
    for (size_t i = 0; i < nt; i++) {
        if (t[i].lit < 256u) {
            lf[t[i].lit]++;
        } else {
            lf[257u + lsym(t[i].len)]++;
            df[dsym(t[i].dist)]++;
        }
    }
    lf[256] = 1u;
    if (lf[0] == 0u) {
        lf[0] = 1u;   /* at least two codes: a complete tree */
    }
    if (df[0] == 0u) {
        df[0] = 1u;
    }
    if (df[1] == 0u) {
        df[1] = 1u;
    }
    uint8_t ll[286], dl[30];
    uint32_t lc[286], dc[30];
    huff_lengths(lf, 286u, 15u, ll);
    huff_lengths(df, 30u, 15u, dl);
    canon(ll, 286u, lc);
    canon(dl, 30u, dc);
    uint32_t hlit = 286u, hdist = 30u;
    while (hlit > 257u && ll[hlit - 1u] == 0u) {
        hlit--;
    }
    while (hdist > 1u && dl[hdist - 1u] == 0u) {
        hdist--;
    }
    /* the code-length sequence, run-length coded with 16 / 17 / 18 (or left plain now and then) */
    uint8_t all[316];
    memcpy(all, ll, hlit);
    memcpy(all + hlit, dl, hdist);
    uint32_t na = hlit + hdist, rle[316][2], nr = 0u, cf[19] = {0};
    int plain = rn(4) == 0u;
    for (uint32_t i = 0; i < na;) {
        uint32_t run = 1u;
        while (i + run < na && all[i + run] == all[i]) {
            run++;
        }
        if (!plain && all[i] == 0u && run >= 3u) {
            uint32_t r = run > 138u ? 138u : run;
            rle[nr][0] = r >= 11u ? 18u : 17u;
            rle[nr][1] = r >= 11u ? r - 11u : r - 3u;
            nr++;
            i += r;
        } else if (!plain && i > 0u && all[i] == all[i - 1u] && run >= 3u) {
            uint32_t r = run > 6u ? 6u : run;
            rle[nr][0] = 16u;
            rle[nr][1] = r - 3u;
            nr++;
            i += r;
        } else {
            rle[nr][0] = all[i];
            rle[nr][1] = 0u;
            nr++;
            i++;
        }
    }
    for (uint32_t i = 0; i < nr; i++) {
        cf[rle[i][0]]++;
    }
    uint32_t nz = 0u;
    for (uint32_t i = 0; i < 19u; i++) {
        nz += cf[i] != 0u;
    }
    for (uint32_t i = 0; nz < 2u; i++) {
        if (cf[i] == 0u) {
            cf[i] = 1u;
            nz++;
        }
    }
    uint8_t cl[19];
    uint32_t cc[19];
    huff_lengths(cf, 19u, 7u, cl);
    canon(cl, 19u, cc);
    uint32_t hclen = 19u;
    while (hclen > 4u && cl[k_clorder[hclen - 1u]] == 0u) {
        hclen--;
    }
    bits(w, (uint32_t)last, 1u);
    bits(w, 2u, 2u);
    bits(w, hlit - 257u, 5u);
    bits(w, hdist - 1u, 5u);
    bits(w, hclen - 4u, 4u);
    for (uint32_t i = 0; i < hclen; i++) {
        bits(w, cl[k_clorder[i]], 3u);
    }
    for (uint32_t i = 0; i < nr; i++) {
        uint32_t s = rle[i][0];
        bits(w, cc[s], cl[s]);
        if (s == 16u) {
            bits(w, rle[i][1], 2u);
        } else if (s == 17u) {
            bits(w, rle[i][1], 3u);
        } else if (s == 18u) {
            bits(w, rle[i][1], 7u);
        }
    }
    emit_tokens(w, t, nt, ll, lc, dl, dc);
}

static void block_stored(bitw *w, const uint8_t *d, size_t n, int last)
{
    bits(w, (uint32_t)last, 1u);
    bits(w, 0u, 2u);
    bits_align(w);
    put8(w->v, (uint32_t)n);
    put8(w->v, (uint32_t)(n >> 8));
    put8(w->v, (uint32_t)~n);
    put8(w->v, (uint32_t)(~n >> 8));
    put(w->v, d, n);
}

/* zlib stream of d: tokens from a greedy hash-chain matcher, cut into blocks of random type and size */
static vec zlib_encode(const uint8_t *d, size_t n)
{
    vec v = {0};
    put8(&v, 0x78u);
    put8(&v, 0x01u);
    tok *t = (tok *)malloc((n + 1u) * sizeof(tok));
    uint32_t *head = (uint32_t *)malloc(65536u * sizeof(uint32_t));
    uint32_t *prev = (uint32_t *)malloc((n + 1u) * sizeof(uint32_t));
    size_t *start = (size_t *)malloc((n + 1u) * sizeof(size_t));   /* source offset of each token */
    if (t == NULL || head == NULL || prev == NULL || start == NULL) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    memset(head, 0xff, 65536u * sizeof(uint32_t));
    uint32_t depth = 1u + rn(16u), lazy = rn(3u);
    size_t nt = 0u;
    for (size_t i = 0; i < n;) {
        uint32_t best = 0u, bd = 0u;
        if (i + 3u <= n && rn(8u) != 0u) {
            uint32_t hh = ((uint32_t)d[i] << 8 ^ (uint32_t)d[i + 1u] << 4 ^ d[i + 2u]) & 0xffffu;
            uint32_t c = head[hh];
            for (uint32_t k = 0; k < depth && c != UINT32_MAX && i - c <= 32768u; k++, c = prev[c]) {
                uint32_t l = 0u;
                while (l < 258u && i + l < n && d[c + l] == d[i + l]) {
                    l++;
                }
                if (l > best) {
                    best = l;
                    bd = (uint32_t)(i - c);
                }
            }
        }
        if (best >= 3u && !(lazy == 0u && best < 5u && rn(2u) == 0u)) {
            if (rn(6u) == 0u && best > 3u) {
                best = 3u + rn(best - 2u);   /* shorter than the longest, now and then */
            }
            t[nt].lit = 256u;
            t[nt].len = (uint16_t)best;
            t[nt].dist = (uint16_t)bd;
        } else {
            best = 1u;
            t[nt].lit = d[i];
        }
        start[nt++] = i;
        for (uint32_t k = 0; k < best; k++, i++) {
            if (i + 3u <= n) {
                uint32_t hh = ((uint32_t)d[i] << 8 ^ (uint32_t)d[i + 1u] << 4 ^ d[i + 2u]) & 0xffffu;
                prev[i] = head[hh];
                head[hh] = (uint32_t)i;
            }
        }
    }
    start[nt] = n;
    bitw w = {&v, 0u, 0u};
    size_t i = 0u;
    do {
        size_t k = rn(3u) == 0u ? 1u + rn(64u) : 1u + rn(20000u);
        if (k > nt - i) {
            k = nt - i;
        }
        int last = i + k == nt;
        size_t bytes = start[i + k] - start[i];
        uint32_t type = rn(8u);
        if (type == 0u && bytes <= 65535u) {
            block_stored(&w, d + start[i], bytes, last);
        } else if (type <= 2u) {
            block_fixed(&w, t + i, k, last);
        } else {
            block_dynamic(&w, t + i, k, last);
        }
        i += k;
    } while (i < nt);
    if (nt == 0u) {
        block_fixed(&w, t, 0u, 1);
    }
    bits_align(&w);
    be32(&v, adler32(d, n));
    free(t);
    free(head);
    free(prev);
    free(start);
    return v;
}

/* pinf on its own: the whole stream in one call, then again paused at random output positions */
static void check_pinf(const vec *raw, const vec *z)
{
    uint64_t cpu = timg_cpu_features();
    uint8_t *out = (uint8_t *)malloc(raw->n + 64u);
    if (out == NULL) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    for (int pass = 0; pass < 2; pass++) {
        memset(out, 0xa5, raw->n + 64u);
        timg_pinf_state *st = timg_pinf_open(z->p, z->n, cpu);
        CHECK(st != NULL, "pinf open");
        if (st == NULL) {
            break;
        }
        timg_pinf_set_window(st, out, out, out + raw->n, 1);
        int r;
        int calls = 0;
        do {
            uint8_t *at = timg_pinf_out(st);
            uint8_t *stop = pass == 0 ? out + raw->n : at + 1u + rn(rn(2u) != 0u ? 64u : 20000u);
            r = timg_pinf_run(st, stop < out + raw->n ? stop : out + raw->n);
            calls++;
        } while (r == 0 && calls < 1000000);
        CHECK(r == 1, "pinf %s: returned %d (%zu bytes)", pass == 0 ? "whole" : "paused", r, raw->n);
        CHECK(r != 1 || (timg_pinf_out(st) == out + raw->n && memcmp(out, raw->p, raw->n) == 0),
              "pinf %s: output differs (%zu bytes)", pass == 0 ? "whole" : "paused", raw->n);
        CHECK(r != 1 || timg_pinf_adler_want(st) == timg_pinf_adler32(1u, out, raw->n, cpu),
              "pinf %s: Adler-32", pass == 0 ? "whole" : "paused");
        timg_pinf_close(st);
    }
    free(out);
}

/* ---- PNG cases ---- */
static const uint8_t k_kinds[][2] = { /* ctype, depth; whole-byte 8-bit kinds listed more than once */
    {2, 8}, {2, 8}, {2, 8}, {6, 8}, {6, 8}, {6, 8}, {4, 8}, {4, 8}, {0, 8}, {0, 8}, {3, 8}, {3, 8},
    {2, 16}, {6, 16}, {4, 16}, {0, 16}, {0, 1}, {0, 2}, {0, 4}, {3, 1}, {3, 2}, {3, 4}};
static const uint8_t k_adam7[7][4] = { /* x0, y0, dx, dy */
    {0, 0, 8, 8}, {4, 0, 8, 8}, {0, 4, 4, 8}, {2, 0, 4, 4}, {0, 2, 2, 4}, {1, 0, 2, 2}, {0, 1, 1, 2}};

static vec make_png(int big)
{
    const uint8_t *kind = big ? k_kinds[rn(6u)] : k_kinds[rn((uint32_t)(sizeof k_kinds / sizeof k_kinds[0]))];
    uint32_t ctype = kind[0], depth = kind[1];
    uint32_t chans = ctype == 2u ? 3u : ctype == 6u ? 4u : ctype == 4u ? 2u : 1u;
    uint32_t bits_pp = chans * depth;
    uint32_t w = 1u + (rn(4u) == 0u ? rn(9u) : rn(500u)), h = 1u + (rn(3u) == 0u ? rn(10u) : rn(90u));
    uint32_t lace = rn(8u) == 0u;
    if (big) {
        /* a stream past 64 KiB of short matches, as screenshots have: arm64 decodes those in speculative chains */
        w = 500u + rn(600u);
        h = 80u + rn(120u);
        lace = 0u;
    }

    /* the filtered scanlines, pass by pass */
    vec raw = {0};
    int fmode = (int)rn(4u);   /* random filters, all Paeth, Paeth / Avg, or None / Sub / Up */
    uint32_t alpha = 1u + rn(6u);
    for (uint32_t p = 0; p < (lace ? 7u : 1u); p++) {
        uint32_t pw = w, ph = h;
        if (lace) {
            const uint8_t *a = k_adam7[p];
            pw = w > a[0] ? (w - a[0] + a[2] - 1u) / a[2] : 0u;
            ph = h > a[1] ? (h - a[1] + a[3] - 1u) / a[3] : 0u;
        }
        if (pw == 0u || ph == 0u) {
            continue;
        }
        size_t rb = ((size_t)pw * bits_pp + 7u) / 8u;
        for (uint32_t y = 0; y < ph; y++) {
            uint32_t f = fmode == 0 ? rn(5u) : fmode == 1 ? 4u : fmode == 2 ? 3u + rn(2u) : rn(3u);
            if (rn(4000u) == 0u) {
                f = 5u + rn(251u);   /* a bad filter byte now and then */
            }
            put8(&raw, f);
            size_t r0 = raw.n;
            for (size_t i = 0; i < rb;) {
                if (big && raw.n > 4096u && rn(2u) != 0u) {
                    size_t from = raw.n - 1u - rn(4000u);
                    for (uint32_t k = 3u + rn(5u); k > 0u && i < rb; k--, i++) {
                        put8(&raw, raw.p[from++]);
                    }
                    continue;
                }
                uint32_t x = rn(3u) != 0u ? rn(alpha) : rnd();
                if (!big && i >= 8u && rn(3u) != 0u) {
                    x = raw.p[r0 + i - 1u - rn(8u)];
                }
                put8(&raw, x);
                i++;
            }
        }
    }
    uint32_t tail = rn(40u);
    if (tail == 0u && raw.n > 1u) {
        raw.n -= 1u + rn((uint32_t)(raw.n - 1u));   /* short: the stream ends early */
    } else if (tail == 1u) {
        for (uint32_t k = 1u + rn(300u); k > 0u; k--) {
            put8(&raw, rnd());   /* long: data after the last row */
        }
    }
    vec z = zlib_encode(raw.p, raw.n);
    check_pinf(&raw, &z);

    vec v = {0};
    put(&v, "\x89PNG\r\n\x1a\n", 8u);
    uint8_t ih[13] = {(uint8_t)(w >> 24), (uint8_t)(w >> 16), (uint8_t)(w >> 8), (uint8_t)w,
                      (uint8_t)(h >> 24), (uint8_t)(h >> 16), (uint8_t)(h >> 8), (uint8_t)h,
                      (uint8_t)depth, (uint8_t)ctype, 0u, 0u, (uint8_t)lace};
    chunk(&v, "IHDR", ih, 13u);
    uint8_t trns[256];
    size_t ntrns = 0u;
    if (rn(4u) == 0u) {
        ntrns = ctype == 3u ? 1u + rn(256u) : ctype == 0u ? 2u : ctype == 2u ? 6u : 0u;
        for (size_t i = 0; i < ntrns; i++) {
            trns[i] = (uint8_t)(rn(2u) != 0u ? rn(alpha) : rnd());
        }
    }
    int late = ntrns != 0u && rn(2u) != 0u;
    if (ctype == 3u) {
        uint8_t pal[768];
        uint32_t np = 1u + rn(256u);
        for (uint32_t i = 0; i < np * 3u; i++) {
            pal[i] = (uint8_t)rnd();
        }
        chunk(&v, "PLTE", pal, (size_t)np * 3u);
    }
    if (ntrns != 0u && !late) {
        chunk(&v, "tRNS", trns, ntrns);
    }
    for (size_t o = 0; o < z.n;) {
        size_t k = rn(3u) == 0u ? 1u + rn(64u) : rn(2u) != 0u ? 1u + rn(8192u) : z.n - o;
        if (k > z.n - o) {
            k = z.n - o;
        }
        chunk(&v, "IDAT", z.p + o, k);
        o += k;
        if (o < z.n && rn(60u) == 0u) {
            chunk(&v, "tEXt", (const uint8_t *)"k\0v", 3u);   /* a chunk between IDATs */
        }
    }
    if (late) {
        chunk(&v, "tRNS", trns, ntrns);
    }
    chunk(&v, "IEND", NULL, 0u);
    free(raw.p);
    free(z.p);
    return v;
}

/* the first IDAT's data and the end of the last consecutive IDAT, or 0 */
static int idat_span(const uint8_t *p, size_t n, size_t *a, size_t *b)
{
    size_t q = 8u;
    *a = *b = 0u;
    while (q + 12u <= n) {
        uint32_t l = (uint32_t)p[q] << 24 | (uint32_t)p[q + 1u] << 16 | (uint32_t)p[q + 2u] << 8 | p[q + 3u];
        if (memcmp(p + q + 4u, "IDAT", 4u) == 0) {
            if (*a == 0u) {
                *a = q + 8u;
            }
            *b = q + 8u + l;
        }
        q += 12u + (size_t)l;
    }
    return *a != 0u && *b <= n && *b > *a;
}

/* a corrupted copy: flipped bits, truncation, a random byte, the checksum, or a zeroed run */
static vec mutate(const vec *in)
{
    vec v = {0};
    put(&v, in->p, in->n);
    size_t a, b;
    if (!idat_span(v.p, v.n, &a, &b)) {
        return v;
    }
    uint32_t span = (uint32_t)(b - a);
    switch (rn(5u)) {
    case 0:
        for (uint32_t k = 1u + rn(3u); k > 0u; k--) {
            v.p[a + rn(span)] ^= (uint8_t)(1u << rn(8u));
        }
        break;
    case 1:
        v.n = a + rn((uint32_t)(v.n - a));
        break;
    case 2:
        v.p[a + rn(span)] = (uint8_t)rnd();
        break;
    case 3:
        v.p[b - 1u - rn(span < 8u ? span : 8u)] ^= 0xffu;
        break;
    default: {
        size_t x = a + rn(span), l = 1u + rn(16u);
        memset(v.p + x, 0, x + l > b ? b - x : l);
        break;
    }
    }
    return v;
}

/* ---- the comparison ---- */
static void compare_decode(const toks_img_ctx *ctx, const vec *v, const char *what)
{
    toks_img_raw f, e;
    int64_t rf = timg_dec_png(ctx, v->p, v->n, &f);
    int64_t re = timg_dec_png_exact(ctx, v->p, v->n, &e);
    CHECK(rf == re, "%s: decode rc %lld, exact %lld", what, (long long)rf, (long long)re);
    if (rf == 0 && re == 0) {
        size_t bytes = (size_t)f.w * f.h * timg_mode_bpp(f.mode);
        CHECK(f.w == e.w && f.h == e.h && f.mode == e.mode && f.has_trns == e.has_trns && f.trns_v == e.trns_v &&
                  f.pcore == e.pcore && f.format == e.format && memcmp(f.pal, e.pal, sizeof f.pal) == 0,
              "%s: decode metadata differs", what);
        CHECK(f.mode != e.mode || memcmp(f.pix, e.pix, bytes) == 0, "%s: decoded pixels differ", what);
    }
    if (rf == 0) {
        free(f.pix);
    }
    if (re == 0) {
        free(e.pix);
    }
}

static void compare_encode(const toks_img_ctx *ctx, const vec *v, int kind, const char *what)
{
    toks_img_geo gf, ge;
    memset(&gf, 0, sizeof gf);
    memset(&ge, 0, sizeof ge);
    int64_t sf = timg_png_encode_stream(ctx, v->p, v->n, kind, NULL, 0u, &gf);
    int64_t se = timg_png_encode_stream_exact(ctx, v->p, v->n, kind, NULL, 0u, &ge);
    CHECK(sf == se && memcmp(&gf, &ge, sizeof gf) == 0, "%s: sizing %lld, exact %lld", what, (long long)sf,
          (long long)se);
    if (se <= 0 || se > (int64_t)(64u << 20)) {
        return;
    }
    size_t unit = kind == TIMG_OUT_RGB8 ? 1u : 4u, bytes = (size_t)se * unit;
    uint8_t *of = (uint8_t *)malloc(bytes), *oe = (uint8_t *)malloc(bytes);
    if (of == NULL || oe == NULL) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    memset(of, 0xa5, bytes);
    memset(oe, 0xa5, bytes);
    int64_t rf = timg_png_encode_stream(ctx, v->p, v->n, kind, of, (uint64_t)se, &gf);
    int64_t re = timg_png_encode_stream_exact(ctx, v->p, v->n, kind, oe, (uint64_t)se, &ge);
    CHECK(rf == re, "%s: encode rc %lld, exact %lld", what, (long long)rf, (long long)re);
    CHECK(memcmp(of, oe, bytes) == 0, "%s: encoded output differs", what);
    free(of);
    free(oe);
}

static void compare(const toks_img_ctx *const *ctxs, const vec *v, const char *what)
{
    for (int c = 0; c < 2; c++) {
        compare_decode(ctxs[c], v, what);
        compare_encode(ctxs[c], v, TIMG_OUT_RGB8, what);
    }
    compare_encode(ctxs[0], v, TIMG_OUT_F32, what);
}

static const char QWEN_CFG[] =
    "{\"image_processor_type\": \"Qwen2VLImageProcessor\", \"do_resize\": true, \"do_rescale\": true,"
    " \"do_normalize\": true, \"do_convert_rgb\": true, \"resample\": 3, \"rescale_factor\": 0.00392156862745098,"
    " \"image_mean\": [0.48145466, 0.4578275, 0.40821073], \"image_std\": [0.26862954, 0.26130258, 0.27577711],"
    " \"min_pixels\": 3136, \"max_pixels\": 12845056, \"patch_size\": 14, \"temporal_patch_size\": 2,"
    " \"merge_size\": 2}";

int main(int argc, char **argv)
{
    int ncase = argc > 1 ? atoi(argv[1]) : 1500;
    toks_img_ctx *ctxs[2] = {NULL, NULL};
    toks_img_load_opts oa = {sizeof oa, TOKS_IMG_TIER_AUTO, 0u, 0u, NULL};
    toks_img_load_opts os = {sizeof os, TOKS_IMG_TIER_SCALAR, 0u, 0u, NULL};
    if (toks_img_load_mem(&ctxs[0], QWEN_CFG, sizeof QWEN_CFG - 1u, &oa) != 0 ||
        toks_img_load_mem(&ctxs[1], QWEN_CFG, sizeof QWEN_CFG - 1u, &os) != 0) {
        fprintf(stderr, "test_png_fast: config load failed\n");
        return 1;
    }
    char what[64];
    for (int i = 0; i < ncase; i++) {
        int big = i % 40 == 39;
        vec v = make_png(big);
        snprintf(what, sizeof what, "case %d", i);
        compare((const toks_img_ctx *const *)ctxs, &v, what);
        for (int k = 0; k < (big ? 1 : 3); k++) {
            vec m = mutate(&v);
            snprintf(what, sizeof what, "case %d mutation %d", i, k);
            compare((const toks_img_ctx *const *)ctxs, &m, what);
            free(m.p);
        }
        free(v.p);
    }
    CHECK(png_exact_refusals > 0u, "the exact copy never refused its fast source: is it still exact-only?");
    toks_img_unload(ctxs[0]);
    toks_img_unload(ctxs[1]);
    printf("test_png_fast: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail != 0;
}
