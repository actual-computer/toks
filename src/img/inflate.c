/* SPDX-License-Identifier: Apache-2.0 */
/*
 * inflate.c: pure C17 streaming RFC 1950 (zlib) + RFC 1951 (deflate) inflater.
 *
 * Design notes:
 *  - Exact zlib Z_NO_FLUSH streaming state machine: pauses cleanly when *avail_out == 0 or
 *    *avail_in == 0 at any byte/symbol/copy boundary, preserving bit buffer, pending match,
 *    and 32 KiB sliding window.
 *  - Slow exact path pulls 1 byte at a time only as needed so unused trailing bytes remain in
 *    *avail_in (matching zlib/Pillow row-boundary truncation behavior).
 *  - Fast inner decode path (10-bit lit/len LUT, 9-bit dist LUT, 32-bit bitbuf refill, bulk
 *    match copy) runs whenever >= 8 input bytes and >= 258 output bytes are available, returning
 *    any unread whole bytes from bitbuf on exit.
 *  - Zero writable global state; all lookup tables are static const.
 */
#include "inflate.h"
#include "img.h"

#include <string.h>

/* ---- inflater states --------------------------------------------------------------------------------- */

enum {
    INF_HEAD1 = 0,
    INF_HEAD2,
    INF_TYPE,
    INF_STORED_LEN,
    INF_STORED_DATA,
    INF_TABLE,
    INF_CL_LENS,
    INF_LENS,
    INF_LEN,
    INF_LIT,
    INF_LENEXT,
    INF_DIST,
    INF_DISTEXT,
    INF_COPY,
    INF_CHECK,
    INF_DONE,
    INF_BAD
};

/* ---- Huffman table entry packing --------------------------------------------------------------------- */
/*
 * uint32_t entry layout:
 *   bits  0..15 : val   (literal byte, base length, base dist, code-len sym, or subtable offset)
 *   bits 16..19 : bits  (code bit length to consume: 1..15)
 *   bits 20..23 : extra (extra bit count 0..13, or subtable lookup width 1..6 for OP_SUBTABLE)
 *   bits 24..31 : op    (TIMG_OP_*)
 */
enum {
    OP_LIT      = 0u,
    OP_EOB      = 1u,
    OP_LEN      = 2u,
    OP_SUBTABLE = 3u,
    OP_INVALID  = 4u
};

enum {
    TBL_CODES = 0u,
    TBL_LENS  = 1u,
    TBL_DISTS = 2u
};

static inline uint32_t make_entry(uint32_t op, uint32_t bits, uint32_t extra, uint32_t val)
{
    return (op << 24) | (extra << 20) | (bits << 16) | (val & 0xFFFFu);
}

static inline uint32_t entry_op(uint32_t e)    { return e >> 24; }
static inline uint32_t entry_extra(uint32_t e) { return (e >> 20) & 0xFu; }
static inline uint32_t entry_bits(uint32_t e)  { return (e >> 16) & 0xFu; }
static inline uint32_t entry_val(uint32_t e)   { return e & 0xFFFFu; }

/* ---- RFC 1951 static const tables -------------------------------------------------------------------- */

static const uint8_t k_cl_order[19] = {
    16u, 17u, 18u, 0u, 8u, 7u, 9u, 6u, 10u, 5u, 11u, 4u, 12u, 3u, 13u, 2u, 14u, 1u, 15u
};

static const uint16_t k_len_base[29] = {
    3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u,
    11u, 13u, 15u, 17u, 19u, 23u, 27u, 31u,
    35u, 43u, 51u, 59u, 67u, 83u, 99u, 115u,
    131u, 163u, 195u, 227u, 258u
};

static const uint8_t k_len_extra[29] = {
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    1u, 1u, 1u, 1u, 2u, 2u, 2u, 2u,
    3u, 3u, 3u, 3u, 4u, 4u, 4u, 4u,
    5u, 5u, 5u, 5u, 0u
};

static const uint16_t k_dist_base[30] = {
    1u, 2u, 3u, 4u, 5u, 7u, 9u, 13u,
    17u, 25u, 33u, 49u, 65u, 97u, 129u, 193u,
    257u, 385u, 513u, 769u, 1025u, 1537u, 2049u, 3073u,
    4097u, 6145u, 8193u, 12289u, 16385u, 24577u
};

static const uint8_t k_dist_extra[30] = {
    0u, 0u, 0u, 0u, 1u, 1u, 2u, 2u,
    3u, 3u, 4u, 4u, 5u, 5u, 6u, 6u,
    7u, 7u, 8u, 8u, 9u, 9u, 10u, 10u,
    11u, 11u, 12u, 12u, 13u, 13u
};

/* ---- helpers ----------------------------------------------------------------------------------------- */

static inline uint32_t bitrev16(uint32_t x)
{
    x = ((x & 0x5555u) << 1) | ((x & 0xAAAAu) >> 1);
    x = ((x & 0x3333u) << 2) | ((x & 0xCCCCu) >> 2);
    x = ((x & 0x0F0Fu) << 4) | ((x & 0xF0F0u) >> 4);
    x = ((x & 0x00FFu) << 8) | ((x & 0xFF00u) >> 8);
    return x;
}

static uint32_t adler32_update(uint32_t adler, const uint8_t *buf, size_t len)
{
    uint32_t s1 = adler & 0xFFFFu;
    uint32_t s2 = (adler >> 16) & 0xFFFFu;
    while (len > 0u) {
        size_t n = (len > 5552u) ? 5552u : len;
        len -= n;
        while (n >= 16u) {
            uint32_t sum = 0u;
            uint32_t wsum = 0u;
            for (uint32_t i = 0u; i < 16u; i++) {
                uint32_t v = buf[i];
                sum += v;
                wsum += (16u - i) * v;
            }
            s2 += 16u * s1 + wsum;
            s1 += sum;
            buf += 16;
            n -= 16u;
        }
        while (n > 0u) {
            s1 += *buf++;
            s2 += s1;
            n--;
        }
        s1 %= 65521u;
        s2 %= 65521u;
    }
    return (s2 << 16) | s1;
}

static void win_append(timg_inf *s, const uint8_t *src, size_t len)
{
    if (len == 0u) {
        return;
    }
    if (len >= TIMG_INF_WIN_SIZE) {
        memcpy(s->win, src + (len - TIMG_INF_WIN_SIZE), TIMG_INF_WIN_SIZE);
        s->win_pos = 0u;
        s->win_total = TIMG_INF_WIN_SIZE;
        return;
    }
    uint32_t p = (uint32_t)len;
    uint32_t tail = TIMG_INF_WIN_SIZE - s->win_pos;
    if (p <= tail) {
        memcpy(s->win + s->win_pos, src, p);
        s->win_pos = (s->win_pos + p) & TIMG_INF_WIN_MASK;
    } else {
        memcpy(s->win + s->win_pos, src, tail);
        memcpy(s->win, src + tail, p - tail);
        s->win_pos = p - tail;
    }
    uint32_t tot = s->win_total + p;
    s->win_total = (tot > TIMG_INF_WIN_SIZE) ? TIMG_INF_WIN_SIZE : tot;
}

static inline void flush_output(timg_inf *s, const uint8_t *out_start, const uint8_t *out)
{
    size_t produced = (size_t)(out - out_start);
    if (produced > 0u) {
        s->adler = adler32_update(s->adler, out_start, produced);
        win_append(s, out_start, produced);
    }
}

/*
 * Copy `n` bytes at LZ77 distance `dist` behind `out`.
 * Caller guarantees: dist >= 1, dist <= 32768, dist <= s->win_total + (out - out_start),
 * and `out` has room for at least `n` bytes.
 */
static inline void copy_match(const timg_inf *s, const uint8_t *out_start,
                              uint8_t *out, uint32_t n, uint32_t dist)
{
    size_t have_out = (size_t)(out - out_start);
    if ((size_t)dist > have_out) {
        uint32_t back = (uint32_t)((size_t)dist - have_out);
        uint32_t from_win = (n < back) ? n : back;
        uint32_t widx = (s->win_pos - back) & TIMG_INF_WIN_MASK;
        uint32_t c1 = TIMG_INF_WIN_SIZE - widx;
        if (from_win <= c1) {
            memcpy(out, s->win + widx, from_win);
        } else {
            memcpy(out, s->win + widx, c1);
            memcpy(out + c1, s->win, from_win - c1);
        }
        out += from_win;
        n -= from_win;
        if (n == 0u) {
            return;
        }
    }

    const uint8_t *src = out - dist;
    if (dist >= 16u) {
        while (n >= 16u) {
            memcpy(out, src, 16u);
            out += 16;
            src += 16;
            n -= 16u;
        }
        if (n >= 8u) {
            memcpy(out, src, 8u);
            out += 8;
            src += 8;
            n -= 8u;
        }
        while (n > 0u) {
            *out++ = *src++;
            n--;
        }
    } else if (dist >= 8u) {
        while (n >= 8u) {
            memcpy(out, src, 8u);
            out += 8;
            src += 8;
            n -= 8u;
        }
        while (n > 0u) {
            *out++ = *src++;
            n--;
        }
    } else if (dist == 1u) {
        memset(out, src[0], n);
    } else {
        while (n > 0u) {
            *out++ = *src++;
            n--;
        }
    }
}

/* ---- Canonical Huffman table builder ----------------------------------------------------------------- */

static inline uint32_t make_sym_entry(uint32_t kind, uint32_t sym, uint32_t bits)
{
    if (kind == TBL_CODES) {
        return make_entry(OP_LIT, bits, 0u, sym);
    }
    if (kind == TBL_LENS) {
        if (sym < 256u) {
            return make_entry(OP_LIT, bits, 0u, sym);
        }
        if (sym == 256u) {
            return make_entry(OP_EOB, bits, 0u, 0u);
        }
        if (sym <= 285u) {
            uint32_t k = sym - 257u;
            return make_entry(OP_LEN, bits, k_len_extra[k], k_len_base[k]);
        }
        return make_entry(OP_INVALID, bits, 0u, 0u);
    }
    /* TBL_DISTS */
    if (sym < 30u) {
        return make_entry(OP_LIT, bits, k_dist_extra[sym], k_dist_base[sym]);
    }
    return make_entry(OP_INVALID, bits, 0u, 0u);
}

static int build_table(uint32_t kind, const uint8_t *lens, uint32_t nsyms,
                       uint32_t *tbl, uint32_t tbl_cap, uint32_t max_root,
                       uint32_t *mask_out)
{
    uint32_t max_allowed = (kind == TBL_CODES) ? 7u : 15u;
    uint32_t count[16];
    memset(count, 0, sizeof(count));

    for (uint32_t i = 0u; i < nsyms; i++) {
        uint32_t l = lens[i];
        if (l > max_allowed) {
            return -1;
        }
        count[l]++;
    }

    uint32_t max_len = max_allowed;
    while (max_len > 0u && count[max_len] == 0u) {
        max_len--;
    }

    if (max_len == 0u) {
        /* Empty distance table is permitted when a block has only literals + EOB */
        if (kind != TBL_DISTS) {
            return -1;
        }
        tbl[0] = make_entry(OP_INVALID, 1u, 0u, 0u);
        tbl[1] = make_entry(OP_INVALID, 1u, 0u, 0u);
        *mask_out = 1u;
        return 0;
    }

    /* Validate completeness (allowing single-symbol length-1 exception for LENS/DISTS) */
    int32_t left = 1;
    for (uint32_t len = 1u; len <= max_allowed; len++) {
        left <<= 1;
        left -= (int32_t)count[len];
        if (left < 0) {
            return -1; /* over-subscribed */
        }
    }
    if (left > 0 && (kind == TBL_CODES || max_len != 1u)) {
        return -1; /* under-subscribed */
    }

    /* Sort non-zero symbols by (code_length, symbol_index) */
    uint32_t offs[16];
    offs[0] = 0u;
    offs[1] = 0u;
    for (uint32_t len = 1u; len < 15u; len++) {
        offs[len + 1u] = offs[len] + count[len];
    }

    uint16_t work[288];
    for (uint32_t sym = 0u; sym < nsyms; sym++) {
        uint32_t l = lens[sym];
        if (l != 0u) {
            work[offs[l]++] = (uint16_t)sym;
        }
    }

    uint32_t root = (max_len < max_root) ? max_len : max_root;
    uint32_t root_size = 1u << root;
    if (root_size > tbl_cap) {
        return -1;
    }

    uint32_t inv = make_entry(OP_INVALID, 1u, 0u, 0u);
    for (uint32_t i = 0u; i < root_size; i++) {
        tbl[i] = inv;
    }

    /* Compute starting canonical code for each bit length */
    uint32_t next_code[16];
    uint32_t code = 0u;
    next_code[0] = 0u;
    for (uint32_t len = 1u; len <= max_len; len++) {
        code = (code + count[len - 1u]) << 1;
        next_code[len] = code;
    }

    /* Pass 1: fill primary entries (len <= root) and measure secondary subtable widths (len > root) */
    uint8_t sub_bits[1u << TIMG_INF_LIT_ROOT];
    if (max_len > root) {
        memset(sub_bits, 0, root_size);
    }

    uint32_t wpos = 0u;
    for (uint32_t len = 1u; len <= max_len; len++) {
        uint32_t cnt = count[len];
        uint32_t c = next_code[len];
        if (len <= root) {
            uint32_t step = 1u << len;
            for (uint32_t k = 0u; k < cnt; k++, c++) {
                uint32_t sym = work[wpos++];
                uint32_t rev = bitrev16(c) >> (16u - len);
                uint32_t e = make_sym_entry(kind, sym, len);
                for (uint32_t j = rev; j < root_size; j += step) {
                    tbl[j] = e;
                }
            }
        } else {
            uint32_t shift = len - root;
            for (uint32_t k = 0u; k < cnt; k++, c++) {
                wpos++;
                uint32_t prefix = c >> shift;
                uint32_t rev_p = bitrev16(prefix) >> (16u - root);
                sub_bits[rev_p] = (uint8_t)shift; /* len is non-decreasing, so this records max */
            }
        }
    }

    /* Allocate and populate secondary subtables when max_len > root */
    if (max_len > root) {
        uint32_t next_free = root_size;
        for (uint32_t p = 0u; p < root_size; p++) {
            uint32_t sb = sub_bits[p];
            if (sb > 0u) {
                uint32_t sub_size = 1u << sb;
                if (next_free + sub_size > tbl_cap) {
                    return -1;
                }
                tbl[p] = make_entry(OP_SUBTABLE, root, sb, next_free);
                for (uint32_t j = 0u; j < sub_size; j++) {
                    tbl[next_free + j] = inv;
                }
                next_free += sub_size;
            }
        }

        /* Rewind wpos to start of codes with len > root */
        uint32_t start_pos = 0u;
        for (uint32_t len = 1u; len <= root; len++) {
            start_pos += count[len];
        }
        wpos = start_pos;
        for (uint32_t len = root + 1u; len <= max_len; len++) {
            uint32_t cnt = count[len];
            uint32_t c = next_code[len];
            uint32_t sub_len = len - root;
            uint32_t sub_mask = (1u << sub_len) - 1u;
            uint32_t step = 1u << sub_len;
            for (uint32_t k = 0u; k < cnt; k++, c++) {
                uint32_t sym = work[wpos++];
                uint32_t rev_p = bitrev16(c >> sub_len) >> (16u - root);
                uint32_t pe = tbl[rev_p];
                uint32_t sub_off = entry_val(pe);
                uint32_t sub_size = 1u << entry_extra(pe);
                uint32_t rev_s = bitrev16(c & sub_mask) >> (16u - sub_len);
                uint32_t e = make_sym_entry(kind, sym, sub_len);
                for (uint32_t j = rev_s; j < sub_size; j += step) {
                    tbl[sub_off + j] = e;
                }
            }
        }
    }

    *mask_out = root_size - 1u;
    return 0;
}

static void build_fixed_tables(timg_inf *s)
{
    uint8_t lit_lens[288];
    uint8_t dist_lens[32];

    for (uint32_t i = 0u;   i < 144u; i++) { lit_lens[i] = 8u; }
    for (uint32_t i = 144u; i < 256u; i++) { lit_lens[i] = 9u; }
    for (uint32_t i = 256u; i < 280u; i++) { lit_lens[i] = 7u; }
    for (uint32_t i = 280u; i < 288u; i++) { lit_lens[i] = 8u; }
    for (uint32_t i = 0u;   i < 32u;  i++) { dist_lens[i] = 5u; }

    (void)build_table(TBL_LENS, lit_lens, 288u,
                      s->lit_tbl, TIMG_INF_LIT_CAP, TIMG_INF_LIT_ROOT, &s->lit_mask);
    (void)build_table(TBL_DISTS, dist_lens, 32u,
                      s->dist_tbl, TIMG_INF_DIST_CAP, TIMG_INF_DIST_ROOT, &s->dist_mask);
}

/* ---- Public streaming API ---------------------------------------------------------------------------- */

void timg_inf_init(timg_inf *s)
{
    s->bitbuf = 0ull;
    s->nbits = 0u;
    s->state = INF_HEAD1;
    s->last = 0u;
    s->cmf = 0u;
    s->adler = 1u;
    s->copy_len = 0u;
    s->copy_dist = 0u;
    s->lit_val = 0u;
    s->extra_bits = 0u;
    s->nlit = 0u;
    s->ndist = 0u;
    s->ncode = 0u;
    s->idx = 0u;
    s->cl_mask = 0u;
    s->lit_mask = 0u;
    s->dist_mask = 0u;
    s->win_pos = 0u;
    s->win_total = 0u;
}

int timg_inf_step(timg_inf *s,
                  const uint8_t **in_p, size_t *avail_in_p,
                  uint8_t **out_p, size_t *avail_out_p)
{
    const uint8_t *in = *in_p;
    const uint8_t *in_end = in + *avail_in_p;
    uint8_t *out = *out_p;
    uint8_t *out_start = out;
    uint8_t *out_end = out + *avail_out_p;

    uint64_t bitbuf = s->bitbuf;
    uint32_t nbits = s->nbits;
    int ret = TIMG_INF_OK;

    for (;;) {
        switch (s->state) {
        case INF_HEAD1:
            if (in == in_end) { goto leave; }
            s->cmf = *in++;
            s->state = INF_HEAD2;
            /* fall through */

        case INF_HEAD2: {
            if (in == in_end) { goto leave; }
            uint32_t flg = *in++;
            uint32_t cmf = s->cmf;
            if ((cmf & 0x0Fu) != 8u ||
                (cmf >> 4) > 7u ||
                (((cmf << 8) | flg) % 31u) != 0u ||
                (flg & 0x20u) != 0u) {
                s->state = INF_BAD;
                ret = TIMG_INF_ERR;
                goto leave;
            }
            s->state = INF_TYPE;
            break;
        }

        case INF_TYPE: {
            if (s->last != 0u) {
                uint32_t drop = nbits & 7u;
                bitbuf >>= drop;
                nbits -= drop;
                s->state = INF_CHECK;
                break;
            }
            while (nbits < 3u) {
                if (in == in_end) { goto leave; }
                bitbuf |= (uint64_t)(*in++) << nbits;
                nbits += 8u;
            }
            s->last = (uint32_t)(bitbuf & 1u);
            uint32_t btype = (uint32_t)((bitbuf >> 1) & 3u);
            bitbuf >>= 3;
            nbits -= 3u;
            if (btype == 0u) {
                uint32_t drop = nbits & 7u;
                bitbuf >>= drop;
                nbits -= drop;
                s->state = INF_STORED_LEN;
            } else if (btype == 1u) {
                build_fixed_tables(s);
                s->state = INF_LEN;
            } else if (btype == 2u) {
                s->state = INF_TABLE;
            } else {
                s->state = INF_BAD;
                ret = TIMG_INF_ERR;
                goto leave;
            }
            break;
        }

        case INF_STORED_LEN: {
            while (nbits < 32u) {
                if (in == in_end) { goto leave; }
                bitbuf |= (uint64_t)(*in++) << nbits;
                nbits += 8u;
            }
            uint32_t slen = (uint32_t)(bitbuf & 0xFFFFu);
            uint32_t snlen = (uint32_t)((bitbuf >> 16) & 0xFFFFu);
            bitbuf >>= 32;
            nbits -= 32u;
            if ((slen ^ snlen) != 0xFFFFu) {
                s->state = INF_BAD;
                ret = TIMG_INF_ERR;
                goto leave;
            }
            s->copy_len = slen;
            s->state = (slen == 0u) ? INF_TYPE : INF_STORED_DATA;
            break;
        }

        case INF_STORED_DATA: {
            if (in == in_end || out == out_end) { goto leave; }
            size_t n = (size_t)s->copy_len;
            size_t ai = (size_t)(in_end - in);
            size_t ao = (size_t)(out_end - out);
            if (n > ai) { n = ai; }
            if (n > ao) { n = ao; }
            memcpy(out, in, n);
            in += n;
            out += n;
            s->copy_len -= (uint32_t)n;
            if (s->copy_len == 0u) {
                s->state = INF_TYPE;
            } else {
                goto leave;
            }
            break;
        }

        case INF_TABLE: {
            while (nbits < 14u) {
                if (in == in_end) { goto leave; }
                bitbuf |= (uint64_t)(*in++) << nbits;
                nbits += 8u;
            }
            s->nlit  = (uint32_t)(bitbuf & 31u) + 257u;
            s->ndist = (uint32_t)((bitbuf >> 5) & 31u) + 1u;
            s->ncode = (uint32_t)((bitbuf >> 10) & 15u) + 4u;
            bitbuf >>= 14;
            nbits -= 14u;
            if (s->nlit > 286u || s->ndist > 30u) {
                s->state = INF_BAD;
                ret = TIMG_INF_ERR;
                goto leave;
            }
            memset(s->cl_lens, 0, sizeof(s->cl_lens));
            s->idx = 0u;
            s->state = INF_CL_LENS;
            /* fall through */
        }

        case INF_CL_LENS: {
            while (s->idx < s->ncode) {
                while (nbits < 3u) {
                    if (in == in_end) { goto leave; }
                    bitbuf |= (uint64_t)(*in++) << nbits;
                    nbits += 8u;
                }
                s->cl_lens[k_cl_order[s->idx++]] = (uint8_t)(bitbuf & 7u);
                bitbuf >>= 3;
                nbits -= 3u;
            }
            if (build_table(TBL_CODES, s->cl_lens, 19u,
                            s->cl_tbl, TIMG_INF_CL_CAP, TIMG_INF_CL_ROOT, &s->cl_mask) != 0) {
                s->state = INF_BAD;
                ret = TIMG_INF_ERR;
                goto leave;
            }
            s->idx = 0u;
            s->state = INF_LENS;
            /* fall through */
        }

        case INF_LENS: {
            uint32_t total = s->nlit + s->ndist;
            while (s->idx < total) {
                uint32_t e;
                for (;;) {
                    e = s->cl_tbl[bitbuf & s->cl_mask];
                    if (entry_bits(e) <= nbits) { break; }
                    if (in == in_end) { goto leave; }
                    bitbuf |= (uint64_t)(*in++) << nbits;
                    nbits += 8u;
                }
                uint32_t sym = entry_val(e);
                uint32_t cbits = entry_bits(e);
                if (sym < 16u) {
                    bitbuf >>= cbits;
                    nbits -= cbits;
                    s->lens[s->idx++] = (uint8_t)sym;
                } else {
                    uint32_t xbits = (sym == 16u) ? 2u : (sym == 17u) ? 3u : 7u;
                    uint32_t need = cbits + xbits;
                    while (nbits < need) {
                        if (in == in_end) { goto leave; }
                        bitbuf |= (uint64_t)(*in++) << nbits;
                        nbits += 8u;
                    }
                    bitbuf >>= cbits;
                    nbits -= cbits;
                    uint32_t xval = (uint32_t)(bitbuf & ((1u << xbits) - 1u));
                    bitbuf >>= xbits;
                    nbits -= xbits;

                    uint8_t fill_v;
                    uint32_t rep;
                    if (sym == 16u) {
                        if (s->idx == 0u) {
                            s->state = INF_BAD;
                            ret = TIMG_INF_ERR;
                            goto leave;
                        }
                        fill_v = s->lens[s->idx - 1u];
                        rep = 3u + xval;
                    } else if (sym == 17u) {
                        fill_v = 0u;
                        rep = 3u + xval;
                    } else {
                        fill_v = 0u;
                        rep = 11u + xval;
                    }
                    if (s->idx + rep > total) {
                        s->state = INF_BAD;
                        ret = TIMG_INF_ERR;
                        goto leave;
                    }
                    for (uint32_t r = 0u; r < rep; r++) {
                        s->lens[s->idx++] = fill_v;
                    }
                }
            }
            if (s->lens[256] == 0u ||
                build_table(TBL_LENS, s->lens, s->nlit,
                            s->lit_tbl, TIMG_INF_LIT_CAP, TIMG_INF_LIT_ROOT, &s->lit_mask) != 0 ||
                build_table(TBL_DISTS, s->lens + s->nlit, s->ndist,
                            s->dist_tbl, TIMG_INF_DIST_CAP, TIMG_INF_DIST_ROOT, &s->dist_mask) != 0) {
                s->state = INF_BAD;
                ret = TIMG_INF_ERR;
                goto leave;
            }
            s->state = INF_LEN;
            break;
        }

        case INF_LEN: {
            /* Fast inner loop when plenty of input (>= 8B) and output (>= 258B) remain */
            if (nbits < 8u &&
                (size_t)(in_end - in) >= 8u &&
                (size_t)(out_end - out) >= 258u) {
                const uint32_t *lit_tbl = s->lit_tbl;
                const uint32_t *dist_tbl = s->dist_tbl;
                uint32_t lmask = s->lit_mask;
                uint32_t dmask = s->dist_mask;
                int fast_err = 0;
                int fast_eob = 0;

                while ((size_t)(in_end - in) >= 8u && (size_t)(out_end - out) >= 258u) {
                    if (nbits < 24u) {
                        bitbuf |= (uint64_t)timg_le32(in) << nbits;
                        in += 4;
                        nbits += 32u;
                    }
                    uint32_t e = lit_tbl[bitbuf & lmask];
                    uint32_t op = entry_op(e);
                    if (op == OP_SUBTABLE) {
                        uint32_t rb = entry_bits(e);
                        bitbuf >>= rb;
                        nbits -= rb;
                        uint32_t smask = (1u << entry_extra(e)) - 1u;
                        e = lit_tbl[entry_val(e) + (bitbuf & smask)];
                        op = entry_op(e);
                    }
                    uint32_t b = entry_bits(e);
                    bitbuf >>= b;
                    nbits -= b;

                    if (op == OP_LIT) {
                        *out++ = (uint8_t)entry_val(e);
                        continue;
                    }
                    if (op == OP_LEN) {
                        uint32_t mlen = entry_val(e);
                        uint32_t xlen = entry_extra(e);
                        if (xlen > 0u) {
                            mlen += (uint32_t)(bitbuf & ((1u << xlen) - 1u));
                            bitbuf >>= xlen;
                            nbits -= xlen;
                        }
                        if (nbits < 28u) {
                            bitbuf |= (uint64_t)timg_le32(in) << nbits;
                            in += 4;
                            nbits += 32u;
                        }
                        uint32_t de = dist_tbl[bitbuf & dmask];
                        uint32_t dop = entry_op(de);
                        if (dop == OP_SUBTABLE) {
                            uint32_t rb = entry_bits(de);
                            bitbuf >>= rb;
                            nbits -= rb;
                            uint32_t smask = (1u << entry_extra(de)) - 1u;
                            de = dist_tbl[entry_val(de) + (bitbuf & smask)];
                            dop = entry_op(de);
                        }
                        if (dop != OP_LIT) {
                            fast_err = 1;
                            break;
                        }
                        uint32_t db = entry_bits(de);
                        bitbuf >>= db;
                        nbits -= db;

                        uint32_t dist = entry_val(de);
                        uint32_t xdist = entry_extra(de);
                        if (xdist > 0u) {
                            dist += (uint32_t)(bitbuf & ((1u << xdist) - 1u));
                            bitbuf >>= xdist;
                            nbits -= xdist;
                        }
                        size_t have_out = (size_t)(out - out_start);
                        if (dist == 0u || dist > TIMG_INF_WIN_SIZE ||
                            ((size_t)dist > have_out &&
                             ((size_t)dist - have_out) > (size_t)s->win_total)) {
                            fast_err = 1;
                            break;
                        }
                        copy_match(s, out_start, out, mlen, dist);
                        out += mlen;
                        continue;
                    }
                    if (op == OP_EOB) {
                        fast_eob = 1;
                        break;
                    }
                    fast_err = 1;
                    break;
                }

                /* Return unread whole bytes pulled during fast loop (safe since entry nbits < 8) */
                uint32_t back_bytes = nbits >> 3;
                in -= back_bytes;
                nbits &= 7u;
                bitbuf &= (1ull << nbits) - 1ull;

                if (fast_err) {
                    s->state = INF_BAD;
                    ret = TIMG_INF_ERR;
                    goto leave;
                }
                if (fast_eob) {
                    s->state = INF_TYPE;
                    break;
                }
            }

            /* Slow exact symbol decode (never over-reads a byte past the current code) */
            uint32_t e;
            for (;;) {
                e = s->lit_tbl[bitbuf & s->lit_mask];
                if (entry_bits(e) <= nbits) { break; }
                if (in == in_end) { goto leave; }
                bitbuf |= (uint64_t)(*in++) << nbits;
                nbits += 8u;
            }
            uint32_t consume = entry_bits(e);
            if (entry_op(e) == OP_SUBTABLE) {
                uint32_t root_b = consume;
                uint32_t sub_off = entry_val(e);
                uint32_t sub_mask = (1u << entry_extra(e)) - 1u;
                uint32_t se;
                for (;;) {
                    se = s->lit_tbl[sub_off + ((bitbuf >> root_b) & sub_mask)];
                    if (root_b + entry_bits(se) <= nbits) { break; }
                    if (in == in_end) { goto leave; }
                    bitbuf |= (uint64_t)(*in++) << nbits;
                    nbits += 8u;
                }
                e = se;
                consume = root_b + entry_bits(se);
            }
            bitbuf >>= consume;
            nbits -= consume;

            uint32_t op = entry_op(e);
            if (op == OP_LIT) {
                s->lit_val = entry_val(e);
                s->state = INF_LIT;
            } else if (op == OP_LEN) {
                s->copy_len = entry_val(e);
                s->extra_bits = entry_extra(e);
                s->state = INF_LENEXT;
            } else if (op == OP_EOB) {
                s->state = INF_TYPE;
            } else {
                s->state = INF_BAD;
                ret = TIMG_INF_ERR;
                goto leave;
            }
            break;
        }

        case INF_LIT:
            if (out == out_end) { goto leave; }
            *out++ = (uint8_t)s->lit_val;
            s->state = INF_LEN;
            break;

        case INF_LENEXT: {
            uint32_t xb = s->extra_bits;
            if (xb > 0u) {
                while (nbits < xb) {
                    if (in == in_end) { goto leave; }
                    bitbuf |= (uint64_t)(*in++) << nbits;
                    nbits += 8u;
                }
                s->copy_len += (uint32_t)(bitbuf & ((1u << xb) - 1u));
                bitbuf >>= xb;
                nbits -= xb;
            }
            s->state = INF_DIST;
            /* fall through */
        }

        case INF_DIST: {
            uint32_t e;
            for (;;) {
                e = s->dist_tbl[bitbuf & s->dist_mask];
                if (entry_bits(e) <= nbits) { break; }
                if (in == in_end) { goto leave; }
                bitbuf |= (uint64_t)(*in++) << nbits;
                nbits += 8u;
            }
            uint32_t consume = entry_bits(e);
            if (entry_op(e) == OP_SUBTABLE) {
                uint32_t root_b = consume;
                uint32_t sub_off = entry_val(e);
                uint32_t sub_mask = (1u << entry_extra(e)) - 1u;
                uint32_t se;
                for (;;) {
                    se = s->dist_tbl[sub_off + ((bitbuf >> root_b) & sub_mask)];
                    if (root_b + entry_bits(se) <= nbits) { break; }
                    if (in == in_end) { goto leave; }
                    bitbuf |= (uint64_t)(*in++) << nbits;
                    nbits += 8u;
                }
                e = se;
                consume = root_b + entry_bits(se);
            }
            if (entry_op(e) != OP_LIT) {
                s->state = INF_BAD;
                ret = TIMG_INF_ERR;
                goto leave;
            }
            bitbuf >>= consume;
            nbits -= consume;
            s->copy_dist = entry_val(e);
            s->extra_bits = entry_extra(e);
            s->state = INF_DISTEXT;
            /* fall through */
        }

        case INF_DISTEXT: {
            uint32_t xb = s->extra_bits;
            if (xb > 0u) {
                while (nbits < xb) {
                    if (in == in_end) { goto leave; }
                    bitbuf |= (uint64_t)(*in++) << nbits;
                    nbits += 8u;
                }
                s->copy_dist += (uint32_t)(bitbuf & ((1u << xb) - 1u));
                bitbuf >>= xb;
                nbits -= xb;
            }
            s->state = INF_COPY;
            /* fall through */
        }

        case INF_COPY: {
            if (out == out_end) { goto leave; }
            size_t have_out = (size_t)(out - out_start);
            if (s->copy_dist == 0u || s->copy_dist > TIMG_INF_WIN_SIZE ||
                ((size_t)s->copy_dist > have_out &&
                 ((size_t)s->copy_dist - have_out) > (size_t)s->win_total)) {
                s->state = INF_BAD;
                ret = TIMG_INF_ERR;
                goto leave;
            }
            size_t ao = (size_t)(out_end - out);
            uint32_t n = (s->copy_len < ao) ? s->copy_len : (uint32_t)ao;
            copy_match(s, out_start, out, n, s->copy_dist);
            out += n;
            s->copy_len -= n;
            if (s->copy_len == 0u) {
                s->state = INF_LEN;
            } else {
                goto leave;
            }
            break;
        }

        case INF_CHECK: {
            while (nbits < 32u) {
                if (in == in_end) { goto leave; }
                bitbuf |= (uint64_t)(*in++) << nbits;
                nbits += 8u;
            }
            uint32_t expected =
                ((uint32_t)(bitbuf & 0xFFu) << 24) |
                ((uint32_t)((bitbuf >> 8) & 0xFFu) << 16) |
                ((uint32_t)((bitbuf >> 16) & 0xFFu) << 8) |
                (uint32_t)((bitbuf >> 24) & 0xFFu);
            bitbuf >>= 32;
            nbits -= 32u;

            flush_output(s, out_start, out);
            out_start = out;

            if (expected != s->adler) {
                s->state = INF_BAD;
                ret = TIMG_INF_ERR;
                goto leave;
            }
            s->state = INF_DONE;
            ret = TIMG_INF_STREAM_END;
            goto leave;
        }

        case INF_DONE:
            ret = TIMG_INF_STREAM_END;
            goto leave;

        default:
            s->state = INF_BAD;
            ret = TIMG_INF_ERR;
            goto leave;
        }
    }

leave:
    flush_output(s, out_start, out);
    s->bitbuf = bitbuf;
    s->nbits = nbits;
    *in_p = in;
    *avail_in_p = (size_t)(in_end - in);
    *out_p = out;
    *avail_out_p = (size_t)(out_end - out);
    return ret;
}
