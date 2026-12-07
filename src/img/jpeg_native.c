/* SPDX-License-Identifier: Apache-2.0 */
/* Single-scan, 8-bit JFIF. A three-MCU-row ring supplies both neighbors for
 * centered 4:2:0 chroma reconstruction. Other JPEG streams use the codec. */
#include "img.h"
#if defined(TIMG_JPEG_NATIVE)

#include <arm_neon.h>
#include <stdlib.h>
#include <string.h>

enum { LOOK = 11, LOOK_SIZE = 1 << LOOK };

typedef struct {
    uint16_t fast[LOOK_SIZE]; /* length in high byte, symbol in low byte */
    uint16_t first[17], base[17], count[17];
    uint8_t symbols[256];
    unsigned present;
    /* Consumed bits, symbol, following EOB length, signed 12-bit amplitude. */
    uint32_t combined[LOOK_SIZE];
} jtable;

typedef struct {
    const uint8_t *p, *end;
    uint64_t bits;
    unsigned nbits;
    jtable tables[2][4];
    unsigned quant[4][64], qid[3], dcid[3], acid[3];
    int predictor[3];
    unsigned w, h, scale, cols, decoded, y;
    uint32_t flat_code;
    unsigned flat_len;
    size_t pitch[3], band_bytes;
    uint8_t *ring;
    int16_t *flat;
    timg_jpeg_filter *filter;
    unsigned out_width;
} jscan;

static unsigned be16(const uint8_t *p) { return (unsigned)p[0] * 256u + p[1]; }

static int huff_table(jtable *t, const uint8_t *p, size_t avail, unsigned ac)
{
    if (avail < 16u)
        return 0;
    memset(t, 0, sizeof *t);
    unsigned code = 0, n = 0;
    for (unsigned k = 1; k <= 16; k++) {
        unsigned cnt = p[k - 1];
        if (n + cnt > 256u || 16u + n + cnt > avail || code + cnt >= (1u << k))
            return 0;
        t->first[k] = (uint16_t)code;
        t->base[k] = (uint16_t)n;
        t->count[k] = (uint16_t)cnt;
        for (unsigned i = 0; i < cnt; i++) {
            unsigned symbol = p[16 + n++];
            t->symbols[n - 1] = (uint8_t)symbol;
            if (k <= LOOK) {
                unsigned reps = 1u << (LOOK - k);
                for (unsigned j = 0; j < reps; j++)
                    t->fast[(code + i) * reps + j] = (uint16_t)((k << 8) | symbol);
            }
        }
        code = (code + cnt) * 2u;
    }
    for (unsigned i = 0; i < LOOK_SIZE; i++) {
        unsigned f = t->fast[i], width = f >> 8, bits = f & 15u;
        if (!f || width + bits > LOOK)
            continue;
        int val = (int)((i >> (LOOK - width - bits)) & ((1u << bits) - 1u));
        if (bits && val < (1 << (bits - 1)))
            val += 1 - (1 << bits);
        unsigned used = width + bits, eob = 0;
        if (ac && (f & 255u) != 0 && used < LOOK) {
            unsigned next = t->fast[(i << used) & (LOOK_SIZE - 1)];
            unsigned k = next >> 8;
            if (!(next & 255u) && used + k <= LOOK)
                eob = k;
        }
        t->combined[i] = (used << 24) | ((f & 255u) << 16) | (eob << 12) | ((uint16_t)val & 4095u);
    }
    t->present = n != 0;
    return (int)(16u + n);
}

static int header(jscan *s, const uint8_t *p, size_t len)
{
    if (len < 4 || be16(p) != 0xffd8)
        return 0;
    s->end = p + len;
    p += 2;
    int jfif = 0;
    while ((size_t)(s->end - p) >= 4) {
        if (*p++ != 255)
            return 0;
        unsigned marker = *p++;
        size_t size = be16(p);
        if (size < 2 || size > (size_t)(s->end - p))
            return 0;
        const uint8_t *q = p + 2;
        p += size;
        size -= 2;
        switch (marker) {
        case 0xe0:
            if (size < 14 || memcmp(q, "JFIF\0", 5))
                return 0;
            jfif = 1;
            break;
        case 0xdb:
            while (q < p) {
                unsigned id = *q++;
                if (id >= 4 || (size_t)(p - q) < 64)
                    return 0;
                for (unsigned i = 0; i < 64; i++) {
                    s->quant[id][i] = *q++;
                    if (!s->quant[id][i])
                        return 0;
                }
            }
            break;
        case 0xc4:
            while (q < p) {
                unsigned id = *q++;
                if ((id >> 4) > 1 || (id & 15u) >= 4)
                    return 0;
                int used = huff_table(&s->tables[id >> 4][id & 15u], q, (size_t)(p - q), id >> 4);
                if (!used)
                    return 0;
                q += used;
            }
            break;
        case 0xc0:
            if (s->w || size != 15 || q[0] != 8 || q[5] != 3)
                return 0;
            s->h = be16(q + 1);
            s->w = be16(q + 3);
            if (!s->w || !s->h || (uint64_t)s->w * s->h > TOKS_IMG_MAX_PIXELS)
                return 0;
            s->scale = q[7] == 0x22 ? 2u : 1u;
            for (unsigned c = 0; c < 3; c++) {
                if (q[6 + 3 * c] != c + 1 || q[7 + 3 * c] != (c ? 0x11u : s->scale * 17u))
                    return 0;
                s->qid[c] = q[8 + 3 * c];
                if (s->qid[c] >= 4)
                    return 0;
            }
            break;
        case 0xda:
            if (!jfif || !s->w || size != 10 || q[0] != 3 || q[7] || q[8] != 63 || q[9])
                return 0;
            for (unsigned c = 0; c < 3; c++) {
                unsigned tag = q[2 + c * 2];
                s->dcid[c] = tag >> 4;
                s->acid[c] = tag & 15u;
                if (q[1 + c * 2] != c + 1 || s->dcid[c] >= 4 || s->acid[c] >= 4 ||
                    !s->tables[0][s->dcid[c]].present || !s->tables[1][s->acid[c]].present ||
                    !s->quant[s->qid[c]][0])
                    return 0;
            }
            /* Dense scans spend most of their time on long Huffman codes and
             * full IDCTs. The bound codec wins on these (e.g. high-quality
             * photos). Exclude metadata before the scan from this estimate. */
            if ((uint64_t)(s->end - p) * 2u > (uint64_t)s->w * s->h)
                return 0;
            /* The codec switches to plain replication for very narrow chroma. */
            if (s->scale == 2 && s->w <= 4)
                return 0;
            /* One entirely unchanged MCU: DC delta zero and immediate EOB in
             * every block. Match its whole prefix before reconstructing it. */
            for (unsigned c = 0; c < 3; c++) {
                unsigned reps = c ? 1u : s->scale * s->scale;
                for (unsigned r = 0; r < reps; r++)
                    for (unsigned kind = 0; kind < 2; kind++) {
                        const jtable *t = &s->tables[kind][kind ? s->acid[c] : s->dcid[c]];
                        unsigned width = 0, code = 0;
                        for (unsigned k = 1; k <= 16; k++)
                            for (unsigned j = 0; j < t->count[k]; j++) {
                                if (t->symbols[t->base[k] + j] == 0) {
                                    width = k;
                                    code = t->first[k] + j;
                                }
                            }
                        if (!width || s->flat_len + width > 32) {
                            s->flat_len = 33;
                            break;
                        }
                        s->flat_len += width;
                        s->flat_code = (s->flat_code << width) | code;
                    }
            }
            s->p = p;
            return 1;
        default:
            if (marker != 0xfe && !(marker >= 0xe1 && marker <= 0xed))
                return 0;
        }
    }
    return 0;
}

/* Unstuff FF 00. A marker remains available to the caller after the last block. */
static inline void refill(jscan *s)
{
    if (s->nbits >= 24)
        return;
    if ((size_t)(s->end - s->p) >= 4) {
        uint32_t word;
        memcpy(&word, s->p, 4);
        uint32_t inv = ~word;
        if (!((inv - 0x01010101u) & ~inv & 0x80808080u)) {
            uint32_t chunk = ((uint32_t)be16(s->p) << 16) | be16(s->p + 2);
            s->bits |= (uint64_t)chunk << (32 - s->nbits);
            s->p += 4;
            s->nbits += 32;
            return;
        }
    }
    while (s->nbits < 24 && s->p < s->end) {
        unsigned b = s->p[0];
        if (b == 255) {
            if ((size_t)(s->end - s->p) < 2 || s->p[1])
                break;
            ++s->p;
        }
        ++s->p;
        s->bits |= (uint64_t)b << (56 - s->nbits);
        s->nbits += 8;
    }
}

static inline unsigned peek(const jscan *s, unsigned n) { return (unsigned)(s->bits >> (64 - n)); }

static inline int symbol(jscan *s, const jtable *t)
{
    refill(s);
    if (s->nbits >= LOOK) {
        unsigned f = t->fast[peek(s, LOOK)];
        if (f) {
            s->bits <<= f >> 8;
            s->nbits -= f >> 8;
            return (int)(f & 255);
        }
    }
    for (unsigned k = s->nbits < LOOK ? 1u : LOOK + 1u; k <= 16 && k <= s->nbits; k++) {
        unsigned i = peek(s, k) - t->first[k];
        if (i < t->count[k]) {
            s->bits <<= k;
            s->nbits -= k;
            return t->symbols[t->base[k] + i];
        }
    }
    return -1;
}

static inline int magnitude(jscan *s, unsigned n, int *v)
{
    if (!n) {
        *v = 0;
        return 1;
    }
    if (s->nbits < n)
        refill(s);
    if (s->nbits < n)
        return 0;
    int x = (int)peek(s, n);
    s->bits <<= n;
    s->nbits -= n;
    *v = x < (1 << (n - 1)) ? x + 1 - (1 << n) : x;
    return 1;
}

static __attribute__((noinline)) int slow_token(jscan *s, const jtable *t, int *val)
{
    int code = symbol(s, t);
    if (code < 0 || (code & 15) > 11 || !magnitude(s, (unsigned)code & 15u, val))
        return -1;
    return code;
}

static inline __attribute__((always_inline)) int token(jscan *s, const jtable *t, int *val)
{
    if (s->nbits < LOOK)
        refill(s);
    unsigned packed = t->combined[peek(s, LOOK)];
    unsigned used = packed >> 24;
    if (used && used <= s->nbits) {
        s->bits <<= used;
        s->nbits -= used;
        *val = ((int16_t)(packed << 4)) >> 4;
        unsigned eob = (packed >> 12) & 15u;
        return (int)(((packed >> 16) & 255u) | (eob <= s->nbits ? eob << 8 : 0u));
    }
    return slow_token(s, t, val);
}

/* Low six bits are the coefficient offset, high bits select the sparse transform. */
enum { VERTICAL = 1, HORIZONTAL = 2, HIGH_ROW = 4, HIGH_COLUMN = 8, OUTSIDE_2X2 = 16 };
#define Z(pos)                                                                                                    \
    ((pos) | (((((pos) / 8 != 0) * VERTICAL) | (((pos) % 8 != 0) * HORIZONTAL) | (((pos) / 8 >= 4) * HIGH_ROW) |  \
               (((pos) % 8 >= 4) * HIGH_COLUMN) | (((pos) / 8 >= 2 || (pos) % 8 >= 2) * OUTSIDE_2X2))             \
              << 6))
static const uint16_t location[64] = {Z(0),  Z(1),  Z(8),  Z(16), Z(9),  Z(2),  Z(3),  Z(10), Z(17), Z(24), Z(32),
                                      Z(25), Z(18), Z(11), Z(4),  Z(5),  Z(12), Z(19), Z(26), Z(33), Z(40), Z(48),
                                      Z(41), Z(34), Z(27), Z(20), Z(13), Z(6),  Z(7),  Z(14), Z(21), Z(28), Z(35),
                                      Z(42), Z(49), Z(56), Z(57), Z(50), Z(43), Z(36), Z(29), Z(22), Z(15), Z(23),
                                      Z(30), Z(37), Z(44), Z(51), Z(58), Z(59), Z(52), Z(45), Z(38), Z(31), Z(39),
                                      Z(46), Z(53), Z(60), Z(61), Z(54), Z(47), Z(55), Z(62), Z(63)};
#undef Z

static inline uint8_t clip(int x) { return (uint8_t)(x < 0 ? 0 : x > 255 ? 255 : x); }

/* The separable integer cosine transform, 13 fractional bits. Round once
 * per pass. The two neighboring basis weights for frequency 2 differ by one
 * because ISLOW rounds the rotation factors before combining them. */
static void axis(const int16_t *v, unsigned stride, int *out, unsigned step, unsigned shift)
{
    int a = v[0], b = v[stride], c = v[2 * stride], d = v[3 * stride];
    int e = v[4 * stride], f = v[5 * stride], g = v[6 * stride], h = v[7 * stride];
    int ev0 = (a + e) * 8192, ev1 = (a - e) * 8192;
    int rot0 = 10703 * c + 4433 * g, rot1 = 4433 * c - 10704 * g;
    int even[4] = {ev0 + rot0, ev1 + rot1, ev1 - rot1, ev0 - rot0};
    int common = (b + d + f + h) * 9633;
    int bd = (h + b) * -7373, df = (f + d) * -20995, dh = (h + d) * -16069, fb = (f + b) * -3196;
    int odd[4] = {12299 * b + bd + fb + common, 25172 * d + df + dh + common, 16819 * f + df + fb + common,
                  2446 * h + bd + dh + common};
    for (unsigned k = 0; k < 4; k++) {
        int bias = 1 << (shift - 1);
        out[k * step] = (even[k] + odd[k] + bias) >> shift;
        out[(7 - k) * step] = (even[k] - odd[k] + bias) >> shift;
    }
}

/* Transpose eight halfword rows with three interleaves; both 1-D passes can
 * then use the same contiguous vector kernel. */
static inline void transpose8(const int16x8_t r[8], int16x8_t t[8])
{
    int16x8x2_t a[4];
    int32x4x2_t b[4];
    for (unsigned i = 0; i < 4; i++)
        a[i] = vtrnq_s16(r[2 * i], r[2 * i + 1]);
    for (unsigned i = 0; i < 2; i++)
        for (unsigned j = 0; j < 2; j++) {
            b[2 * i + j] =
                vtrnq_s32(vreinterpretq_s32_s16(a[2 * i].val[j]), vreinterpretq_s32_s16(a[2 * i + 1].val[j]));
        }
    for (unsigned i = 0; i < 2; i++)
        for (unsigned j = 0; j < 2; j++) {
            int16x8_t lo = vreinterpretq_s16_s32(b[i].val[j]), hi = vreinterpretq_s16_s32(b[2 + i].val[j]);
            t[i + 2 * j] = vcombine_s16(vget_low_s16(lo), vget_low_s16(hi));
            t[i + 2 * j + 4] = vcombine_s16(vget_high_s16(lo), vget_high_s16(hi));
        }
}
static inline void half_axis(const int16x4_t in[8], int16x4_t out[8], unsigned shift, unsigned low)
{
    int32x4_t base = vshll_n_s16(in[0], 13);
    int32x4_t ev0 = base, ev1 = base;
    int32x4_t rot0 = vmull_n_s16(in[2], 10703), rot1 = vmull_n_s16(in[2], 4433);
    if (!low) {
        ev0 = vmlal_n_s16(ev0, in[4], 8192);
        ev1 = vmlsl_n_s16(ev1, in[4], 8192);
        rot0 = vmlal_n_s16(rot0, in[6], 4433);
        rot1 = vmlsl_n_s16(rot1, in[6], 10704);
    }
    int32x4_t even[4] = {vaddq_s32(ev0, rot0), vaddq_s32(ev1, rot1), vsubq_s32(ev1, rot1), vsubq_s32(ev0, rot0)};
    static const int16_t weights[4][4] = {{11363, 9633, 6437, 2260},
                                          {9633, -2259, -11362, -6436},
                                          {6437, -11362, 2261, 9633},
                                          {2260, -6436, 9633, -11363}};
    for (unsigned i = 0; i < 4; i++) {
        int32x4_t odd = vmull_n_s16(in[1], weights[i][0]);
        odd = vmlal_n_s16(odd, in[3], weights[i][1]);
        if (!low) {
            odd = vmlal_n_s16(odd, in[5], weights[i][2]);
            odd = vmlal_n_s16(odd, in[7], weights[i][3]);
        }
        int32x4_t a = vaddq_s32(even[i], odd), b = vsubq_s32(even[i], odd);
        out[i] = shift == 11 ? vqrshrn_n_s32(a, 11) : vmovn_s32(vrshrq_n_s32(a, 18));
        out[7 - i] = shift == 11 ? vqrshrn_n_s32(b, 11) : vmovn_s32(vrshrq_n_s32(b, 18));
    }
}
static inline void packed_axis(int16x8_t in[8], int16x8_t res[8], unsigned shift, unsigned low)
{
    int16x4_t lo[8], hi[8], a[8], b[8];
    for (unsigned i = 0; i < 8; i++) {
        lo[i] = vget_low_s16(in[i]);
        hi[i] = vget_high_s16(in[i]);
    }
    half_axis(lo, a, shift, low);
    half_axis(hi, b, shift, low);
    for (unsigned i = 0; i < 8; i++)
        res[i] = vcombine_s16(a[i], b[i]);
}
static inline int idct(const int16_t *v, uint8_t *dst, size_t pitch, unsigned maxrow, unsigned horizontal,
                       unsigned sum)
{
    int16x8_t col[8], tmp[8];
    for (unsigned i = 0; i < 8; i++)
        col[i] = vld1q_s16(v + 8 * i);
    packed_axis(col, tmp, 11, maxrow < 4);
    transpose8(tmp, col);
    packed_axis(col, tmp, 18, horizontal < 16);
    transpose8(tmp, col);
    if (sum > 1400u) {
        /* Extreme reconstructed values can hit a codec-specific range-limit
         * behavior. Leave that block to the bound codec. */
        int16x8_t magnitude = vabsq_s16(col[0]);
        for (unsigned i = 1; i < 8; i++)
            magnitude = vmaxq_s16(magnitude, vabsq_s16(col[i]));
        if (vmaxvq_s16(magnitude) > 380)
            return 0;
    }
    for (unsigned i = 0; i < 8; i++)
        vst1_u8(dst + i * pitch, vqmovun_s16(vaddq_s16(col[i], vdupq_n_s16(128))));
    return 1;
}

/* A common smooth block has AC only in the first two frequencies of
 * each dimension. Evaluate that submatrix directly with the same two rounds. */
static void idct2(const int16_t *v, uint8_t *dst, size_t pitch)
{
    const int16x8_t freq = {11363, 9633, 6437, 2260, -2260, -6437, -9633, -11363};
    int16_t col[2][8];
    for (unsigned x = 0; x < 2; x++) {
        int32x4_t base = vdupq_n_s32(v[x] * 8192);
        int32x4_t a = vmlal_n_s16(base, vget_low_s16(freq), v[x + 8]);
        int32x4_t b = vmlal_high_n_s16(base, freq, v[x + 8]);
        vst1q_s16(col[x], vcombine_s16(vrshrn_n_s32(a, 11), vrshrn_n_s32(b, 11)));
    }
    for (unsigned y = 0; y < 8; y++) {
        int32x4_t base = vdupq_n_s32(col[0][y] * 8192 + (128 << 18));
        int32x4_t a = vmlal_n_s16(base, vget_low_s16(freq), col[1][y]);
        int32x4_t b = vmlal_high_n_s16(base, freq, col[1][y]);
        int16x8_t px = vcombine_s16(vmovn_s32(vrshrq_n_s32(a, 18)), vmovn_s32(vrshrq_n_s32(b, 18)));
        vst1_u8(dst + y * pitch, vqmovun_s16(px));
    }
}

static int block(jscan *s, unsigned c, uint8_t *dst, size_t pitch, int16_t *flat)
{
    *flat = -1;
    int diff;
    int n = token(s, &s->tables[0][s->dcid[c]], &diff);
    if (n < 0 || n > 11)
        return 0;
    int pred = s->predictor[c] + diff;
    if (pred < -2048 || pred > 2047)
        return 0;
    s->predictor[c] = pred;
    const unsigned *q = s->quant[s->qid[c]];
    int dc = pred * (int)q[0];
    /* Conservatively defer out-of-range blocks to the reference codec. */
    if (dc < -2048 || dc > 2047)
        return 0;
    const jtable *ac = &s->tables[1][s->acid[c]];
    int val;
    int code = token(s, ac, &val);
    if (code == 0) {
        uint8_t value = clip(128 + ((dc + 4) >> 3));
        *flat = value;
        for (unsigned y = 0; y < 8; y++)
            memset(dst + y * pitch, value, 8);
        return 1;
    }
    int16_t v[64] = {0};
    v[0] = (int16_t)dc;
    unsigned flags = 0, sum = (unsigned)abs(dc);
    for (unsigned i = 1; i < 64;) {
        if (code < 0)
            return 0;
        unsigned run = ((unsigned)code >> 4) & 15u, bits = (unsigned)code & 15u;
        if (!bits) {
            if (!run)
                break;
            if (run != 15 || i + 16 > 64)
                return 0;
            i += 16;
        } else {
            i += run;
            if (i >= 64 || bits > 10)
                return 0;
            int deq = val * (int)q[i];
            if (deq < -2048 || deq > 2047)
                return 0;
            sum += (unsigned)abs(deq);
            unsigned entry = location[i++];
            flags |= entry >> 6;
            unsigned pos = entry & 63;
            v[pos] = (int16_t)deq;
        }
        if (i < 64) {
            unsigned eob = (unsigned)code >> 8;
            if (eob) {
                s->nbits -= eob;
                s->bits <<= eob;
                break;
            }
            code = token(s, ac, &val);
        }
    }

    /* Bounds the first pass below 32768 after its 11-bit shift and the
     * second pass inside int32. Quantized DC and AC were bounded above. */
    if (sum > 5600u)
        return 0;
    if (!(flags & OUTSIDE_2X2) && (flags & (VERTICAL | HORIZONTAL)) == (VERTICAL | HORIZONTAL) && sum <= 1400u) {
        idct2(v, dst, pitch);
        return 1;
    }
    /* Only horizontal frequencies: one transform row covers the whole block.
     * Only vertical frequencies: each output row has one constant sample. */
    if (!(flags & VERTICAL)) {
        int row[8];
        uint8_t pixels[8];
        axis(v, 1, row, 1, 16);
        for (unsigned x = 0; x < 8; x++) {
            if (abs(row[x]) > 380)
                return 0;
            pixels[x] = clip(128 + row[x]);
        }
        for (unsigned y = 0; y < 8; y++)
            memcpy(dst + y * pitch, pixels, 8);
        return 1;
    }
    if (!(flags & HORIZONTAL)) {
        int col[8];
        axis(v, 8, col, 1, 11);
        for (unsigned y = 0; y < 8; y++) {
            int sample = (col[y] + 16) >> 5;
            if (abs(sample) > 380)
                return 0;
            memset(dst + y * pitch, clip(128 + sample), 8);
        }
        return 1;
    }
    return idct(v, dst, pitch, (flags & HIGH_ROW) ? 4u : 0u, (flags & HIGH_COLUMN) ? 16u : 0u, sum);
}

static uint8_t *plane(jscan *s, unsigned band, unsigned c)
{
    size_t chroma = s->pitch[1] * 8;
    return s->ring + band % 3 * s->band_bytes + (c ? s->band_bytes - (3u - c) * chroma : 0);
}

static int16_t *tile_tags(jscan *s, unsigned band, unsigned c)
{
    size_t blocks = s->cols * (s->scale * s->scale + 2);
    return s->flat + band % 3 * blocks + (c ? blocks - s->cols * (3 - c) : 0);
}
static int decode_band(jscan *s)
{
    for (unsigned m = 0; m < s->cols; m++) {
        if (s->flat_len <= 32) {
            if (s->nbits < s->flat_len && s->nbits >= 24) {
                if (s->p < s->end && s->p[0] != 255) {
                    s->bits |= (uint64_t)*s->p++ << (56 - s->nbits);
                    s->nbits += 8;
                }
            }
            refill(s);
            if (s->nbits >= s->flat_len && peek(s, s->flat_len) == s->flat_code) {
                s->bits <<= s->flat_len;
                s->nbits -= s->flat_len;
                for (unsigned c = 0; c < 3; c++) {
                    unsigned width = (c ? 1u : s->scale) * 8u;
                    uint8_t *dst = plane(s, s->decoded, c) + m * width;
                    int dc = s->predictor[c] * (int)s->quant[s->qid[c]][0];
                    uint8_t value = clip(128 + ((dc + 4) >> 3));
                    unsigned k = width / 8;
                    int16_t *tags = tile_tags(s, s->decoded, c) + m * k;
                    for (unsigned by = 0; by < k; by++)
                        for (unsigned bx = 0; bx < k; bx++)
                            tags[by * s->cols * k + bx] = value;
                    for (unsigned j = 0; j < width; j++)
                        if (width == 16)
                            memset(dst + j * s->pitch[c], value, 16);
                        else
                            memset(dst + j * s->pitch[c], value, 8);
                }
                continue;
            }
        }
        for (unsigned c = 0; c < 3; c++) {
            unsigned k = c ? 1u : s->scale;
            uint8_t *dst = plane(s, s->decoded, c) + m * k * 8;
            for (unsigned y = 0; y < k; y++)
                for (unsigned x = 0; x < k; x++)
                    if (!block(s, c, dst + y * 8 * s->pitch[c] + x * 8, s->pitch[c],
                               tile_tags(s, s->decoded, c) + y * s->cols * k + m * k + x))
                        return 0;
        }
    }
    ++s->decoded;
    return 1;
}

static inline void rgb(uint8_t *dst, int y, int cb, int cr)
{
    cb -= 128;
    cr -= 128;
    dst[0] = clip(y + ((91881 * cr + 32768) >> 16));
    dst[1] = clip(y + ((-22554 * cb - 46802 * cr + 32768) >> 16));
    dst[2] = clip(y + ((116130 * cb + 32768) >> 16));
    dst[3] = 255;
}

static const uint8_t *component_row(jscan *s, unsigned c, unsigned y)
{
    unsigned rows = c ? 8 : 8 * s->scale;
    return plane(s, y / rows, c) + (y % rows) * s->pitch[c];
}

/* Produce eight RGBX pixels. The rounded R and B corrections fit a halfword.
 * G gets a single rounding after adding both chroma terms. */
static inline uint8x8x4_t color8(uint8x8_t l, uint8x8_t u, uint8x8_t v)
{
    int16x8_t y = vreinterpretq_s16_u16(vmovl_u8(l));
    int16x8_t cb = vreinterpretq_s16_u16(vsubl_u8(u, vdup_n_u8(128)));
    int16x8_t cr = vreinterpretq_s16_u16(vsubl_u8(v, vdup_n_u8(128)));
    int16x8_t r = vaddq_s16(cr, vqrdmulhq_n_s16(cr, 13173));
    int16x8_t b = vaddq_s16(vaddq_s16(cb, cb), vqrdmulhq_n_s16(cb, -7471));
    int32x4_t gl = vmull_n_s16(vget_low_s16(cb), -22554), gh = vmull_high_n_s16(cb, -22554);
    gl = vmlal_n_s16(gl, vget_low_s16(cr), 18734);
    gh = vmlal_high_n_s16(gh, cr, 18734);
    int16x8_t g = vsubq_s16(vcombine_s16(vrshrn_n_s32(gl, 16), vrshrn_n_s32(gh, 16)), cr);
    uint8x8x4_t res = {{vqmovun_s16(vaddq_s16(y, r)), vqmovun_s16(vaddq_s16(y, g)), vqmovun_s16(vaddq_s16(y, b)),
                        vdup_n_u8(255)}};
    return res;
}
static inline uint16x8_t vsum(const uint8_t *p, const uint8_t *a)
{
    return vmlal_u8(vmovl_u8(vld1_u8(a)), vld1_u8(p), vdup_n_u8(3));
}
static inline uint8x8x2_t chroma(const uint8_t *p, const uint8_t *a)
{
    uint16x8_t mid = vmulq_n_u16(vsum(p, a), 3);
    uint8x8_t left = vrshrn_n_u16(vaddq_u16(mid, vsum(p - 1, a - 1)), 4);
    uint8x8_t right = vshrn_n_u16(vaddq_u16(vaddq_u16(mid, vdupq_n_u16(7)), vsum(p + 1, a + 1)), 4);
    return vzip_u8(left, right);
}

static int uniform_plane(jscan *s, unsigned c, unsigned y, unsigned first, unsigned end)
{
    unsigned k = c ? 1u : s->scale;
    const int16_t *row = tile_tags(s, y / (8 * k), c) + (y / 8 % k) * s->cols * k;
    int value = row[first / 8];
    if (value < 0)
        return -1;
    for (unsigned x = first / 8 + 1; x <= (end - 1) / 8; x++)
        if (row[x] != value)
            return -1;
    return value;
}
static int uniform_span(void *user, unsigned first, unsigned n, uint32_t *pixel)
{
    jscan *s = user;
    unsigned end = first + n, y = s->y, scale = s->scale, cy = y / scale;
    int l = uniform_plane(s, 0, y, first, end);
    if (l < 0)
        return 0;
    unsigned lo = first / scale, hi = (end + scale - 1) / scale, adj = cy;
    if (scale == 2) {
        if (lo)
            lo--;
        if (hi < (s->w + 1) / 2)
            hi++;
        if ((y % 2) && cy + 1 < (s->h + 1) / 2)
            adj++;
        if (!(y % 2) && cy)
            adj--;
    }
    int u = uniform_plane(s, 1, cy, lo, hi), v = uniform_plane(s, 2, cy, lo, hi);
    if (u < 0 || v < 0 ||
        (adj != cy && (uniform_plane(s, 1, adj, lo, hi) != u || uniform_plane(s, 2, adj, lo, hi) != v)))
        return 0;
    rgb((uint8_t *)pixel, l, u, v);
    return 1;
}

static inline void store8(uint8_t *dst, uint8x8x4_t pixels, unsigned bpp)
{
    if (bpp == 4)
        vst4_u8(dst, pixels);
    else {
        uint8x8x3_t packed = {{pixels.val[0], pixels.val[1], pixels.val[2]}};
        vst3_u8(dst, packed);
    }
}
static inline void store_pixel(uint8_t *d, int y, int cb, int cr, unsigned bpp)
{
    uint8_t pixel[4];
    rgb(pixel, y, cb, cr);
    if (bpp == 4)
        memcpy(d, pixel, 4);
    else
        memcpy(d, pixel, 3);
}
static inline void emit_pixels(void *user, unsigned first, unsigned n, uint8_t *dst, unsigned bpp)
{
    jscan *s = user;
    unsigned end = first + n, y = s->y, cy = y / s->scale, adjacent = cy;
    if (s->scale == 2) {
        if (y % 2 && cy + 1 < (s->h + 1) / 2)
            adjacent++;
        if (!(y % 2) && cy)
            adjacent--;
    }
    const uint8_t *l = component_row(s, 0, y), *u = component_row(s, 1, cy), *v = component_row(s, 2, cy);
    if (s->scale == 1) {
        unsigned x = first;

        for (; x + 8 <= end; x += 8)
            store8(dst + (x - first) * bpp, color8(vld1_u8(l + x), vld1_u8(u + x), vld1_u8(v + x)), bpp);
        for (; x < end; x++)
            store_pixel(dst + (x - first) * bpp, l[x], u[x], v[x], bpp);
    } else {
        const uint8_t *ua = component_row(s, 1, adjacent), *va = component_row(s, 2, adjacent);
        for (unsigned x = first; x < end; x++) {

            if (x >= 2 && !(x % 2) && x + 16 <= end && x + 18 <= s->w) {
                unsigned a = x / 2;
                uint8x8x2_t us = chroma(u + a, ua + a), vs = chroma(v + a, va + a);
                store8(dst + bpp * (x - first), color8(vld1_u8(l + x), us.val[0], vs.val[0]), bpp);
                store8(dst + bpp * (x - first + 8), color8(vld1_u8(l + x + 8), us.val[1], vs.val[1]), bpp);
                x += 15;
                continue;
            }
            unsigned a = x / 2, b = a;
            if ((x & 1) && a + 1 < (s->w + 1) / 2)
                b++;
            if (!(x & 1) && a)
                b--;
            int bias = (x & 1) ? 7 : 8;
            int cb = (9 * u[a] + 3 * ua[a] + 3 * u[b] + ua[b] + bias) >> 4;
            int cr = (9 * v[a] + 3 * va[a] + 3 * v[b] + va[b] + bias) >> 4;
            store_pixel(dst + (x - first) * bpp, l[x], cb, cr, bpp);
        }
    }
}

static void emit_span(void *user, unsigned start, unsigned count, uint8_t *dst)
{
    emit_pixels(user, start, count, dst, 4);
}
static inline int64_t rows(void *user, uint8_t *dst, uint32_t max_rows, uint32_t *got, unsigned bpp)
{
    jscan *s = user;
    unsigned n = s->h - s->y;
    if (n > max_rows)
        n = max_rows;
    for (unsigned i = 0; i < n; i++, s->y++, dst += bpp * s->out_width) {
        unsigned y = s->y, cy = y / s->scale, adjacent = cy;
        if (s->scale == 2) {
            if (y % 2 && cy + 1 < (s->h + 1) / 2)
                adjacent++;
            if (!(y % 2) && cy)
                adjacent--;
        }
        unsigned need = (cy > adjacent ? cy : adjacent) / 8;
        while (s->decoded <= need)
            if (!decode_band(s))
                return TIMG_STREAM_FALLBACK;
        if (s->filter)
            timg_jpeg_filter_row(s->filter, s, emit_span, uniform_span, dst);
        else
            emit_pixels(s, 0, s->w, dst, bpp);
    }
    *got = n;
    return 0;
}

static int64_t next_rows(void *user, uint8_t *dst, uint32_t max_rows, uint32_t *got)
{
    return rows(user, dst, max_rows, got, 4);
}

static int64_t prepare(jscan *s, const uint8_t *data, size_t len)
{
    if (!header(s, data, len))
        return TIMG_STREAM_FALLBACK;
    unsigned span = 8 * s->scale;
    s->cols = (s->w + span - 1) / span;
    s->pitch[0] = s->cols * span;
    s->pitch[1] = s->pitch[2] = s->cols * 8;
    s->band_bytes = s->pitch[0] * span + 16 * s->pitch[1];
    s->ring = malloc(3 * s->band_bytes);
    s->flat = malloc(3 * s->cols * (s->scale * s->scale + 2) * sizeof(*s->flat));
    s->out_width = s->w;
    return s->ring && s->flat ? 0 : TOKS_IMG_E_NOMEM;
}

static int finished(const jscan *s)
{
    return s->y == s->h && s->nbits < 8 && s->end - s->p >= 2 && be16(s->p) == 0xffd9;
}

static void release(jscan *s)
{
    if (s) {
        timg_jpeg_filter_free(s->filter);
        free(s->ring);
        free(s->flat);
        free(s);
    }
}

int64_t timg_native_jpeg_raw(const uint8_t *data, size_t len, toks_img_raw *raw)
{
    jscan *s = calloc(1, sizeof(*s));
    if (!s)
        return TOKS_IMG_E_NOMEM;
    int64_t rc = prepare(s, data, len);
    uint8_t *pix = NULL;
    if (!rc) {
        pix = malloc((size_t)s->w * s->h * 3);
        uint32_t got = 0;
        rc = pix ? rows(s, pix, s->h, &got, 3) : TOKS_IMG_E_NOMEM;
        if (!rc && !finished(s))
            rc = TIMG_STREAM_FALLBACK;
    }
    if (!rc) {
        raw->w = s->w;
        raw->h = s->h;
        raw->mode = TOKS_IMG_MODE_RGB;
        raw->format = TOKS_IMG_FMT_JPEG;
        raw->pix = pix;
    } else
        free(pix);
    release(s);
    return rc;
}

int64_t timg_native_jpeg_encode(const toks_img_ctx *ctx, const uint8_t *data, size_t len, int kind, void *out,
                                uint64_t cap, toks_img_geo *geo)
{
    if (!out || !ctx->jpeg.ready || ctx->tier != TOKS_IMG_TIER_NEON)
        return TIMG_STREAM_FALLBACK;
    jscan *s = calloc(1, sizeof(*s));
    if (!s)
        return TOKS_IMG_E_NOMEM;
    int64_t rc = prepare(s, data, len);
    if (rc)
        goto done;
    toks_img_geo g;
    rc = toks_img_geometry(ctx, s->w, s->h, &g);
    if (rc)
        goto done;
    uint64_t required = kind == TIMG_OUT_RGB8 ? g.rgb_bytes : g.tensor_elems;
    if (cap < required) {
        if (geo)
            *geo = g;
        rc = TOKS_IMG_E_CAP;
        goto done;
    }
    if (!decode_band(s)) {
        rc = TIMG_STREAM_FALLBACK;
        goto done;
    }
    unsigned first_tags = s->cols * s->scale * s->scale, solid_count = 0;
    for (unsigned i = 0; i < first_tags; i++)
        if (s->flat[i] >= 0)
            solid_count++;
    /* A mostly flat first band amortizes tile probing. Textured images keep the
     * ordinary batched four-row horizontal SIMD path. */
    if (solid_count * 4u >= first_tags * 3u && s->w != g.resized_w &&
        (uint64_t)g.resized_w * s->h <= TOKS_IMG_MAX_PIXELS &&
        (ctx->resample == TOKS_IMG_RESAMPLE_TORCH_U8_BICUBIC_AA ||
         ctx->resample == TOKS_IMG_RESAMPLE_TORCH_U8_BILINEAR_AA)) {
        s->filter = timg_jpeg_filter_make(ctx, s->w, g.resized_w);
        if (s->filter)
            s->out_width = g.resized_w;
    }
    timg_stream_src src = {0};
    src.w = s->out_width;
    src.h = s->h;
    src.mode = TOKS_IMG_MODE_RGB;
    src.is_rgbx = 1;
    src.next_rows = next_rows;
    src.ud = s;
    rc = timg_stream_encode(ctx, &src, &g, kind, out, cap);
    if (rc >= 0 && !finished(s))
        rc = TIMG_STREAM_FALLBACK;
    if (rc >= 0 && geo)
        *geo = g;
done:
    release(s);
    return rc;
}
#endif /* TIMG_JPEG_NATIVE */
