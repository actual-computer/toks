/* SPDX-License-Identifier: Apache-2.0 */
/* Sequential, progressive and lossless JPEG (ITU-T T.81, Annexes D, F, G and H).
 * Scans update coefficients in zigzag order. Quantization is latched on the
 * first scan of each component, since later scans may redefine the table. */
#include "img.h"
#include "jpeg_arith.h"
#include "jpeg_common.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint16_t fast[512];
    uint32_t prefix_value[1024];
} huff_lookup;

typedef struct {
    const uint8_t *definition;
    huff_lookup *lookup;
    unsigned first[17], count[17], base[17], size;
} portable_huff;

typedef struct {
    unsigned id, sx, sy, tq, dc, ac, width, height, bx, by, stride, block_rows;
    unsigned dc_history, pitch;
    int predictor, precision[64];
    uint16_t quant[64];
    int16_t *coeff;
    uint64_t *nonzero;
    uint8_t *pixels;
} portable_component;

typedef struct {
    const uint8_t *pos, *end;
    uint64_t bits;
    unsigned available;
    int error, progressive, padded;
} bit_reader;

typedef struct {
    unsigned w, h, components, max_x, max_y, mcu_cols, mcu_rows, interval;
    int progressive, arithmetic, lossless, jfif, adobe, simd, saw_huffman;
    unsigned sample_bits;
    unsigned lower[16], upper[16], boundary[16];
    timg_jpeg_arith *arith;
    const toks_img_ctx *ctx;
    uint16_t quant[4][64];
    portable_huff tables[2][4];
    portable_component plane[4];
} portable_jpeg;

static unsigned word(const uint8_t *p) { return ((unsigned)p[0] << 8) | p[1]; }
static unsigned ceil_div(unsigned n, unsigned d) { return (n + d - 1u) / d; }

static inline __attribute__((always_inline)) void fill(bit_reader *b, unsigned n)
{
    if (b->end - b->pos >= 4 && b->available <= 32) {
        uint32_t v = ((uint32_t)word(b->pos) << 16) | word(b->pos + 2);
        uint32_t inv = ~v;
        if (!((inv - 0x01010101u) & ~inv & 0x80808080u)) {
            b->pos += 4;
            b->bits = (b->bits << 32) | v;
            b->available += 32;
            return;
        }
    }
    while (b->available < n && b->pos < b->end) {
        unsigned byte = *b->pos;
        if (byte == 255) {
            if (b->end - b->pos < 2 || b->pos[1] != 0)
                break;
            b->pos++;
        }
        b->pos++;
        b->bits = (b->bits << 8) | byte;
        b->available += 8;
    }
}

/* A marker that arrives inside the last coded MCU terminates the scan.
 * Finish that MCU with zero bits; subsequent MCUs keep their prior coefficients. */
static int pad_progressive(bit_reader *b, unsigned count)
{
    if (!b->progressive || b->end - b->pos < 2 || b->pos[0] != 255 || !b->pos[1])
        return 0;
    unsigned missing = count - b->available;
    b->bits <<= missing;
    b->available = count;
    b->padded = 1;
    return 1;
}

static inline __attribute__((always_inline)) unsigned take(bit_reader *b, unsigned n)
{
    if (b->available < n) {
        fill(b, n);
        if (b->available < n && !pad_progressive(b, n)) {
            b->error = 1;
            return 0;
        }
    }
    b->available -= n;
    return (unsigned)(b->bits >> b->available) & ((1u << n) - 1u);
}

static inline __attribute__((always_inline)) int amplitude(bit_reader *b, unsigned n)
{
    unsigned sample = take(b, n);
    return n && sample < (1u << (n - 1)) ? (int)sample + 1 - (1 << n) : (int)sample;
}

static int read_table(portable_huff *t, const uint8_t *p, size_t len, unsigned kind, int compact)
{
    if (len < 16)
        return 0;
    if (!compact && !t->lookup) {
        t->lookup = calloc(1, sizeof *t->lookup);
        if (!t->lookup)
            return -1;
    } else if (t->lookup) {
        memset(t->lookup, 0, sizeof *t->lookup);
    }
    t->size = 0;
    t->definition = p;
    unsigned code = 0;
    for (unsigned k = 1; k <= 16; k++) {
        unsigned num = p[k - 1];
        if (t->size + num > 256 || 16 + t->size + num > len || code + num >= (1u << k))
            return 0;
        t->first[k] = code;
        t->base[k] = t->size;
        t->count[k] = num;
        if (!t->lookup) {
            t->size += num;
            code = (code + num) << 1;
            continue;
        }
        for (unsigned i = 0; i < num; i++) {
            uint8_t v = p[16 + t->size++];
            if (k <= 9)
                for (unsigned j = 0; j < (1u << (9 - k)); j++)
                    t->lookup->fast[((code + i) << (9 - k)) + j] = (uint16_t)(k * 256 + v);
            unsigned category = v & 15u;
            unsigned run = v >> 4;
            unsigned extra = category ? category : run < 15 ? run : 0;
            if (kind && category <= 10 && k + extra <= 10) {
                unsigned tail = 10 - k;
                for (unsigned j = 0; j < (1u << tail); j++) {
                    int value = (int)(j >> (tail - extra));
                    if (category && value < (1 << (category - 1)))
                        value -= (1 << category) - 1;
                    if (!category && run < 15)
                        value += 1 << run;
                    t->lookup->prefix_value[((code + i) << tail) + j] =
                        ((k + extra) << 24) | ((unsigned)v << 16) | (uint16_t)value;
                }
            }
        }
        code = (code + num) << 1;
    }
    return (int)t->size + 16;
}

static unsigned long_symbol(bit_reader *reader, const portable_huff *table)
{
    if (reader->available < 16)
        fill(reader, 16);
    unsigned available = reader->available;

    unsigned width = available < 16 ? available : 16;
    unsigned prefix = (unsigned)(reader->bits >> (available - width)) & ((1u << width) - 1);
    unsigned first = table->lookup && width >= 9 && !reader->padded ? 10 : 1;
    for (unsigned k = first; k <= width; k++) {
        unsigned offset = (prefix >> (width - k)) - table->first[k];
        if (offset < table->count[k]) {
            reader->available -= k;
            return table->definition[16 + table->base[k] + offset];
        }
    }
    if (available < 16 && pad_progressive(reader, 16))
        return long_symbol(reader, table);
    reader->error = 1;
    return 0;
}

static inline __attribute__((always_inline)) unsigned huff(bit_reader *b, const portable_huff *t)
{
    if (b->available < 9)
        fill(b, 9);
    if (t->lookup && b->available >= 9) {
        unsigned entry = t->lookup->fast[(b->bits >> (b->available - 9)) & 511u];
        if (entry) {
            b->available -= entry >> 8;
            return entry & 255u;
        }
    }
    return long_symbol(b, t);
}

static int read_frame(portable_jpeg *j, const uint8_t *p, size_t len)
{
    if (j->components || len < 6 || (j->lossless ? p[0] < 2 || p[0] > 8 : p[0] != 8))
        return TOKS_IMG_E_UNSUPPORTED;
    unsigned nc = p[5];
    if (nc != 1 && nc != 3 && nc != 4)
        return TOKS_IMG_E_UNSUPPORTED;
    if (len != 6 + nc * 3u)
        return TOKS_IMG_E_FORMAT;
    j->h = word(p + 1);
    j->w = word(p + 3);
    if (!j->h || !j->w)
        return TOKS_IMG_E_FORMAT;
    if ((uint64_t)j->w * j->h > TOKS_IMG_MAX_PIXELS)
        return TOKS_IMG_E_LIMIT;
    j->components = nc;
    j->sample_bits = p[0];
    for (unsigned c = 0; c < nc; c++) {
        portable_component *s = &j->plane[c];
        s->id = p[6 + 3 * c];
        s->sx = p[7 + 3 * c] >> 4;
        s->sy = p[7 + 3 * c] & 15u;
        s->tq = p[8 + 3 * c];
        if (!s->sx || s->sx > 4 || !s->sy || s->sy > 4 || s->tq >= 4)
            return TOKS_IMG_E_FORMAT;
        for (unsigned k = 0; k < c; k++)
            if (j->plane[k].id == s->id)
                return TOKS_IMG_E_FORMAT;
        for (unsigned k = 0; k < 64; k++)
            s->precision[k] = -1;
        if (s->sx > j->max_x)
            j->max_x = s->sx;
        if (s->sy > j->max_y)
            j->max_y = s->sy;
    }
    unsigned unit = j->lossless ? 1 : 8;
    j->mcu_cols = ceil_div(j->w, unit * j->max_x);
    j->mcu_rows = ceil_div(j->h, unit * j->max_y);
    for (unsigned c = 0; c < nc; c++) {
        portable_component *s = &j->plane[c];
        s->width = ceil_div(j->w * s->sx, j->max_x);
        s->height = ceil_div(j->h * s->sy, j->max_y);
        s->bx = ceil_div(s->width, unit);
        s->by = ceil_div(s->height, unit);
        s->stride = j->mcu_cols * s->sx;
        s->block_rows = j->mcu_rows * s->sy;
        s->pitch = s->stride * unit;
    }
    return 0;
}

typedef struct {
    unsigned start, end, high, low, eobs;
} scan_band;

/* Refinement scans code one correction bit for each previously nonzero
 * coefficient. Keep their zigzag positions across scans so EOB runs do
 * not revisit every zero in every block. */
static void refine_known(bit_reader *reader, int16_t *coeff, uint64_t known, int bit)
{
    while (known) {
        unsigned count = (unsigned)__builtin_popcountll(known);
        unsigned all = count;
        if (count > 24)
            count = 24;
        unsigned corrections = take(reader, count);
        if (!corrections && count == all)
            return;
        for (unsigned i = count; i; i--) {
            unsigned k = (unsigned)__builtin_ctzll(known);
            known &= known - 1;
            int delta = coeff[k] < 0 ? -bit : bit;
            coeff[k] = (int16_t)(coeff[k] + (((corrections >> (i - 1)) & 1u) ? delta : 0));
        }
    }
}

static int refine_ac(bit_reader *reader, const portable_huff *table, scan_band *scan, int16_t *coeff, uint64_t *nonzero)
{
    uint64_t band = (UINT64_MAX << scan->start) & (UINT64_MAX >> (63 - scan->end));
    uint64_t known = *nonzero & band, zeros = band & ~known;
    uint64_t newly_set = 0;
    int bit = 1 << scan->low;
    while (band && !reader->error) {
        if (scan->eobs) {
            refine_known(reader, coeff, known, bit);
            scan->eobs--;
            break;
        }
        if (reader->available < 10)
            fill(reader, 10);
        unsigned entry =
            table->lookup && reader->available >= 10 ? table->lookup->prefix_value[(reader->bits >> (reader->available - 10)) & 1023u] : 0;
        unsigned symbol;
        int extra;
        if (entry) {
            reader->available -= entry >> 24;
            symbol = (entry >> 16) & 255u;
            extra = (int16_t)entry;
        } else {
            symbol = huff(reader, table);
            unsigned size = symbol & 15u, run = symbol >> 4;
            if (size > 1)
                return 0;
            extra = size ? (take(reader, 1) ? 1 : -1) : run < 15 ? (int)((1u << run) + take(reader, run)) : 0;
        }
        unsigned run = symbol >> 4, size = symbol & 15u;
        if (!size && run != 15) {
            scan->eobs = (unsigned)extra;
            continue;
        }
        if (size > 1)
            return 0;
        int value = extra * bit;
        /* A run of adjacent zeros can be skipped with one shift. */
        uint64_t first_zero = zeros & -zeros;
        uint64_t consecutive = first_zero << run;
        if (consecutive && ((consecutive - first_zero) & ~zeros) == 0)
            zeros &= -consecutive;
        else
            for (unsigned i = 0; i < run; i++)
                zeros &= zeros - 1;
        if (!zeros) {
            refine_known(reader, coeff, known, bit);
            /* A refinement past the band reaches the following zigzag slot.
             * Clamp the final slot to the end of the 8x8 block. */
            if (size) {
                unsigned k = scan->end < 63 ? scan->end + 1u : 63u;
                coeff[k] = (int16_t)value;
                newly_set |= UINT64_C(1) << k;
            }
            break;
        }
        uint64_t target = zeros & (0 - zeros);
        refine_known(reader, coeff, known & (target - 1), bit);
        if (size) {
            coeff[__builtin_ctzll(target)] = (int16_t)value;
            newly_set |= target;
        }
        zeros &= zeros - 1;
        band &= ~(target | (target - 1));
        known &= band;
    }
    *nonzero |= newly_set;
    return !reader->error;
}

static inline int first_ac(bit_reader *reader, const portable_huff *table, scan_band *scan, int16_t *coeff,
                           uint64_t *nonzero)
{
    uint64_t mask = 0;
    unsigned k = scan->start;
    int step = 1 << scan->low;
    while (k <= scan->end && !reader->error) {
        if (reader->available < 10)
            fill(reader, 10);
        unsigned entry =
            table->lookup && reader->available >= 10 ? table->lookup->prefix_value[(reader->bits >> (reader->available - 10)) & 1023u] : 0;
        int value;
        if (entry) {
            reader->available -= entry >> 24;
            unsigned symbol = (entry >> 16) & 255u;
            if (!(symbol & 15u)) {
                if (symbol != 240) {
                    scan->eobs = (uint16_t)entry - 1u;
                    break;
                }
                k += 16;
                if (k > scan->end + 1)
                    return 0;
                continue;
            }
            k += symbol >> 4;
            value = (int16_t)entry;
        } else {
            unsigned code = huff(reader, table), run = code >> 4, size = code & 15u;
            if (!size) {
                if (run != 15) {
                    scan->eobs = (1u << run) - 1u + take(reader, run);
                    break;
                }
                k += 16;
                if (k > scan->end + 1)
                    return 0;
                continue;
            }
            if (size > 10)
                return 0;
            k += run;
            value = amplitude(reader, size);
        }
        value *= step;
        if (k > scan->end || value < INT16_MIN || value > INT16_MAX)
            return 0;
        coeff[k] = (int16_t)value;
        mask |= UINT64_C(1) << k++;
    }
    *nonzero |= mask;
    return !reader->error;
}

/* Progressive AC scans always cover a single component. Walk one block row
 * at a time, splitting it at restart markers. An initial EOB run can skip
 * whole blocks without touching their coefficients. */
static int read_ac_scan(portable_component *plane, const portable_huff *table, scan_band *scan, bit_reader *input,
                        unsigned interval)
{
    /* Keep the bit reservoir local across the scan, disjoint from coefficient writes. */
    bit_reader state = *input;
    bit_reader *reader = &state;
    unsigned remaining = interval, restart = 0;
    for (unsigned y = 0; y < plane->by; y++) {
        unsigned x = 0;
        while (x < plane->bx) {
            if (interval && !remaining) {
                const uint8_t *p = reader->pos;
                while (reader->end - p > 2 && p[0] == 255 && p[1] == 255)
                    p++;
                if (reader->end - p < 2 || word(p) != 0xffd0u + restart || scan->eobs)
                    return 0;
                reader->pos = p + 2;
                reader->available = 0;
                reader->padded = 0;
                restart = (restart + 1u) & 7u;
                remaining = interval;
            }
            unsigned n = plane->bx - x;
            if (interval && n > remaining)
                n = remaining;
            size_t pos = (size_t)y * plane->stride + x;
            int16_t *v = plane->coeff + pos * 64;
            uint64_t *mask = plane->nonzero + pos;
            if (scan->high) {
                for (unsigned i = 0; i < n; i++)
                    if (!reader->padded && !refine_ac(reader, table, scan, v + 64 * i, mask + i))
                        return 0;
            } else {
                for (unsigned i = 0; i < n;) {
                    if (scan->eobs) {
                        unsigned skip = scan->eobs < n - i ? scan->eobs : n - i;
                        scan->eobs -= skip;
                        i += skip;
                    } else {
                        if (!reader->padded && !first_ac(reader, table, scan, v + 64 * i, mask + i))
                            return 0;
                        i++;
                    }
                }
            }
            if (interval)
                remaining -= n;
            x += n;
        }
    }
    *input = state;
    return !reader->error && (!scan->eobs || reader->padded);
}

/* Read a sequential AC symbol and its signed amplitude together. */
static inline __attribute__((always_inline)) int sequential_ac(bit_reader *b, const portable_huff *table, unsigned *code, int *value)
{
    if (b->available < 10)
        fill(b, 10);
    unsigned entry = table->lookup && b->available >= 10 ? table->lookup->prefix_value[(b->bits >> (b->available - 10)) & 1023u] : 0;
    if (entry) {
        b->available -= entry >> 24;
        *code = (entry >> 16) & 255u;
        *value = (int16_t)entry;
    } else {
        *code = huff(b, table);
        unsigned category = *code & 15u;
        if (category > 10)
            return 0;
        *value = amplitude(b, category);
    }
    return !b->error;
}

static int decode_coefficients(portable_jpeg *j, bit_reader *b, portable_component *c, scan_band *s, int16_t *v)
{
    int bit = 1 << s->low;
    unsigned k = s->start;
    if (!k) {
        if (s->high) {
            if (take(b, 1))
                v[0] = (int16_t)(v[0] | bit);
        } else {
            unsigned n = huff(b, &j->tables[0][c->dc]);
            if (n > 11)
                return 0;
            int pred = c->predictor + amplitude(b, n);
            if (pred < -(32768 >> s->low) || pred > (32767 >> s->low))
                return 0;
            c->predictor = pred;
            v[0] = (int16_t)(pred * bit);
        }
        k++;
    }
    while (k <= s->end && !b->error) {
        unsigned code;
        int value;
        if (!sequential_ac(b, &j->tables[1][c->ac], &code, &value))
            return 0;
        if (!code)
            break;
        if (!(code & 15u) && code != 240)
            return 0;
        k += code >> 4;
        if (k > 63)
            return 0;
        v[k++] = (int16_t)value;
    }
    return !b->error;
}

static portable_component *component_by_id(portable_jpeg *j, unsigned id)
{
    for (unsigned c = 0; c < j->components; c++)
        if (j->plane[c].id == id)
            return &j->plane[c];
    return NULL;
}

/* DC tables do not otherwise use prefix_value. Build a single lookup for
 * the Huffman category and the following signed prediction difference. */
#if defined(TIMG_ARCH_X86_64)
static void prepare_lossless_prefix(portable_huff *table)
{
    if (!table->lookup)
        return;
    for (unsigned i = 0; i < 1024; i++) {
        unsigned entry = table->lookup->fast[i >> 1], bits = entry >> 8, width = entry & 255u;
        if (!bits || bits + width > 10)
            continue;
        unsigned value = (i >> (10 - bits - width)) & ((1u << width) - 1u);
        int diff = width && value < (1u << (width - 1)) ? (int)value + 1 - (1 << width) : (int)value;
        table->lookup->prefix_value[i] = ((bits + width) << 24) | (uint16_t)diff;
    }
}

#endif

static inline int lossless_diff(bit_reader *reader, const portable_huff *table)
{
#if defined(TIMG_ARCH_X86_64)
    if (reader->available < 10)
        fill(reader, 10);
    if (table->lookup && reader->available >= 10) {
        unsigned entry = table->lookup->prefix_value[(reader->bits >> (reader->available - 10)) & 1023u];
        if (entry) {
            reader->available -= entry >> 24;
            return (int16_t)entry;
        }
    }
#endif
    unsigned width = huff(reader, table);
    if (width > 16) {
        reader->error = 1;
        return 0;
    }
    return width == 16 ? 32768 : amplitude(reader, width);
}

/* Differences fit modulo 256 because the supported precision is at most
 * eight bits. Reconstruct each plane in scanline order, selecting the
 * predictor once per row. The first sample after a restart has no top. */
static void restore_lossless_row(uint8_t *row, size_t pitch, unsigned cols, unsigned mask,
                                 unsigned predictor, int first)
{
    const uint8_t *top = first ? NULL : row - pitch;
    row[0] = (uint8_t)((row[0] + (first ? (mask + 1) / 2 : top[0])) & mask);
    if (first)
        predictor = 1;
#define RESTORE_ROW(estimate) do {                                                              \
        for (unsigned x = 1; x < cols; x++)                                                     \
            row[x] = (uint8_t)((unsigned)(row[x] + (estimate)) & mask);                         \
    } while (0)
    switch (predictor) {
    case 1: RESTORE_ROW(row[x - 1]); break;
    case 2: RESTORE_ROW(top[x]); break;
    case 3: RESTORE_ROW(top[x - 1]); break;
    case 4: RESTORE_ROW(row[x - 1] + top[x] - top[x - 1]); break;
    case 5: RESTORE_ROW(row[x - 1] + ((top[x] - top[x - 1]) >> 1)); break;
    case 6: RESTORE_ROW(top[x] + ((row[x - 1] - top[x - 1]) >> 1)); break;
    case 7: RESTORE_ROW((row[x - 1] + top[x]) >> 1); break;
    }
#undef RESTORE_ROW
}

/* An equal-width canonical table with symbol i == i stores the difference
 * category directly in the prefix. A four-bit prefix can address categories
 * 0 through 15, which excludes the special lossless category 16. */
static unsigned fixed_category_width(const portable_huff *t)
{
    for (unsigned width = 1; width <= 4; width++) {
        if (!t->size || t->count[width] != t->size)
            continue;
        for (unsigned i = 0; i < t->size; i++)
            if (t->definition[16 + i] != i)
                return 0;
        return width;
    }
    return 0;
}

static inline unsigned fixed_value(uint64_t *head, unsigned width, unsigned *used, unsigned *largest)
{
    unsigned category = (unsigned)(*head >> (64 - width));
    unsigned bits = width + category;
    unsigned mask = (1u << category) - 1u;
    unsigned value = (unsigned)(*head >> (64 - bits)) & mask;
    if (category > *largest)
        *largest = category;
    *used += bits;
    *head <<= bits;
    return value - (value < ((mask + 1u) >> 1) ? mask : 0u);
}

/* Three samples fit in one reservoir, including three maximal four-bit
 * prefixes. At a restart or the end of a row the bounded reader handles
 * the final short group and validates each individual category. */
static inline int fixed_samples(bit_reader *reader, unsigned width, unsigned count, uint8_t *a, uint8_t *b, uint8_t *c)
{
    unsigned need = 3 * (width + count - 1u);
    if (reader->available < need)
        fill(reader, need);
    if (reader->available >= need) {
        uint64_t head = reader->bits << (64 - reader->available);
        unsigned used = 0, largest = 0;
        *a = (uint8_t)fixed_value(&head, width, &used, &largest);
        *b = (uint8_t)fixed_value(&head, width, &used, &largest);
        *c = (uint8_t)fixed_value(&head, width, &used, &largest);
        if (largest >= count)
            return 0;
        reader->available -= used;
        return 1;
    }
    uint8_t *out[3] = {a, b, c};
    for (unsigned i = 0; i < 3; i++) {
        unsigned n = take(reader, width);
        if (n >= count)
            return 0;
        *out[i] = (uint8_t)amplitude(reader, n);
    }
    return !reader->error;
}

static int read_fixed_row(bit_reader *reader, uint8_t *const *row, unsigned cols, unsigned planes, unsigned width,
                          unsigned count)
{
    if (planes == 3) {
        for (unsigned x = 0; x < cols; x++)
            if (!fixed_samples(reader, width, count, row[0] + x, row[1] + x, row[2] + x))
                return 0;
    } else {
        unsigned x = 0;
        for (; x + 3 <= cols; x += 3)
            if (!fixed_samples(reader, width, count, row[0] + x, row[0] + x + 1, row[0] + x + 2))
                return 0;
        for (; x < cols; x++) {
            unsigned n = take(reader, width);
            if (n >= count)
                return 0;
            row[0][x] = (uint8_t)amplitude(reader, n);
        }
    }
    return !reader->error;
}

/* Annex H codes one prediction difference per sample. Keep transformed
 * samples in the planes so subsequent predictions need no point shift. */
static int read_lossless_scan(portable_jpeg *j, const uint8_t *p, size_t len, const uint8_t **next, const uint8_t *end)
{
    if (!len)
        return TOKS_IMG_E_FORMAT;
    unsigned n = p[0];
    if (!n || n > j->components || len != 2 * n + 4)
        return TOKS_IMG_E_FORMAT;
    unsigned predictor = p[len - 3], shift = p[len - 1];
    if (!predictor || predictor > 7 || p[len - 2] || shift >= j->sample_bits)
        return TOKS_IMG_E_FORMAT;
    portable_component *scan[4];
    int unit = 1;
    for (unsigned i = 0; i < n; i++) {
        portable_component *c = scan[i] = component_by_id(j, p[2 * i + 1]);
        unsigned tables = p[2 * i + 2], dc = tables >> 4;
        if (!c || c->pixels || (tables & 15u) || dc >= 4 || !j->tables[0][dc].size)
            return TOKS_IMG_E_FORMAT;
        c->pixels = malloc((size_t)c->pitch * c->block_rows);
        if (!c->pixels)
            return TOKS_IMG_E_NOMEM;
        if (n > 1 && (c->sx != 1 || c->sy != 1))
            unit = 0;
        c->dc = dc;
        c->precision[0] = (int)shift;
    }
    unsigned category_width = unit && (n == 1 || n == 3) ? fixed_category_width(&j->tables[0][scan[0]->dc]) : 0;
    for (unsigned i = 1; i < n; i++)
        if (scan[i]->dc != scan[0]->dc)
            category_width = 0;
#if defined(TIMG_ARCH_X86_64)
    if (unit && !category_width) {
        unsigned prepared = 0;
        for (unsigned i = 0; i < n; i++) {
            unsigned dc = scan[i]->dc;
            if (!(prepared & (1u << dc)))
                prepare_lossless_prefix(&j->tables[0][dc]);
            prepared |= 1u << dc;
        }
    }
#else
    /* Other tables favor reconstruction in place on ARM. */
    unit = category_width != 0;
#endif
    unsigned cols = n == 1 ? scan[0]->width : j->mcu_cols, rows = n == 1 ? scan[0]->height : j->mcu_rows;
    if (j->interval && j->interval % cols)
        return TOKS_IMG_E_FORMAT;
    unsigned stripe = j->interval ? j->interval / cols : rows;
    bit_reader reader = {.pos = *next, .end = end};
    unsigned restart = 0, mask = (1u << (j->sample_bits - shift)) - 1u;
    for (unsigned y = 0; y < rows; y++) {
        int first_row = y % stripe == 0;
        if (y && first_row) {
            while (end - reader.pos > 2 && reader.pos[0] == 255 && reader.pos[1] == 255)
                reader.pos++;
            if (end - reader.pos < 2 || word(reader.pos) != 0xffd0u + restart)
                return TOKS_IMG_E_FORMAT;
            reader.pos += 2;
            reader.available = 0;
            restart = (restart + 1) & 7u;
        }
        if (unit) {
            uint8_t *row[4];
            const portable_huff *table[4];
            for (unsigned i = 0; i < n; i++) {
                row[i] = scan[i]->pixels + (size_t)y * scan[i]->pitch;
                table[i] = &j->tables[0][scan[i]->dc];
            }
            if (category_width) {
                if (!read_fixed_row(&reader, row, cols, n, category_width, table[0]->size))
                    return TOKS_IMG_E_FORMAT;
            } else {
                for (unsigned x = 0; x < cols; x++)
                    for (unsigned i = 0; i < n; i++)
                        row[i][x] = (uint8_t)lossless_diff(&reader, table[i]);
            }
            if (reader.error)
                return TOKS_IMG_E_FORMAT;
            for (unsigned i = 0; i < n; i++)
                restore_lossless_row(row[i], scan[i]->pitch, cols, mask, predictor, first_row);
            continue;
        }
        for (unsigned x = 0; x < cols; x++)
            for (unsigned i = 0; i < n; i++) {
                portable_component *c = scan[i];
                unsigned nx = n == 1 ? 1 : c->sx, ny = n == 1 ? 1 : c->sy;
                for (unsigned dy = 0; dy < ny; dy++)
                    for (unsigned dx = 0; dx < nx; dx++) {
                        unsigned col = x * nx + dx;
                        uint8_t *dst = c->pixels + (size_t)(y * ny + dy) * c->pitch + col;
                        int estimate;
                        if (first_row && !dy)
                            estimate = col ? dst[-1] : (int)((mask + 1u) / 2);
                        else {
                            const uint8_t *above = dst - c->pitch;
                            if (!col)
                                estimate = above[0];
                            else {
                                int left = dst[-1], top = above[0], diagonal = above[-1];
                                switch (predictor) {
                                case 1:
                                    estimate = left;
                                    break;
                                case 2:
                                    estimate = top;
                                    break;
                                case 3:
                                    estimate = diagonal;
                                    break;
                                case 4:
                                    estimate = left + top - diagonal;
                                    break;
                                case 5:
                                    estimate = left + ((top - diagonal) >> 1);
                                    break;
                                case 6:
                                    estimate = top + ((left - diagonal) >> 1);
                                    break;
                                default:
                                    estimate = (left + top) >> 1;
                                    break;
                                }
                            }
                        }
                        int diff = lossless_diff(&reader, &j->tables[0][c->dc]);
                        if (reader.error)
                            return TOKS_IMG_E_FORMAT;
                        *dst = (uint8_t)((unsigned)(estimate + diff) & mask);
                    }
            }
    }
    if (reader.available >= 8)
        return TOKS_IMG_E_FORMAT;
    if (shift)
        for (unsigned i = 0; i < n; i++) {
            portable_component *c = scan[i];
            for (unsigned y = 0; y < c->height; y++) {
                uint8_t *row = c->pixels + (size_t)y * c->pitch;
                for (unsigned x = 0; x < c->width; x++)
                    row[x] = (uint8_t)((unsigned)row[x] << shift);
            }
        }
    *next = reader.pos;
    return 0;
}

static int read_scalar_block(portable_jpeg *, portable_component *, bit_reader *, uint8_t *);
static void draw_block(const portable_jpeg *, const portable_component *, const int16_t *, uint8_t *);

static int read_scan(portable_jpeg *j, const uint8_t *p, size_t len, const uint8_t **next, const uint8_t *end)
{
    if (!len || !j->components)
        return TOKS_IMG_E_FORMAT;
    unsigned nc = p[0];
    if (!nc || nc > j->components || len != nc * 2u + 4u)
        return TOKS_IMG_E_FORMAT;
    scan_band s = {p[len - 3], p[len - 2], p[len - 1] >> 4, p[len - 1] & 15u, 0};
    if (s.end > 63 || s.start > s.end || s.low > 13 ||
        (j->progressive ? ((!s.start && s.end) || (s.start && nc != 1) || (s.high && s.high != s.low + 1))
                        : (s.start || s.end != 63 || s.low || s.high)))
        return TOKS_IMG_E_FORMAT;
    /* Abbreviated Motion JPEG frames can omit all four Annex K tables. */
    if (!j->progressive && !j->arithmetic && !j->saw_huffman) {
        j->saw_huffman = 1;
        for (unsigned kind = 0; kind < 2; kind++)
            for (unsigned id = 0; id < 2; id++) {
                const huff_definition *def = &standard_definitions[kind][id];
                if (read_table(&j->tables[kind][id], def->data, def->size, kind, j->simd) < 0)
                    return TOKS_IMG_E_NOMEM;
            }
    }
    portable_component *scan[4];
    for (unsigned i = 0; i < nc; i++) {
        portable_component *v = scan[i] = component_by_id(j, p[1 + 2 * i]);
        if (!v)
            return TOKS_IMG_E_FORMAT;
        for (unsigned k = 0; k < i; k++)
            if (scan[k] == v)
                return TOKS_IMG_E_FORMAT;
        v->dc = p[2 + 2 * i] >> 4;
        v->ac = p[2 + 2 * i] & 15u;
        if (!j->arithmetic && (v->dc >= 4 || v->ac >= 4 || (!s.start && !s.high && !j->tables[0][v->dc].size) ||
                               (s.end && !j->tables[1][v->ac].size)))
            return TOKS_IMG_E_FORMAT;
        if (!v->coeff) {
            if (!j->quant[v->tq][0])
                return TOKS_IMG_E_FORMAT;
            memcpy(v->quant, j->quant[v->tq], sizeof v->quant);
        }
        for (unsigned k = s.start; k <= s.end; k++) {
            if (v->precision[k] != (s.high ? (int)s.high : -1) && !(s.high && v->precision[k] < 0))
                return TOKS_IMG_E_FORMAT;
            v->precision[k] = (int)s.low;
        }
        v->predictor = 0;
        v->dc_history = 0;
    }
    bit_reader bits = {.pos = *next, .end = end, .progressive = j->progressive};
    if (j->arithmetic)
        timg_jpeg_arith_init(j->arith, *next, end);
    unsigned cols = nc == 1 ? scan[0]->bx : j->mcu_cols;
    unsigned rows = nc == 1 ? scan[0]->by : j->mcu_rows;
    if (!j->progressive) {
        for (unsigned i = 0; i < nc; i++) {
            portable_component *c = scan[i];
            if (c->pitch > SIZE_MAX / (8u * c->block_rows))
                return TOKS_IMG_E_LIMIT;
            c->pixels = malloc((size_t)c->pitch * 8 * c->block_rows);
            if (!c->pixels)
                return TOKS_IMG_E_NOMEM;
        }
    }
#if defined(TIMG_JPEG_NATIVE)
    if (j->simd && !j->arithmetic && !j->progressive) {
        timg_jpeg_scan_plane planes[4];
        for (unsigned i = 0; i < nc; i++) {
            portable_component *v = scan[i];
            size_t pitch = v->stride * 8u;
            portable_huff *dc = &j->tables[0][v->dc], *ac = &j->tables[1][v->ac];
            planes[i] = (timg_jpeg_scan_plane){
                nc == 1 ? 1 : v->sx, nc == 1 ? 1 : v->sy, v->dc,          v->ac,         pitch, v->pixels, v->quant,
                dc->definition,      ac->definition,      dc->size + 16u, ac->size + 16u};
        }
        if (j->ctx->jpeg_ops->decode_planes(next, end, cols, rows, j->interval, nc, planes))
            return 0;
    }
#endif
    /* Most sequential scans finish above using the shared standard
     * codebooks. Build portable lookups only if this scan will use them. */
    if (j->simd && !j->progressive && !j->arithmetic && (uint64_t)j->w * j->h > 256) {
        for (unsigned i = 0; i < nc; i++) {
            for (unsigned kind = 0; kind < 2; kind++) {
                portable_huff *t = &j->tables[kind][kind ? scan[i]->ac : scan[i]->dc];
                if (!t->lookup && read_table(t, t->definition, t->size + 16u, kind, 0) < 0)
                    return TOKS_IMG_E_NOMEM;
            }
        }
    }
    for (unsigned i = 0; i < nc; i++) {
        portable_component *v = scan[i];
        if (j->progressive && !v->coeff) {
            size_t blocks = (size_t)v->stride * v->block_rows;
            if (blocks > SIZE_MAX / (64 * sizeof(int16_t)))
                return TOKS_IMG_E_LIMIT;
            v->coeff = calloc(blocks, 64 * sizeof(int16_t));
            if (!v->coeff)
                return TOKS_IMG_E_NOMEM;
            if (!j->arithmetic) {
                v->nonzero = calloc(blocks, sizeof *v->nonzero);
                if (!v->nonzero)
                    return TOKS_IMG_E_NOMEM;
            }
        }
    }
    if (!j->arithmetic && s.start) {
        if (!read_ac_scan(scan[0], &j->tables[1][scan[0]->ac], &s, &bits, j->interval))
            return TOKS_IMG_E_FORMAT;
        *next = bits.pos;
        return 0;
    }
    unsigned remaining = j->interval, restart = 0;
    for (unsigned y = 0; y < rows; y++)
        for (unsigned x = 0; x < cols; x++) {
            if (j->interval && !remaining) {
                if (j->arithmetic)
                    bits.pos = j->arith->pos;
                bits.pos = jpeg_entropy_marker(bits.pos, end);
                if (end - bits.pos < 2 || word(bits.pos) != 0xffd0u + restart || s.eobs)
                    return TOKS_IMG_E_FORMAT;
                bits.pos += 2;
                bits.available = 0;
                remaining = j->interval;
                restart = (restart + 1u) & 7u;
                if (j->arithmetic)
                    timg_jpeg_arith_init(j->arith, bits.pos, end);
                for (unsigned i = 0; i < nc; i++) {
                    scan[i]->predictor = 0;
                    scan[i]->dc_history = 0;
                }
            }
            if (j->interval)
                remaining--;
            for (unsigned i = 0; i < nc; i++) {
                portable_component *c = scan[i];
                unsigned nx = nc == 1 ? 1 : c->sx, ny = nc == 1 ? 1 : c->sy;
                for (unsigned dy = 0; dy < ny; dy++)
                    for (unsigned dx = 0; dx < nx; dx++) {
                        size_t pos = (size_t)(y * ny + dy) * c->stride + x * nx + dx;
                        if (!j->simd && !j->arithmetic && !j->progressive) {
                            uint8_t *dst = c->pixels + (size_t)(y * ny + dy) * 8 * c->pitch + (x * nx + dx) * 8;
                            if (!read_scalar_block(j, c, &bits, dst))
                                return TOKS_IMG_E_FORMAT;
                            continue;
                        }
                        int16_t scratch[64], *block;
                        if (j->progressive)
                            block = c->coeff + pos * 64;
                        else {
                            memset(scratch, 0, sizeof scratch);
                            block = scratch;
                        }
                        int ok = j->arithmetic
                                     ? timg_jpeg_arith_block(j->arith, s.start, s.end, s.high, s.low, c->dc, c->ac,
                                                             j->lower[c->dc], j->upper[c->dc], j->boundary[c->ac],
                                                             &c->predictor, &c->dc_history, block)
                                     : decode_coefficients(j, &bits, c, &s, block);
                        if (!ok)
                            return TOKS_IMG_E_FORMAT;
                        if (!j->progressive) {
                            uint8_t *dst = c->pixels + (size_t)(y * ny + dy) * 8 * c->pitch + (x * nx + dx) * 8;
                            draw_block(j, c, block, dst);
                        }
                    }
            }
        }
    if (s.eobs)
        return TOKS_IMG_E_FORMAT;
    *next = j->arithmetic ? j->arith->pos : bits.pos;
    return 0;
}

/* Basis weights include the integer rounding in the ISLOW rotations. Use
 * wide accumulators for 16-bit quantizers and unusual coefficient ranges. */
static const int16_t basis[4][8] = {{8192, 11363, 10703, 9633, 8192, 6437, 4433, 2260},
                                    {8192, 9633, 4433, -2259, -8192, -11362, -10704, -6436},
                                    {8192, 6437, -4433, -11362, -8192, 2261, 10704, 9633},
                                    {8192, 2260, -10703, -6436, 8192, 9633, -4433, -11363}};
static const uint8_t zigzag[64] = {0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
                                   12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
                                   35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
                                   58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

static void transpose_axis(const int64_t *in, int64_t *out, unsigned shift)
{
    if (!(in[8] | in[16] | in[24] | in[32] | in[40] | in[48] | in[56])) {
        int64_t dc = (in[0] * 8192 + (1 << (shift - 1))) >> shift;
        for (unsigned k = 0; k < 8; k++)
            out[k] = dc;
        return;
    }
    for (unsigned k = 0; k < 4; k++) {
        const int16_t *w = basis[k];
        int64_t even = in[0] * w[0] + in[16] * w[2] + in[32] * w[4] + in[48] * w[6] + (1 << (shift - 1));
        int64_t odd = in[8] * w[1] + in[24] * w[3] + in[40] * w[5] + in[56] * w[7];
        out[k] = (even + odd) >> shift;
        out[7 - k] = (even - odd) >> shift;
    }
}

static uint8_t clip_byte(int n) { return (uint8_t)(n < 0 ? 0 : n > 255 ? 255 : n); }
static uint8_t sample_byte(int64_t n)
{
    unsigned centered = (unsigned)(n + 128) & 1023u;
    return centered < 256 ? (uint8_t)centered : centered < 640 ? 255 : 0;
}

/* Reconstruct ordinary 8-bit blocks in 32-bit lanes. The absolute sum
 * bounds both integer passes. Wide quantizers use the 64-bit transform. */
static inline __attribute__((always_inline)) void narrow_axis(const int32_t *v, unsigned stride, int32_t *dst,
                                                              unsigned step, unsigned shift)
{
    int32_t a = v[0], b = v[stride], c = v[2 * stride], d = v[3 * stride];
    int32_t e = v[4 * stride], f = v[5 * stride], g = v[6 * stride], h = v[7 * stride];
    int32_t p = (a + e) * 8192 + (1 << (shift - 1)), q = (a - e) * 8192 + (1 << (shift - 1));
    int32_t u = c * 10703 + g * 4433, z = c * 4433 - g * 10704;
    int32_t even[4] = {p + u, q + z, q - z, p - u};
    int32_t common = (b + d + f + h) * 9633;
    int32_t bd = (h + b) * -7373, df = (f + d) * -20995, dh = (h + d) * -16069, fb = (f + b) * -3196;
    int32_t odd[4] = {12299 * b + bd + fb + common, 25172 * d + df + dh + common, 16819 * f + df + fb + common,
                      2446 * h + bd + dh + common};
    for (unsigned k = 0; k < 4; k++) {
        dst[k * step] = (even[k] + odd[k]) >> shift;
        dst[(7 - k) * step] = (even[k] - odd[k]) >> shift;
    }
}

static void narrow_pixels(const int32_t *v, unsigned directions, uint8_t *dst, size_t pitch)
{
    int32_t tmp[64], row[8];
    if (!(directions & 56u)) {
        for (unsigned k = 0; k < 8; k++)
            tmp[k] = v[k] * 4;
        narrow_axis(tmp, 1, row, 1, 18);
        uint8_t bytes[8];
        for (unsigned k = 0; k < 8; k++)
            bytes[k] = sample_byte(row[k]);
        for (unsigned y = 0; y < 8; y++)
            memcpy(dst + y * pitch, bytes, 8);
    } else if (!(directions & 7u)) {
        narrow_axis(v, 8, row, 1, 11);
        for (unsigned y = 0; y < 8; y++)
            memset(dst + y * pitch, sample_byte((row[y] + 16) >> 5), 8);
    } else {
        for (unsigned x = 0; x < 8; x++)
            narrow_axis(v + x, 8, tmp + x, 8, 11);
        for (unsigned y = 0; y < 8; y++) {
            narrow_axis(tmp + 8 * y, 1, row, 1, 18);
            for (unsigned x = 0; x < 8; x++)
                dst[y * pitch + x] = sample_byte(row[x]);
        }
    }
}

static int reconstruct_narrow(const int16_t *coeff, const uint16_t *quant, uint8_t *dst, size_t pitch)
{
    int32_t v[64];
    uint64_t total = 0;
    unsigned directions = 0;
    for (unsigned k = 0; k < 64; k++) {
        int32_t value = coeff[k] * (int32_t)quant[k];
        unsigned pos = zigzag[k];
        v[pos] = value;
        total += (unsigned)abs(value);
        if (value)
            directions |= pos;
    }
    if (total > 5600)
        return 0;
    narrow_pixels(v, directions, dst, pitch);
    return 1;
}

static void wide_pixels(const int64_t *v, uint8_t *dst, size_t pitch)
{
    int64_t tmp[64], row[8];
    for (unsigned x = 0; x < 8; x++)
        transpose_axis(v + x, tmp + 8 * x, 11);
    for (unsigned y = 0; y < 8; y++) {
        transpose_axis(tmp + y, row, 18);
        for (unsigned x = 0; x < 8; x++)
            dst[y * pitch + x] = sample_byte(row[x]);
    }
}

/* The streaming reader has already consumed this block's entropy. Keep its
 * position and widen only the transform when the packed IDCT is out of range. */
int timg_jpeg_wide_block(const int16_t *natural, uint8_t *dst, size_t pitch)
{
    int64_t v[64];
    for (unsigned i = 0; i < 64; i++)
        v[i] = natural[i];
    wide_pixels(v, dst, pitch);
    return 1;
}

static void reconstruct(const int16_t *coeff, const uint16_t *quant, uint8_t *dst, size_t pitch)
{
    unsigned ac = 0;
    for (unsigned i = 1; i < 64; i++)
        ac |= (unsigned)coeff[i];
    if (!ac) {
        uint8_t val = sample_byte(((int64_t)coeff[0] * quant[0] + 4) >> 3);
        for (unsigned i = 0; i < 8; i++)
            memset(dst + i * pitch, val, 8);
        return;
    }
    if (reconstruct_narrow(coeff, quant, dst, pitch))
        return;
    int64_t v[64];
    for (unsigned i = 0; i < 64; i++)
        v[zigzag[i]] = (int64_t)coeff[i] * quant[i];
    wide_pixels(v, dst, pitch);
}

/* A sequential scalar scan can dequantize directly into transform order. */
static int read_scalar_block(portable_jpeg *j, portable_component *c, bit_reader *reader, uint8_t *dst)
{
    unsigned n = huff(reader, &j->tables[0][c->dc]);
    if (n > 11)
        return 0;
    int dc = c->predictor + amplitude(reader, n);
    if (dc < INT16_MIN || dc > INT16_MAX)
        return 0;
    c->predictor = dc;
    dc *= c->quant[0];
    const portable_huff *ac = &j->tables[1][c->ac];
    unsigned code;
    int value;
    if (!sequential_ac(reader, ac, &code, &value))
        return 0;
    if (!code) {
        uint8_t byte = sample_byte(((int64_t)dc + 4) >> 3);
        for (unsigned y = 0; y < 8; y++)
            memset(dst + y * c->pitch, byte, 8);
        return 1;
    }
    int32_t v[64] = {0};
    v[0] = dc;
    uint64_t total = (unsigned)abs(dc);
    unsigned directions = 0, k = 1;
    do {
        k += code >> 4;
        if (k >= 64 || (!(code & 15u) && code != 240))
            return 0;
        if (value) {
            unsigned pos = zigzag[k];
            int val = value * c->quant[k];
            directions |= pos;
            total += (unsigned)abs(val);
            v[pos] = val;
        }
        if (++k == 64)
            break;
        if (!sequential_ac(reader, ac, &code, &value))
            return 0;
    } while (code);
    if (total <= 5600)
        narrow_pixels(v, directions, dst, c->pitch);
    else {
        int64_t wide[64];
        for (unsigned i = 0; i < 64; i++)
            wide[i] = v[i];
        wide_pixels(wide, dst, c->pitch);
    }
    return 1;
}

static void draw_block(const portable_jpeg *j, const portable_component *c, const int16_t *block, uint8_t *dst)
{
#if defined(TIMG_JPEG_NATIVE)
    if (j->simd && j->ctx->jpeg_ops->reconstruct(block, c->quant, dst, c->pitch))
        return;
#else
    (void)j;
#endif
    reconstruct(block, c->quant, dst, c->pitch);
}

static unsigned neighbor(unsigned x, unsigned limit)
{
    unsigned i = x / 2;
    return x & 1u ? (i + 1 < limit ? i + 1 : i) : (i ? i - 1 : 0);
}

/* Only the first and last chroma samples need clamping. Keeping the
 * interior contiguous lets the compiler process several pairs at once. */
static inline void expand_horizontal(uint8_t *restrict out, const uint8_t *row, const uint8_t *other, unsigned n,
                                     unsigned w, int vertical)
{
    unsigned first = vertical ? 3u * row[0] + other[0] : row[0];
    unsigned next = vertical ? 3u * row[1] + other[1] : row[1];
    unsigned shift = vertical ? 4u : 2u, even = vertical ? 8u : 1u, odd = vertical ? 7u : 2u;
    out[0] = (uint8_t)((4 * first + even) >> shift);
    out[1] = (uint8_t)((3 * first + next + odd) >> shift);
    for (unsigned i = 1; i + 1 < n; i++) {
        unsigned left = vertical ? 3u * row[i - 1] + other[i - 1] : row[i - 1];
        unsigned mid = vertical ? 3u * row[i] + other[i] : row[i];
        unsigned right = vertical ? 3u * row[i + 1] + other[i + 1] : row[i + 1];
        out[2 * i] = (uint8_t)((3 * mid + left + even) >> shift);
        out[2 * i + 1] = (uint8_t)((3 * mid + right + odd) >> shift);
    }
    unsigned last = vertical ? 3u * row[n - 1] + other[n - 1] : row[n - 1];
    unsigned left = vertical ? 3u * row[n - 2] + other[n - 2] : row[n - 2];
    out[2 * n - 2] = (uint8_t)((3 * last + left + even) >> shift);
    if (2 * n == w)
        out[w - 1] = (uint8_t)((4 * last + odd) >> shift);
}

static void expand_row(const portable_component *c, unsigned y, unsigned hx, unsigned vy, unsigned w, uint8_t *out)
{
    const uint8_t *row = c->pixels + (size_t)(y / vy) * c->pitch;
    const uint8_t *other = vy == 2 ? c->pixels + (size_t)neighbor(y, c->height) * c->pitch : row;
    if (hx == 2 && c->width > 2 && vy == 2)
        expand_horizontal(out, row, other, c->width, w, 1);
    else if (hx == 2 && c->width > 2 && vy == 1)
        expand_horizontal(out, row, row, c->width, w, 0);
    else if (hx == 1 && vy == 2) {
        for (unsigned x = 0; x < w; x++)
            out[x] = (uint8_t)((3u * row[x] + other[x] + 1u + (y & 1u)) >> 2);
    } else if (hx == 4) {
        unsigned x = 0;
        for (; x + 4 <= w; x += 4)
            memset(out + x, row[x / 4], 4);
        if (x < w)
            memset(out + x, row[x / 4], w - x);
    } else {
        for (unsigned x = 0; x < w; x++)
            out[x] = row[x / hx];
    }
}

static uint8_t color(int y, int correction) { return clip_byte(y + ((correction + 32768) >> 16)); }

static inline void convert_row(uint8_t *restrict dst, const uint8_t *const row[4], unsigned width, unsigned n)
{
    for (unsigned x = 0; x < width; x++) {
        int y = row[0][x], u = row[1][x] - 128, v = row[2][x] - 128;
        dst[n * x] = color(y, 91881 * v);
        dst[n * x + 1] = color(y, -22554 * u - 46802 * v);
        dst[n * x + 2] = color(y, 116130 * u);
        if (n == 4)
            dst[n * x + 3] = (uint8_t)~row[3][x];
    }
}

static int raster(portable_jpeg *j, toks_img_raw *out)
{
    unsigned hx[4], vy[4];
    int subsampled = 0;
    for (unsigned i = 0; i < j->components; i++) {
        portable_component *c = &j->plane[i];
        if (!c->coeff && !c->pixels)
            return TOKS_IMG_E_FORMAT;
        if (j->max_x % c->sx || j->max_y % c->sy)
            return TOKS_IMG_E_UNSUPPORTED;
        hx[i] = j->max_x / c->sx;
        vy[i] = j->max_y / c->sy;
        subsampled |= hx[i] != 1 || vy[i] != 1;
        if (c->pixels)
            continue;
        size_t pitch = c->pitch;
        c->pixels = malloc(pitch * c->by * 8u);
        if (!c->pixels)
            return TOKS_IMG_E_NOMEM;
        for (unsigned y = 0; y < c->by; y++)
            for (unsigned x = 0; x < c->bx; x++) {
                const int16_t *coeff = c->coeff + 64 * ((size_t)y * c->stride + x);
                uint8_t *dst = c->pixels + 8 * y * pitch + 8 * x;
                draw_block(j, c, coeff, dst);
            }
        free(c->coeff);
        c->coeff = NULL;
    }
    unsigned n = j->components;
    if (n == 1) {
        portable_component *gray = &j->plane[0];
        if (gray->pitch != j->w)
            for (unsigned y = 1; y < j->h; y++)
                memmove(gray->pixels + (size_t)y * j->w, gray->pixels + (size_t)y * gray->pitch, j->w);
        out->w = j->w;
        out->h = j->h;
        out->mode = TOKS_IMG_MODE_L;
        out->format = TOKS_IMG_FMT_JPEG;
        out->pix = gray->pixels;
        gray->pixels = NULL;
        return 0;
    }
    uint8_t *data = malloc((size_t)j->w * j->h * n);
    if (!data)
        return TOKS_IMG_E_NOMEM;
    int rgb =
        n == 3 && !j->jfif &&
        (j->adobe == 0 || (j->adobe < 0 && j->plane[0].id == 'R' && j->plane[1].id == 'G' && j->plane[2].id == 'B'));
    int ycc = n == 3 ? !rgb : n == 4 && j->adobe > 0;
    uint8_t *expanded = subsampled ? malloc((size_t)j->w * n) : NULL;
    if (subsampled && !expanded) {
        free(data);
        return TOKS_IMG_E_NOMEM;
    }
    for (unsigned y = 0; y < j->h; y++) {
        const uint8_t *row[4];
        uint8_t *dst = data + (size_t)y * j->w * n;
        for (unsigned i = 0; i < n; i++) {
            const portable_component *c = &j->plane[i];
            if (hx[i] == 1 && vy[i] == 1)
                row[i] = c->pixels + (size_t)y * c->pitch;
            else {
                uint8_t *interpolated = expanded + (size_t)i * j->w;
#if defined(TIMG_JPEG_NATIVE)
                if (j->simd && hx[i] == 2 && vy[i] == 2 && c->width > 2) {
                    size_t pitch = c->pitch;
                    j->ctx->jpeg_ops->upsample_420(interpolated, c->pixels + (y / 2) * pitch,
                                                   c->pixels + neighbor(y, c->height) * pitch, j->w);
                } else
#endif
                    expand_row(c, y, hx[i], vy[i], j->w, interpolated);
                row[i] = interpolated;
            }
        }
#if defined(TIMG_JPEG_NATIVE)
        if (ycc && j->simd) {
            if (n == 4)
                j->ctx->jpeg_ops->ycck_row(dst, row, j->w);
            else
                j->ctx->jpeg_ops->rgb_row(dst, row[0], row[1], row[2], j->w);
            continue;
        }
#endif
        if (ycc) {
            if (n == 3)
                convert_row(dst, row, j->w, 3);
            else
                convert_row(dst, row, j->w, 4);
        } else if (n == 4) {
            for (unsigned x = 0; x < j->w; x++)
                for (unsigned i = 0; i < 4; i++)
                    dst[4 * x + i] = (uint8_t)~row[i][x];
        } else {
            for (unsigned x = 0; x < j->w; x++)
                for (unsigned i = 0; i < 3; i++)
                    dst[3 * x + i] = row[i][x];
        }
    }
    free(expanded);
    out->w = j->w;
    out->h = j->h;
    out->mode = n == 3 ? TOKS_IMG_MODE_RGB : TOKS_IMG_MODE_CMYK;
    out->format = TOKS_IMG_FMT_JPEG;
    out->pix = data;
    return 0;
}

static int walk(portable_jpeg *j, const uint8_t *p, size_t len, toks_img_raw *out)
{
    if (len < 4 || word(p) != 0xffd8)
        return TOKS_IMG_E_FORMAT;
    const uint8_t *end = p + len;
    j->adobe = -1;
    for (unsigned i = 0; i < 16; i++) {
        j->upper[i] = 1;
        j->boundary[i] = 5;
    }
    p += 2;
    int scans = 0;
    while (end - p >= 2) {
        /* Some writers leave padding between segments. The entropy reader
         * has already consumed the exact number of blocks in each scan. */
        if (*p++ != 255)
            continue;
        while (p < end && *p == 255)
            p++;
        if (p == end)
            break;
        unsigned marker = *p++;
        if (!marker || marker == 1)
            continue;
        if (marker == 0xd9) {
            if (!scans)
                return TOKS_IMG_E_FORMAT;
            return out ? raster(j, out) : 0;
        }
        if (end - p < 2)
            return TOKS_IMG_E_FORMAT;
        size_t size = word(p);
        if (size < 2 || size > (size_t)(end - p))
            return TOKS_IMG_E_FORMAT;
        const uint8_t *q = p + 2;
        p += size;
        size -= 2;
        int rc = 0;
        switch (marker) {
        case 0xc0:
        case 0xc1:
        case 0xc2:
        case 0xc3:
        case 0xc9:
        case 0xca:
            j->progressive = marker == 0xc2 || marker == 0xca;
            j->arithmetic = marker == 0xc9 || marker == 0xca;
            j->lossless = marker == 0xc3;
            if (!out && !j->progressive)
                return TIMG_STREAM_FALLBACK;
            rc = read_frame(j, q, size);
            if (!rc && j->arithmetic) {
                j->arith = malloc(sizeof *j->arith);
                if (!j->arith)
                    return TOKS_IMG_E_NOMEM;
            }
            if (!rc && !out &&
                (j->components != 3 || j->plane[0].sx != 2 || j->plane[0].sy != 2 || j->plane[1].sx != 1 ||
                 j->plane[1].sy != 1 || j->plane[2].sx != 1 || j->plane[2].sy != 1 || j->plane[1].width <= 2))
                return TIMG_STREAM_FALLBACK;
            break;
        case 0xc4:
            j->saw_huffman = 1;
            while (q < p) {
                unsigned tag = *q++, id = tag & 15u, kind = tag >> 4;
                if (kind > 1 || id >= 4)
                    return TOKS_IMG_E_FORMAT;
                int compact = (j->w && (uint64_t)j->w * j->h <= (j->progressive ? 1024u : 256u) && !j->lossless) ||
                              (j->simd && j->components && !j->lossless && !j->progressive);
                int used = read_table(&j->tables[kind][id], q, (size_t)(p - q), kind, compact);
                if (used < 0)
                    return TOKS_IMG_E_NOMEM;
                if (!used)
                    return TOKS_IMG_E_FORMAT;
                q += used;
            }
            break;
        case 0xdb:
            while (q < p) {
                unsigned tag = *q++, id = tag & 15u, wide = tag >> 4;
                if (id >= 4 || wide > 1 || (size_t)(p - q) < 64u * (1u + wide))
                    return TOKS_IMG_E_FORMAT;
                for (unsigned k = 0; k < 64; k++, q += 1 + wide) {
                    unsigned val = wide ? word(q) : q[0];
                    if (!val)
                        return TOKS_IMG_E_FORMAT;
                    j->quant[id][k] = (uint16_t)val;
                }
            }
            break;
        case 0xcc:
            if (size & 1u)
                return TOKS_IMG_E_FORMAT;
            while (q < p) {
                unsigned id = *q++, v = *q++;
                if (id < 16 && (v & 15u) <= (v >> 4)) {
                    j->lower[id] = v & 15u;
                    j->upper[id] = v >> 4;
                } else if (id >= 16 && id < 32 && v <= 63)
                    j->boundary[id - 16] = v;
                else
                    return TOKS_IMG_E_FORMAT;
            }
            break;
        case 0xdd:
            if (size != 2)
                return TOKS_IMG_E_FORMAT;
            j->interval = word(q);
            break;
        case 0xda:
            rc = j->lossless ? read_lossless_scan(j, q, size, &p, end) : read_scan(j, q, size, &p, end);
            scans++;
            break;
        case 0xe0:
            if (size >= 5 && !memcmp(q, "JFIF\0", 5))
                j->jfif = 1;
            break;
        case 0xee:
            if (size >= 12 && !memcmp(q, "Adobe", 5))
                j->adobe = q[11];
            break;
        default:
            if (marker != 0xfe && !(marker >= 0xe0 && marker <= 0xef))
                return TOKS_IMG_E_UNSUPPORTED;
        }
        if (rc)
            return rc;
    }
    return TOKS_IMG_E_FORMAT;
}

static void release_portable(portable_jpeg *j)
{
    for (unsigned i = 0; i < j->components; i++) {
        free(j->plane[i].nonzero);
        free(j->plane[i].coeff);
        free(j->plane[i].pixels);
    }
    for (unsigned kind = 0; kind < 2; kind++)
        for (unsigned id = 0; id < 4; id++)
            free(j->tables[kind][id].lookup);
    free(j->arith);
    free(j);
}

int64_t timg_portable_jpeg_raw(const toks_img_ctx *ctx, const uint8_t *data, size_t len, toks_img_raw *out)
{
    portable_jpeg *j = calloc(1, sizeof *j);
    if (!j)
        return TOKS_IMG_E_NOMEM;
#if defined(TIMG_JPEG_NATIVE)
    j->simd = ctx->jpeg_ops != NULL;
#else
    (void)ctx;
#endif
    j->ctx = ctx;
    int rc = walk(j, data, len, out);
    release_portable(j);
    return rc;
}

#if defined(TIMG_JPEG_NATIVE)
typedef struct {
    portable_jpeg *image;
    unsigned next_y, bands[3][2];
    uint8_t *chroma;
} progressive_rows;

/* The centered chroma filter can reference a row on either side of a block
 * boundary. Keep both block bands until the output cursor passes them. */
static const uint8_t *progressive_row(progressive_rows *src, unsigned plane, unsigned y)
{
    portable_component *c = &src->image->plane[plane];
    unsigned band = y / 8, slot = band % 2;
    uint8_t *dst = c->pixels + (size_t)(8 * slot) * c->pitch;
    if (src->bands[plane][slot] != band + 1) {
        const int16_t *coeff = c->coeff + (size_t)64 * band * c->stride;
        for (unsigned x = 0; x < c->bx; x++)
            draw_block(src->image, c, coeff + 64 * x, dst + 8 * x);
        src->bands[plane][slot] = band + 1;
    }
    return dst + (y % 8u) * c->pitch;
}

static int64_t progressive_strided(void *user, uint8_t *dst, size_t stride, uint32_t max, uint32_t *got)
{
    progressive_rows *src = user;
    portable_jpeg *j = src->image;
    unsigned n = j->h - src->next_y;
    if (n > max)
        n = max;
    for (unsigned i = 0; i < n; i++, src->next_y++, dst += stride) {
        unsigned y = src->next_y, cy = y / 2, other = neighbor(y, j->plane[1].height);
        const uint8_t *luma = progressive_row(src, 0, y);
        for (unsigned c = 1; c <= 2; c++) {
            const uint8_t *current = progressive_row(src, c, cy);
            const uint8_t *adjacent = progressive_row(src, c, other);
            j->ctx->jpeg_ops->upsample_420(src->chroma + (c - 1) * j->w, current, adjacent, j->w);
        }
        j->ctx->jpeg_ops->rgbx_row(dst, luma, src->chroma, src->chroma + j->w, j->w);
    }
    *got = n;
    return 0;
}

static int64_t progressive_next(void *user, uint8_t *dst, uint32_t max, uint32_t *got)
{
    progressive_rows *rows = user;
    return progressive_strided(rows, dst, (size_t)rows->image->w * 4, max, got);
}

int64_t timg_progressive_jpeg_encode(const toks_img_ctx *ctx, const uint8_t *data, size_t len, int kind, void *out,
                                     uint64_t cap, toks_img_geo *geo)
{
    portable_jpeg *j = calloc(1, sizeof *j);
    if (!j)
        return TOKS_IMG_E_NOMEM;
    j->ctx = ctx;
    j->simd = 1;
    progressive_rows rows = {.image = j};
    int64_t rc = walk(j, data, len, NULL);
    if (rc)
        goto done;
    if (!j->jfif &&
        (j->adobe == 0 || (j->adobe < 0 && j->plane[0].id == 'R' && j->plane[1].id == 'G' && j->plane[2].id == 'B'))) {
        rc = TIMG_STREAM_FALLBACK;
        goto done;
    }
    for (unsigned i = 0; i < 3; i++) {
        portable_component *c = &j->plane[i];
        if (!c->coeff) {
            rc = TOKS_IMG_E_FORMAT;
            goto done;
        }
        c->pixels = malloc((size_t)16 * c->pitch);
        if (!c->pixels) {
            rc = TOKS_IMG_E_NOMEM;
            goto done;
        }
    }
    rows.chroma = malloc((size_t)2 * j->w);
    if (!rows.chroma) {
        rc = TOKS_IMG_E_NOMEM;
        goto done;
    }
    toks_img_geo g;
    rc = toks_img_geometry(ctx, j->w, j->h, &g);
    if (rc)
        goto done;
    if (geo)
        *geo = g;
    timg_stream_src src = {.w = j->w,
                           .h = j->h,
                           .mode = TOKS_IMG_MODE_RGB,
                           .is_rgbx = 1,
                           .ud = &rows,
                           .next_rows = progressive_next,
                           .next_strided = progressive_strided};
    rc = timg_stream_encode(ctx, &src, &g, kind, out, cap);
done:
    free(rows.chroma);
    release_portable(j);
    return rc;
}
#endif
