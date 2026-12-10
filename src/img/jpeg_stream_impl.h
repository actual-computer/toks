/* SPDX-License-Identifier: Apache-2.0 */
/* Single-scan baseline JPEG. Two MCU rows cover the current and adjacent chroma
 * for centered 4:2:0 reconstruction. Grayscale and 4:2:2 consume one MCU row. */
#include "img.h"
#if defined(TIMG_JPEG_NATIVE)

#include <stdlib.h>
#include <string.h>

#if defined(TIMG_ARCH_ARM64)
#include <arm_neon.h>
#else
#include <immintrin.h>
/* The public decoder checks CPUID and OS vector state before either entry. */
#if defined(__clang__)
#if defined(TIMG_JPEG_AVX2_ONLY)
#pragma clang attribute push(__attribute__((target("avx2"))), apply_to = function)
#else
#pragma clang attribute push(__attribute__((target("avx2,avx512f,avx512bw,avx512vl,avx512vbmi"))), apply_to = function)
#endif
#else
#pragma GCC push_options
#if defined(TIMG_JPEG_AVX2_ONLY)
#pragma GCC target("avx2")
#else
#pragma GCC target("avx2,avx512f,avx512bw,avx512vl,avx512vbmi")
#endif
#endif
#endif

/* Short custom scans use compact codebooks. Large scans and the shared
 * standard definitions amortize the wider two-coefficient lookup. */
#if defined(TIMG_ARCH_X86_64)
enum { SHORT_LOOK = 8 };
#else
enum { SHORT_LOOK = 7 };
#endif
#if defined(TIMG_ARCH_X86_64) || (defined(TIMG_ARCH_ARM64) && defined(__APPLE__))
#define TIMG_JPEG_COMPACT_TABLES 1
enum { COMPACT_LOOK = 10, COMPACT_SIZE = 1 << COMPACT_LOOK };
#endif
enum { LOOK = 11, LOOK_SIZE = 1 << LOOK };

/* High-quality images use dense Huffman lookups. A single-symbol 16 KiB
 * table per component class fits the x86 decode loop. ARM benefits from
 * using a wider prefix to resolve two coefficients in one lookup. */
#if defined(TIMG_ARCH_ARM64)
enum { DENSE_BITS = 14 };
typedef uint64_t dense_entry;
#else
enum { DENSE_BITS = 12 };
typedef uint32_t dense_entry;
#endif
enum { DENSE_SIZE = 1u << DENSE_BITS };
#if defined(TIMG_ARCH_X86_64)
enum { SMALL_DENSE_BITS = 9 };
#else
enum { SMALL_DENSE_BITS = 11 };
#endif

typedef struct {
    uint16_t *fast; /* length in high byte, symbol in low byte */
    uint16_t first[17], base[17], count[17];
    uint8_t symbols[256];
    unsigned present, zero_width, zero_code, look;
    /* Consumed bits, symbol, following EOB length, signed 12-bit amplitude. */
    uint32_t *combined;
    dense_entry *dense;
} jtable;

/* Standard luminance/chrominance Huffman definitions. Build once per image
 * processor. Decodes only share immutable tables; custom tables are scan-local. */
typedef struct timg_jpeg_codebooks {
    jtable tables[2][2];
    uint16_t fast[2][2][LOOK_SIZE];
    uint32_t combined[2][2][LOOK_SIZE];
    uint64_t packets[2][LOOK_SIZE];
    dense_entry dense_ac[2][DENSE_SIZE];
#if defined(TIMG_JPEG_COMPACT_TABLES)
    jtable compact[2][2];
    uint16_t compact_fast[2][2][COMPACT_SIZE];
    uint32_t compact_combined[2][2][COMPACT_SIZE];
    uint64_t compact_packets[2][COMPACT_SIZE];
#endif
    dense_entry small_ac[2][1u << SMALL_DENSE_BITS];
} jpeg_codebooks;

typedef struct {
    jtable *tables[2][4];
} custom_codebooks;

typedef struct {
    const jtable *dc, *ac;
    const uint64_t *packets;
    const uint8_t *quant;
} jpeg_component;

typedef struct {
    unsigned end;
    int repeat;
} jpeg_span;

typedef struct {
    const uint8_t *p, *end;
    uint64_t bits;
    unsigned nbits;
    const jpeg_codebooks *common;
    custom_codebooks *custom;
    const jtable *tables[2][4];
    const uint64_t *ac_packets[4];
    const uint8_t *quant[4];
    struct jpeg_wide_quant {
        uint16_t values[4][64];
        uint8_t narrow[4][64];
        unsigned mask;
    } *wide_quant;
    unsigned qid[3], dcid[3], acid[3];
    jpeg_component component[4];
    int predictor[4];
    unsigned w, h, scale, cols, decoded, y;
    unsigned restart_interval, until_restart, next_restart;
    uint32_t flat_code;
    unsigned flat_len;
    size_t pitch[3], band_bytes;
    jpeg_span *spans;
    unsigned span_count;
    uint8_t *ring;
    int16_t *flat;
    unsigned out_width, stream_bpp;
#if defined(TIMG_ARCH_X86_64) || (defined(TIMG_ARCH_ARM64) && defined(__linux__))
    unsigned omit_tile_tags;
#endif
#if defined(TIMG_ARCH_X86_64)
    uint32_t *tile_colors;
    unsigned cached_luma_block_y, cached_chroma_block_y;
#endif
#if defined(TIMG_ARCH_ARM64)
    timg_jpeg_filter *filter;
    uint8_t *chroma_rows;
#endif
    unsigned components, single_row, progressive_420;
    unsigned unit_quant[3], small_quant[3];
#if (defined(TIMG_ARCH_ARM64) && defined(__linux__)) || defined(TIMG_JPEG_AVX2_ONLY)
    uint16_t natural_quant[3][64];
#endif
    const dense_entry *dense_tables[3];
    unsigned dense_shift;
    unsigned custom_dense;
    uint8_t *dense_data;
    uint64_t dense_length, dense_pos;
} jscan;

static unsigned be16(const uint8_t *p) { return (unsigned)p[0] * 256u + p[1]; }

static int huff_table(jtable *t, const uint8_t *p, size_t avail, unsigned ac, unsigned look)
{
    unsigned code = 0, n = 0;
    t->look = look;
    t->dense = NULL;
    if (avail < 16)
        return 0;
    t->zero_width = t->zero_code = 0;
    for (unsigned k = 1; k <= 16; k++) {
        unsigned count = p[k - 1];
        if (n + count > 256 || 16 + n + count > avail || code + count >= (1u << k))
            return 0;
        t->first[k] = (uint16_t)code;
        t->count[k] = (uint16_t)count;
        t->base[k] = (uint16_t)n;
        for (unsigned i = 0; i < count; i++)
            if (!p[16 + n + i]) {
                t->zero_width = k;
                t->zero_code = code + i;
            }
        code = (code + count) << 1;
        n += count;
    }
    t->present = n != 0;
    memcpy(t->symbols, p + 16, n);
    /* A symbol occupies a contiguous prefix range. Fill both representations
     * in one pass over that range, leaving only the unused suffix to clear. */
    unsigned used_entries = 0;
    for (unsigned k = 1; k <= look; k++) {
        unsigned tail = look - k, reps = 1u << tail;
        for (unsigned i = 0; i < t->count[k]; i++) {
            unsigned sym = t->symbols[t->base[k] + i], bits = sym & 15u;
            unsigned start = (t->first[k] + i) << tail;
            unsigned prefix = (k << 8) | sym;
            for (unsigned j = 0; j < reps; j++)
                t->fast[start + j] = (uint16_t)prefix;
            if (bits > tail) {
                uint32_t partial = look < LOOK && bits <= 11 ? ((128u + k) << 24) | (sym << 16) : 0;
                for (unsigned j = 0; j < reps; j++)
                    t->combined[start + j] = partial;
            } else {
                unsigned spare = tail - bits, used = k + bits;
                int eob = ac && sym && t->zero_width && spare >= t->zero_width;
                for (unsigned j = 0; j < reps; j++) {
                    int value = (int)((j >> spare) & ((1u << bits) - 1u));
                    if (bits && value < (1 << (bits - 1)))
                        value += 1 - (1 << bits);
                    unsigned width = 0;
                    if (eob && ((j & ((1u << spare) - 1u)) >> (spare - t->zero_width)) == t->zero_code)
                        width = t->zero_width;
                    t->combined[start + j] = (used << 24) | (sym << 16) | (width << 12) | ((uint16_t)value & 4095u);
                }
            }
            used_entries = start + reps;
        }
    }
    unsigned rest = (1u << look) - used_entries;
    memset(t->fast + used_entries, 0, rest * sizeof *t->fast);
    memset(t->combined + used_entries, 0, rest * sizeof *t->combined);
    return (int)(16 + n);
}

static void build_dense_table(const jtable *t, dense_entry *dense, unsigned look)
{
    unsigned entries = 1u << look;
    memset(dense, 0, entries * sizeof *dense);
    for (unsigned k = 1; k <= look; k++)
        for (unsigned j = 0; j < t->count[k]; j++) {
            unsigned sym = t->symbols[t->base[k] + j], size = sym & 15u;
            unsigned start = (t->first[k] + j) << (look - k), reps = 1u << (look - k);
            for (unsigned z = 0; z < reps; z++) {
                unsigned entry = 0;
                if (size <= 10 && k + size <= look) {
                    int a = (int)((z >> (look - k - size)) & ((1u << size) - 1u));
                    if (size && a < (1 << (size - 1)))
                        a += 1 - (1 << size);
#if defined(TIMG_ARCH_X86_64)
                    /* The common loop consumes the coefficient and its preceding zeros together. */
                    unsigned advance = sym ? 1 + (sym >> 4) : 0;
                    if (size || !sym || sym == 240)
                        entry = ((k + size) << 24) | (advance << 16) | (uint16_t)a;
#else
                    entry = ((k + size) << 24) | (sym << 16) | (uint16_t)a;
#endif
                } else if (size <= 10) {
                    entry = (k << 24) | (sym << 16) | 0x8000u;
                }
                dense[start + z] = entry;
            }
        }
#if defined(TIMG_ARCH_ARM64)
    /* Record a second symbol or EOB when the bits left in the prefix
     * determine it. Each entry stores its own width. */
    for (unsigned z = 0; z < entries; z++) {
        uint32_t a = (uint32_t)dense[z];
        unsigned used = (a >> 24) & 31u, sym = (a >> 16) & 255u;
        if (!used || used >= look || !(sym & 15u) || (int16_t)a == INT16_MIN)
            continue;
        uint32_t b = (uint32_t)dense[(z << used) & (entries - 1u)];
        unsigned eb = (b >> 24) & 31u, next = (b >> 16) & 255u;
        if (eb && used + eb <= look && (int16_t)b != INT16_MIN && (next == 0 || (next & 15u))) {
            dense[z] = ((uint64_t)b << 32) | a;
        }
    }
#endif
}

/* An eleven-bit prefix can cover one or two ordinary AC coefficients and
 * sometimes the following end-of-block code. Pack their zigzag offsets and
 * signed amplitudes together so the hot loop advances the reservoir once.
 * A zero entry takes the existing single-symbol path (e.g. long codes/ZRL). */
static void build_ac_packets(const jtable *ac, uint64_t *packets)
{
    unsigned look = ac->look;
    unsigned size = 1u << look;
    for (unsigned prefix = 0; prefix < size; prefix++) {
        unsigned a = ac->combined[prefix], used = a >> 24, symbol = (a >> 16) & 255u;
        packets[prefix] = 0;
        if (!used || used > look || !(symbol & 15u) || (symbol & 15u) > 10u)
            continue;
        unsigned first = symbol >> 4, last = first, second_value = 0;
        unsigned eob = (a >> 12) & 15u;
        unsigned b = ac->combined[(prefix << used) & (size - 1)];
        unsigned next_width = b >> 24, next_symbol = (b >> 16) & 255u;
        if (next_width && (next_symbol & 15u) && (next_symbol & 15u) <= 10u && used + next_width <= look) {
            last += 1 + (next_symbol >> 4);
            used += next_width;
            second_value = b & 4095u;
            eob = (b >> 12) & 15u;
            if (used + eob > look)
                eob = 0;
        }
        packets[prefix] = ((uint64_t)eob << 56) | ((uint64_t)used << 48) | ((uint64_t)first << 40) |
                          ((uint64_t)last << 32) | ((uint64_t)second_value << 16) | (a & 4095u);
    }
}

static const uint8_t dc_luma[] = {
    0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
};
static const uint8_t dc_chroma[] = {
    0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
};
static const uint8_t ac_luma[] = {
    0,   2,   1,   3,   3,   2,   4,   3,   5,   5,   4,   4,   0,   0,   1,   125, 1,   2,   3,   0,   4,   17,  5,
    18,  33,  49,  65,  6,   19,  81,  97,  7,   34,  113, 20,  50,  129, 145, 161, 8,   35,  66,  177, 193, 21,  82,
    209, 240, 36,  51,  98,  114, 130, 9,   10,  22,  23,  24,  25,  26,  37,  38,  39,  40,  41,  42,  52,  53,  54,
    55,  56,  57,  58,  67,  68,  69,  70,  71,  72,  73,  74,  83,  84,  85,  86,  87,  88,  89,  90,  99,  100, 101,
    102, 103, 104, 105, 106, 115, 116, 117, 118, 119, 120, 121, 122, 131, 132, 133, 134, 135, 136, 137, 138, 146, 147,
    148, 149, 150, 151, 152, 153, 154, 162, 163, 164, 165, 166, 167, 168, 169, 170, 178, 179, 180, 181, 182, 183, 184,
    185, 186, 194, 195, 196, 197, 198, 199, 200, 201, 202, 210, 211, 212, 213, 214, 215, 216, 217, 218, 225, 226, 227,
    228, 229, 230, 231, 232, 233, 234, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250,
};
static const uint8_t ac_chroma[] = {
    0,   2,   1,   2,   4,   4,   3,   4,   7,   5,   4,   4,   0,   1,   2,   119, 0,   1,   2,   3,   17,  4,   5,
    33,  49,  6,   18,  65,  81,  7,   97,  113, 19,  34,  50,  129, 8,   20,  66,  145, 161, 177, 193, 9,   35,  51,
    82,  240, 21,  98,  114, 209, 10,  22,  36,  52,  225, 37,  241, 23,  24,  25,  26,  38,  39,  40,  41,  42,  53,
    54,  55,  56,  57,  58,  67,  68,  69,  70,  71,  72,  73,  74,  83,  84,  85,  86,  87,  88,  89,  90,  99,  100,
    101, 102, 103, 104, 105, 106, 115, 116, 117, 118, 119, 120, 121, 122, 130, 131, 132, 133, 134, 135, 136, 137, 138,
    146, 147, 148, 149, 150, 151, 152, 153, 154, 162, 163, 164, 165, 166, 167, 168, 169, 170, 178, 179, 180, 181, 182,
    183, 184, 185, 186, 194, 195, 196, 197, 198, 199, 200, 201, 202, 210, 211, 212, 213, 214, 215, 216, 217, 218, 226,
    227, 228, 229, 230, 231, 232, 233, 234, 242, 243, 244, 245, 246, 247, 248, 249, 250,
};
typedef struct {
    const uint8_t *data;
    size_t size;
} huff_definition;
static const huff_definition standard_definitions[2][2] = {{{dc_luma, sizeof dc_luma}, {dc_chroma, sizeof dc_chroma}},
                                                           {{ac_luma, sizeof ac_luma}, {ac_chroma, sizeof ac_chroma}}};

#if defined(TIMG_JPEG_COMPACT_TABLES)
/* Each compact prefix spans two standard prefixes. A packet which consumes
 * the extra bit can still represent its first coefficient, if that fits. */
static void narrow_packets(uint64_t *dst, const uint64_t *full, const jtable *ac)
{
    for (unsigned i = 0; i < COMPACT_SIZE; i++) {
        uint64_t packet = full[2 * i];
        unsigned used = (unsigned)((packet >> 48) & 255u);
        unsigned eob = (unsigned)(packet >> 56);
        if (used <= COMPACT_LOOK) {
            if (used + eob > COMPACT_LOOK)
                packet &= UINT64_C(0x00ffffffffffffff);
        } else {
            uint32_t a = ac->combined[i];
            unsigned width = a >> 24, sym = (a >> 16) & 255u, run = sym >> 4;
            packet = 0;
            if (width && width <= COMPACT_LOOK && (sym & 15u))
                packet = ((uint64_t)width << 48) | ((uint64_t)run << 40) | ((uint64_t)run << 32) | (a & 4095u);
        }
        dst[i] = packet;
    }
}
#endif

static struct timg_jpeg_codebooks *timg_jpeg_codebooks_make(void)
{
    jpeg_codebooks *common = malloc(sizeof *common);
    if (common) {
        for (unsigned kind = 0; kind < 2; kind++) {
            for (unsigned id = 0; id < 2; id++) {
                const huff_definition *def = &standard_definitions[kind][id];
                common->tables[kind][id].fast = common->fast[kind][id];
                common->tables[kind][id].combined = common->combined[kind][id];
                huff_table(&common->tables[kind][id], def->data, def->size, kind, LOOK);
#if defined(TIMG_JPEG_COMPACT_TABLES)
                jtable *compact = &common->compact[kind][id];
                compact->fast = common->compact_fast[kind][id];
                compact->combined = common->compact_combined[kind][id];
                huff_table(compact, def->data, def->size, kind, COMPACT_LOOK);
#endif
                if (kind) {
                    jtable *table = &common->tables[kind][id];
                    build_dense_table(table, common->dense_ac[id], DENSE_BITS);
                    build_dense_table(table, common->small_ac[id], SMALL_DENSE_BITS);
                    table->dense = common->dense_ac[id];
                }
                if (kind) {
                    build_ac_packets(&common->tables[kind][id], common->packets[id]);
#if defined(TIMG_JPEG_COMPACT_TABLES)
                    narrow_packets(common->compact_packets[id], common->packets[id], &common->compact[kind][id]);
#endif
                }
            }
        }
    }
    return common;
}

static void free_custom(custom_codebooks *custom)
{
    if (custom) {
        for (unsigned i = 0; i < 4; i++) {
            free(custom->tables[0][i]);
            free(custom->tables[1][i]);
        }
        free(custom);
    }
}

static int install_huffman(jscan *s, unsigned kind, unsigned id, const uint8_t *p, size_t avail, unsigned look)
{
    if (s->common && id < 2) {
        const huff_definition *def = &standard_definitions[kind][id];
        if (avail >= def->size && !memcmp(p, def->data, def->size)) {
            s->tables[kind][id] = &s->common->tables[kind][id];
            if (kind)
                s->ac_packets[id] = s->common->packets[id];
            return (int)def->size;
        }
    }
    if (!s->custom && !(s->custom = calloc(1, sizeof *s->custom)))
        return 0;
    size_t size = (size_t)1u << look;
    /* Short custom scans decode from single-symbol prefixes. */
    int build_packets = kind && look == LOOK;
    size_t bytes = sizeof(jtable) + size * (sizeof(uint16_t) + sizeof(uint32_t));
    if (build_packets)
        bytes += size * sizeof(uint64_t);
    jtable *t = realloc(s->custom->tables[kind][id], bytes);
    if (!t)
        return 0;
    s->custom->tables[kind][id] = t;
    t->fast = (uint16_t *)(t + 1);
    t->combined = (uint32_t *)(t->fast + size);
    int used = huff_table(t, p, avail, kind, look);
    if (used && t->present) {
        s->tables[kind][id] = t;
        if (kind)
            s->ac_packets[id] = NULL;
        if (build_packets) {
            uint64_t *packets = (uint64_t *)(t->combined + size);
            build_ac_packets(t, packets);
            s->ac_packets[id] = packets;
        }
    } else {
        s->tables[kind][id] = NULL;
    }
    return used;
}

/* Low six bits are the coefficient offset, high bits select the sparse transform. */
enum { VERTICAL = 1, HORIZONTAL = 2, HIGH_ROW = 4, HIGH_COLUMN = 8, OUTSIDE_2X2 = 16 };
#if (defined(TIMG_ARCH_ARM64) && defined(__linux__)) || defined(TIMG_JPEG_AVX2_ONLY)
enum { OTHER_MIXED = 32 };
#define MIXED_FLAG(pos) (((pos) / 8 && (pos) % 8 && (pos) != 9) * OTHER_MIXED)
#else
#define MIXED_FLAG(pos) 0
#endif
#define Z(pos)                                                                                                         \
    ((pos) |                                                                                                           \
     (((((pos) / 8 != 0) * VERTICAL) | (((pos) % 8 != 0) * HORIZONTAL) | (((pos) / 8 >= 4) * HIGH_ROW) |               \
       (((pos) % 8 >= 4) * HIGH_COLUMN) | (((pos) / 8 >= 2 || (pos) % 8 >= 2) * OUTSIDE_2X2) | MIXED_FLAG(pos))        \
      << 6))
static const uint16_t location[64] = {
    Z(0),  Z(1),  Z(8),  Z(16), Z(9),  Z(2),  Z(3),  Z(10), Z(17), Z(24), Z(32), Z(25), Z(18), Z(11), Z(4),  Z(5),
    Z(12), Z(19), Z(26), Z(33), Z(40), Z(48), Z(41), Z(34), Z(27), Z(20), Z(13), Z(6),  Z(7),  Z(14), Z(21), Z(28),
    Z(35), Z(42), Z(49), Z(56), Z(57), Z(50), Z(43), Z(36), Z(29), Z(22), Z(15), Z(23), Z(30), Z(37), Z(44), Z(51),
    Z(58), Z(59), Z(52), Z(45), Z(38), Z(31), Z(39), Z(46), Z(53), Z(60), Z(61), Z(54), Z(47), Z(55), Z(62), Z(63)};
#undef Z
#undef MIXED_FLAG

static int header(jscan *s, const uint8_t *p, size_t len)
{
    if (len < 4 || be16(p) != 0xffd8)
        return 0;
    s->end = p + len;
    p += 2;
    unsigned component_id[3] = {0};
    int adobe_transform = -1;
    while ((size_t)(s->end - p) >= 4) {
        if (*p++ != 255)
            return 0;
        while (*p == 255 && (size_t)(s->end - p) > 3)
            p++;
        unsigned marker = *p++;
        size_t size = be16(p);
        if (size < 2 || size > (size_t)(s->end - p))
            return 0;
        const uint8_t *q = p + 2;
        p += size;
        size -= 2;
        switch (marker) {
        case 0xdb:
            while (q < p) {
                unsigned spec = *q++, id = spec & 15u, precision = spec >> 4;
                if (id >= 4 || precision > 1 || (size_t)(p - q) < (64u << precision))
                    return 0;
                if (precision) {
                    if (!s->wide_quant && !(s->wide_quant = calloc(1, sizeof(*s->wide_quant))))
                        return 0;
                    /* Flat runs use the DC multiplier directly from the narrow table. */
                    if (be16(q) > 255)
                        return 0;
                    for (unsigned k = 0; k < 64; k++) {
                        unsigned value = be16(q + 2u * k);
                        if (!value)
                            return 0;
                        s->wide_quant->values[id][k] = (uint16_t)value;
                        s->wide_quant->narrow[id][k] = (uint8_t)(value > 255 ? 255 : value);
                    }
                    s->wide_quant->mask |= 1u << id;
                    s->quant[id] = s->wide_quant->narrow[id];
                    q += 128;
                    continue;
                }
                if (s->wide_quant)
                    s->wide_quant->mask &= ~(1u << id);
                /* These 8-bit tables are already in JPEG zigzag order. */
                if (memchr(q, 0, 64))
                    return 0;
                s->quant[id] = q;
                q += 64;
            }
            break;
        case 0xc4:
            while (q < p) {
                unsigned id = *q++;
                if ((id >> 4) > 1 || (id & 15u) >= 4)
                    return 0;
                unsigned look = s->w && (uint64_t)s->w * s->h <= 65536 ? SHORT_LOOK : LOOK;
                int used = install_huffman(s, id >> 4, id & 15u, q, (size_t)(p - q), look);
                if (!used)
                    return 0;
                q += used;
            }
            break;
        case 0xc2:
        case 0xca:
            /* A progressive frame completes its coefficient scans before its
             * rows are available. Large YCbCr images can then stream band by band. */
            s->progressive_420 = size == 15 && q[0] == 8 && q[5] == 3 && q[7] == 0x22 &&
                                 q[10] == 0x11 && q[13] == 0x11 &&
                                 (uint64_t)be16(q + 1) * be16(q + 3) >= 262144;
            return 0;
        case 0xc0:
        case 0xc1:
            if (s->w || size < 6 || q[0] != 8 || (q[5] != 1 && q[5] != 3) || size != 6u + 3u * q[5])
                return 0;
            s->h = be16(q + 1);
            s->w = be16(q + 3);
            if (!s->w || !s->h)
                return 0;
            if ((uint64_t)s->w * s->h > TOKS_IMG_MAX_PIXELS)
                return TOKS_IMG_E_LIMIT;
            s->components = q[5];
            unsigned sampling = q[7];
            s->single_row = s->components == 1 || sampling == 0x21 ||
                            (sampling == 0x11 && (uint64_t)s->w * s->h <= 65536);
            s->scale = s->components == 3 && sampling != 0x11 ? 2u : 1u;
            for (unsigned c = 0; c < s->components; c++) {
                component_id[c] = q[6 + 3 * c];
                unsigned factor = q[7 + 3 * c];
                if (s->components == 1) {
                    /* A single-component scan always codes one 8x8 block per MCU. */
                    if (!(factor >> 4) || (factor >> 4) > 4 || !(factor & 15u) || (factor & 15u) > 4)
                        return 0;
                } else if (component_id[c] != c + 1 ||
                           (c ? factor != 0x11 : factor != 0x11 && factor != 0x21 && factor != 0x22)) {
                    return 0;
                }
                s->qid[c] = q[8 + 3 * c];
                if (s->qid[c] >= 4)
                    return 0;
            }
            break;
        case 0xdd:
            if (size != 2)
                return 0;
            s->until_restart = s->restart_interval = be16(q);
            break;
        case 0xee:
            if (size >= 5 && !memcmp(q, "Adobe", 5)) {
                if (size < 12)
                    return 0;
                adobe_transform = q[11];
            }
            break;
        case 0xda:
            if (adobe_transform >= 0 && adobe_transform != (s->components == 1 ? 0 : 1))
                return 0;
            if (!s->w || size != 4u + 2u * s->components || q[0] != s->components || q[size - 3] || q[size - 2] != 63 ||
                q[size - 1])
                return 0;
            for (unsigned c = 0; c < s->components; c++) {
                unsigned tag = q[2 + c * 2];
                s->dcid[c] = tag >> 4;
                s->acid[c] = tag & 15u;
                if (q[1 + c * 2] != component_id[c] || s->dcid[c] >= 4 || s->acid[c] >= 4 ||
                    !s->tables[0][s->dcid[c]] || !s->tables[1][s->acid[c]] || !s->quant[s->qid[c]])
                    return 0;
            }
            for (unsigned c = 0; c < s->components; c++) {
                s->component[c].dc = s->tables[0][s->dcid[c]];
                s->component[c].ac = s->tables[1][s->acid[c]];
                s->component[c].packets = s->ac_packets[s->acid[c]];
                s->component[c].quant = s->quant[s->qid[c]];
                s->unit_quant[c] = 1;
                s->small_quant[c] = 1;
                for (unsigned k = 0; k < 64; k++) {
#if (defined(TIMG_ARCH_ARM64) && defined(__linux__)) || defined(TIMG_JPEG_AVX2_ONLY)
                    s->natural_quant[c][location[k] & 63u] = s->component[c].quant[k];
#endif
                    s->unit_quant[c] &= s->component[c].quant[k] == 1;
                    s->small_quant[c] &= s->component[c].quant[k] <= 16;
                }
            }
            /* One entirely unchanged MCU: DC delta zero and immediate EOB in
             * every block. Match its whole prefix before reconstructing it. */
            for (unsigned c = 0; c < s->components; c++) {
                unsigned reps = c ? 1u : s->single_row ? s->scale : s->scale * s->scale;
                for (unsigned r = 0; r < reps; r++)
                    for (unsigned kind = 0; kind < 2; kind++) {
                        const jtable *t = s->tables[kind][kind ? s->acid[c] : s->dcid[c]];
                        unsigned width = t->zero_width, code = t->zero_code;
                        if (!width || s->flat_len + width > 32) {
                            s->flat_len = 33;
                            break;
                        }
                        s->flat_len += width;
                        s->flat_code = (s->flat_code << width) | code;
                    }
            }
            if (s->single_row && (uint64_t)(s->end - p) >
                    (uint64_t)s->w * s->h / (s->components == 3 && s->scale == 1 ? 8u : 3u))
                s->flat_len = 33;
            s->p = p;
            return 1;
        default:
            if (marker != 0xfe && !(marker >= 0xe0 && marker <= 0xef))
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
    /* Check a whole word for marker bytes. Up to six clean bytes fit in
     * the reservoir. A word containing FF takes the shorter paths below. */
    if ((size_t)(s->end - s->p) >= 8) {
        uint64_t word;
        memcpy(&word, s->p, 8);
        uint64_t inv = ~word;
        if (!((inv - UINT64_C(0x0101010101010101)) & ~inv & UINT64_C(0x8080808080808080))) {
#if defined(TIMG_ARCH_ARM64) && defined(__linux__)
#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_BIG_ENDIAN__
            word = __builtin_bswap64(word);
#endif
            /* The marker check already loaded this word. Append every whole
             * byte that fits, clearing the unused low bits of the reservoir. */
            unsigned n = s->nbits;
            unsigned bytes = (64 - n) >> 3;
            s->bits |= (word >> n) & (UINT64_MAX << ((0u - n) & 7u));
            s->p += bytes;
            s->nbits = n + 8 * bytes;
#else
            uint64_t chunk = ((uint64_t)be16(s->p) << 32) | ((uint64_t)be16(s->p + 2) << 16) | be16(s->p + 4);
            if (s->nbits <= 16) {
                s->bits |= chunk << (16u - s->nbits);
                s->p += 6;
                s->nbits += 48;
            } else {
                s->bits |= (chunk >> 8) << (24u - s->nbits);
                s->p += 5;
                s->nbits += 40;
            }
#endif
            return;
        }
    }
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
    if (s->nbits >= t->look) {
        unsigned f = t->fast[peek(s, t->look)];
        if (f) {
            s->bits <<= f >> 8;
            s->nbits -= f >> 8;
            return (int)(f & 255);
        }
    }
    for (unsigned k = s->nbits < t->look ? 1u : t->look + 1u; k <= 16 && k <= s->nbits; k++) {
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

static inline __attribute__((always_inline)) int token(jscan *s, const jtable *t, int *val, unsigned look)
{
    if (s->nbits < look)
        refill(s);
    unsigned packed = t->combined[peek(s, look)];
    unsigned used = packed >> 24;
    if (used && used <= s->nbits) {
        s->bits <<= used;
        s->nbits -= used;
        *val = ((int16_t)(packed << 4)) >> 4;
        unsigned eob = (packed >> 12) & 15u;
        return (int)(((packed >> 16) & 255u) | (eob <= s->nbits ? eob << 8 : 0u));
    }
    if (look < LOOK && used >= 128u) {
        unsigned width = used - 128u, code = (packed >> 16) & 255u, bits = code & 15u;
        if (s->nbits < width + bits)
            refill(s);
        if (s->nbits >= width + bits) {
            unsigned value = peek(s, width + bits) & ((1u << bits) - 1u);
            s->bits <<= width + bits;
            s->nbits -= width + bits;
            *val = value < (1u << (bits - 1)) ? (int)value + 1 - (1 << bits) : (int)value;
            return (int)code;
        }
    }
    return slow_token(s, t, val);
}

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

#if defined(TIMG_ARCH_ARM64)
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
static inline __attribute__((always_inline)) void half_axis(const int16x4_t in[8], int16x4_t out[8], unsigned shift,
                                                            unsigned low)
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
static inline __attribute__((always_inline)) void packed_axis(int16x8_t in[8], int16x8_t res[8], unsigned shift,
                                                              unsigned low)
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
static inline int idct(const int16_t *v, uint8_t *dst, size_t pitch, unsigned maxrow, unsigned horizontal, unsigned sum)
{
    int16x8_t col[8] = {0}, tmp[8];
    if (horizontal < 16) {
        /* Only four columns contain coefficients. Transform those columns
         * and transpose the resulting 8-by-4 rectangle for the row pass. */
        int16x4_t in[8], out[8];
        for (unsigned i = 0; i < 8; i++)
            in[i] = vld1_s16(v + 8 * i);
        half_axis(in, out, 11, maxrow < 4);
        int16x8x2_t a = vtrnq_s16(vcombine_s16(out[0], out[4]), vcombine_s16(out[1], out[5]));
        int16x8x2_t b = vtrnq_s16(vcombine_s16(out[2], out[6]), vcombine_s16(out[3], out[7]));
        for (unsigned i = 0; i < 2; i++) {
            int32x4x2_t t = vtrnq_s32(vreinterpretq_s32_s16(a.val[i]), vreinterpretq_s32_s16(b.val[i]));
            col[i] = vreinterpretq_s16_s32(t.val[0]);
            col[i + 2] = vreinterpretq_s16_s32(t.val[1]);
        }
    } else {
        for (unsigned i = 0; i < 8; i++)
            col[i] = vld1q_s16(v + 8 * i);
        packed_axis(col, tmp, 11, maxrow < 4);
        transpose8(tmp, col);
    }
    packed_axis(col, tmp, 18, horizontal < 16);
    transpose8(tmp, col);
    if (sum > 1400u) {
        /* Extreme reconstructed values can hit a codec-specific range-limit
         * behavior. Use the wide reconstruction for that block. */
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

/* When the only frequencies are DC, (1,0) and (0,1), the horizontal
 * contribution is constant across all rows. Shift it into first-pass units
 * before the addition; the discarded low bits cannot affect the result. */
static inline void idct_axes(int dc, int horizontal, int vertical, uint8_t *dst, size_t pitch)
{
    const int16x8_t freq = {11363, 9633, 6437, 2260, -2260, -6437, -9633, -11363};
    int32x4_t base = vdupq_n_s32((dc + 1024) * 8192 + 1024);
    int32x4_t a = vmlal_n_s16(base, vget_low_s16(freq), (int16_t)vertical);
    int32x4_t b = vmlal_high_n_s16(base, freq, (int16_t)vertical);
    int16_t rows[8];
    vst1q_s16(rows, vcombine_s16(vshrn_n_s32(a, 11), vshrn_n_s32(b, 11)));
    int32x4_t bias = vdupq_n_s32(32768);
    a = vmlal_n_s16(bias, vget_low_s16(freq), (int16_t)horizontal);
    b = vmlal_high_n_s16(bias, freq, (int16_t)horizontal);
    int16x8_t col = vcombine_s16(vshrn_n_s32(a, 11), vshrn_n_s32(b, 11));
    for (unsigned i = 0; i < 8; i++)
        vst1_u8(dst + i * pitch, vqshrun_n_s16(vaddq_s16(col, vdupq_n_s16(rows[i])), 5));
}

#if defined(__linux__)
/* If the only mixed frequency is (1,1), the vertical transform changes
 * at most two horizontal coefficients per row. All other contributions
 * to the horizontal transform are identical across its eight rows. */
static void idct_low_cross(const int16_t *v, uint8_t *dst, size_t pitch)
{
    const int16x8_t f1 = {11363, 9633, 6437, 2260, -2260, -6437, -9633, -11363};
    const int16x8_t f2 = {10703, 4433, -4433, -10703, -10703, -4433, 4433, 10703};
    const int16x8_t f3 = {9633, -2259, -11362, -6436, 6436, 11362, 2259, -9633};
    int32x4_t center = vdupq_n_s32((v[0] + 1024) * 8192 + 1024);
    int32x4_t lo = vmlal_n_s16(center, vget_low_s16(f1), v[8]);
    int32x4_t hi = vmlal_high_n_s16(center, f1, v[8]);
    lo = vmlal_n_s16(lo, vget_low_s16(f2), v[16]);
    hi = vmlal_high_n_s16(hi, f2, v[16]);
    lo = vmlal_n_s16(lo, vget_low_s16(f3), v[24]);
    hi = vmlal_high_n_s16(hi, f3, v[24]);
    int16_t rows[8];
    vst1q_s16(rows, vcombine_s16(vshrn_n_s32(lo, 11), vshrn_n_s32(hi, 11)));
    lo = vdupq_n_s32(32768);
    hi = lo;
    if (!v[9]) {
        lo = vmlal_n_s16(lo, vget_low_s16(f1), v[1]);
        hi = vmlal_high_n_s16(hi, f1, v[1]);
    }
    lo = vmlal_n_s16(lo, vget_low_s16(f2), v[2]);
    hi = vmlal_high_n_s16(hi, f2, v[2]);
    lo = vmlal_n_s16(lo, vget_low_s16(f3), v[3]);
    hi = vmlal_high_n_s16(hi, f3, v[3]);
    if (!v[9]) {
        int16x8_t col = vcombine_s16(vshrn_n_s32(lo, 11), vshrn_n_s32(hi, 11));
        for (unsigned y = 0; y < 8; y++)
            vst1_u8(dst + y * pitch, vqshrun_n_s16(vaddq_s16(col, vdupq_n_s16(rows[y])), 5));
    } else {
        lo = vshlq_n_s32(lo, 2);
        hi = vshlq_n_s32(hi, 2);
        center = vdupq_n_s32(v[1] * 8192);
        int32x4_t a = vmlal_n_s16(center, vget_low_s16(f1), v[9]);
        int32x4_t b = vmlal_high_n_s16(center, f1, v[9]);
        int16_t slope[8];
        vst1q_s16(slope, vcombine_s16(vrshrn_n_s32(a, 11), vrshrn_n_s32(b, 11)));
        for (unsigned y = 0; y < 8; y++) {
            int32x4_t base = vdupq_n_s32((int)rows[y] * 8192);
            a = vmlal_n_s16(vaddq_s32(lo, base), vget_low_s16(f1), slope[y]);
            b = vmlal_high_n_s16(vaddq_s32(hi, base), f1, slope[y]);
            int16x8_t pixels = vcombine_s16(vmovn_s32(vshrq_n_s32(a, 18)), vmovn_s32(vshrq_n_s32(b, 18)));
            vst1_u8(dst + y * pitch, vqmovun_s16(pixels));
        }
    }
}
#endif

#else
#include "jpeg_x86.h"
#endif

/* Reuse the vector IDCT for coefficients retained across progressive scans.
 * The wide scalar transform handles unusual precision and output ranges. */
static int timg_jpeg_reconstruct_simd(const int16_t *coeff, const uint16_t *quant, uint8_t *dst, size_t pitch)
{
    int16_t natural[64];
#if (defined(TIMG_ARCH_ARM64) && defined(__linux__)) || defined(TIMG_JPEG_AVX2_ONLY)
#if defined(TIMG_JPEG_AVX2_ONLY)
    __m128i rest = _mm_insert_epi16(_mm_loadu_si128((const void *)(coeff + 8)), 0, 1);
    for (unsigned i = 16; i < 64; i += 8)
        rest = _mm_or_si128(rest, _mm_loadu_si128((const void *)(coeff + i)));
    int sparse = !coeff[7] && _mm_testz_si128(rest, rest);
#else
    int16x8_t rest = vsetq_lane_s16(0, vld1q_s16(coeff + 8), 1);
    for (unsigned i = 16; i < 64; i += 8)
        rest = vorrq_s16(rest, vld1q_s16(coeff + i));
    int sparse = !coeff[7] && !vmaxvq_u16(vreinterpretq_u16_s16(rest));
#endif
    if (sparse) {
        static const uint8_t positions[8] = {0, 1, 8, 16, 9, 2, 3, 24};
        unsigned sum = 0;
        for (unsigned i = 0; i < 8; i++) {
            unsigned k = i == 7 ? 9 : i;
            int product = coeff[k] * (int)quant[k];
            sum += (unsigned)abs(product);
            if (sum > 1400)
                break;
            natural[positions[i]] = (int16_t)product;
        }
        if (sum <= 1400) {
            idct_low_cross(natural, dst, pitch);
            return 1;
        }
    }
#endif
#if defined(TIMG_ARCH_ARM64)
    static const uint8_t order[128] = {
        0,   1,   2,   3,   10,  11,  12,  13,  28, 29, 30,  31,  54,  55,  56,  57,  4,   5,   8,   9,   14,  15,
        26,  27,  32,  33,  52,  53,  58,  59,  84, 85, 6,   7,   16,  17,  24,  25,  34,  35,  50,  51,  60,  61,
        82,  83,  86,  87,  18,  19,  22,  23,  36, 37, 48,  49,  62,  63,  80,  81,  88,  89,  106, 107, 20,  21,
        38,  39,  46,  47,  64,  65,  78,  79,  90, 91, 104, 105, 108, 109, 40,  41,  44,  45,  66,  67,  76,  77,
        92,  93,  102, 103, 110, 111, 120, 121, 42, 43, 68,  69,  74,  75,  94,  95,  100, 101, 112, 113, 118, 119,
        122, 123, 70,  71,  72,  73,  96,  97,  98, 99, 114, 115, 116, 117, 124, 125, 126, 127};
    uint8x16x4_t lower, upper;
    uint16x8_t maximum = vdupq_n_u16(0);
    uint32x4_t sum = vdupq_n_u32(0);
    for (unsigned i = 0; i < 8; i++) {
        int16x8_t v = vld1q_s16(coeff + 8 * i);
        uint16x8_t uq = vld1q_u16(quant + 8 * i);
        if (vmaxvq_u16(uq) > INT16_MAX)
            return 0;
        int16x8_t q = vreinterpretq_s16_u16(uq);
        int16x8_t product =
            vcombine_s16(vqmovn_s32(vmull_s16(vget_low_s16(v), vget_low_s16(q))), vqmovn_s32(vmull_high_s16(v, q)));
        uint16x8_t mag = vreinterpretq_u16_s16(vabsq_s16(product));
        maximum = vmaxq_u16(maximum, mag);
        sum = vpadalq_u16(sum, mag);
        if (i < 4)
            lower.val[i] = vreinterpretq_u8_s16(product);
        else
            upper.val[i - 4] = vreinterpretq_u8_s16(product);
    }
    unsigned total = vaddvq_u32(sum);
    if (total > 5600 || vmaxvq_u16(maximum) > 2047)
        return 0;
    for (unsigned i = 0; i < 8; i++) {
        uint8x16_t indices = vld1q_u8(order + 16 * i);
        uint8x16_t row = vqtbl4q_u8(lower, indices);
        row = vqtbx4q_u8(row, upper, vsubq_u8(indices, vdupq_n_u8(64)));
        vst1q_s16(natural + 8 * i, vreinterpretq_s16_u8(row));
    }
#elif defined(TIMG_JPEG_AVX2_ONLY)
    unsigned total = 0;
    for (unsigned k = 0; k < 64; k++) {
        int value = (int)coeff[k] * quant[k];
        if (value < -2048 || value > 2047)
            return 0;
        natural[location[k] & 63u] = (int16_t)value;
        total += (unsigned)abs(value);
    }
    if (total > 5600)
        return 0;
#else
    static const uint16_t order[64] = {0,  1,  5,  6,  14, 15, 27, 28, 2,  4,  7,  13, 16, 26, 29, 42,
                                       3,  8,  12, 17, 25, 30, 41, 43, 9,  11, 18, 24, 31, 40, 44, 53,
                                       10, 19, 23, 32, 39, 45, 52, 54, 20, 22, 33, 38, 46, 51, 55, 60,
                                       21, 34, 37, 47, 50, 56, 59, 61, 35, 36, 48, 49, 57, 58, 62, 63};
    __m512i a = _mm512_loadu_si512(coeff), b = _mm512_loadu_si512(coeff + 32);
    __m512i qa = _mm512_loadu_si512(quant), qb = _mm512_loadu_si512(quant + 32);
    if (_mm512_movepi16_mask(_mm512_or_si512(qa, qb)))
        return 0;
    __m512i hi_a = _mm512_mulhi_epi16(a, qa), hi_b = _mm512_mulhi_epi16(b, qb);
    a = _mm512_mullo_epi16(a, qa);
    b = _mm512_mullo_epi16(b, qb);
    if (_mm512_cmpneq_epi16_mask(hi_a, _mm512_srai_epi16(a, 15)) ||
        _mm512_cmpneq_epi16_mask(hi_b, _mm512_srai_epi16(b, 15)))
        return 0;
    __m512i ma = _mm512_abs_epi16(a), mb = _mm512_abs_epi16(b);
    if (_mm512_cmpgt_epu16_mask(_mm512_max_epu16(ma, mb), _mm512_set1_epi16(2047)))
        return 0;
    unsigned total =
        (unsigned)_mm512_reduce_add_epi32(_mm512_madd_epi16(_mm512_add_epi16(ma, mb), _mm512_set1_epi16(1)));
    if (total > 5600)
        return 0;
    _mm512_storeu_si512(natural, _mm512_permutex2var_epi16(a, _mm512_loadu_si512(order), b));
    _mm512_storeu_si512(natural + 32, _mm512_permutex2var_epi16(a, _mm512_loadu_si512(order + 32), b));
#endif
    if (total == (unsigned)abs(natural[0])) {
        uint8_t value = clip(128 + ((natural[0] + 4) >> 3));
        for (unsigned y = 0; y < 8; y++)
            memset(dst + y * pitch, value, 8);
        return 1;
    }
    return idct(natural, dst, pitch, 4, 16, total);
}

static inline int finish_sequential(const int16_t *v, uint8_t *dst, size_t pitch, unsigned flags, unsigned sum)
{
    int dc = v[0];
    /* Bounds the first pass below 32768 after its 11-bit shift and the
     * second pass inside int32. Quantized DC and AC were bounded above. */
    if (sum > 5600u)
        return 0;
    if (!(flags & OUTSIDE_2X2) && !v[9] && sum <= 1400u) {
        idct_axes(dc, v[1], v[8], dst, pitch);
        return 1;
    }
    if (!(flags & OUTSIDE_2X2) && (flags & (VERTICAL | HORIZONTAL)) == (VERTICAL | HORIZONTAL) && sum <= 1400u) {
        idct2(v, dst, pitch);
        return 1;
    }
#if (defined(TIMG_ARCH_ARM64) && defined(__linux__)) || defined(TIMG_JPEG_AVX2_ONLY)
    if (!(flags & (HIGH_ROW | HIGH_COLUMN | OTHER_MIXED)) && sum <= 1400) {
        idct_low_cross(v, dst, pitch);
        return 1;
    }
#endif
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

/* Keep the Huffman reader inside the MCU loop. The Linux ARM loop has six
 * direct block calls and benefits from sharing the same instruction cache lines. */
#if !(defined(TIMG_ARCH_ARM64) && defined(__linux__))
__attribute__((always_inline))
#endif
static inline int
block_quant(jscan *s, unsigned c, uint8_t *dst, size_t pitch, int16_t *flat, const uint16_t *wide,
            unsigned dc_look, unsigned ac_look)
{
    *flat = -1;
    int diff;
    int n = token(s, s->component[c].dc, &diff, dc_look);
    if (n < 0 || n > 11)
        return 0;
    int pred = s->predictor[c] + diff;
    if (pred < -2048 || pred > 2047)
        return 0;
    s->predictor[c] = pred;
    const uint8_t *q = s->component[c].quant;
    int dc = pred * (int)(wide ? wide[0] : q[0]);
    /* Conservatively defer out-of-range blocks to the portable decoder. */
    if (dc < -2048 || dc > 2047)
        return 0;
    const jtable *ac = s->component[c].ac;
    const uint64_t *packets = s->component[c].packets;
    int val;
    int code = token(s, ac, &val, ac_look);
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
            int deq = val * (int)(wide ? wide[i] : q[i]);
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
            uint64_t reservoir = s->bits;
            unsigned available = s->nbits;
            while (packets && i < 64) {
                if (available < ac_look) {
                    s->bits = reservoir;
                    s->nbits = available;
                    refill(s);
                    reservoir = s->bits;
                    available = s->nbits;
                    if (available < ac_look)
                        break;
                }
                uint64_t packet = packets[reservoir >> (64 - ac_look)];
                unsigned width = (unsigned)(packet >> 48) & 255u;
                unsigned last = i + ((unsigned)(packet >> 32) & 255u);
                /* Let token() decide the boundary if the prefix looks ahead
                 * into the next block. No bits from that block are consumed. */
                if (!width || last >= 64)
                    break;
                unsigned first = i + ((unsigned)(packet >> 40) & 255u);
                int a = ((int16_t)(packet << 4) >> 4) * (int)(wide ? wide[first] : q[first]);
                int b = ((int16_t)(packet >> 12) >> 4) * (int)(wide ? wide[last] : q[last]);
                if (((unsigned)(a + 2048) | (unsigned)(b + 2048)) > 4095u)
                    return 0;
                unsigned pa = location[first], pb = location[last];
                flags |= (pa | pb) >> 6;
                /* Single-symbol entries alias the two destinations and have
                 * b == 0. Write the real first coefficient last. */
                v[pb & 63] = (int16_t)b;
                v[pa & 63] = (int16_t)a;
                sum += (unsigned)(abs(a) + abs(b));
                i = last + 1;
                reservoir <<= width;
                available -= width;
                if (i == 64)
                    break;
                unsigned tail = (unsigned)(packet >> 56);
                if (tail) {
                    reservoir <<= tail;
                    available -= tail;
                    i = 64;
                    break;
                }
            }
            s->bits = reservoir;
            s->nbits = available;
            if (i == 64)
                break;
            code = token(s, ac, &val, ac_look);
        }
    }

    return finish_sequential(v, dst, pitch, flags, sum);
}

static __attribute__((noinline)) int custom_block(jscan *s, unsigned c, uint8_t *dst, size_t pitch, int16_t *flat)
{
    const jpeg_component *component = &s->component[c];
    if (component->dc->look == SHORT_LOOK && component->ac->look == SHORT_LOOK)
        return block_quant(s, c, dst, pitch, flat, NULL, SHORT_LOOK, SHORT_LOOK);
    return block_quant(s, c, dst, pitch, flat, NULL, component->dc->look, component->ac->look);
}

static inline int block(jscan *s, unsigned c, uint8_t *dst, size_t pitch, int16_t *flat)
{
    if (s->wide_quant && (s->wide_quant->mask & (1u << s->qid[c])))
        return block_quant(s, c, dst, pitch, flat, s->wide_quant->values[s->qid[c]], s->component[c].dc->look,
                           s->component[c].ac->look);
#if defined(TIMG_JPEG_COMPACT_TABLES)
    if (!s->custom && s->component[c].ac->look == COMPACT_LOOK)
        return block_quant(s, c, dst, pitch, flat, NULL, COMPACT_LOOK, COMPACT_LOOK);
#endif
    if (s->custom)
        return custom_block(s, c, dst, pitch, flat);
    return block_quant(s, c, dst, pitch, flat, NULL, LOOK, LOOK);
}

#if defined(TIMG_ARCH_X86_64) && !defined(TIMG_JPEG_AVX2_ONLY)
/* Strip entropy byte stuffing once for the unit-quantizer block reader. The
 * longest 8-bit sequential block needs fewer than 256 bytes, even if every
 * coefficient uses a 16-bit Huffman prefix. Padded lookahead is checked at
 * each block boundary before any resulting pixels are returned. */
/* Keep one 0xff and discard its stuffed zero. The marker is left for
 * the scalar tail. The one-byte overlap also covers block boundaries. */
__attribute__((target("avx512vbmi2"))) static size_t unstuff_wide(const uint8_t **cursor, const uint8_t *end,
                                                                  uint8_t *out)
{
    const uint8_t *p = *cursor;
    size_t size = 0;
    uint64_t carry = 0;
    while (end - p >= 65) {
        __m512i v = _mm512_loadu_si512(p);
        uint64_t ff = _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(-1));
        uint64_t zero = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p + 1), _mm512_setzero_si512());
        if (ff & ~zero)
            break;
        uint64_t drop = (ff << 1) | carry;
        if (!drop)
            _mm512_storeu_si512(out + size, v);
        else
            _mm512_mask_compressstoreu_epi8(out + size, ~drop, v);
        size += 64u - (unsigned)__builtin_popcountll(drop);
        carry = ff >> 63;
        p += 64;
    }
    *cursor = p + carry;
    return size;
}

#elif defined(TIMG_JPEG_AVX2_ONLY)
static size_t unstuff_avx2(const uint8_t **cursor, const uint8_t *end, uint8_t *out)
{
    const uint8_t *p = *cursor;
    size_t size = 0;
    while (end - p >= 33) {
        __m256i bytes = _mm256_loadu_si256((const __m256i *)p);
        unsigned mask = (unsigned)_mm256_movemask_epi8(_mm256_cmpeq_epi8(bytes, _mm256_set1_epi8(-1)));
        unsigned count = mask ? (unsigned)__builtin_ctz(mask) : 32;
        if (mask && p[count + 1])
            break;
        _mm256_storeu_si256((__m256i *)(out + size), bytes);
        size += count + (mask != 0);
        p += count + 2 * (mask != 0);
    }
    *cursor = p;
    return size;
}
#else
static size_t unstuff_neon(const uint8_t **cursor, const uint8_t *end, uint8_t *out)
{
    const uint8_t *p = *cursor;
    size_t size = 0;
    while (end - p >= 17) {
        uint8x16_t bytes = vld1q_u8(p);
        uint8x16_t flags = vceqq_u8(bytes, vdupq_n_u8(255));
        uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(flags), 4)), 0);
        if (!mask) {
            vst1q_u8(out + size, bytes);
            size += 16;
            p += 16;
        } else {
            unsigned count = (unsigned)__builtin_ctzll(mask) / 4;
            if (p[count + 1])
                break;
            vst1q_u8(out + size, bytes);
            p += count + 2;
            size += count + 1;
        }
    }
    *cursor = p;
    return size;
}
#endif

static int prepare_clean_data(jscan *s, uint64_t block_count)
{
    const uint8_t *p = s->p;
    size_t capacity = (size_t)(s->end - p);
    /* Even a fully stuffed 8-bit block consumes at most 418 bytes. Ignore
     * this fast path for large unrelated trailers after the entropy data. */
    if (capacity > SIZE_MAX - 264 || capacity > block_count * 420 + 2)
        return 0;
    uint8_t *clean = malloc(capacity + 264);
    if (!clean)
        return 0;
    size_t n = 0;
#if defined(TIMG_ARCH_ARM64)
    n = unstuff_neon(&p, s->end, clean);
#elif defined(TIMG_JPEG_AVX2_ONLY)
    n = unstuff_avx2(&p, s->end, clean);
#else
    if (__builtin_cpu_supports("avx512vbmi2"))
        n = unstuff_wide(&p, s->end, clean);
#endif
    while (p < s->end) {
        const uint8_t *mark = memchr(p, 255, (size_t)(s->end - p));
        if (!mark)
            break;
        size_t run = (size_t)(mark - p);
        memcpy(clean + n, p, run);
        n += run;
        if (s->end - mark < 2 || mark[1]) {
            if (s->end - mark < 2 || mark[1] != 217)
                break;
            memset(clean + n, 0, 264);
            s->dense_data = clean;
            s->dense_length = n * UINT64_C(8);
            s->p = mark;
            return 1;
        }
        clean[n++] = 255;
        p = mark + 2;
    }
    free(clean);
    return 0;
}

static int prepare_dense_stream(jscan *s)
{
    size_t pixels = (size_t)s->w * s->h;
    unsigned mcu_height = s->single_row ? 8 : 8 * s->scale;
    unsigned blocks = s->components == 1 ? 1 : (s->single_row ? s->scale : s->scale * s->scale) + 2;
    uint64_t block_count = (uint64_t)s->cols * ((s->h + mcu_height - 1) / mcu_height) * blocks;
    if (!s->wide_quant && s->custom && pixels <= 65536 && !s->restart_interval && prepare_clean_data(s, block_count)) {
        s->custom_dense = 1;
        return 1;
    }

#if defined(TIMG_ARCH_ARM64)
    /* Unstuffing the entropy stream pays off on dense, lightly quantized scans. */
    if (s->unit_quant[0] && (size_t)(s->end - s->p) < pixels / 2)
        return 0;
#endif
    for (unsigned i = 0; i < s->components; i++) {
#if defined(TIMG_ARCH_ARM64)
        if (!s->unit_quant[i]) {
#if defined(__linux__)
            int full_chroma = s->components == 3 && s->scale == 1;
            int dense_thumbnail = s->single_row && ((s->components == 3 && (size_t)(s->end - s->p) > pixels / 2) ||
                                                    (s->components == 1 && (size_t)(s->end - s->p) > pixels / 3));
            if (!dense_thumbnail && (pixels < (1u << 22) || full_chroma))
                return 0;
#else
            return 0;
#endif
        }
#endif
        if (!s->component[i].ac->dense || s->component[i].dc->look != LOOK || !s->small_quant[i])
            return 0;
        if (!s->unit_quant[i] && (size_t)(s->end - s->p) < pixels / 3) {
#if defined(TIMG_JPEG_AVX2_ONLY)
            /* A large color scan amortizes unstuffing even at lower bit rates.
             * Its unchanged MCU runs are still filled in one operation. */
            if (s->components == 3 && pixels >= (1u << 20) && (size_t)(s->end - s->p) >= pixels / 12)
                continue;
#endif
            return 0;
        }
    }
    /* A small image visits each prefix too rarely to amortize fetching the wider table. */
    int small = pixels <= 65536;
#if defined(TIMG_ARCH_X86_64)
    /* Dense scans amortize a wider prefix over many coefficients per block. */
    if (s->unit_quant[0] && (uint64_t)(s->end - s->p) > 40u * block_count)
        small = 0;
#endif
    s->dense_shift = 32u - (small ? SMALL_DENSE_BITS : DENSE_BITS);
    for (unsigned i = 0; i < s->components; i++)
        s->dense_tables[i] = small ? s->common->small_ac[s->acid[i]] : s->component[i].ac->dense;
#if defined(TIMG_ARCH_X86_64)
    if (small) {
        for (unsigned id = 0; id < (s->components == 1 ? 1u : 2u); id++)
            for (unsigned i = 0; i < (1u << SMALL_DENSE_BITS); i += 64 / sizeof(dense_entry))
                __builtin_prefetch(s->common->small_ac[id] + i);
    }
#endif
    if (s->restart_interval)
        return 0;
    return prepare_clean_data(s, block_count);
}

static inline uint32_t dense_peek(const uint8_t *data, uint64_t pos)
{
    uint64_t word;
    memcpy(&word, data + (pos >> 3), 8);
    return (uint32_t)((__builtin_bswap64(word) << (pos & 7u)) >> 32);
}

static inline int dense_symbol(const jtable *t, uint32_t window, unsigned *width)
{
    unsigned f = t->fast[window >> (32 - LOOK)];
    if (f) {
        *width = f >> 8;
        return (int)(f & 255u);
    }
    for (unsigned k = LOOK + 1; k <= 16; k++) {
        unsigned i = (window >> (32 - k)) - t->first[k];
        if (i < t->count[k]) {
            *width = k;
            return t->symbols[t->base[k] + i];
        }
    }
    return -1;
}

static inline int dense_amplitude(uint32_t window, unsigned width, unsigned size)
{
    if (!size)
        return 0;
    unsigned v = (window << width) >> (32 - size);
    return v < (1u << (size - 1)) ? (int)v + 1 - (1 << size) : (int)v;
}

static inline int clean_symbol(const jtable *t, uint32_t window, unsigned *used, int *value)
{
    unsigned look = t->look;
    uint32_t packed = t->combined[window >> (32 - look)];
    unsigned width = packed >> 24, code = (packed >> 16) & 255u;
    if (width && width < 128) {
        *used = width;
        *value = (int16_t)(packed << 4) >> 4;
        return (int)(code | (((packed >> 12) & 15u) << 8));
    }
    if (width)
        width -= 128;
    else {
        unsigned entry = t->fast[window >> (32 - look)];
        if (entry) {
            width = entry >> 8;
            code = entry & 255u;
        } else {
            for (width = look + 1; width <= 16; width++) {
                unsigned i = (window >> (32 - width)) - t->first[width];
                if (i < t->count[width]) {
                    code = t->symbols[t->base[width] + i];
                    break;
                }
            }
            if (width > 16)
                return -1;
        }
    }
    unsigned bits = code & 15u;
    *used = width + bits;
    *value = dense_amplitude(window, width, bits);
    return (int)code;
}

static inline __attribute__((always_inline)) int custom_clean_block(jscan *s, unsigned c, uint8_t *dst, size_t pitch,
                                                                    int16_t *flat, const uint16_t *wide)
{
    const jpeg_component *comp = &s->component[c];
    uint64_t pos = s->dense_pos;
    const uint8_t *data = s->dense_data;
    unsigned used = 0;
    int value = 0;
    const uint8_t *next = data + (pos >> 3);
    uint64_t reservoir;
    memcpy(&reservoir, next, 8);
    reservoir = __builtin_bswap64(reservoir) << (pos & 7u);
    unsigned available = 64 - (unsigned)(pos & 7u);
    next += 8;
    int code = clean_symbol(comp->dc, (uint32_t)(reservoir >> 32), &used, &value);
    if (code < 0 || code > 11)
        return 0;
    pos += used;
    reservoir <<= used;
    available -= used;
    int pred = s->predictor[c] + value;
    if (pred < -2048 || pred > 2047)
        return 0;
    s->predictor[c] = pred;
    int dc = pred * (int)(wide ? wide[0] : comp->quant[0]);
    if (dc < -2048 || dc > 2047)
        return 0;
    unsigned end_bits = comp->ac->zero_width;
    if (end_bits && (reservoir >> (64 - end_bits)) == comp->ac->zero_code) {
        pos += end_bits;
        if (pos > s->dense_length)
            return 0;
        s->dense_pos = pos;
        uint8_t sample = clip(128 + ((dc + 4) >> 3));
        *flat = sample;
        for (unsigned y = 0; y < 8; y++)
            memset(dst + y * pitch, sample, 8);
        return 1;
    }
    unsigned i = 1, flags = 0, sum = (unsigned)abs(dc);
    int16_t v[64] = {0};
    v[0] = (int16_t)dc;
    while (i < 64) {
        if (available < 32) {
            uint32_t extra;
            memcpy(&extra, next, 4);
            reservoir |= (uint64_t)__builtin_bswap32(extra) << (32 - available);
            next += 4;
            available += 32;
        }
        code = clean_symbol(comp->ac, (uint32_t)(reservoir >> 32), &used, &value);
        if (code < 0)
            return 0;
        reservoir <<= used;
        available -= used;
        if (!code)
            break;
        if ((code & 255) == 240) {
            i += 16;
            if (i > 64)
                return 0;
            continue;
        }
        i += ((unsigned)code >> 4) & 15u;
        if (!(code & 15) || (code & 15) > 10 || i >= 64)
            return 0;
        int coeff = value * (int)(wide ? wide[i] : comp->quant[i]);
        if (coeff < -2048 || coeff > 2047)
            return 0;
        sum += (unsigned)abs(coeff);
        unsigned loc = location[i++];
        v[loc & 63u] = (int16_t)coeff;
        flags |= loc >> 6;
        unsigned eob = (unsigned)code >> 8;
        if (eob && i < 64) {
            reservoir <<= eob;
            available -= eob;
            break;
        }
    }
    s->dense_pos = (uint64_t)(next - data) * 8u - available;
    if (s->dense_pos > s->dense_length)
        return 0;
    *flat = -1;
    return finish_sequential(v, dst, pitch, flags, sum);
}

/* Choose the coefficient order that the vector IDCT consumes. AVX2 and
 * Linux NEON store directly in natural order to avoid a separate permutation. */
static inline unsigned dense_offset(unsigned i)
{
#if defined(TIMG_JPEG_AVX2_ONLY) || (defined(TIMG_ARCH_ARM64) && defined(__linux__))
    return location[i] & 63u;
#else
    return i;
#endif
}

/* AVX2 shares this fill between its early and general end-of-block paths.
 * Keep the single-use fill inline in the other decoder variants. */
#if !defined(TIMG_JPEG_AVX2_ONLY)
__attribute__((always_inline))
#endif
static inline int dense_dc_block(const jscan *s, unsigned c, int dc, uint8_t *dst, size_t pitch, int16_t *flat)
{
    int scaled = dc * s->component[c].quant[0];
    if (scaled < -2048 || scaled > 2047)
        return 0;
    uint8_t sample = clip(128 + ((scaled + 4) >> 3));
    *flat = sample;
    for (unsigned y = 0; y < 8; y++)
        memset(dst + y * pitch, sample, 8);
    return 1;
}

static inline __attribute__((always_inline)) int dense_coefficients(jscan *s, unsigned c, uint8_t *dst, size_t pitch,
                                                                    int16_t *flat, unsigned offset)
{
    *flat = -1;
    uint64_t pos = s->dense_pos;
    const uint8_t *data = s->dense_data;
    unsigned n = 0;
    uint32_t window = dense_peek(data, pos);
    int category = dense_symbol(s->component[c].dc, window, &n);
    if (category < 0 || category > 11)
        return 0;
    int dc = s->predictor[c] + dense_amplitude(window, n, (unsigned)category);
    pos += n + (unsigned)category;
    if (dc < -2048 || dc > 2047)
        return 0;
    s->predictor[c] = dc;
    const uint8_t *next_byte = data + (pos >> 3) + 8;
    uint64_t initial;
    memcpy(&initial, next_byte - 8, 8);
    uint64_t reservoir = __builtin_bswap64(initial) << (pos & 7);
    unsigned available = 64u - (unsigned)(pos & 7);
    const jtable *ac = s->component[c].ac;
#if defined(TIMG_JPEG_AVX2_ONLY)
    if (ac->zero_width && (reservoir >> (64 - ac->zero_width)) == ac->zero_code) {
        s->dense_pos = pos + ac->zero_width;
        return s->dense_pos <= s->dense_length && dense_dc_block(s, c, dc, dst, pitch, flat);
    }
#endif
    int16_t zig[64] = {0};
    zig[0] = (int16_t)dc;
    unsigned i = 1;
    while (i < 64) {
        if (available < 26) {
            uint32_t more;
            memcpy(&more, next_byte, 4);
            next_byte += 4;
            reservoir |= (uint64_t)__builtin_bswap32(more) << (32 - available);
            available += 32;
        }
        window = (uint32_t)(reservoir >> 32);
        dense_entry pair = s->dense_tables[c][window >> offset];
        unsigned entry = (unsigned)pair;
        unsigned width = entry >> 24, code = (entry >> 16) & 255u;
#if defined(TIMG_ARCH_X86_64)
        unsigned advance = code;
        int value = (int16_t)entry;
        if (!width || value == INT16_MIN) {
            if (!width) {
                int sym = dense_symbol(ac, window, &width);
                if (sym < 0)
                    return 0;
                code = (unsigned)sym;
            }
            unsigned bits = code & 15u;
            if (bits > 10 || (!bits && code && code != 240))
                return 0;
            value = dense_amplitude(window, width, bits);
            width += bits;
            advance = code ? 1 + (code >> 4) : 0;
        }
        reservoir <<= width;
        available -= width;
        if (!advance)
            break;
        i += advance;
        if (i > 64)
            return 0;
        zig[dense_offset(i - 1)] = (int16_t)value;
#else
        int value = (int16_t)entry;
        if (!width || value == INT16_MIN) {
            if (!width) {
                int sym = dense_symbol(ac, window, &width);
                if (sym < 0)
                    return 0;
                code = (unsigned)sym;
            }
            unsigned bits = code & 15u;
            if (bits > 10)
                return 0;
            value = dense_amplitude(window, width, bits);
            width += bits;
        }
        reservoir <<= width;
        available -= width;
        if (!code)
            break;
        if (code == 240) {
            if (i + 16 > 64)
                return 0;
            i += 16;
            continue;
        }
        i += code >> 4;
        if (!(code & 15) || (code & 15) > 10 || i >= 64)
            return 0;
        zig[dense_offset(i++)] = (int16_t)value;
#endif
#if defined(TIMG_ARCH_ARM64)
        unsigned next = (unsigned)(pair >> 32);
        if (next && i < 64) {
            unsigned nb = (next >> 16) & 255u;
            if (!nb) {
                reservoir <<= next >> 24;
                available -= next >> 24;
                break;
            }
            i += nb >> 4;
            if (i >= 64)
                return 0;
            zig[dense_offset(i++)] = (int16_t)next;
            reservoir <<= next >> 24;
            available -= next >> 24;
        }
#endif
    }
    pos = (uint64_t)(next_byte - data) * 8u - available;
    s->dense_pos = pos;
    if (pos > s->dense_length)
        return 0;
    if (i == 1)
        return dense_dc_block(s, c, dc, dst, pitch, flat);
#if defined(TIMG_ARCH_ARM64) && defined(__linux__)
    /* Dense scans have quantizers <= 16 and AC magnitudes <= 1023,
     * so the products fit in signed halfwords, including the DC term. */
    uint16x8_t maxval = vdupq_n_u16(0);
    uint32x4_t totals = vdupq_n_u32(0);
    for (unsigned k = 0; k < 64; k += 8) {
        int16x8_t values = vld1q_s16(zig + k);
        if (!s->unit_quant[c])
            values = vmulq_s16(values, vreinterpretq_s16_u16(vld1q_u16(s->natural_quant[c] + k)));
        vst1q_s16(zig + k, values);
        uint16x8_t magnitude = vreinterpretq_u16_s16(vabsq_s16(values));
        maxval = vmaxq_u16(maxval, magnitude);
        totals = vpadalq_u16(totals, magnitude);
    }
    unsigned total = vaddvq_u32(totals);
    if (vmaxvq_u16(maxval) > 2047 || total > 5600)
        return 0;
    return idct(zig, dst, pitch, 4, 16, total);
#elif defined(TIMG_ARCH_ARM64)
    static const uint16_t ones[64] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                      1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                      1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    return timg_jpeg_reconstruct_simd(zig, ones, dst, pitch);
#elif defined(TIMG_JPEG_AVX2_ONLY)
    __m256i sum = _mm256_setzero_si256(), maximum = _mm256_setzero_si256();
    for (unsigned k = 0; k < 64; k += 16) {
        __m256i values = _mm256_loadu_si256((const __m256i *)(zig + k));
        if (!s->unit_quant[c]) {
            values = _mm256_mullo_epi16(values, _mm256_loadu_si256((const __m256i *)(s->natural_quant[c] + k)));
            _mm256_storeu_si256((__m256i *)(zig + k), values);
        }
        __m256i magnitude = _mm256_abs_epi16(values);
        maximum = _mm256_max_epu16(maximum, magnitude);
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(magnitude, _mm256_set1_epi16(1)));
    }
    if (_mm256_movemask_epi8(_mm256_cmpeq_epi16(maximum, _mm256_min_epu16(maximum, _mm256_set1_epi16(2048)))) != -1)
        return 0;
    __m128i half = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    half = _mm_hadd_epi32(half, half);
    unsigned total = (unsigned)_mm_cvtsi128_si32(_mm_hadd_epi32(half, half));
    return total <= 5600 && idct(zig, dst, pitch, i > 10 ? 4u : 0u, i > 14 ? 16u : 0u, total);
#else
    static const uint16_t order[64] = {0,  1,  5,  6,  14, 15, 27, 28, 2,  4,  7,  13, 16, 26, 29, 42,
                                       3,  8,  12, 17, 25, 30, 41, 43, 9,  11, 18, 24, 31, 40, 44, 53,
                                       10, 19, 23, 32, 39, 45, 52, 54, 20, 22, 33, 38, 46, 51, 55, 60,
                                       21, 34, 37, 47, 50, 56, 59, 61, 35, 36, 48, 49, 57, 58, 62, 63};
    __m512i a = _mm512_loadu_si512(zig), b = _mm512_loadu_si512(zig + 32);
    if (!s->unit_quant[c]) {
        const uint8_t *q = s->component[c].quant;
        a = _mm512_mullo_epi16(a, _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)q)));
        b = _mm512_mullo_epi16(b, _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(q + 32))));
        if (_mm512_cmpgt_epu16_mask(_mm512_max_epu16(_mm512_abs_epi16(a), _mm512_abs_epi16(b)),
                                    _mm512_set1_epi16(2047)))
            return 0;
    }
    __m512i sum = _mm512_madd_epi16(_mm512_add_epi16(_mm512_abs_epi16(a), _mm512_abs_epi16(b)), _mm512_set1_epi16(1));
    unsigned total = (unsigned)_mm512_reduce_add_epi32(sum);
    if (total > 5600)
        return 0;
    int16_t v[64];
    _mm512_storeu_si512(v, _mm512_permutex2var_epi16(a, _mm512_loadu_si512(order), b));
    _mm512_storeu_si512(v + 32, _mm512_permutex2var_epi16(a, _mm512_loadu_si512(order + 32), b));
    return idct(v, dst, pitch, i > 10 ? 4u : 0u, i > 14 ? 16u : 0u, total);
#endif
}

static int dense_block(jscan *s, unsigned c, uint8_t *dst, size_t pitch, int16_t *flat)
{
    if (s->custom_dense)
        return custom_clean_block(s, c, dst, pitch, flat, NULL);
    if (s->dense_shift == 32 - SMALL_DENSE_BITS)
        return dense_coefficients(s, c, dst, pitch, flat, 32 - SMALL_DENSE_BITS);
    return dense_coefficients(s, c, dst, pitch, flat, 32 - DENSE_BITS);
}
static uint8_t *plane(jscan *s, unsigned band, unsigned c)
{
    size_t chroma = s->pitch[1] * 8;
    return s->ring + band % 2 * s->band_bytes + (c ? s->band_bytes - (3u - c) * chroma : 0);
}

static int16_t *tile_tags(jscan *s, unsigned band, unsigned c)
{
    size_t blocks = s->cols * (s->scale * s->scale + 2);
    return s->flat + band % 2 * blocks + (c ? blocks - s->cols * (3 - c) : 0);
}
static inline int take_flat_mcu(jscan *s)
{
#if defined(TIMG_JPEG_AVX2_ONLY)
    if (s->dense_data) {
        if (s->dense_pos + s->flat_len > s->dense_length ||
            (dense_peek(s->dense_data, s->dense_pos) >> (32u - s->flat_len)) != s->flat_code)
            return 0;
        s->dense_pos += s->flat_len;
        return 1;
    }
#endif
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
        return 1;
    }
    return 0;
}

static inline __attribute__((always_inline)) void write_flat_run(jscan *s, unsigned m, unsigned run)
{
    for (unsigned c = 0; c < 3; c++) {
        unsigned k = c ? 1u : s->scale, width = k * 8u;
        int dc = s->predictor[c] * (int)s->quant[s->qid[c]][0];
        uint8_t value = clip(128 + ((dc + 4) >> 3));
        int16_t *tags = tile_tags(s, s->decoded, c) + m * k;
        for (unsigned by = 0; by < k; by++)
            for (unsigned bx = 0; bx < k * run; bx++)
                tags[by * s->cols * k + bx] = value;
        uint8_t *dst = plane(s, s->decoded, c) + m * width;
        for (unsigned j = 0; j < width; j++)
            if (run == 1 && width == 16)
                memset(dst + j * s->pitch[c], value, 16);
            else if (run == 1)
                memset(dst + j * s->pitch[c], value, 8);
            else
                memset(dst + j * s->pitch[c], value, width * run);
    }
}

static inline int use_single_flat_mcu(const jscan *s)
{
#if defined(TIMG_ARCH_ARM64)
    /* The fused 4:2:0 filter favors fixed-width writes on short flat runs. */
    if (s->scale == 2 && s->filter)
        return 1;
#endif
    return s->cols < 64;
}

static inline int restart_mcu(jscan *s)
{
    if (s->until_restart == 0) {
        if (s->nbits > 7 || s->end - s->p < 2)
            return 0;
        while (s->end - s->p > 2 && s->p[0] == 255 && s->p[1] == 255)
            s->p++;
        if (be16(s->p) != (0xffd0u | s->next_restart))
            return 0;
        s->p += 2;
        s->bits = 0;
        s->nbits = 0;
        memset(s->predictor, 0, sizeof s->predictor);
        s->next_restart = (s->next_restart + 1) & 7u;
        s->until_restart = s->restart_interval;
    }
    s->until_restart--;
    return 1;
}

static int timg_jpeg_decode_planes(const toks_img_ctx *ctx, const uint8_t **scan, const uint8_t *end, unsigned cols,
                                   unsigned rows, unsigned interval, unsigned count, const timg_jpeg_scan_plane *planes)
{
    jscan s = {0};
    uint8_t quant[4][64];
    const uint16_t *wide[4] = {0};
    unsigned look = (uint64_t)cols * rows <= 1024 ? SHORT_LOOK : LOOK;
    /* Four-component scans with long entropy payloads repay a wider prefix table. */
    if (count == 4 && look == SHORT_LOOK && (size_t)(end - *scan) > 32u * (uint64_t)rows * cols)
        look = 10;
    s.p = *scan;
    s.end = end;
    s.common = ctx->jpeg_codebooks;
    s.restart_interval = s.until_restart = interval;
    for (unsigned i = 0; i < count; i++) {
        const timg_jpeg_scan_plane *p = &planes[i];
        for (unsigned k = 0; k < 64; k++) {
            if (p->quant[k] > 255)
                wide[i] = p->quant;
            quant[i][k] = (uint8_t)p->quant[k];
        }
        if ((!s.tables[0][p->dc] && !install_huffman(&s, 0, p->dc, p->dc_definition, p->dc_size, look)) ||
            (!s.tables[1][p->ac] && !install_huffman(&s, 1, p->ac, p->ac_definition, p->ac_size, look)))
            goto done;
        s.component[i] = (jpeg_component){s.tables[0][p->dc], s.tables[1][p->ac], s.ac_packets[p->ac], quant[i]};
        if (!s.component[i].dc || !s.component[i].ac)
            goto done;
    }
#if defined(TIMG_JPEG_COMPACT_TABLES)
    if (!s.custom && s.common && (uint64_t)cols * rows <= 256) {
        for (unsigned i = 0; i < count; i++) {
            s.component[i].dc = &s.common->compact[0][planes[i].dc];
            s.component[i].ac = &s.common->compact[1][planes[i].ac];
            s.component[i].packets = s.common->compact_packets[planes[i].ac];
        }
    }
#endif
    if (s.custom && !interval && (uint64_t)rows * cols <= 1024) {
        uint64_t blocks = 0;
        for (unsigned i = 0; i < count; i++)
            blocks += planes[i].sx * planes[i].sy;
        s.custom_dense = (unsigned)prepare_clean_data(&s, blocks * cols * rows);
    }
    for (unsigned y = 0; y < rows; y++)
        for (unsigned x = 0; x < cols; x++) {
            if (interval && !restart_mcu(&s))
                goto done;
            for (unsigned i = 0; i < count; i++) {
                const timg_jpeg_scan_plane *p = &planes[i];
                for (unsigned by = 0; by < p->sy; by++) {
                    uint8_t *dst = p->pixels + (size_t)(y * p->sy + by) * 8 * p->pitch + x * p->sx * 8u;
                    for (unsigned bx = 0; bx < p->sx; bx++) {
                        int16_t unused;
                        if (s.custom_dense) {
                            if (!custom_clean_block(&s, i, dst + bx * 8, p->pitch, &unused, p->quant))
                                goto done;
                            continue;
                        }
                        if (!block_quant(&s, i, dst + bx * 8, p->pitch, &unused, wide[i],
                                         s.component[i].dc->look, s.component[i].ac->look))
                            goto done;
                    }
                }
            }
        }
    if (s.nbits < 8 && (!s.custom_dense || s.dense_length - s.dense_pos < 8)) {
        *scan = s.p;
        free(s.dense_data);
        free_custom(s.custom);
        return 1;
    }
done:
    free(s.dense_data);
    free_custom(s.custom);
    return 0;
}
/* Grayscale and 4:2:2 need only the current eight rows, with no vertical
 * chroma interpolation. Component planes are overwritten on each band. */
static int decode_single_row_band(jscan *s)
{
    for (unsigned m = 0; m < s->cols; m++) {
        if (s->restart_interval && !restart_mcu(s))
            return 0;
#if defined(TIMG_JPEG_AVX2_ONLY)
        if (s->flat_len <= 32 && take_flat_mcu(s)) {
#else
        if (!s->dense_data && s->flat_len <= 32 && take_flat_mcu(s)) {
#endif
            unsigned limit = s->cols - m, run = 1;
            if (s->restart_interval && limit > s->until_restart + 1)
                limit = s->until_restart + 1;
            while (run < limit && take_flat_mcu(s))
                run++;
            if (s->restart_interval)
                s->until_restart -= run - 1;
            for (unsigned c = 0; c < s->components; c++) {
                unsigned width = c ? 8u : 8u * s->scale;
                int dc = s->predictor[c] * s->component[c].quant[0];
                uint8_t sample = clip(128 + ((dc + 4) >> 3));
                uint8_t *dst = plane(s, 0, c) + m * width;
                for (unsigned y = 0; y < 8; y++)
                    memset(dst + y * s->pitch[c], sample, run * width);
            }
            m += run - 1;
            continue;
        }
        for (unsigned c = 0; c < s->components; c++) {
            unsigned blocks = c ? 1u : s->scale;
            uint8_t *dst = plane(s, 0, c) + m * blocks * 8u;
            for (unsigned x = 0; x < blocks; x++) {
                int16_t unused;
                if (s->dense_data) {
                    if (!dense_block(s, c, dst + x * 8u, s->pitch[c], &unused))
                        return 0;
                    continue;
                }
                if (!block(s, c, dst + x * 8u, s->pitch[c], &unused))
                    return 0;
            }
        }
    }
    ++s->decoded;
    return 1;
}

static int decode_band(jscan *s)
{
#if defined(TIMG_ARCH_X86_64) || (defined(TIMG_ARCH_ARM64) && defined(__linux__))
    uint8_t *planes[3] = {plane(s, s->decoded, 0), plane(s, s->decoded, 1), plane(s, s->decoded, 2)};
#endif
    if (s->dense_data) {
        for (unsigned m = 0; m < s->cols; m++) {
#if defined(TIMG_JPEG_AVX2_ONLY)
            if (s->flat_len <= 32 && take_flat_mcu(s)) {
                unsigned run = 1;
                while (run < s->cols - m && take_flat_mcu(s))
                    run++;
                write_flat_run(s, m, run);
                m += run - 1;
                continue;
            }
#endif
            for (unsigned c = 0; c < 3; c++) {
                unsigned k = c ? 1 : s->scale;
                uint8_t *dst = plane(s, s->decoded, c) + m * k * 8;
                int16_t *tags = tile_tags(s, s->decoded, c) + m * k;
                for (unsigned by = 0; by < k; by++)
                    for (unsigned bx = 0; bx < k; bx++)
                        if (!dense_block(s, c, dst + by * 8 * s->pitch[c] + 8 * bx, s->pitch[c],
                                         tags + by * s->cols * k + bx))
                            return 0;
            }
        }
        s->decoded++;
        return 1;
    }
    for (unsigned m = 0; m < s->cols; m++) {
        if (s->restart_interval && !restart_mcu(s))
            return 0;
        if (s->flat_len <= 32 && take_flat_mcu(s)) {
            /* An unchanged predictor and all-zero AC coefficients give every
             * MCU in a run the same value in each component. Write full rows
             * of the run while their destination cache lines are active. */
            /* Short MCU rows favor fixed-width fills over a prefix probe
             * for the next block and variable-width row stores. */
            if (use_single_flat_mcu(s)) {
                write_flat_run(s, m, 1);
                continue;
            }
            unsigned limit = s->cols - m;
            if (s->restart_interval && limit > 1u + s->until_restart)
                limit = 1u + s->until_restart;
            unsigned run = 1;
            while (run < limit && take_flat_mcu(s))
                run++;
            if (s->restart_interval)
                s->until_restart -= run - 1;
            write_flat_run(s, m, run);
            m += run - 1;
            continue;
        }
#if defined(TIMG_ARCH_X86_64) || (defined(TIMG_ARCH_ARM64) && defined(__linux__))
        /* Walk the six 4:2:0 blocks directly when the consumer only needs pixels. */
        if (s->omit_tile_tags && s->scale == 2) {
            int16_t unused;
            uint8_t *y = planes[0] + m * 16;
            uint8_t *below = y + 8 * s->pitch[0];
            if (!block(s, 0, y, s->pitch[0], &unused) || !block(s, 0, y + 8, s->pitch[0], &unused) ||
                !block(s, 0, below, s->pitch[0], &unused) || !block(s, 0, below + 8, s->pitch[0], &unused) ||
                !block(s, 1, planes[1] + m * 8, s->pitch[1], &unused) ||
                !block(s, 2, planes[2] + m * 8, s->pitch[2], &unused))
                return 0;
            continue;
        }
#endif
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

#if defined(TIMG_ARCH_ARM64)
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
    uint8x8x4_t res = {
        {vqmovun_s16(vaddq_s16(y, r)), vqmovun_s16(vaddq_s16(y, g)), vqmovun_s16(vaddq_s16(y, b)), vdup_n_u8(255)}};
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

#endif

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

#if defined(TIMG_ARCH_ARM64)
static inline void store8(uint8_t *dst, uint8x8x4_t pixels, unsigned bpp)
{
    if (bpp == 4)
        vst4_u8(dst, pixels);
    else {
        uint8x8x3_t packed = {{pixels.val[0], pixels.val[1], pixels.val[2]}};
        vst3_u8(dst, packed);
    }
}
#endif

static inline void store_pixel(uint8_t *d, int y, int cb, int cr, unsigned bpp)
{
    uint8_t pixel[4];
    rgb(pixel, y, cb, cr);
    if (bpp == 4)
        memcpy(d, pixel, 4);
    else
        memcpy(d, pixel, 3);
}
static inline void convert_444(uint8_t *dst, const uint8_t *y, const uint8_t *u, const uint8_t *v, unsigned n, unsigned bpp)
{
    unsigned x = 0;
#if defined(TIMG_ARCH_ARM64)
    for (; x + 16 <= n || (n >= 16 && x + 4 <= n); x += 16) {
        if (x + 16 > n)
            x = n - 16;
        uint8x8x4_t lo = color8(vld1_u8(y + x), vld1_u8(u + x), vld1_u8(v + x));
        uint8x8x4_t hi = color8(vld1_u8(y + x + 8), vld1_u8(u + x + 8), vld1_u8(v + x + 8));
        uint8x16_t r = vcombine_u8(lo.val[0], hi.val[0]);
        uint8x16_t g = vcombine_u8(lo.val[1], hi.val[1]);
        uint8x16_t b = vcombine_u8(lo.val[2], hi.val[2]);
        if (bpp == 4) {
            uint8x16x4_t pixels = {{r, g, b, vdupq_n_u8(255)}};
            vst4q_u8(dst + bpp * x, pixels);
        } else {
            uint8x16x3_t pixels = {{r, g, b}};
            vst3q_u8(dst + bpp * x, pixels);
        }
    }
#else
    for (; x + 16 <= n; x += 16)
        store_sixteen(dst + bpp * x,
                      color_sixteen(_mm_loadu_si128((const void *)(y + x)), _mm_loadu_si128((const void *)(u + x)),
                                    _mm_loadu_si128((const void *)(v + x))),
                      bpp);
#endif
    for (; x < n; x++)
        store_pixel(dst + bpp * x, y[x], u[x], v[x], bpp);
}
static void timg_jpeg_rgb_row(uint8_t *dst, const uint8_t *y, const uint8_t *u, const uint8_t *v, unsigned n)
{
    convert_444(dst, y, u, v, n, 3);
}
static void timg_jpeg_rgbx_row(uint8_t *dst, const uint8_t *y, const uint8_t *u, const uint8_t *v, unsigned n)
{
    convert_444(dst, y, u, v, n, 4);
}
static void timg_jpeg_ycck_row(uint8_t *dst, const uint8_t *const row[4], unsigned w)
{
    unsigned x = 0;
#if defined(TIMG_ARCH_ARM64)
    for (; x + 8 <= w; x += 8) {
        uint8x8x4_t out = color8(vld1_u8(row[0] + x), vld1_u8(row[1] + x), vld1_u8(row[2] + x));
        out.val[3] = vmvn_u8(vld1_u8(row[3] + x));
        vst4_u8(dst + 4u * x, out);
    }
#else
    for (; x + 16 <= w; x += 16) {
        jpeg_color16 c =
            color_sixteen(_mm_loadu_si128((const void *)(row[0] + x)), _mm_loadu_si128((const void *)(row[1] + x)),
                          _mm_loadu_si128((const void *)(row[2] + x)));
        __m128i k = _mm_xor_si128(_mm_loadu_si128((const void *)(row[3] + x)), _mm_set1_epi8(-1));
#if defined(TIMG_JPEG_AVX2_ONLY)
        __m128i rg0 = _mm_unpacklo_epi8(c.r, c.g), rg1 = _mm_unpackhi_epi8(c.r, c.g);
        __m128i bk0 = _mm_unpacklo_epi8(c.b, k), bk1 = _mm_unpackhi_epi8(c.b, k);
        _mm_storeu_si128((void *)(dst + 4u * x), _mm_unpacklo_epi16(rg0, bk0));
        _mm_storeu_si128((void *)(dst + 4u * x + 16), _mm_unpackhi_epi16(rg0, bk0));
        _mm_storeu_si128((void *)(dst + 4u * x + 32), _mm_unpacklo_epi16(rg1, bk1));
        _mm_storeu_si128((void *)(dst + 4u * x + 48), _mm_unpackhi_epi16(rg1, bk1));
#else
        store_sixteen(dst + 4u * x, _mm512_inserti32x4(c, k, 3), 4);
#endif
    }
#endif
    for (; x < w; x++) {
        rgb(dst + 4u * x, row[0][x], row[1][x], row[2][x]);
        dst[4u * x + 3] = (uint8_t)~row[3][x];
    }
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
        convert_444(dst, l + first, u + first, v + first, n, bpp);
    } else {
        const uint8_t *ua = component_row(s, 1, adjacent), *va = component_row(s, 2, adjacent);
        for (unsigned x = first; x < end; x++) {

#if defined(TIMG_ARCH_X86_64)
            /* Finish the paired samples with one overlapping vector. All
             * repeated stores are inside the caller's span and identical. */
            if (end == s->w && n >= 33 && end - x < 32 && end - x >= 8)
                x = (end - 32) & ~1u;
            if (!(x % 2) && x + 32 <= end) {
                unsigned a = x / 2;
                int last = x + 32 == s->w;
                __m256i cb = chroma32(u + a, ua + a, x == 0, last);
                __m256i cr = chroma32(v + a, va + a, x == 0, last);
                jpeg_color16 lo = color_sixteen(_mm_loadu_si128((const void *)(l + x)), _mm256_castsi256_si128(cb),
                                                _mm256_castsi256_si128(cr));
                jpeg_color16 hi = color_sixteen(_mm_loadu_si128((const void *)(l + x + 16)),
                                                _mm256_extracti128_si256(cb, 1), _mm256_extracti128_si256(cr, 1));
                store_sixteen(dst + (x - first) * bpp, lo, bpp);
                store_sixteen(dst + (x - first + 16) * bpp, hi, bpp);
                x += 31;
                continue;
            }
#else
            if (end == s->w && n >= 20 && end - x < 18 && end - x >= 8)
                x = (end - 18) & ~1u;
            if (x >= 2 && !(x % 2) && x + 16 <= end && x + 18 <= s->w) {
                unsigned a = x / 2;
                uint8x8x2_t us = chroma(u + a, ua + a), vs = chroma(v + a, va + a);
                store8(dst + bpp * (x - first), color8(vld1_u8(l + x), us.val[0], vs.val[0]), bpp);
                store8(dst + bpp * (x - first + 8), color8(vld1_u8(l + x + 8), us.val[1], vs.val[1]), bpp);
                x += 15;
                continue;
            }
#endif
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

#if defined(TIMG_ARCH_ARM64)
/* Interpolate 4:2:0 chroma using the same integer rounding as fancy upsampling.
 * Keep the neighboring vertical sums across vector boundaries. */
static inline void expand_chroma_row(uint8_t *out, const uint8_t *cur, const uint8_t *adj, unsigned w)
{
    unsigned n = (w + 1u) / 2u, a = 0;
    if (w >= 16) {
        uint16x8_t mid = vsum(cur, adj);
        uint16x8_t prev = vdupq_n_u16(vgetq_lane_u16(mid, 0));
        for (; 2 * a + 16 <= w; a += 8) {
            uint16x8_t next;
            if (a + 16 <= n)
                next = vsum(cur + a + 8, adj + a + 8);
            else if (a + 8 < n)
                next = vdupq_n_u16((uint16_t)(3u * cur[a + 8] + adj[a + 8]));
            else
                next = vdupq_n_u16(vgetq_lane_u16(mid, 7));
            uint16x8_t center = vmulq_n_u16(mid, 3);
            uint8x8x2_t pair;
            pair.val[0] = vrshrn_n_u16(vaddq_u16(center, vextq_u16(prev, mid, 7)), 4);
            pair.val[1] = vshrn_n_u16(vaddq_u16(vaddq_u16(center, vdupq_n_u16(7)), vextq_u16(mid, next, 1)), 4);
            vst2_u8(out + 2 * a, pair);
            prev = mid;
            mid = next;
        }
    }
    /* Keep the chroma phase at the odd right edge. A final unpaired
     * luma pixel is handled by the scalar loop. */
    if (2 * a + 4 <= w && w >= 18) {
        unsigned tail = (w - 16) / 2;
        uint16x8_t center = vsum(cur + tail, adj + tail);
        uint16x8_t left = vsum(cur + tail - 1, adj + tail - 1);
        uint16_t last = tail + 8 < n ? (uint16_t)(3u * cur[tail + 8] + adj[tail + 8]) : vgetq_lane_u16(center, 7);
        uint16x8_t right = vextq_u16(center, vdupq_n_u16(last), 1);
        center = vmulq_n_u16(center, 3);
        uint8x8x2_t pair;
        pair.val[0] = vrshrn_n_u16(vaddq_u16(center, left), 4);
        pair.val[1] = vshrn_n_u16(vaddq_u16(vaddq_u16(center, vdupq_n_u16(7)), right), 4);
        vst2_u8(out + 2 * tail, pair);
        a = tail + 8;
    }
    for (unsigned x = 2 * a; x < w; x++) {
        unsigned c = x / 2, b = c;
        if ((x & 1u) && c + 1 < n)
            b++;
        if (!(x & 1u) && c)
            b--;
        unsigned bias = (x & 1u) ? 7u : 8u;
        out[x] = (uint8_t)((9u * cur[c] + 3u * adj[c] + 3u * cur[b] + adj[b] + bias) >> 4);
    }
}
static inline void split_rgb_row(jscan *s, uint8_t *dst, unsigned cy, unsigned adjacent, unsigned bpp)
{
    uint8_t *cb = s->chroma_rows, *cr = cb + s->w;
    const uint8_t *y = component_row(s, 0, s->y);
    expand_chroma_row(cb, component_row(s, 1, cy), component_row(s, 1, adjacent), s->w);
    expand_chroma_row(cr, component_row(s, 2, cy), component_row(s, 2, adjacent), s->w);
    unsigned x = 0;
    for (; x + 16 <= s->w || (s->w >= 16 && x + 4 <= s->w); x += 16) {
        if (x + 16 > s->w)
            x = s->w - 16;
        uint8x8x4_t lo = color8(vld1_u8(y + x), vld1_u8(cb + x), vld1_u8(cr + x));
        uint8x8x4_t hi = color8(vld1_u8(y + x + 8), vld1_u8(cb + x + 8), vld1_u8(cr + x + 8));
        uint8x16_t r = vcombine_u8(lo.val[0], hi.val[0]);
        uint8x16_t g = vcombine_u8(lo.val[1], hi.val[1]);
        uint8x16_t b = vcombine_u8(lo.val[2], hi.val[2]);
        if (bpp == 4) {
            uint8x16x4_t pixel = {{r, g, b, vdupq_n_u8(255)}};
            vst4q_u8(dst + 4u * x, pixel);
        } else {
            uint8x16x3_t pixel = {{r, g, b}};
            vst3q_u8(dst + 3u * x, pixel);
        }
    }
#if defined(__linux__)
    if (x + 8 <= s->w) {
        store8(dst + bpp * x, color8(vld1_u8(y + x), vld1_u8(cb + x), vld1_u8(cr + x)), bpp);
        x += 8;
    }
#endif

    for (; x < s->w; x++)
        store_pixel(dst + bpp * x, y[x], cb[x], cr[x], bpp);
}
static void emit_span(void *user, unsigned start, unsigned count, uint8_t *dst)
{
    emit_pixels(user, start, count, dst, 4);
}
#endif

/* The portable rasterizer has full component planes, so its edge samples
 * can use the same centered interpolation as the streaming decoder. */
static void timg_jpeg_upsample_420(uint8_t *dst, const uint8_t *cur, const uint8_t *adj, unsigned w)
{
#if defined(TIMG_ARCH_ARM64)
    expand_chroma_row(dst, cur, adj, w);
#else
    unsigned n = (w + 1) / 2, x = 0;
    for (; x + 32 <= w; x += 32)
        _mm256_storeu_si256((__m256i *)(dst + x), chroma32(cur + x / 2, adj + x / 2, x == 0, x / 2 + 16 == n));
    for (; x < w; x++) {
        unsigned i = x / 2;
        unsigned neighbor = x & 1u ? (i + 1 < n ? i + 1 : i) : (i ? i - 1 : i);
        dst[x] = (uint8_t)((9u * cur[i] + 3u * adj[i] + 3u * cur[neighbor] + adj[neighbor] + 8u - (x & 1u)) >> 4);
    }
#endif
}

#if defined(TIMG_ARCH_X86_64)
enum { COLOR_TILE = 64 };

/* A DC-only block is uniform across its eight rows. Recheck the tile when
 * either the luma blocks or the adjacent chroma blocks can have changed.
 * Zero marks a textured tile. Every valid packed color has opaque alpha. */
static void emit_rgbx_tiles(jscan *s, uint8_t *dst, unsigned adjacent)
{
    unsigned luma_block_y = s->y / 8, chroma_block_y = adjacent / 8;
    if (s->cached_luma_block_y != luma_block_y || s->cached_chroma_block_y != chroma_block_y) {
        for (unsigned x = 0; x + COLOR_TILE <= s->w; x += COLOR_TILE) {
            uint32_t pixel;
            s->tile_colors[x / COLOR_TILE] = uniform_span(s, x, COLOR_TILE, &pixel) ? pixel : 0;
        }
        s->cached_luma_block_y = luma_block_y;
        s->cached_chroma_block_y = chroma_block_y;
    }
    unsigned first = 0;
    for (unsigned x = 0; x + COLOR_TILE <= s->w; x += COLOR_TILE) {
        uint32_t color = s->tile_colors[x / COLOR_TILE];
        if (!color)
            continue;
        if (first < x)
            emit_pixels(s, first, x - first, dst + 4u * first, 4);
#if defined(TIMG_JPEG_AVX2_ONLY)
        __m256i pixels = _mm256_set1_epi32((int)color);
        for (unsigned i = 0; i < COLOR_TILE; i += 8)
            _mm256_storeu_si256((__m256i *)(dst + 4u * (x + i)), pixels);
#else
        __m512i pixels = _mm512_set1_epi32((int)color);
        for (unsigned i = 0; i < COLOR_TILE; i += 16)
            _mm512_storeu_si512(dst + 4u * (x + i), pixels);
#endif
        first = x + COLOR_TILE;
    }
    if (first < s->w)
        emit_pixels(s, first, s->w - first, dst + 4u * first, 4);
}
#endif
/* Consecutive DC-only blocks may have different colors but have identical
 * rows within each block. Cache the boundaries of those horizontal runs. */
static int dc_only(const int16_t *tags, unsigned first, unsigned last)
{
    for (unsigned i = first; i <= last; i++)
        if (tags[i] < 0)
            return 0;
    return 1;
}

enum { ROW_TILE = 64 };

static void plan_row_spans(jscan *s)
{
    unsigned k = s->scale, band = s->y / (8 * k);
    const int16_t *luma = tile_tags(s, band, 0) + (s->y / 8 % k) * s->cols * k;
    const int16_t *cb = tile_tags(s, band, 1), *cr = tile_tags(s, band, 2);
    unsigned count = 0;
    for (unsigned x = 0; x < s->w; x += ROW_TILE) {
        unsigned end = x + ROW_TILE < s->w ? x + ROW_TILE : s->w;
        unsigned left = x / k, right = (end - 1) / k;
        /* Fancy upsampling also reads the chroma sample on either side. */
        if (k == 2 && left)
            left--;
        if (k == 2 && right + 1 < (s->w + 1) / 2)
            right++;
        int repeat =
            dc_only(luma, x / 8, (end - 1) / 8) && dc_only(cb, left / 8, right / 8) && dc_only(cr, left / 8, right / 8);
        if (!count || repeat != s->spans[count - 1].repeat)
            s->spans[count++].repeat = repeat;
        s->spans[count - 1].end = end;
    }
    s->span_count = count;
}

static void emit_repeated_spans(jscan *s, uint8_t *dst, size_t stride, unsigned bpp, unsigned back)
{
    const uint8_t *anchor = dst - back * stride;
    unsigned first = 0;
    for (unsigned i = 0; i < s->span_count; i++) {
        unsigned width = s->spans[i].end - first;
        if (s->spans[i].repeat)
            memcpy(dst + first * bpp, anchor + first * bpp, width * bpp);
        else
            emit_pixels(s, first, width, dst + first * bpp, bpp);
        first += width;
    }
}

/* Expand eight interior chroma samples into sixteen pixel positions. The
 * horizontal triangle filter rounds ties in opposite directions on each side. */
#if defined(TIMG_ARCH_ARM64)
static inline uint8x16_t expand_422(const uint8_t *p, int first, int last)
{
    uint8x8_t u = vld1_u8(p);
    uint8x8_t prev = first ? vext_u8(vdup_n_u8(vget_lane_u8(u, 0)), u, 7) : vld1_u8(p - 1);
    uint8x8_t next = last ? vext_u8(u, vdup_n_u8(vget_lane_u8(u, 7)), 1) : vld1_u8(p + 1);
    uint16x8_t triple = vaddw_u8(vshll_n_u8(u, 1), u);
    uint8x8_t left = vshrn_n_u16(vaddq_u16(vaddw_u8(triple, prev), vdupq_n_u16(1)), 2);
    uint8x8_t right = vrshrn_n_u16(vaddw_u8(triple, next), 2);
    uint8x8x2_t pair = vzip_u8(left, right);
    return vcombine_u8(pair.val[0], pair.val[1]);
}
#else
static inline __m128i expand_422(const uint8_t *p, int first, int last)
{
    __m128i bytes = _mm_loadl_epi64((const __m128i *)p);
    __m128i prev = first ? _mm_shuffle_epi8(bytes, _mm_setr_epi8(0, 0, 1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0, 0, 0))
                         : _mm_loadl_epi64((const __m128i *)(p - 1));
    __m128i next = last ? _mm_shuffle_epi8(bytes, _mm_setr_epi8(1, 2, 3, 4, 5, 6, 7, 7, 0, 0, 0, 0, 0, 0, 0, 0))
                        : _mm_loadl_epi64((const __m128i *)(p + 1));
#if defined(TIMG_JPEG_AVX2_ONLY)
    /* Compute 3 * current + neighbor for eight chroma samples at once. */
    __m128i weights = _mm_set1_epi16(0x0103);
    __m128i left = _mm_maddubs_epi16(_mm_unpacklo_epi8(bytes, prev), weights);
    __m128i right = _mm_maddubs_epi16(_mm_unpacklo_epi8(bytes, next), weights);
    left = _mm_srli_epi16(_mm_add_epi16(left, _mm_set1_epi16(1)), 2);
    right = _mm_srli_epi16(_mm_add_epi16(right, _mm_set1_epi16(2)), 2);
    return _mm_or_si128(left, _mm_slli_epi16(right, 8));
#else
    __m128i u = _mm_cvtepu8_epi16(bytes), triple = _mm_add_epi16(u, _mm_slli_epi16(u, 1));
    __m128i left = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(triple, _mm_cvtepu8_epi16(prev)), _mm_set1_epi16(1)), 2);
    __m128i right = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(triple, _mm_cvtepu8_epi16(next)), _mm_set1_epi16(2)), 2);
    return _mm_or_si128(left, _mm_slli_epi16(right, 8));
#endif
}
#endif

static void emit_422(jscan *s, uint8_t *dst, unsigned bpp)
{
    unsigned row = s->y % 8u, cw = (s->w + 1u) / 2u, x = 0;
    const uint8_t *l = plane(s, 0, 0) + row * s->pitch[0];
    const uint8_t *u = plane(s, 0, 1) + row * s->pitch[1];
    const uint8_t *v = plane(s, 0, 2) + row * s->pitch[2];
    for (; x + 16 <= s->w; x += 16) {
        int first = !x, last = x / 2 + 8 == cw;
#if defined(TIMG_ARCH_ARM64)
        uint8x16_t cb = expand_422(u + x / 2, first, last), cr = expand_422(v + x / 2, first, last);
        uint8x8x4_t lo = color8(vld1_u8(l + x), vget_low_u8(cb), vget_low_u8(cr));
        uint8x8x4_t hi = color8(vld1_u8(l + x + 8), vget_high_u8(cb), vget_high_u8(cr));
        uint8x16_t r = vcombine_u8(lo.val[0], hi.val[0]), g = vcombine_u8(lo.val[1], hi.val[1]),
                   b = vcombine_u8(lo.val[2], hi.val[2]);
        if (bpp == 3) {
            uint8x16x3_t rgb = {{r, g, b}};
            vst3q_u8(dst + 3 * x, rgb);
        } else {
            uint8x16x4_t rgbx = {{r, g, b, vdupq_n_u8(255)}};
            vst4q_u8(dst + 4 * x, rgbx);
        }
#else
        jpeg_color16 color = color_sixteen(_mm_loadu_si128((const __m128i *)(l + x)),
                                           expand_422(u + x / 2, first, last), expand_422(v + x / 2, first, last));
        store_sixteen(dst + x * bpp, color, bpp);
#endif
    }
    for (; x < s->w; x++) {
        unsigned i = x / 2, j = i;
        if (cw > 2) {
            if ((x & 1u) && i + 1 < cw)
                j++;
            if (!(x & 1u) && i)
                j--;
        }
        unsigned bias = 1u + (x & 1u);
        int cb = (int)((3u * u[i] + u[j] + bias) >> 2);
        int cr = (int)((3u * v[i] + v[j] + bias) >> 2);
        store_pixel(dst + x * bpp, l[x], cb, cr, bpp);
    }
}

static int64_t single_rows(jscan *s, uint8_t *dst, size_t stride, uint32_t max_rows, uint32_t *got, unsigned bpp)
{
    unsigned n = s->h - s->y;
    if (n > max_rows)
        n = max_rows;
    for (unsigned i = 0; i < n; i++, s->y++, dst += stride) {
        if (s->y % 8u == 0 && !decode_single_row_band(s))
            return TIMG_STREAM_FALLBACK;
        if (s->components == 1) {
            const uint8_t *gray = s->ring + (s->y % 8u) * s->pitch[0];
            if (bpp == 1)
                memcpy(dst, gray, s->w);
            else {
                unsigned x = 0;
#if defined(TIMG_ARCH_ARM64)
                for (; x + 16 <= s->w; x += 16) {
                    uint8x16_t value = vld1q_u8(gray + x);
                    uint8x16x3_t rgb = {{value, value, value}};
                    vst3q_u8(dst + 3 * x, rgb);
                }
#endif
                for (; x < s->w; x++)
                    dst[3 * x] = dst[3 * x + 1] = dst[3 * x + 2] = gray[x];
            }
        } else if (s->scale == 1) {
            const uint8_t *y = plane(s, 0, 0) + (s->y % 8u) * s->pitch[0];
            const uint8_t *u = plane(s, 0, 1) + (s->y % 8u) * s->pitch[1];
            const uint8_t *v = plane(s, 0, 2) + (s->y % 8u) * s->pitch[2];
            convert_444(dst, y, u, v, s->w, bpp);
        } else
            emit_422(s, dst, bpp);
    }
    *got = n;
    return 0;
}

static int64_t next_single_strided(void *user, uint8_t *dst, size_t stride, uint32_t n, uint32_t *got)
{
    jscan *s = user;
    return single_rows(s, dst, stride, n, got, s->stream_bpp);
}

static int64_t next_single_rows(void *user, uint8_t *dst, uint32_t n, uint32_t *got)
{
    jscan *s = user;
    return single_rows(s, dst, (size_t)s->w * s->stream_bpp, n, got, s->stream_bpp);
}

static inline int64_t rows(void *user, uint8_t *dst, uint32_t max_rows, uint32_t *got, unsigned bpp, size_t stride)
{
    jscan *s = user;
    unsigned n = s->h - s->y;
    if (n > max_rows)
        n = max_rows;
    for (unsigned i = 0; i < n; i++, s->y++, dst += stride) {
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
        if (s->scale == 2 && s->w <= 4) {
            /* With at most two chroma samples libjpeg uses nearest-neighbor. */
            const uint8_t *l = component_row(s, 0, y);
            const uint8_t *u = component_row(s, 1, cy), *v = component_row(s, 2, cy);
            for (unsigned x = 0; x < s->w; x++)
                store_pixel(dst + x * bpp, l[x], u[x / 2], v[x / 2], bpp);
            continue;
        }
        if (s->spans && n >= 4) {
            if (!i || (y & 7u) == 0)
                plan_row_spans(s);
            unsigned back = y & 7u;
            if (s->scale == 2 && (y & 15u) < 8 && back)
                back--;
            /* Reuse only an anchor already written in this pull. The caller
             * may change destination buffers between scanline requests. */
            if (back && back <= i && (s->scale == 1 || (y & 15u) != 15)) {
                emit_repeated_spans(s, dst, stride, bpp, back);
                continue;
            }
        }
#if defined(TIMG_ARCH_ARM64)
        if (s->filter)
            timg_jpeg_filter_row(s->filter, s, emit_span, uniform_span, dst);
        else if (s->chroma_rows)
            split_rgb_row(s, dst, cy, adjacent, bpp);
        else
#else
        if (s->tile_colors && bpp == 4)
            emit_rgbx_tiles(s, dst, adjacent);
        else
#endif
            emit_pixels(s, 0, s->w, dst, bpp);
    }
    *got = n;
    return 0;
}

static int64_t next_rows(void *user, uint8_t *dst, uint32_t max_rows, uint32_t *got)
{
    jscan *s = user;
    return rows(user, dst, max_rows, got, 4, (size_t)s->out_width * 4u);
}

static int64_t next_strided(void *user, uint8_t *dst, size_t stride, uint32_t n, uint32_t *got)
{
    return rows(user, dst, n, got, 4, stride);
}

static int64_t prepare(jscan *s, const uint8_t *data, size_t len)
{
    int parsed = header(s, data, len);
    if (parsed != 1)
        return parsed ? parsed : TIMG_STREAM_FALLBACK;
    unsigned span = 8 * s->scale;
    s->cols = (s->w + span - 1) / span;
    s->pitch[0] = s->cols * span;
    s->pitch[1] = s->pitch[2] = s->cols * 8;
    s->out_width = s->w;
    (void)prepare_dense_stream(s);
#if defined(TIMG_JPEG_COMPACT_TABLES)
    uint64_t pixels = (uint64_t)s->w * s->h;
    if (!s->custom && s->common && !s->dense_data &&
        (pixels <= 65536 || (pixels <= 262144 && (size_t)(s->end - s->p) <= 65536))) {
        for (unsigned c = 0; c < s->components; c++) {
            s->component[c].dc = &s->common->compact[0][s->dcid[c]];
            s->component[c].ac = &s->common->compact[1][s->acid[c]];
            s->component[c].packets = s->common->compact_packets[s->acid[c]];
        }
        for (unsigned id = 0; id < (s->components == 1 ? 1u : 2u); id++) {
            for (unsigned i = 0; i < COMPACT_SIZE; i += 16) {
                __builtin_prefetch(s->common->compact[0][id].combined + i);
                __builtin_prefetch(s->common->compact[1][id].combined + i);
            }
            for (unsigned i = 0; i < COMPACT_SIZE; i += 8)
                __builtin_prefetch(s->common->compact_packets[id] + i);
        }
    }
#endif
    if (s->single_row) {
        s->band_bytes = 8u * s->pitch[0] + (s->components - 1u) * 8u * s->pitch[1];
        s->ring = malloc(s->band_bytes);
        return s->ring ? 0 : TOKS_IMG_E_NOMEM;
    }
    s->band_bytes = s->pitch[0] * span + 16 * s->pitch[1];
    s->ring = malloc(2 * s->band_bytes);
    s->flat = malloc(2 * s->cols * (s->scale * s->scale + 2) * sizeof(*s->flat));
    return s->ring && s->flat ? 0 : TOKS_IMG_E_NOMEM;
}

static int finished(const jscan *s)
{
    if (s->dense_data && s->dense_length - s->dense_pos >= 8)
        return 0;
    const uint8_t *p = s->p;
    while (s->end - p > 2 && p[0] == 255 && p[1] == 255)
        p++;
    return s->y == s->h && s->nbits < 8 && s->end - p >= 2 && be16(p) == 0xffd9;
}

static void release(jscan *s)
{
    if (s) {
        free(s->wide_quant);
        free(s->spans);
        free(s->ring);
#if defined(TIMG_ARCH_X86_64)
        free(s->tile_colors);
#endif
        free(s->dense_data);
        free_custom(s->custom);
#if defined(TIMG_ARCH_ARM64)
        timg_jpeg_filter_free(s->filter);
        free(s->chroma_rows);
#endif
        free(s->flat);
        free(s);
    }
}

static int mostly_flat(jscan *s)
{
    unsigned count = s->cols * s->scale * s->scale, solid = 0;
    for (unsigned i = 0; i < count; i++)
        solid += s->flat[i] >= 0;
    return solid * 4u >= count * 3u;
}

static int64_t timg_native_jpeg_raw(const toks_img_ctx *ctx, const uint8_t *data, size_t len, toks_img_raw *raw)
{
    jscan *s = calloc(1, sizeof(*s));
    if (!s)
        return TOKS_IMG_E_NOMEM;
    s->common = ctx->jpeg_codebooks;
    int64_t rc = prepare(s, data, len);
    uint8_t *pix = NULL;
    if (!rc && !s->single_row && (uint64_t)s->w * s->h >= (1u << 20)) {
        if (!decode_band(s))
            rc = TIMG_STREAM_FALLBACK;
        else if (mostly_flat(s))
            s->spans = malloc(((s->w + ROW_TILE - 1) / ROW_TILE) * sizeof(*s->spans));
    }
    if (!rc) {
        unsigned bpp = s->components;
        pix = malloc((size_t)s->w * s->h * bpp);
#if (defined(TIMG_ARCH_ARM64) && defined(__linux__)) || defined(TIMG_JPEG_AVX2_ONLY)
        s->omit_tile_tags = s->spans == NULL;
#endif
#if defined(TIMG_ARCH_ARM64)
        if (!s->single_row && s->scale == 2)
            s->chroma_rows = malloc(2u * (size_t)s->w);
#endif
        uint32_t got = 0;
        if (!pix)
            rc = TOKS_IMG_E_NOMEM;
        else if (s->single_row)
            rc = single_rows(s, pix, (size_t)s->w * bpp, s->h, &got, bpp);
        else
            rc = rows(s, pix, s->h, &got, 3, (size_t)s->w * 3u);
        if (!rc && !finished(s))
            rc = TIMG_STREAM_FALLBACK;
    }
    if (!rc) {
        raw->w = s->w;
        raw->h = s->h;
        raw->mode = s->components == 1 ? TOKS_IMG_MODE_L : TOKS_IMG_MODE_RGB;
        raw->format = TOKS_IMG_FMT_JPEG;
        raw->pix = pix;
    } else
        free(pix);
    release(s);
    return rc;
}

static int64_t timg_native_jpeg_encode(const toks_img_ctx *ctx, const uint8_t *data, size_t len, int kind, void *out,
                                       uint64_t cap, toks_img_geo *geo)
{
    jscan *s = calloc(1, sizeof(*s));
    if (!s)
        return TOKS_IMG_E_NOMEM;
    s->common = ctx->jpeg_codebooks;
    int64_t rc = prepare(s, data, len);
    if (rc == TIMG_STREAM_FALLBACK && s->progressive_420 && out) {
        release(s);
        return timg_progressive_jpeg_encode(ctx, data, len, kind, out, cap, geo);
    }
    if (rc)
        goto done;
    toks_img_geo g;
    rc = toks_img_geometry(ctx, s->w, s->h, &g);
    if (rc)
        goto done;
    uint64_t required = kind == TIMG_OUT_RGB8 ? g.rgb_bytes : g.tensor_elems;
    if (!out) {
        unsigned height = s->single_row ? 8u : 8u * s->scale;
        while (s->decoded * height < s->h) {
            if (!(s->single_row ? decode_single_row_band(s) : decode_band(s))) {
                rc = TIMG_STREAM_FALLBACK;
                goto done;
            }
        }
        s->y = s->h;
        if (!finished(s)) {
            rc = TIMG_STREAM_FALLBACK;
            goto done;
        }
        if (geo)
            *geo = g;
        rc = (int64_t)required;
        goto done;
    }
    if (cap < required) {
        if (geo)
            *geo = g;
        rc = TOKS_IMG_E_CAP;
        goto done;
    }
    if (!s->single_row) {
        if (!decode_band(s)) {
            rc = TIMG_STREAM_FALLBACK;
            goto done;
        }
        int flat = mostly_flat(s);
        /* On x86 the contiguous RGBX conversion and batched resize are cheaper
         * than repeatedly converting short, overlapping source spans. */
#if defined(TIMG_ARCH_ARM64)
        /* Probe uniform tiles only for a large reduction. At near-native widths,
         * the batched horizontal filter costs less than walking overlapping tiles. */
        unsigned min_reduction = ctx->resample == TOKS_IMG_RESAMPLE_TORCH_U8_BILINEAR_AA ? 3u : 2u;
        if (flat && s->w > 4 && g.resized_w * min_reduction < s->w && (uint64_t)g.resized_w * s->h <= TOKS_IMG_MAX_PIXELS &&
            (ctx->resample == TOKS_IMG_RESAMPLE_TORCH_U8_BICUBIC_AA ||
             ctx->resample == TOKS_IMG_RESAMPLE_TORCH_U8_BILINEAR_AA)) {
            unsigned span = 8 * ((s->w + g.resized_w - 1) / g.resized_w);
            if (span > s->w)
                span = s->w;
            uint32_t pixel;
            if (uniform_span(s, 0, span, &pixel) || uniform_span(s, (s->w - span) / 2, span, &pixel))
                s->filter = timg_jpeg_filter_make(ctx, s->w, g.resized_w);
            if (s->filter)
                s->out_width = g.resized_w;
        }
        /* Same-size ARM output can reuse RGBX spans inside the caller's strip.
         * The x86 path uses its existing cached-color tiles for these rows. */
        if (g.resized_w == s->w && g.resized_h == s->h && (uint64_t)s->w * s->h >= (1u << 20) && flat)
            s->spans = malloc(((s->w + ROW_TILE - 1) / ROW_TILE) * sizeof(*s->spans));
#if defined(__linux__)
        /* Only the flat-span consumers inspect per-block tags after the first band. */
        s->omit_tile_tags = !s->filter && !s->spans;
#endif
        if (!s->filter && s->scale == 2)
            s->chroma_rows = malloc(2u * (size_t)s->w);
#else
        if (s->w >= COLOR_TILE && flat) {
            s->tile_colors = malloc((s->w / COLOR_TILE) * sizeof(*s->tile_colors));
            s->cached_luma_block_y = UINT32_MAX;
        }
        s->omit_tile_tags = !s->tile_colors;
#endif
    }
    timg_stream_src src = {0};
    src.w = s->out_width;
    src.h = s->h;
    s->stream_bpp = s->components == 1 ? 1 : 4;
    /* Emit gray directly into an unscaled RGB patch strip, including rows
     * with right padding. This avoids an intermediate pull and expansion. */
    if (s->components == 1 && kind != TIMG_OUT_RGB8 && ctx->family == TOKS_IMG_FAMILY_SMART_RESIZE_PAD &&
        g.resized_w == s->w && g.resized_h == s->h)
        s->stream_bpp = 3;
    src.mode = s->stream_bpp == 1 ? TOKS_IMG_MODE_L : TOKS_IMG_MODE_RGB;
    src.is_rgbx = s->components == 3;
    src.next_rows = s->single_row ? next_single_rows : next_rows;
    src.next_strided = s->single_row ? next_single_strided : next_strided;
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
#if defined(TIMG_JPEG_AVX2_ONLY)
const timg_jpeg_ops timg_jpeg_avx2_ops = {
#else
const timg_jpeg_ops timg_jpeg_native_ops = {
#endif
    timg_jpeg_codebooks_make, timg_native_jpeg_raw,       timg_native_jpeg_encode,
    timg_jpeg_decode_planes,  timg_jpeg_reconstruct_simd, timg_jpeg_upsample_420,
    timg_jpeg_rgb_row,        timg_jpeg_rgbx_row,         timg_jpeg_ycck_row};

#if defined(TIMG_ARCH_X86_64)
#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif
#endif
#endif /* TIMG_JPEG_NATIVE */
