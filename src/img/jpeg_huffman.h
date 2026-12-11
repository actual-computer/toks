/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Short custom scans use compact codebooks. Large scans and the shared
 * standard definitions amortize the wider two-coefficient lookup. */
#if defined(TIMG_ARCH_X86_64)
enum { SHORT_LOOK = 8 };
#else
enum { SHORT_LOOK = 7 };
#endif
#ifdef TIMG_JPEG_COMPACT_TABLES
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
    const uint16_t *fast; /* length in high byte, symbol in low byte */
    uint16_t first[17], base[17], count[17];
    uint8_t symbols[256];
    unsigned present, zero_width, zero_code, look;
    /* Consumed bits, symbol, following EOB length, signed 12-bit amplitude. */
    const uint32_t *combined;
    const dense_entry *dense;
} jtable;

/* Standard luminance and chrominance tables shared by all processors of a target. */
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

static int huff_table(jtable *t, const uint8_t *p, size_t avail, unsigned ac, unsigned look,
                      uint16_t *fast, uint32_t *combined)
{
    unsigned code = 0, n = 0;
    t->fast = fast;
    t->combined = combined;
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
                fast[start + j] = (uint16_t)prefix;
            if (bits > tail) {
                uint32_t partial = look < LOOK && bits <= 11 ? ((128u + k) << 24) | (sym << 16) : 0;
                for (unsigned j = 0; j < reps; j++)
                    combined[start + j] = partial;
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
                    combined[start + j] = (used << 24) | (sym << 16) | (width << 12) | ((uint16_t)value & 4095u);
                }
            }
            used_entries = start + reps;
        }
    }
    unsigned rest = (1u << look) - used_entries;
    memset(fast + used_entries, 0, rest * sizeof *fast);
    memset(combined + used_entries, 0, rest * sizeof *combined);
    return (int)(16 + n);
}

/* A wide prefix can cover one or two ordinary AC coefficients and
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
