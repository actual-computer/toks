/* SPDX-License-Identifier: Apache-2.0 */
/* Binary arithmetic JPEG (ITU-T T.81, Annex D and Tables F.4/F.5).
 * Keep the current code value normalized to a 16-bit interval. A marker
 * terminates the byte stream and supplies implicit zero bits. */
#include "jpeg_arith.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint16_t qe;
    uint8_t lps, mps;
} qe_state;

/* Normative probability estimates and state transitions from Table D.3.
 * Bit 7 of an LPS transition flips the probable symbol. */
static const qe_state states[] = {
    {0x5a1d, 129, 1},   {0x2586, 14, 2},    {0x1114, 16, 3},    {0x080b, 18, 4},    {0x03d8, 20, 5},
    {0x01da, 23, 6},    {0x00e5, 25, 7},    {0x006f, 28, 8},    {0x0036, 30, 9},    {0x001a, 33, 10},
    {0x000d, 35, 11},   {0x0006, 9, 12},    {0x0003, 10, 13},   {0x0001, 12, 13},   {0x5a7f, 143, 15},
    {0x3f25, 36, 16},   {0x2cf2, 38, 17},   {0x207c, 39, 18},   {0x17b9, 40, 19},   {0x1182, 42, 20},
    {0x0cef, 43, 21},   {0x09a1, 45, 22},   {0x072f, 46, 23},   {0x055c, 48, 24},   {0x0406, 49, 25},
    {0x0303, 51, 26},   {0x0240, 52, 27},   {0x01b1, 54, 28},   {0x0144, 56, 29},   {0x00f5, 57, 30},
    {0x00b7, 59, 31},   {0x008a, 60, 32},   {0x0068, 62, 33},   {0x004e, 63, 34},   {0x003b, 32, 35},
    {0x002c, 33, 9},    {0x5ae1, 165, 37},  {0x484c, 64, 38},   {0x3a0d, 65, 39},   {0x2ef1, 67, 40},
    {0x261f, 68, 41},   {0x1f33, 69, 42},   {0x19a8, 70, 43},   {0x1518, 72, 44},   {0x1177, 73, 45},
    {0x0e74, 74, 46},   {0x0bfb, 75, 47},   {0x09f8, 77, 48},   {0x0861, 78, 49},   {0x0706, 79, 50},
    {0x05cd, 48, 51},   {0x04de, 50, 52},   {0x040f, 50, 53},   {0x0363, 51, 54},   {0x02d4, 52, 55},
    {0x025c, 53, 56},   {0x01f8, 54, 57},   {0x01a4, 55, 58},   {0x0160, 56, 59},   {0x0125, 57, 60},
    {0x00f6, 58, 61},   {0x00cb, 59, 62},   {0x00ab, 61, 63},   {0x008f, 61, 32},   {0x5b12, 193, 65},
    {0x4d04, 80, 66},   {0x412c, 81, 67},   {0x37d8, 82, 68},   {0x2fe8, 83, 69},   {0x293c, 84, 70},
    {0x2379, 86, 71},   {0x1edf, 87, 72},   {0x1aa9, 87, 73},   {0x174e, 72, 74},   {0x1424, 72, 75},
    {0x119c, 74, 76},   {0x0f6b, 74, 77},   {0x0d51, 75, 78},   {0x0bb6, 77, 79},   {0x0a40, 77, 48},
    {0x5832, 208, 81},  {0x4d1c, 88, 82},   {0x438e, 89, 83},   {0x3bdd, 90, 84},   {0x34ee, 91, 85},
    {0x2eae, 92, 86},   {0x299a, 93, 87},   {0x2516, 86, 71},   {0x5570, 216, 89},  {0x4ca9, 95, 90},
    {0x44d9, 96, 91},   {0x3e22, 97, 92},   {0x3824, 99, 93},   {0x32b4, 99, 94},   {0x2e17, 93, 86},
    {0x56a8, 223, 96},  {0x4f46, 101, 97},  {0x47e5, 102, 98},  {0x41cf, 103, 99},  {0x3c3d, 104, 100},
    {0x375e, 99, 93},   {0x5231, 105, 102}, {0x4c0f, 106, 103}, {0x4639, 107, 104}, {0x415e, 103, 99},
    {0x5627, 233, 106}, {0x50e7, 108, 107}, {0x4b85, 109, 103}, {0x5597, 110, 109}, {0x504f, 111, 107},
    {0x5a10, 238, 111}, {0x5522, 112, 109}, {0x59eb, 240, 111}, {0x5a1d, 113, 113},
};

/* The top 16 bits hold the code value. The following bits are
 * queued so normalization usually needs just a shift. */
static inline unsigned next_byte(timg_jpeg_arith *a)
{
    if (a->pos == a->end)
        return 0;
    unsigned v = a->pos[0];
    if (v != 255) {
        a->pos++;
        return v;
    }
    if (a->end - a->pos >= 2 && a->pos[1] == 0) {
        a->pos += 2;
        return 255;
    }
    return 0;
}

/* Keeping byte refill out of line lets the compiler inline the frequent
 * arithmetic decisions into the coefficient loops on these targets. */
#if defined(__x86_64__) || (defined(__linux__) && defined(__aarch64__))
static __attribute__((noinline)) void refill(timg_jpeg_arith *a)
#else
static inline void refill(timg_jpeg_arith *a)
#endif
{
    uint32_t bytes = 0;
    if (a->end - a->pos >= 4 && a->pos[0] != 255 && a->pos[1] != 255 && a->pos[2] != 255 && a->pos[3] != 255) {
        bytes = (uint32_t)a->pos[0] << 24 | (uint32_t)a->pos[1] << 16 | (uint32_t)a->pos[2] << 8 | a->pos[3];
        a->pos += 4;
    } else {
        for (unsigned i = 0; i < 4; i++)
            bytes = (bytes << 8) | next_byte(a);
    }
    a->value |= (uint64_t)bytes << (16 - a->remaining);
    a->remaining += 32;
}

void timg_jpeg_arith_init(timg_jpeg_arith *a, const uint8_t *p, const uint8_t *end)
{
    memset(a, 0, sizeof *a);
    a->fixed = 113;
    a->pos = p;
    a->end = end;
    a->range = 65536;
    a->value = (uint64_t)next_byte(a) << 56;
    a->value |= (uint64_t)next_byte(a) << 48;
}

static unsigned decision(timg_jpeg_arith *a, uint8_t *ctx)
{
    unsigned state = *ctx, probable = state >> 7;
    qe_state q = states[state & 127u];
    unsigned split = a->range - q.qe;
    uint64_t threshold = (uint64_t)split << 48;
    unsigned upper = a->value >= threshold;
    if (upper)
        a->value -= threshold;
    a->range = upper ? q.qe : split;
    if (!upper && split >= 32768)
        return probable;
    unsigned unlikely = upper ^ (split < q.qe);
    *ctx = (uint8_t)((state & 128u) ^ (unlikely ? q.lps : q.mps));
    unsigned shift = (unsigned)__builtin_clz(a->range) - 16u;
    if (a->remaining < shift)
        refill(a);
    a->range <<= shift;
    a->value <<= shift;
    a->remaining -= shift;
    return probable ^ unlikely;
}

/* Decode abs(coefficient)-1 as a unary exponent followed by a suffix. */
static int magnitude(timg_jpeg_arith *a, uint8_t *first, uint8_t *second, uint8_t *large)
{
    if (!decision(a, first))
        return 1;
    unsigned leading = 1;
    uint8_t *bin = second;
    while (decision(a, bin)) {
        leading *= 2;
        if (leading > 16384)
            return -1;
        bin = leading == 2 ? large : bin + 1;
    }
    unsigned v = leading;
    for (unsigned mask = leading >> 1; mask; mask >>= 1)
        if (decision(a, bin + 14))
            v |= mask;
    return (int)v + 1;
}

int timg_jpeg_arith_block(timg_jpeg_arith *a, unsigned start, unsigned end, unsigned high, unsigned low, unsigned dc,
                          unsigned ac, unsigned lower, unsigned upper, unsigned boundary, int *predictor,
                          unsigned *history, int16_t *coeff)
{
    int step = 1 << low;
    if (!start) {
        if (high) {
            if (decision(a, &a->fixed))
                coeff[0] = (int16_t)(coeff[0] | step);
        } else {
            uint8_t *base = a->dc[dc], *c = base + *history;
            *history = 0;
            if (decision(a, c)) {
                unsigned neg = decision(a, c + 1);
                int mag = magnitude(a, c + 2 + neg, base + 20, base + 21);
                if (mag < 0)
                    return 0;
                if ((unsigned)mag > ((1u << lower) >> 1))
                    *history = 4 + 4 * neg;
                if ((unsigned)mag > (1u << upper))
                    *history = 12 + 4 * neg;
                *predictor += neg ? -mag : mag;
            }
            if (*predictor < INT16_MIN / step || *predictor > INT16_MAX / step)
                return 0;
            coeff[0] = (int16_t)(*predictor * step);
        }
        start++;
    }
    unsigned last = end;
    if (high)
        while (last >= start && !coeff[last])
            last--;
    unsigned k = start;
    while (k <= end) {
        uint8_t *base = a->ac[ac];
        if ((!high || k > last) && decision(a, base + 3 * (k - 1)))
            break;
        for (;;) {
            uint8_t *c = base + 3 * (k - 1);
            if (high && coeff[k]) {
                if (decision(a, c + 2))
                    coeff[k] = (int16_t)(coeff[k] + (coeff[k] < 0 ? -step : step));
                break;
            }
            if (decision(a, c + 1)) {
                unsigned neg = decision(a, &a->fixed);
                int mag = high ? 1 : magnitude(a, c + 2, c + 2, base + (k <= boundary ? 189 : 217));
                if (mag < 0 || mag > 32767 / step)
                    return 0;
                coeff[k] = (int16_t)((neg ? -mag : mag) * step);
                break;
            }
            if (++k > end)
                return 0;
        }
        k++;
    }
    return 1;
}
