/* SPDX-License-Identifier: Apache-2.0 */
#ifndef TIMG_JPEG_ARITH_H
#define TIMG_JPEG_ARITH_H
#include <stdint.h>

typedef struct {
    const uint8_t *pos, *end;
    uint64_t value;
    unsigned range, remaining;
    uint8_t dc[16][64], ac[16][256], fixed;
} timg_jpeg_arith;

void timg_jpeg_arith_init(timg_jpeg_arith *, const uint8_t *, const uint8_t *);
int timg_jpeg_arith_block(timg_jpeg_arith *decoder, unsigned start, unsigned end, unsigned high, unsigned low,
                          unsigned dc, unsigned ac, unsigned lower, unsigned upper, unsigned boundary, int *predictor,
                          unsigned *history, int16_t *coeff);
#endif
