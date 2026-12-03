/* SPDX-License-Identifier: Apache-2.0 */
/*
 * inflate.h: built-in zero-dependency streaming RFC 1950 (zlib) + RFC 1951 (deflate) inflater.
 *
 * Pure C17, zero external dependencies, zero writable global state, byte-granular streaming
 * suspend/resume matching zlib inflate(..., Z_NO_FLUSH) semantics.
 */
#ifndef TOKS_IMG_INFLATE_H
#define TOKS_IMG_INFLATE_H

#include <stddef.h>
#include <stdint.h>

#define TIMG_INF_OK          0
#define TIMG_INF_STREAM_END  1
#define TIMG_INF_ERR        (-1)

#define TIMG_INF_WIN_SIZE    32768u
#define TIMG_INF_WIN_MASK    32767u

/* Primary Huffman lookup table bit widths and proven upper-bound total capacities */
#define TIMG_INF_CL_ROOT     7u
#define TIMG_INF_LIT_ROOT    10u
#define TIMG_INF_DIST_ROOT   9u

#define TIMG_INF_CL_CAP      128u
#define TIMG_INF_LIT_CAP     2560u
#define TIMG_INF_DIST_CAP    768u

typedef struct timg_inf {
    uint64_t bitbuf;
    uint32_t nbits;
    uint32_t state;
    uint32_t last;
    uint32_t cmf;
    uint32_t adler;
    uint32_t copy_len;
    uint32_t copy_dist;
    uint32_t lit_val;
    uint32_t extra_bits;
    uint32_t nlit;
    uint32_t ndist;
    uint32_t ncode;
    uint32_t idx;
    uint32_t cl_mask;
    uint32_t lit_mask;
    uint32_t dist_mask;
    uint32_t win_pos;
    uint32_t win_total;
    uint8_t  cl_lens[19];
    uint8_t  lens[316];
    uint32_t cl_tbl[TIMG_INF_CL_CAP];
    uint32_t lit_tbl[TIMG_INF_LIT_CAP];
    uint32_t dist_tbl[TIMG_INF_DIST_CAP];
    uint8_t  win[TIMG_INF_WIN_SIZE];
} timg_inf;

/* Initialize streaming inflater state (O(1); does not zero the 32 KiB window). */
void timg_inf_init(timg_inf *s);

/*
 * Advance inflation using available input/output slices (Z_NO_FLUSH semantics).
 * Updates *in, *avail_in, *out, *avail_out in place.
 * Returns TIMG_INF_OK, TIMG_INF_STREAM_END, or TIMG_INF_ERR.
 */
int timg_inf_step(timg_inf *s,
                  const uint8_t **in, size_t *avail_in,
                  uint8_t **out, size_t *avail_out);

#endif /* TOKS_IMG_INFLATE_H */
