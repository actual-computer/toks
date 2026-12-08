/* SPDX-License-Identifier: Apache-2.0 */
/*
 * pinf.h: fast zlib (RFC 1950/1951) inflate for PNG IDAT streams.
 *
 * Unlike inflate.c (the exact, byte-streaming twin of zlib's inflate() that dec_png.c uses for Pillow-exact
 * semantics on any input), this decoder needs the whole zlib stream in one buffer and is resumable only at
 * symbol boundaries. It is the fast path: dec_png.c uses it when the stream is well formed and falls back to the
 * exact decoder for anything else (any error, a short or long stream, a wrong Adler-32).
 *
 * Output goes into a caller window [win, out_end). Matches may reach back to win, so a caller that slides the
 * window keeps at least the last 32 KiB of output in it. Writes may run up to 32 bytes past out_end, so the
 * buffer needs that much slack. Adler-32 is not checked by timg_pinf_run: the caller keeps a running
 * timg_pinf_adler32 of all output (while it is still in cache) and compares it with timg_pinf_adler_want().
 */
#ifndef TOKS_IMG_PINF_H
#define TOKS_IMG_PINF_H

#include <stddef.h>
#include <stdint.h>

typedef struct timg_pinf_state timg_pinf_state;

/* cpu: timg_cpu_features() bits (BMI2 / AVX2 code paths on x86-64). NULL on allocation failure. */
timg_pinf_state *timg_pinf_open(const uint8_t *in, size_t in_len, uint64_t cpu);
void timg_pinf_close(timg_pinf_state *st);

/* Set the output window. end_is_final: out_end is the true end of all output and the stream must end exactly
 * there; otherwise out_end is only the end of the window and the caller pauses before it (out_stop). */
void timg_pinf_set_window(timg_pinf_state *st, uint8_t *win, uint8_t *out, uint8_t *out_end, int end_is_final);

/* Decode until the stream ends (1), out reaches out_stop (0; call again to continue) or an error (-1, final).
 * When the window is not final, out_stop must be at most out_end - 300 (a symbol may write 258 bytes). */
int timg_pinf_run(timg_pinf_state *st, uint8_t *out_stop);

uint8_t *timg_pinf_out(const timg_pinf_state *st);
uint32_t timg_pinf_adler_want(const timg_pinf_state *st);   /* valid after timg_pinf_run returned 1 */

uint32_t timg_pinf_adler32(uint32_t adler, const uint8_t *p, size_t n, uint64_t cpu);

#endif /* TOKS_IMG_PINF_H */
