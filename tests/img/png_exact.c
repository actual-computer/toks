/* SPDX-License-Identifier: Apache-2.0 */
/* png_exact.c: src/img/dec_png.c a second time with its fast source unable to start, so every PNG takes the exact
 * per-row path, and its two entry points renamed, so tests/img/test_png_fast.c can check the shipped decoder
 * against the exact one in one program. The library has no switch for this: the fast source starts only if
 * timg_pinf_open returns a state, and here, after pinf.h (include-guarded, so dec_png.c's own include of it is
 * skipped), timg_pinf_open is a stand-in that returns NULL and counts its calls. test_png_fast.c requires calls:
 * none would mean the fast source no longer starts through timg_pinf_open and this copy is no longer exact-only. */
#include "pinf.h"

unsigned long png_exact_refusals;

static timg_pinf_state *png_exact_refuse(void)
{
    png_exact_refusals++;
    return NULL;
}

#define timg_pinf_open(in, in_len, cpu) ((void)(in), (void)(in_len), (void)(cpu), png_exact_refuse())
#define timg_dec_png timg_dec_png_exact
#define timg_png_encode_stream timg_png_encode_stream_exact
#include "../../src/img/dec_png.c"
