/* SPDX-License-Identifier: Apache-2.0 */
/* png_exact.c: src/img/dec_png.c a second time, the fast source compiled out and its two entry points renamed, so
 * tests/img/test_png_fast.c can check the shipped decoder against the exact per-row decoder in one program. */
#define TIMG_PNG_FAST 0
#define timg_dec_png timg_dec_png_exact
#define timg_png_encode_stream timg_png_encode_stream_exact
#include "../../src/img/dec_png.c"
