/* SPDX-License-Identifier: Apache-2.0 */
#include "img.h"
#include <string.h>

#if defined(TIMG_JPEG_NATIVE)
const timg_jpeg_ops *timg_jpeg_select_ops(const toks_img_ctx *ctx)
{
#if defined(TIMG_ARCH_X86_64)
    if (ctx->tier != TOKS_IMG_TIER_AVX2)
        return NULL;
    uint64_t wide = TOKS_X86_AVX512F | TOKS_X86_AVX512BW | TOKS_X86_AVX512VL | TOKS_X86_AVX512VBMI;
    return (ctx->cpu_features & wide) == wide ? &timg_jpeg_native_ops : &timg_jpeg_avx2_ops;
#else
    return ctx->tier == TOKS_IMG_TIER_NEON ? &timg_jpeg_native_ops : NULL;
#endif
}
#endif

int64_t timg_dec_jpeg(const toks_img_ctx *ctx, const uint8_t *buf, uint64_t len, toks_img_raw *out)
{
    if (!out)
        return TOKS_IMG_E_ARG;
    memset(out, 0, sizeof *out);
    if (!ctx || (!buf && len))
        return TOKS_IMG_E_ARG;
    if (len > SIZE_MAX)
        return TOKS_IMG_E_LIMIT;
    if (len < 3 || buf[0] != 255 || buf[1] != 216 || buf[2] != 255)
        return TOKS_IMG_E_FORMAT;
#if defined(TIMG_JPEG_NATIVE)
    if (ctx->jpeg_ops) {
        int64_t rc = ctx->jpeg_ops->raw(ctx, buf, (size_t)len, out);
        if (rc != TIMG_STREAM_FALLBACK)
            return rc;
    }
#endif
    return timg_portable_jpeg_raw(ctx, buf, (size_t)len, out);
}

int64_t timg_jpeg_encode_stream(const toks_img_ctx *ctx, const uint8_t *buf, uint64_t len, int kind, void *out,
                                uint64_t cap, toks_img_geo *geo)
{
    if (!ctx || !buf || (!out && cap))
        return TOKS_IMG_E_ARG;
    if (len > SIZE_MAX)
        return TOKS_IMG_E_LIMIT;
#if defined(TIMG_JPEG_NATIVE)
    if (ctx->jpeg_ops)
        return ctx->jpeg_ops->encode(ctx, buf, (size_t)len, kind, out, cap, geo);
#else
    (void)kind;
    (void)geo;
#endif
    return TIMG_STREAM_FALLBACK;
}
