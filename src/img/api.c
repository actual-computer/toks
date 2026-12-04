/* SPDX-License-Identifier: Apache-2.0 */
/*
 * api.c: public entry points, version/error strings, decode dispatch, and end-to-end encode
 * pipelines for libtoks_img.
 */
#include "img.h"
#include "toks.h" /* TOKS_VERSION string macro only; zero link dependency on libtoks.a */

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

TOKS_IMG_API const char *toks_img_version(void)
{
    return TOKS_VERSION;
}

TOKS_IMG_API const char *toks_img_strerror(int64_t code)
{
    static const char msg[12][48] = {
        "ok",
        "open or read error",
        "malformed config or image format",
        "unsupported config or image feature",
        "required runtime codec library unavailable",
        "requested SIMD tier unsupported",
        "unknown error",
        "unknown error",
        "output buffer capacity too small",
        "image or config exceeds limit",
        "invalid argument",
        "out of memory"
    };
    if (code >= 0) { return msg[0]; }
    if (code >= -11) { return msg[(size_t)(-code)]; }
    return msg[6];
}

TOKS_IMG_API int64_t toks_img_decode(const toks_img_ctx *ctx, const void *buf, uint64_t len,
                                     toks_img_raw *out)
{
    if (out == NULL) { return TOKS_IMG_E_ARG; }
    memset(out, 0, sizeof *out);
    if (ctx == NULL || buf == NULL) {
        return TOKS_IMG_E_ARG;
    }

    const uint8_t *p = (const uint8_t *)buf;
    uint32_t fmt = timg_sniff_magic(p, len);
    int64_t rc;
    switch (fmt) {
    case TOKS_IMG_FMT_PNG:  rc = timg_dec_png(ctx, p, len, out);  break;
    case TOKS_IMG_FMT_JPEG: rc = timg_dec_jpeg(ctx, p, len, out); break;
    case TOKS_IMG_FMT_GIF:  rc = timg_dec_gif(ctx, p, len, out);  break;
    case TOKS_IMG_FMT_WEBP: rc = timg_dec_webp(ctx, p, len, out); break;
    default:                return TOKS_IMG_E_FORMAT;
    }

    if (rc != 0) {
        free(out->pix);
        memset(out, 0, sizeof *out);
        return rc;
    }

    out->format = fmt;
    return 0;
}

TOKS_IMG_API void toks_img_raw_free(toks_img_raw *raw)
{
    if (raw == NULL) { return; }
    free(raw->pix);
    memset(raw, 0, sizeof *raw);
}

static void zero_pad_rgb(uint8_t *dst, const toks_img_geo *g, uint64_t stride)
{
    uint64_t active_row = (uint64_t)g->resized_w * 3ull;
    if (stride > active_row) {
        uint64_t right_bytes = stride - active_row;
        for (uint32_t y = 0u; y < g->resized_h; y++) {
            memset(dst + (uint64_t)y * stride + active_row, 0, (size_t)right_bytes);
        }
    }
    if (g->pad_bottom > 0u) {
        memset(dst + (uint64_t)g->resized_h * stride, 0,
               (size_t)((uint64_t)g->pad_bottom * stride));
    }
}

static int64_t encode_rgb_into(const toks_img_ctx *ctx, const toks_img_raw *raw,
                               const toks_img_geo *g, uint8_t *dst, uint64_t dst_stride)
{
    if (ctx->do_center_crop != 0u &&
        (g->resized_w != g->padded_w || g->resized_h != g->padded_h)) {
        if (g->resized_w == 0u || g->resized_h == 0u ||
            (uint64_t)g->resized_w > UINT64_MAX / 3ull) {
            return TOKS_IMG_E_LIMIT;
        }
        uint64_t res_stride = (uint64_t)g->resized_w * 3ull;
        if (res_stride > UINT64_MAX / (uint64_t)g->resized_h) {
            return TOKS_IMG_E_LIMIT;
        }
        uint64_t res_bytes = res_stride * (uint64_t)g->resized_h;
        if ((uint64_t)(size_t)res_bytes != res_bytes) {
            return TOKS_IMG_E_NOMEM;
        }
        uint8_t *res_buf = (uint8_t *)malloc((size_t)res_bytes);
        if (res_buf == NULL) {
            return TOKS_IMG_E_NOMEM;
        }
        int64_t rc = toks_img_resize_rgb(ctx, raw, g->resized_w, g->resized_h, res_buf, res_stride);
        if (rc == 0) {
            rc = timg_center_crop_rgb(res_buf, g->resized_w, g->resized_h, res_stride,
                                      g->padded_w, g->padded_h, dst, dst_stride);
        }
        free(res_buf);
        return (rc < 0) ? rc : 0;
    }

    int64_t rc = toks_img_resize_rgb(ctx, raw, g->resized_w, g->resized_h, dst, dst_stride);
    if (rc != 0) {
        return rc;
    }
    zero_pad_rgb(dst, g, dst_stride);
    return 0;
}

typedef struct timg_raw_stream_ud {
    const uint8_t *pix;
    uint64_t       row_bytes;
    uint32_t       h;
    uint32_t       cur_y;
} timg_raw_stream_ud;

static int64_t raw_next_rows(void *ud, uint8_t *dst, uint32_t max_rows, uint32_t *got_rows)
{
    timg_raw_stream_ud *s = (timg_raw_stream_ud *)ud;
    if (s == NULL || dst == NULL || got_rows == NULL || max_rows == 0u) {
        return TOKS_IMG_E_ARG;
    }
    if (s->cur_y >= s->h) {
        *got_rows = 0u;
        return TOKS_IMG_E_FORMAT;
    }
    uint32_t rem = s->h - s->cur_y;
    uint32_t n = (max_rows < rem) ? max_rows : rem;
    uint64_t off = (uint64_t)s->cur_y * s->row_bytes;
    uint64_t bytes = (uint64_t)n * s->row_bytes;
    memcpy(dst, s->pix + (size_t)off, (size_t)bytes);
    s->cur_y += n;
    *got_rows = n;
    return 0;
}

static int64_t encode_stream_dispatch(const toks_img_ctx *ctx, const void *buf, uint64_t len,
                                      int out_kind, void *out, uint64_t cap, toks_img_geo *geo)
{
    if (geo != NULL) { memset(geo, 0, sizeof *geo); }
    if (ctx == NULL || buf == NULL || (out == NULL && cap != 0u)) {
        return TOKS_IMG_E_ARG;
    }
    if (out_kind != TIMG_OUT_RGB8 && out_kind != TIMG_OUT_F32 && out_kind != TIMG_OUT_BF16) {
        return TOKS_IMG_E_ARG;
    }
    if (len == 0u) {
        return TOKS_IMG_E_FORMAT;
    }

    /* Zero-frame-allocation streaming fast path for JPEG and PNG. */
    if (ctx->do_center_crop == 0u &&
        ctx->resample != TOKS_IMG_RESAMPLE_TORCH_F32_BICUBIC_AA) {
        uint32_t fmt = timg_sniff_magic((const uint8_t *)buf, len);
        int64_t s_rc = TIMG_STREAM_FALLBACK;
        if (fmt == TOKS_IMG_FMT_JPEG) {
            s_rc = timg_jpeg_encode_stream(ctx, (const uint8_t *)buf, len, out_kind, out, cap, geo);
        } else if (fmt == TOKS_IMG_FMT_PNG) {
            s_rc = timg_png_encode_stream(ctx, (const uint8_t *)buf, len, out_kind, out, cap, geo);
        }
        if (s_rc != TIMG_STREAM_FALLBACK) {
            return s_rc;
        }
        if (geo != NULL) { memset(geo, 0, sizeof *geo); }
    }

    /* Fallback path: decode full raw raster, compute geometry, validate sizing/cap. */
    toks_img_raw raw;
    int64_t rc = toks_img_decode(ctx, buf, len, &raw);
    if (rc != 0) {
        return rc;
    }

    toks_img_geo g;
    rc = toks_img_geometry(ctx, raw.w, raw.h, &g);
    if (rc != 0) {
        toks_img_raw_free(&raw);
        return rc;
    }
    if (geo != NULL) { *geo = g; }

    uint64_t required = (out_kind == TIMG_OUT_RGB8) ? g.rgb_bytes : g.tensor_elems;
    if (required > (uint64_t)INT64_MAX) {
        toks_img_raw_free(&raw);
        return TOKS_IMG_E_LIMIT;
    }
    if (out == NULL && cap == 0u) {
        toks_img_raw_free(&raw);
        return (int64_t)required;
    }
    if (cap < required) {
        toks_img_raw_free(&raw);
        return TOKS_IMG_E_CAP;
    }

    if (out_kind == TIMG_OUT_RGB8) {
        uint64_t stride = (uint64_t)g.padded_w * 3ull;
        rc = encode_rgb_into(ctx, &raw, &g, (uint8_t *)out, stride);
        toks_img_raw_free(&raw);
        if (rc != 0) {
            return rc;
        }
        return (int64_t)g.rgb_bytes;
    }

    /* Direct float32 antialiased bicubic + NCHW normalize (no intermediate uint8 rounding). */
    if (ctx->resample == TOKS_IMG_RESAMPLE_TORCH_F32_BICUBIC_AA &&
        ctx->layout == TOKS_IMG_LAYOUT_CHW &&
        ctx->do_center_crop == 0u &&
        g.resized_w == g.padded_w && g.resized_h == g.padded_h) {
        if (out_kind == TIMG_OUT_F32) {
            rc = timg_resize_norm_chw_f32(ctx, &raw, g.resized_w, g.resized_h, (float *)out, cap);
        } else {
            rc = timg_resize_norm_chw_bf16(ctx, &raw, g.resized_w, g.resized_h, (uint16_t *)out, cap);
        }
        toks_img_raw_free(&raw);
        return (rc < 0) ? rc : (int64_t)g.tensor_elems;
    }

    /* Stream decoded raw rows directly through resize + SIMD normalize + patchify without rgb_buf. */
    if (ctx->do_center_crop == 0u &&
        ctx->resample != TOKS_IMG_RESAMPLE_TORCH_F32_BICUBIC_AA) {
        uint32_t bpp = timg_mode_bpp(raw.mode);
        if (bpp != 0u && raw.pix != NULL) {
            timg_raw_stream_ud rud;
            rud.pix       = raw.pix;
            rud.row_bytes = (uint64_t)raw.w * (uint64_t)bpp;
            rud.h         = raw.h;
            rud.cur_y     = 0u;

            timg_stream_src rsrc;
            memset(&rsrc, 0, sizeof rsrc);
            rsrc.w         = raw.w;
            rsrc.h         = raw.h;
            rsrc.mode      = raw.mode;
            rsrc.has_trns  = raw.has_trns;
            rsrc.trns_v    = raw.trns_v;
            rsrc.pcore     = raw.pcore;
            rsrc.is_rgbx   = 0u;
            rsrc.pal       = (raw.mode == TOKS_IMG_MODE_P) ? raw.pal : NULL;
            rsrc.next_rows = raw_next_rows;
            rsrc.ud        = &rud;

            rc = timg_stream_encode(ctx, &rsrc, &g, out_kind, out, cap);
            if (rc != TIMG_STREAM_FALLBACK) {
                toks_img_raw_free(&raw);
                return rc;
            }
        }
    }

    if ((uint64_t)(size_t)g.rgb_bytes != g.rgb_bytes) {
        toks_img_raw_free(&raw);
        return TOKS_IMG_E_NOMEM;
    }
    uint8_t *tmp = (uint8_t *)malloc((size_t)g.rgb_bytes);
    if (tmp == NULL) {
        toks_img_raw_free(&raw);
        return TOKS_IMG_E_NOMEM;
    }

    uint64_t stride = (uint64_t)g.padded_w * 3ull;
    rc = encode_rgb_into(ctx, &raw, &g, tmp, stride);
    toks_img_raw_free(&raw);
    if (rc != 0) {
        free(tmp);
        return rc;
    }

    if (out_kind == TIMG_OUT_F32) {
        rc = toks_img_patchify_f32(ctx, &g, tmp, stride, (float *)out, cap);
    } else {
        rc = toks_img_patchify_bf16(ctx, &g, tmp, stride, (uint16_t *)out, cap);
    }
    free(tmp);
    return rc;
}

TOKS_IMG_API int64_t toks_img_encode_rgb(const toks_img_ctx *ctx, const void *buf, uint64_t len,
                                         uint8_t *out, uint64_t cap, toks_img_geo *geo)
{
    return encode_stream_dispatch(ctx, buf, len, TIMG_OUT_RGB8, out, cap, geo);
}

TOKS_IMG_API int64_t toks_img_encode_f32(const toks_img_ctx *ctx, const void *buf, uint64_t len,
                                         float *out, uint64_t cap_elems, toks_img_geo *geo)
{
    return encode_stream_dispatch(ctx, buf, len, TIMG_OUT_F32, out, cap_elems, geo);
}

TOKS_IMG_API int64_t toks_img_encode_bf16(const toks_img_ctx *ctx, const void *buf, uint64_t len,
                                          uint16_t *out, uint64_t cap_elems, toks_img_geo *geo)
{
    return encode_stream_dispatch(ctx, buf, len, TIMG_OUT_BF16, out, cap_elems, geo);
}
