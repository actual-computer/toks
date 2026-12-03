/* SPDX-License-Identifier: Apache-2.0 */
/*
 * sniff.c: zero-allocation container header inspection (PNG, JPEG, GIF, WebP), exact multi-family
 * image geometry calculation, and 2D patch position-ID generation for libtoks_img.
 */
#pragma STDC FP_CONTRACT OFF
#include "img.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/* ---- container magic detection ----------------------------------------------------------------------- */

uint32_t timg_sniff_magic(const uint8_t *buf, uint64_t len)
{
    if (buf == NULL) { return TOKS_IMG_FMT_NONE; }
    if (len >= 8u && memcmp(buf, "\x89PNG\r\n\x1a\n", 8u) == 0) {
        return TOKS_IMG_FMT_PNG;
    }
    if (len >= 3u && buf[0] == 0xFFu && buf[1] == 0xD8u && buf[2] == 0xFFu) {
        return TOKS_IMG_FMT_JPEG;
    }
    if (len >= 6u && (memcmp(buf, "GIF87a", 6u) == 0 || memcmp(buf, "GIF89a", 6u) == 0)) {
        return TOKS_IMG_FMT_GIF;
    }
    if (len >= 16u && memcmp(buf, "RIFF", 4u) == 0 && memcmp(buf + 8, "WEBP", 4u) == 0 &&
        (memcmp(buf + 12, "VP8 ", 4u) == 0 || memcmp(buf + 12, "VP8L", 4u) == 0 ||
         memcmp(buf + 12, "VP8X", 4u) == 0)) {
        return TOKS_IMG_FMT_WEBP;
    }
    return TOKS_IMG_FMT_NONE;
}

/* ---- container dimension parsers --------------------------------------------------------------------- */

static int64_t sniff_png(const uint8_t *p, uint64_t len, uint32_t *w_out, uint32_t *h_out)
{
    for (uint64_t off = 8u; off <= len && len - off >= 12u; ) {
        uint32_t clen = timg_be32(p + off);
        uint64_t step = 12ull + (uint64_t)clen;
        if (memcmp(p + off + 4u, "IHDR", 4u) == 0) {
            if (clen < 13u || step > len - off) { return TOKS_IMG_E_FORMAT; }
            uint32_t w = timg_be32(p + off + 8u), h = timg_be32(p + off + 12u);
            if (w == 0u || h == 0u || w > 0x7FFFFFFFu || h > 0x7FFFFFFFu) { return TOKS_IMG_E_FORMAT; }
            *w_out = w;
            *h_out = h;
            return 0;
        }
        if (memcmp(p + off + 4u, "IEND", 4u) == 0 || step > len - off) { break; }
        off += step;
    }
    return TOKS_IMG_E_FORMAT;
}

static int is_jpeg_sof(uint8_t m)
{
    return (m >= 0xC0u && m <= 0xC3u) || (m >= 0xC5u && m <= 0xC7u) ||
           (m >= 0xC9u && m <= 0xCBu) || (m >= 0xCDu && m <= 0xCFu);
}

static int64_t sniff_jpeg(const uint8_t *p, uint64_t len, uint32_t *w_out, uint32_t *h_out)
{
    for (uint64_t off = 2u; off < len; ) {
        if (p[off] != 0xFFu) { return TOKS_IMG_E_FORMAT; }
        while (off < len && p[off] == 0xFFu) { off++; }
        if (off >= len) { return TOKS_IMG_E_FORMAT; }
        uint8_t marker = p[off++];
        if (marker == 0x00u || marker == 0xD9u || marker == 0xDAu) { return TOKS_IMG_E_FORMAT; }
        if (marker == 0x01u || (marker >= 0xD0u && marker <= 0xD8u)) { continue; }
        if (len - off < 2u) { return TOKS_IMG_E_FORMAT; }
        uint16_t seglen = timg_be16(p + off);
        if (seglen < 2u || (uint64_t)seglen > len - off) { return TOKS_IMG_E_FORMAT; }
        if (is_jpeg_sof(marker)) {
            if (seglen < 7u) { return TOKS_IMG_E_FORMAT; }
            uint32_t h = (uint32_t)timg_be16(p + off + 3u), w = (uint32_t)timg_be16(p + off + 5u);
            if (w == 0u || h == 0u) { return TOKS_IMG_E_FORMAT; }
            *w_out = w;
            *h_out = h;
            return 0;
        }
        off += (uint64_t)seglen;
    }
    return TOKS_IMG_E_FORMAT;
}

static int64_t sniff_gif(const uint8_t *p, uint64_t len, uint32_t *w_out, uint32_t *h_out)
{
    if (len < 13u) { return TOKS_IMG_E_FORMAT; }
    uint32_t w = (uint32_t)timg_le16(p + 6u), h = (uint32_t)timg_le16(p + 8u);
    if (w == 0u || h == 0u) { return TOKS_IMG_E_FORMAT; }
    *w_out = w;
    *h_out = h;
    return 0;
}

static int64_t sniff_webp(const uint8_t *p, uint64_t len, uint32_t *w_out, uint32_t *h_out)
{
    if (len < 20u) { return TOKS_IMG_E_FORMAT; }
    uint32_t chunk_sz = timg_le32(p + 16u);
    if (memcmp(p + 12u, "VP8X", 4u) == 0) {
        if (len < 30u || chunk_sz < 10u) { return TOKS_IMG_E_FORMAT; }
        *w_out = 1u + ((uint32_t)p[24] | ((uint32_t)p[25] << 8) | ((uint32_t)p[26] << 16));
        *h_out = 1u + ((uint32_t)p[27] | ((uint32_t)p[28] << 8) | ((uint32_t)p[29] << 16));
        return 0;
    }
    if (memcmp(p + 12u, "VP8L", 4u) == 0) {
        if (len < 25u || chunk_sz < 5u || p[20] != 0x2Fu) { return TOKS_IMG_E_FORMAT; }
        uint32_t bits = timg_le32(p + 21u);
        if (((bits >> 29) & 7u) != 0u) { return TOKS_IMG_E_FORMAT; }
        *w_out = (bits & 0x3FFFu) + 1u;
        *h_out = ((bits >> 14) & 0x3FFFu) + 1u;
        return 0;
    }
    if (memcmp(p + 12u, "VP8 ", 4u) == 0) {
        if (len < 30u || chunk_sz < 10u || (p[20] & 1u) != 0u ||
            p[23] != 0x9Du || p[24] != 0x01u || p[25] != 0x2Au) {
            return TOKS_IMG_E_FORMAT;
        }
        uint32_t w = (uint32_t)(timg_le16(p + 26u) & 0x3FFFu);
        uint32_t h = (uint32_t)(timg_le16(p + 28u) & 0x3FFFu);
        if (w == 0u || h == 0u) { return TOKS_IMG_E_FORMAT; }
        *w_out = w;
        *h_out = h;
        return 0;
    }
    return TOKS_IMG_E_FORMAT;
}

TOKS_IMG_API int64_t toks_img_sniff(const void *buf, uint64_t len, toks_img_head *out)
{
    if (out == NULL) { return TOKS_IMG_E_ARG; }
    memset(out, 0, sizeof *out);
    if (buf == NULL) { return TOKS_IMG_E_ARG; }

    const uint8_t *p = (const uint8_t *)buf;
    uint32_t fmt = timg_sniff_magic(p, len), w = 0u, h = 0u;
    int64_t rc;
    switch (fmt) {
    case TOKS_IMG_FMT_PNG:  rc = sniff_png(p, len, &w, &h);  break;
    case TOKS_IMG_FMT_JPEG: rc = sniff_jpeg(p, len, &w, &h); break;
    case TOKS_IMG_FMT_GIF:  rc = sniff_gif(p, len, &w, &h);  break;
    case TOKS_IMG_FMT_WEBP: rc = sniff_webp(p, len, &w, &h); break;
    default:                return TOKS_IMG_E_FORMAT;
    }
    if (rc != 0) { return rc; }
    out->format = fmt;
    out->width  = w;
    out->height = h;
    return 0;
}

/* ---- exact 128-bit rational division u64 / u64 -> IEEE-754 binary64 (RNE) ---------------------------- */

static uint32_t msb_u64(uint64_t x)
{
#if defined(__GNUC__) || defined(__clang__)
    return 63u - (uint32_t)__builtin_clzll(x);
#else
    uint32_t b = 0u;
    while (x > 1ull) { x >>= 1; b++; }
    return b;
#endif
}

/* Exact IEEE-754 binary64 round-to-nearest-even value of (num / den) for positive 64-bit integers. */
static double exact_div_u64_to_f64(uint64_t num, uint64_t den)
{
    int e = (int)msb_u64(num) - (int)msb_u64(den);
    if (e >= 0) { if (num < (den << (unsigned)e)) { e--; } }
    else        { if ((num << (unsigned)(-e)) < den) { e--; } }

    uint64_t q = 0u;
    int round_up = 0;

#if defined(__SIZEOF_INT128__)
    int shift = 52 - e;
    if (shift >= 0) {
        __uint128_t scaled = (__uint128_t)num << (unsigned)shift;
        q = (uint64_t)(scaled / (__uint128_t)den);
        uint64_t rem = (uint64_t)(scaled % (__uint128_t)den);
        uint64_t rem_cmp = den - rem;
        round_up = (rem > rem_cmp) || (rem == rem_cmp && (q & 1ull) != 0ull);
    } else {
        __uint128_t dscaled = (__uint128_t)den << (unsigned)(-shift);
        q = (uint64_t)((__uint128_t)num / dscaled);
        __uint128_t rem = (__uint128_t)num % dscaled;
        __uint128_t rem_cmp = dscaled - rem;
        round_up = (rem > rem_cmp) || (rem == rem_cmp && (q & 1ull) != 0ull);
    }
#else
    uint64_t nhi = 0u, nlo = 0u, dhi = 0u, dlo = 0u;
    if (e >= 0) {
        nlo = num;
        dlo = den << (unsigned)e;
    } else {
        uint32_t sh = (uint32_t)(-e);
        if (sh < 64u) { nlo = num << sh; nhi = num >> (64u - sh); }
        else          { nhi = num; }
        dlo = den;
    }
    for (int i = 0; i < 53; i++) {
        q <<= 1;
        if (nhi > dhi || (nhi == dhi && nlo >= dlo)) {
            uint64_t borrow = (nlo < dlo) ? 1u : 0u;
            nlo -= dlo;
            nhi -= dhi + borrow;
            q |= 1ull;
        }
        nhi = (nhi << 1) | (nlo >> 63);
        nlo <<= 1;
    }
    int cmp = (nhi > dhi) ? 1 : (nhi < dhi) ? -1 : (nlo > dlo) ? 1 : (nlo < dlo) ? -1 : 0;
    round_up = (cmp > 0) || (cmp == 0 && (q & 1ull) != 0ull);
#endif

    if (round_up) {
        q++;
        if (q == (1ull << 53)) { q >>= 1; e++; }
    }
    uint64_t bits = ((uint64_t)(e + 1023) << 52) | (q & ((1ull << 52) - 1ull));
    double res = 0.0;
    memcpy(&res, &bits, sizeof res);
    return res;
}

/* ---- geometry helpers -------------------------------------------------------------------------------- */

static int mul_u64_ok(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) { return 0; }
    *out = a * b;
    return 1;
}

static uint64_t ceil_mult_u64(uint64_t v, uint64_t factor)
{
    return (v == 0ull) ? 0ull : (((v - 1ull) / factor + 1ull) * factor);
}

static int over_max_u64(uint64_t t, uint64_t h, uint64_t w, uint64_t max_pixels)
{
    uint64_t hw = 0ull, thw = 0ull;
    return !mul_u64_ok(h, w, &hw) || !mul_u64_ok(t, hw, &thw) || thw > max_pixels;
}

static uint64_t round_half_even_u64(double x)
{
    if (x <= 0.0) { return 0ull; }
    double fl = floor(x);
    double frac = x - fl;
    uint64_t iv = (uint64_t)fl;
    if (frac > 0.5 || (frac == 0.5 && (iv & 1ull) != 0ull)) { iv++; }
    return iv;
}

static int64_t fill_geo(const toks_img_ctx *ctx, uint32_t sw, uint32_t sh,
                        uint32_t rw, uint32_t rh, uint32_t pw, uint32_t ph,
                        uint32_t grid_t, toks_img_geo *out)
{
    uint32_t p = ctx->patch_size;
    uint32_t m = (ctx->merge_size != 0u) ? ctx->merge_size : 1u;
    uint32_t grid_h  = (p != 0u) ? (ph / p) : 0u;
    uint32_t grid_w  = (p != 0u) ? (pw / p) : 0u;
    uint32_t token_h = grid_h / m;
    uint32_t token_w = grid_w / m;

    uint64_t ghw = 0ull, n_patches = 0ull, n_tokens = 0ull, px_count = 0ull, rgb_bytes = 0ull;
    if (!mul_u64_ok((uint64_t)grid_h, (uint64_t)grid_w, &ghw) ||
        !mul_u64_ok((uint64_t)grid_t, ghw, &n_patches) ||
        !mul_u64_ok((uint64_t)token_h, (uint64_t)token_w, &n_tokens) ||
        !mul_u64_ok((uint64_t)pw, (uint64_t)ph, &px_count) ||
        !mul_u64_ok(px_count, 3ull, &rgb_bytes)) {
        return TOKS_IMG_E_LIMIT;
    }
    if (ctx->family == TOKS_IMG_FAMILY_NAVIT && ctx->fixed_tokens != 0u) {
        n_tokens = (uint64_t)ctx->fixed_tokens;
    }

    uint64_t tensor_elems = 0ull;
    if (ctx->layout == TOKS_IMG_LAYOUT_CHW) {
        tensor_elems = rgb_bytes;
    } else if (ctx->layout == TOKS_IMG_LAYOUT_PATCH_CHW) {
        uint64_t pe = 3ull * (uint64_t)p * (uint64_t)p;
        if (!mul_u64_ok(n_patches, pe, &tensor_elems)) { return TOKS_IMG_E_LIMIT; }
    } else if (ctx->layout == TOKS_IMG_LAYOUT_PATCH_MERGE2_TCHW) {
        uint64_t tp = 0ull, pe = 0ull;
        if (!mul_u64_ok(3ull * (uint64_t)ctx->temporal_patch_size, (uint64_t)p, &tp) ||
            !mul_u64_ok(tp, (uint64_t)p, &pe) ||
            !mul_u64_ok(n_patches, pe, &tensor_elems)) {
            return TOKS_IMG_E_LIMIT;
        }
    } else if (ctx->layout == TOKS_IMG_LAYOUT_PATCH_HWC_PAD) {
        uint64_t mp = 0ull, tpx = 0ull;
        if (!mul_u64_ok((uint64_t)ctx->max_patches, (uint64_t)p, &mp) ||
            !mul_u64_ok(mp, (uint64_t)p, &tpx) ||
            !mul_u64_ok(tpx, 3ull, &tensor_elems)) {
            return TOKS_IMG_E_LIMIT;
        }
    } else {
        return TOKS_IMG_E_UNSUPPORTED;
    }

    out->src_w        = sw;
    out->src_h        = sh;
    out->resized_w    = rw;
    out->resized_h    = rh;
    out->pad_right    = (pw > rw) ? (pw - rw) : 0u;
    out->pad_bottom   = (ph > rh) ? (ph - rh) : 0u;
    out->padded_w     = pw;
    out->padded_h     = ph;
    out->grid_t       = grid_t;
    out->grid_h       = grid_h;
    out->grid_w       = grid_w;
    out->token_h      = token_h;
    out->token_w      = token_w;
    out->patch_size   = p;
    out->layout       = ctx->layout;
    out->n_tiles      = 1u;
    out->n_patches    = n_patches;
    out->n_tokens     = n_tokens;
    out->rgb_bytes    = rgb_bytes;
    out->tensor_elems = tensor_elems;
    return 0;
}

/* ---- family geometry implementations ----------------------------------------------------------------- */

static int64_t geo_navit(const toks_img_ctx *ctx, uint32_t width, uint32_t height, toks_img_geo *out)
{
    uint32_t p = ctx->patch_size, m = ctx->merge_size, max_px = ctx->max_side * p;
    uint32_t p_w = width / p, p_h = height / p;
    if (p_w < 1u) { p_w = 1u; }
    if (p_h < 1u) { p_h = 1u; }

    double s1 = sqrt(exact_div_u64_to_f64((uint64_t)ctx->max_patches, (uint64_t)p_w * (uint64_t)p_h));
    double s2 = (double)max_px / (double)width;
    double s3 = (double)max_px / (double)height;
    double scale = 1.0;
    if (s1 < scale) { scale = s1; }
    if (s2 < scale) { scale = s2; }
    if (s3 < scale) { scale = s3; }

    double fw = (double)width * scale, fh = (double)height * scale;
    uint32_t rw = (fw >= (double)max_px) ? max_px : ((fw < 1.0) ? 1u : (uint32_t)fw);
    uint32_t rh = (fh >= (double)max_px) ? max_px : ((fh < 1.0) ? 1u : (uint32_t)fh);
    if (rw < 1u) { rw = 1u; } else if (rw > max_px) { rw = max_px; }
    if (rh < 1u) { rh = 1u; } else if (rh > max_px) { rh = max_px; }

    uint32_t factor = p * m;
    uint64_t pw64 = (uint64_t)rw + (uint64_t)((factor - (rw % factor)) % factor);
    uint64_t ph64 = (uint64_t)rh + (uint64_t)((factor - (rh % factor)) % factor);
    if (pw64 > UINT32_MAX || ph64 > UINT32_MAX) { return TOKS_IMG_E_LIMIT; }

    return fill_geo(ctx, width, height, rw, rh, (uint32_t)pw64, (uint32_t)ph64,
                    ctx->temporal_patch_size, out);
}

static void smart_pad_fit(uint64_t h, uint64_t w, uint64_t factor, uint64_t t_mult,
                          uint64_t max_pixels, uint64_t *out_h, uint64_t *out_w)
{
    uint64_t low = 1ull, high = h, best_h = factor, best_w = factor;
    while (low <= high) {
        uint64_t ch = low + ((high - low) >> 1);
        uint64_t cw = (w * ch) / h;
        if (cw < 1ull) { cw = 1ull; }
        uint64_t cand_h = ceil_mult_u64(ch, factor), cand_w = ceil_mult_u64(cw, factor);
        if (!over_max_u64(t_mult, cand_h, cand_w, max_pixels)) {
            best_h = cand_h;
            best_w = cand_w;
            low = ch + 1ull;
        } else {
            if (ch == 0ull) { break; }
            high = ch - 1ull;
        }
    }
    *out_h = best_h;
    *out_w = best_w;
}

static int64_t geo_smart_resize_pad(const toks_img_ctx *ctx, uint32_t width, uint32_t height,
                                    toks_img_geo *out)
{
    uint64_t factor = (uint64_t)ctx->patch_size * (uint64_t)ctx->merge_size;
    uint64_t t_mult = (uint64_t)ctx->smart_temporal_mult;
    uint64_t min_px = ctx->min_pixels, max_px = ctx->max_pixels;
    uint64_t H = ceil_mult_u64((uint64_t)height, factor);
    uint64_t W = ceil_mult_u64((uint64_t)width, factor);

    if (over_max_u64(t_mult, H, W, max_px)) {
        smart_pad_fit((uint64_t)height, (uint64_t)width, factor, t_mult, max_px, &H, &W);
    } else if (t_mult * H * W < min_px) {
        uint64_t thw = t_mult * (uint64_t)height * (uint64_t)width;
        double beta = sqrt((double)min_px / (double)thw);
        double hb = ceil((double)height * beta), wb = ceil((double)width * beta);
        if (!isfinite(hb) || !isfinite(wb) || hb > (double)UINT32_MAX || wb > (double)UINT32_MAX) {
            smart_pad_fit((uint64_t)height, (uint64_t)width, factor, t_mult, max_px, &H, &W);
        } else {
            H = ceil_mult_u64((hb < 1.0) ? 1ull : (uint64_t)hb, factor);
            W = ceil_mult_u64((wb < 1.0) ? 1ull : (uint64_t)wb, factor);
            if (over_max_u64(t_mult, H, W, max_px)) {
                smart_pad_fit((uint64_t)height, (uint64_t)width, factor, t_mult, max_px, &H, &W);
            }
        }
    }
    if (H == 0ull || W == 0ull || H > UINT32_MAX || W > UINT32_MAX) { return TOKS_IMG_E_LIMIT; }

    double sh = (double)H / (double)height, sw = (double)W / (double)width;
    double scale = (sw < sh) ? sw : sh;
    uint64_t hw_src = 0ull, thw_src = 0ull;
    int allow_upscale = mul_u64_ok((uint64_t)height, (uint64_t)width, &hw_src) &&
                        mul_u64_ok(t_mult, hw_src, &thw_src) && (thw_src < min_px);
    if (!allow_upscale && 1.0 < scale) { scale = 1.0; }

    double ch_d = floor((double)height * scale), cw_d = floor((double)width * scale);
    uint64_t ch = (ch_d < 1.0) ? 1ull : ((ch_d >= (double)H) ? H : (uint64_t)ch_d);
    uint64_t cw = (cw_d < 1.0) ? 1ull : ((cw_d >= (double)W) ? W : (uint64_t)cw_d);
    return fill_geo(ctx, width, height, (uint32_t)cw, (uint32_t)ch, (uint32_t)W, (uint32_t)H, 1u, out);
}

static int64_t geo_smart_resize(const toks_img_ctx *ctx, uint32_t width, uint32_t height,
                                toks_img_geo *out)
{
    uint64_t factor = (uint64_t)ctx->patch_size * (uint64_t)ctx->merge_size;
    uint64_t t_mult = (uint64_t)ctx->smart_temporal_mult;
    uint64_t h_eff = (uint64_t)height, w_eff = (uint64_t)width;

    uint64_t mx = (h_eff > w_eff) ? h_eff : w_eff, mn = (h_eff < w_eff) ? h_eff : w_eff;
    if ((double)mx / (double)mn > 200.0) { return TOKS_IMG_E_LIMIT; }

    if (t_mult > 1ull && (h_eff < factor || w_eff < factor)) {
        double sh = (double)factor / (double)h_eff, sw = (double)factor / (double)w_eff;
        double s = (sh > sw) ? sh : sw;
        h_eff = (uint64_t)((double)h_eff * s);
        w_eff = (uint64_t)((double)w_eff * s);
        if (h_eff == 0ull || w_eff == 0ull) { return TOKS_IMG_E_LIMIT; }
        mx = (h_eff > w_eff) ? h_eff : w_eff;
        mn = (h_eff < w_eff) ? h_eff : w_eff;
        if ((double)mx / (double)mn > 200.0) { return TOKS_IMG_E_LIMIT; }
    }

    uint64_t h_bar = round_half_even_u64((double)h_eff / (double)factor) * factor;
    uint64_t w_bar = round_half_even_u64((double)w_eff / (double)factor) * factor;

    uint64_t hw_u64 = 0ull, thw_u64 = 0ull;
    double thw_d = (mul_u64_ok(h_eff, w_eff, &hw_u64) && mul_u64_ok(t_mult, hw_u64, &thw_u64))
                   ? (double)thw_u64 : ((double)t_mult * (double)h_eff * (double)w_eff);

    if (over_max_u64(t_mult, h_bar, w_bar, ctx->max_pixels)) {
        double beta = sqrt(thw_d / (double)ctx->max_pixels);
        double hf = floor((double)h_eff / beta / (double)factor);
        double wf = floor((double)w_eff / beta / (double)factor);
        if (!isfinite(hf) || !isfinite(wf) || hf > (double)UINT32_MAX || wf > (double)UINT32_MAX) {
            return TOKS_IMG_E_LIMIT;
        }
        uint64_t hb = (hf < 1.0) ? factor : ((uint64_t)hf * factor);
        uint64_t wb = (wf < 1.0) ? factor : ((uint64_t)wf * factor);
        h_bar = (hb < factor) ? factor : hb;
        w_bar = (wb < factor) ? factor : wb;
    } else if (t_mult * h_bar * w_bar < ctx->min_pixels) {
        double beta = sqrt((double)ctx->min_pixels / thw_d);
        double hc = ceil((double)h_eff * beta / (double)factor);
        double wc = ceil((double)w_eff * beta / (double)factor);
        if (!isfinite(hc) || !isfinite(wc) || hc > (double)UINT32_MAX || wc > (double)UINT32_MAX) {
            return TOKS_IMG_E_LIMIT;
        }
        h_bar = (uint64_t)hc * factor;
        w_bar = (uint64_t)wc * factor;
    }

    if (h_bar == 0ull || w_bar == 0ull || h_bar > UINT32_MAX || w_bar > UINT32_MAX) {
        return TOKS_IMG_E_LIMIT;
    }
    return fill_geo(ctx, width, height, (uint32_t)w_bar, (uint32_t)h_bar,
                    (uint32_t)w_bar, (uint32_t)h_bar, 1u, out);
}

static int64_t geo_target_patches(const toks_img_ctx *ctx, uint32_t width, uint32_t height,
                                  toks_img_geo *out)
{
    uint32_t p = ctx->patch_size, m = ctx->merge_size;
    uint64_t max_p = (uint64_t)ctx->max_num_patches, min_p = (uint64_t)ctx->min_num_patches;

    uint64_t cph = round_half_even_u64((double)height / (double)p + 0.5);
    uint64_t cpw = round_half_even_u64((double)width / (double)p + 0.5);
    uint64_t patches_u64 = 0ull;
    double patches_d = mul_u64_ok(cph, cpw, &patches_u64) ? (double)patches_u64 : ((double)cph * (double)cpw);

    double factor = 1.0;
    if (patches_d > 0.0) {
        double s = sqrt((double)max_p / patches_d);
        if (s < 1.0) { factor = s; }
    }
    uint64_t th = (uint64_t)floor(factor * (double)cph);
    uint64_t tw = (uint64_t)floor(factor * (double)cpw);

    uint64_t prod = 0ull;
    if (mul_u64_ok(th, tw, &prod) && prod > 0ull && prod < min_p) {
        double up = sqrt((double)min_p / (double)prod);
        th = (uint64_t)ceil(up * (double)th);
        tw = (uint64_t)ceil(up * (double)tw);
    }
    if (m > 1u) {
        uint64_t rem = th % (uint64_t)m, p_up = 0ull;
        if (rem != 0ull) {
            uint64_t up_v = th + ((uint64_t)m - rem);
            th = (mul_u64_ok(up_v, tw, &p_up) && p_up <= max_p) ? up_v
               : ((th > rem) ? (th - rem) : (uint64_t)m);
        }
        rem = tw % (uint64_t)m;
        if (rem != 0ull) {
            uint64_t up_v = tw + ((uint64_t)m - rem);
            tw = (mul_u64_ok(up_v, th, &p_up) && p_up <= max_p) ? up_v
               : ((tw > rem) ? (tw - rem) : (uint64_t)m);
        }
    }

    uint64_t pw64 = 0ull, ph64 = 0ull;
    if (th == 0ull || tw == 0ull || th > UINT32_MAX || tw > UINT32_MAX ||
        !mul_u64_ok(tw, (uint64_t)p, &pw64) || !mul_u64_ok(th, (uint64_t)p, &ph64) ||
        pw64 > UINT32_MAX || ph64 > UINT32_MAX) {
        return TOKS_IMG_E_LIMIT;
    }
    return fill_geo(ctx, width, height, (uint32_t)pw64, (uint32_t)ph64,
                    (uint32_t)pw64, (uint32_t)ph64, 1u, out);
}

static int64_t geo_fixed(const toks_img_ctx *ctx, uint32_t width, uint32_t height, toks_img_geo *out)
{
    uint32_t p = ctx->patch_size;
    if (ctx->gemma_aspect_budget != 0u) {
        uint32_t m = ctx->merge_size;
        uint64_t max_p = (uint64_t)ctx->max_patches;
        uint64_t side_mult = (uint64_t)m * (uint64_t)p;
        uint64_t target_px_u64 = max_p * (uint64_t)p * (uint64_t)p;

        double target_px = (double)max_p * (double)p * (double)p;
        double factor = sqrt(target_px / ((double)height * (double)width));
        double fh = floor(factor * (double)height / (double)side_mult);
        double fw = floor(factor * (double)width / (double)side_mult);
        if (!isfinite(fh) || !isfinite(fw) || fh > (double)UINT32_MAX || fw > (double)UINT32_MAX) {
            return TOKS_IMG_E_LIMIT;
        }
        uint64_t th = (fh < 1.0) ? 0ull : ((uint64_t)fh * side_mult);
        uint64_t tw = (fw < 1.0) ? 0ull : ((uint64_t)fw * side_mult);
        if (th == 0ull && tw == 0ull) { return TOKS_IMG_E_LIMIT; }

        uint64_t max_side_tiles = max_p / ((uint64_t)m * (uint64_t)m);
        if (th == 0ull) {
            th = side_mult;
            double r = floor((double)width / (double)height);
            tw = ((r >= (double)max_side_tiles) ? max_side_tiles : (uint64_t)r) * side_mult;
        } else if (tw == 0ull) {
            tw = side_mult;
            double r = floor((double)height / (double)width);
            th = ((r >= (double)max_side_tiles) ? max_side_tiles : (uint64_t)r) * side_mult;
        }

        uint64_t area = 0ull;
        if (th == 0ull || tw == 0ull || th > UINT32_MAX || tw > UINT32_MAX ||
            !mul_u64_ok(th, tw, &area) || area > target_px_u64) {
            return TOKS_IMG_E_LIMIT;
        }
        return fill_geo(ctx, width, height, (uint32_t)tw, (uint32_t)th, (uint32_t)tw, (uint32_t)th, 1u, out);
    }

    uint64_t rw64 = (uint64_t)width, rh64 = (uint64_t)height;
    if (ctx->fixed_w > 0u && ctx->fixed_h > 0u) {
        rw64 = (uint64_t)ctx->fixed_w;
        rh64 = (uint64_t)ctx->fixed_h;
    } else if (ctx->shortest_edge > 0u) {
        if (width <= height) {
            rw64 = (uint64_t)ctx->shortest_edge;
            rh64 = ((uint64_t)ctx->shortest_edge * (uint64_t)height) / (uint64_t)width;
        } else {
            rh64 = (uint64_t)ctx->shortest_edge;
            rw64 = ((uint64_t)ctx->shortest_edge * (uint64_t)width) / (uint64_t)height;
        }
    }
    if (rw64 == 0ull || rh64 == 0ull || rw64 > UINT32_MAX || rh64 > UINT32_MAX) {
        return TOKS_IMG_E_LIMIT;
    }
    uint32_t rw = (uint32_t)rw64, rh = (uint32_t)rh64;
    uint32_t pw = rw, ph = rh;
    if (ctx->do_center_crop != 0u && ctx->crop_w > 0u && ctx->crop_h > 0u) {
        pw = ctx->crop_w;
        ph = ctx->crop_h;
    }
    return fill_geo(ctx, width, height, rw, rh, pw, ph, 1u, out);
}

/* ---- public geometry, inspect & 2D patch position IDs ------------------------------------------------ */

TOKS_IMG_API int64_t toks_img_geometry(const toks_img_ctx *ctx, uint32_t width, uint32_t height,
                                       toks_img_geo *out)
{
    if (out == NULL) { return TOKS_IMG_E_ARG; }
    memset(out, 0, sizeof *out);
    if (ctx == NULL || width == 0u || height == 0u) { return TOKS_IMG_E_ARG; }

    int64_t rc;
    switch (ctx->family) {
    case TOKS_IMG_FAMILY_NAVIT:            rc = geo_navit(ctx, width, height, out);            break;
    case TOKS_IMG_FAMILY_SMART_RESIZE_PAD: rc = geo_smart_resize_pad(ctx, width, height, out); break;
    case TOKS_IMG_FAMILY_SMART_RESIZE:     rc = geo_smart_resize(ctx, width, height, out);     break;
    case TOKS_IMG_FAMILY_TARGET_PATCHES:   rc = geo_target_patches(ctx, width, height, out);   break;
    case TOKS_IMG_FAMILY_FIXED:            rc = geo_fixed(ctx, width, height, out);            break;
    default:                               return TOKS_IMG_E_UNSUPPORTED;
    }
    if (rc != 0) { memset(out, 0, sizeof *out); }
    return rc;
}

TOKS_IMG_API int64_t toks_img_inspect(const toks_img_ctx *ctx, const void *buf, uint64_t len,
                                      toks_img_head *head, toks_img_geo *geo)
{
    if (head != NULL) { memset(head, 0, sizeof *head); }
    if (geo != NULL)  { memset(geo, 0, sizeof *geo); }
    if (ctx == NULL || buf == NULL) { return TOKS_IMG_E_ARG; }

    toks_img_head h;
    toks_img_geo g;
    int64_t rc = toks_img_sniff(buf, len, &h);
    if (rc != 0) { return rc; }
    rc = toks_img_geometry(ctx, h.width, h.height, &g);
    if (rc != 0) { return rc; }
    if (head != NULL) { *head = h; }
    if (geo != NULL)  { *geo = g; }
    return 0;
}

TOKS_IMG_API int64_t toks_img_pos_ids(const toks_img_ctx *ctx, const toks_img_geo *geo,
                                      int32_t *out_xy, uint64_t cap_pairs)
{
    if (ctx == NULL || geo == NULL || (out_xy == NULL && cap_pairs != 0u)) { return TOKS_IMG_E_ARG; }
    if (geo->layout == TOKS_IMG_LAYOUT_CHW) { return 0; }

    uint32_t m = (ctx->merge_size != 0u) ? ctx->merge_size : 2u;
    uint64_t hw = 0ull, need = 0ull;
    if (geo->grid_t == 0u || geo->grid_h > (uint32_t)INT32_MAX || geo->grid_w > (uint32_t)INT32_MAX ||
        !mul_u64_ok((uint64_t)geo->grid_h, (uint64_t)geo->grid_w, &hw)) {
        return TOKS_IMG_E_ARG;
    }

    if (geo->layout == TOKS_IMG_LAYOUT_PATCH_HWC_PAD) {
        need = (uint64_t)ctx->max_patches;
        if (hw > need) { return TOKS_IMG_E_ARG; }
    } else if (geo->layout == TOKS_IMG_LAYOUT_PATCH_MERGE2_TCHW) {
        if ((geo->grid_h % m) != 0u || (geo->grid_w % m) != 0u ||
            !mul_u64_ok((uint64_t)geo->grid_t, hw, &need) || geo->n_patches != need) {
            return TOKS_IMG_E_ARG;
        }
    } else if (geo->layout == TOKS_IMG_LAYOUT_PATCH_CHW) {
        if (!mul_u64_ok((uint64_t)geo->grid_t, hw, &need) || geo->n_patches != need) {
            return TOKS_IMG_E_ARG;
        }
    } else {
        return TOKS_IMG_E_ARG;
    }

    if (need > (uint64_t)INT64_MAX)      { return TOKS_IMG_E_LIMIT; }
    if (out_xy == NULL && cap_pairs == 0u) { return (int64_t)need; }
    if (cap_pairs < need)                { return TOKS_IMG_E_CAP; }

    uint64_t idx = 0u;
    if (geo->layout == TOKS_IMG_LAYOUT_PATCH_HWC_PAD) {
        for (uint32_t y = 0u; y < geo->grid_h; y++) {
            for (uint32_t x = 0u; x < geo->grid_w; x++, idx++) {
                out_xy[idx * 2ull] = (int32_t)x;
                out_xy[idx * 2ull + 1ull] = (int32_t)y;
            }
        }
        for (; idx < need; idx++) {
            out_xy[idx * 2ull] = -1;
            out_xy[idx * 2ull + 1ull] = -1;
        }
    } else if (geo->layout == TOKS_IMG_LAYOUT_PATCH_MERGE2_TCHW) {
        uint32_t th = geo->grid_h / m, tw = geo->grid_w / m;
        for (uint32_t t = 0u; t < geo->grid_t; t++) {
            for (uint32_t a = 0u; a < th; a++) {
                for (uint32_t b = 0u; b < tw; b++) {
                    for (uint32_t mh = 0u; mh < m; mh++) {
                        for (uint32_t mw = 0u; mw < m; mw++, idx++) {
                            out_xy[idx * 2ull] = (int32_t)(a * m + mh);
                            out_xy[idx * 2ull + 1ull] = (int32_t)(b * m + mw);
                        }
                    }
                }
            }
        }
    } else {
        for (uint32_t t = 0u; t < geo->grid_t; t++) {
            for (uint32_t py = 0u; py < geo->grid_h; py++) {
                for (uint32_t px = 0u; px < geo->grid_w; px++, idx++) {
                    out_xy[idx * 2ull] = (int32_t)py;
                    out_xy[idx * 2ull + 1ull] = (int32_t)px;
                }
            }
        }
    }
    return (int64_t)need;
}
