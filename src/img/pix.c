/* SPDX-License-Identifier: Apache-2.0 */
/*
 * pix.c: Pillow-exact and PyTorch-exact resamplers, alpha compositor, center crop, and fused
 * normalize/patchify engine across all supported output layouts.
 *
 * Portable C17 scalar implementation paired with bit-identical arm64 NEON and x86-64 AVX2
 * inner loops for both 8-bit fixed-point and float32 separable resampling. Zero writable global state.
 */
#pragma STDC FP_CONTRACT OFF

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "img.h"

#if defined(TIMG_ARCH_ARM64)
#  include <arm_neon.h>
#elif defined(TIMG_ARCH_X86_64)
#  include <immintrin.h>
#endif

#if defined(TIMG_ARCH_X86_64) && (defined(__GNUC__) || defined(__clang__))
#  define TIMG_TARGET_AVX2 __attribute__((target("avx2")))
#else
#  define TIMG_TARGET_AVX2
#endif

/* ---- scalar arithmetic & overflow helpers ------------------------------------------------------------ */

/* Exact Pillow MULDIV255: deliberate two-shift approximation matching Convert.c. */
static inline uint8_t timg_muldiv255(uint32_t v, uint32_t a)
{
    uint32_t t = v * a + 128u;
    return (uint8_t)((t + (t >> 8)) >> 8);
}

/* Exact Pillow rgba2rgbA / la2lA unpremultiply via m255[a] = 255 * ceil(2^24 / a). */
static inline void timg_init_unpremul_lut(uint64_t m255[256])
{
    m255[0] = 0ull;
    m255[255] = 0ull;
    for (uint32_t a = 1u; a < 255u; a++) {
        m255[a] = 255ull * (((1ull << 24) + (uint64_t)a - 1ull) / (uint64_t)a);
    }
}

static inline uint8_t timg_unpremul(uint32_t v, uint32_t a, const uint64_t m255[256])
{
    if (a == 0u || a == 255u) { return (uint8_t)v; }
    uint32_t q = (uint32_t)(((uint64_t)v * m255[a]) >> 24);
    return (uint8_t)(q > 255u ? 255u : q);
}

static inline uint8_t timg_clip8(int32_t v)
{
    if (v <= 0) { return 0u; }
    uint32_t u = (uint32_t)v >> 22;
    return u >= 255u ? 255u : (uint8_t)u;
}

static inline uint8_t timg_clip8_p(int32_t v, int p)
{
    if (v <= 0) { return 0u; }
    uint32_t u = (uint32_t)v >> (unsigned)p;
    return u >= 255u ? 255u : (uint8_t)u;
}

static inline uint16_t timg_clip_u16(double ss)
{
    if (ss <= 0.0) { return 0u; }
    if (ss >= 65535.0) { return 65535u; }
    int32_t iv = (int32_t)(ss + 0.5);
    return (uint16_t)(iv > 65535 ? 65535 : iv);
}

static inline int timg_mul_u64(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) { return 0; }
    *out = a * b;
    return 1;
}

static int64_t timg_alloc_buf(uint64_t bytes, uint8_t **out)
{
    *out = NULL;
    if (bytes == 0ull || bytes > (uint64_t)SIZE_MAX) { return TOKS_IMG_E_LIMIT; }
    uint8_t *p = (uint8_t *)malloc((size_t)bytes);
    if (p == NULL) { return TOKS_IMG_E_NOMEM; }
    *out = p;
    return 0;
}

static int64_t timg_alloc_raster(uint32_t w, uint32_t h, uint32_t bpp, uint8_t **out)
{
    uint64_t px = 0ull, bytes = 0ull;
    if (!timg_mul_u64((uint64_t)w, (uint64_t)h, &px) ||
        !timg_mul_u64(px, (uint64_t)bpp, &bytes)) {
        *out = NULL;
        return TOKS_IMG_E_LIMIT;
    }
    return timg_alloc_buf(bytes, out);
}

/* ---- Pillow / PyTorch v2 fixed-point filter & coefficient tables ------------------------------------- */

typedef struct timg_co {
    int32_t *bounds;  /* 2 * outsize: [xmin, count] per output pixel */
    int32_t *kk_i32;  /* ksize * outsize (quantized 22-bit fixed-point) */
    int16_t *kk_i16;  /* ksize2 * outsize (quant == 2 native int16, zero-padded to even ksize2) */
    double  *kk_f64;  /* ksize * outsize (unquantized double for I;16) */
    int32_t  ksize;
    int32_t  ksize2;  /* (ksize + 1) & ~1 when kk_i16 != NULL */
    int      shift_p; /* dynamic precision p in [1, 22] when kk_i16 != NULL */
    uint32_t insize;
    uint32_t outsize;
} timg_co;

static void timg_co_free(timg_co *co)
{
    free(co->bounds);
    free(co->kk_i32);
    free(co->kk_i16);
    free(co->kk_f64);
    memset(co, 0, sizeof(*co));
}

static inline double timg_bicubic_filter(double x)
{
    if (x < 0.0) { x = -x; }
    if (x < 1.0) { return ((1.5 * x - 2.5) * x) * x + 1.0; }
    if (x < 2.0) { return (((x - 5.0) * x + 8.0) * x - 4.0) * (-0.5); }
    return 0.0;
}

static inline double timg_bilinear_filter(double x)
{
    if (x < 0.0) { x = -x; }
    return (x < 1.0) ? (1.0 - x) : 0.0;
}

/* quant: 0 = unquantized double (I;16), 1 = Pillow 22-bit signed, 2 = Torch v2 dynamic int16.
 * filter_kind: 0 = bicubic (a = -0.5, support = 2.0), 1 = bilinear (triangle, support = 1.0). */
static int64_t timg_co_build(uint32_t insize, uint32_t outsize, int quant, int filter_kind, timg_co *co)
{
    memset(co, 0, sizeof(*co));
    co->insize = insize;
    co->outsize = outsize;

    double scale = (quant == 2) ? ((double)insize / (double)outsize)
                                : ((double)(float)insize / (double)outsize);
    double filterscale = scale < 1.0 ? 1.0 : scale;
    double support = (filter_kind == 1 ? 1.0 : 2.0) * filterscale;
    double inv_filterscale = 1.0 / filterscale;

    int64_t ceil_sup = (int64_t)support;
    if (support > (double)ceil_sup) { ceil_sup++; }
    if (ceil_sup < 0 || ceil_sup > 0x3fffffffll) { return TOKS_IMG_E_LIMIT; }
    int32_t ksize = (int32_t)(ceil_sup * 2ll + 1ll);
    uint64_t kbytes = (uint64_t)(uint32_t)ksize * 8ull;
    if (ksize <= 0 || kbytes > (uint64_t)INT32_MAX || (uint64_t)outsize > (uint64_t)INT32_MAX / kbytes) {
        return TOKS_IMG_E_LIMIT;
    }
    co->ksize = ksize;

    uint64_t total_elems = (uint64_t)outsize * (uint64_t)(uint32_t)ksize;
    if (total_elems > (uint64_t)SIZE_MAX / sizeof(double) ||
        (uint64_t)outsize > (uint64_t)SIZE_MAX / (2ull * sizeof(int32_t))) {
        return TOKS_IMG_E_LIMIT;
    }

    double *kk = (double *)malloc((size_t)total_elems * sizeof(double));
    int32_t *bounds = (kk != NULL) ? (int32_t *)malloc((size_t)outsize * 2u * sizeof(int32_t)) : NULL;
    int32_t *ki = NULL;
    int64_t rc = TOKS_IMG_E_NOMEM;
    if (kk == NULL || bounds == NULL) { goto fail; }

    double wt_max = 0.0;
    for (uint32_t xx = 0u; xx < outsize; xx++) {
        double center = (quant == 2) ? (scale * ((double)xx + 0.5)) : (((double)xx + 0.5) * scale);
        int32_t xmin = (int32_t)(center - support + 0.5);
        int32_t xmax = (int32_t)(center + support + 0.5);
        if (xmin < 0) { xmin = 0; }
        if (xmax > (int32_t)insize) { xmax = (int32_t)insize; }
        int32_t count = xmax - xmin;
        if (count < 0) { count = 0; }
        if (count > ksize) { count = ksize; }
        bounds[(size_t)xx * 2u + 0u] = xmin;
        bounds[(size_t)xx * 2u + 1u] = count;

        double *k = kk + (size_t)xx * (size_t)(uint32_t)ksize;
        double ww = 0.0;
        for (int32_t x = 0; x < count; x++) {
            double arg = ((double)(x + xmin) - center + 0.5) * inv_filterscale;
            k[x] = (filter_kind == 1) ? timg_bilinear_filter(arg) : timg_bicubic_filter(arg);
            ww += k[x];
        }
        if (ww != 0.0) {
            for (int32_t x = 0; x < count; x++) {
                k[x] /= ww;
                if (k[x] > wt_max) { wt_max = k[x]; }
            }
        }
        for (int32_t x = count; x < ksize; x++) { k[x] = 0.0; }
    }

    co->bounds = bounds;
    if (quant == 0) { co->kk_f64 = kk; return 0; }

    ki = (int32_t *)malloc((size_t)total_elems * sizeof(int32_t));
    if (ki == NULL) { goto fail; }

    if (quant == 2) {
        int p = 0;
        while (p < 22 && (int64_t)(0.5 + wt_max * (double)(1ull << (unsigned)(p + 1))) < 32768ll) { p++; }
        if (p < 1) { p = 1; }
        int32_t ksize2 = (ksize + 1) & ~1;
        uint64_t total_i16 = (uint64_t)outsize * (uint64_t)(uint32_t)ksize2;
        if (total_i16 > (uint64_t)SIZE_MAX / sizeof(int16_t)) { rc = TOKS_IMG_E_LIMIT; goto fail; }
        int16_t *k16 = (int16_t *)malloc((size_t)total_i16 * sizeof(int16_t));
        if (k16 == NULL) { goto fail; }
        double pscale = (double)(1ull << (unsigned)p);
        unsigned sh = (unsigned)(22 - p);
        int i16_ok = 1;
        for (uint32_t xx = 0u; xx < outsize; xx++) {
            const double *ks = kk + (size_t)xx * (size_t)(uint32_t)ksize;
            int32_t *kd32 = ki + (size_t)xx * (size_t)(uint32_t)ksize;
            int16_t *kd16 = k16 + (size_t)xx * (size_t)(uint32_t)ksize2;
            for (int32_t t = 0; t < ksize; t++) {
                double v = ks[t] * pscale;
                int32_t w16 = (v < 0.0) ? (int32_t)(v - 0.5) : (int32_t)(v + 0.5);
                if (w16 < INT16_MIN || w16 > INT16_MAX) { i16_ok = 0; }
                kd32[t] = (int32_t)((uint32_t)w16 << sh);
                kd16[t] = (int16_t)w16;
            }
            for (int32_t t = ksize; t < ksize2; t++) { kd16[t] = 0; }
        }
        if (i16_ok) { co->kk_i16 = k16; co->ksize2 = ksize2; co->shift_p = p; }
        else { free(k16); }
    } else {
        for (size_t i = 0u; i < (size_t)total_elems; i++) {
            double w = kk[i];
            ki[i] = (w < 0.0) ? (int32_t)(-0.5 + w * 4194304.0) : (int32_t)(0.5 + w * 4194304.0);
        }
    }
    free(kk);
    co->kk_i32 = ki;
    return 0;

fail:
    free(ki);
    free(kk);
    if (co->bounds == NULL) { free(bounds); }
    timg_co_free(co);
    return rc;
}

/* ---- 8bpc resampling kernels: portable C17 scalar twin ----------------------------------------------- */

static void timg_h8_4ch_scalar(const uint8_t *src, uint8_t *dst, uint32_t nrows, const timg_co *co)
{
    const size_t in_pitch = (size_t)co->insize * 4u, out_pitch = (size_t)co->outsize * 4u;
    const size_t ksize = (size_t)(uint32_t)co->ksize;
    for (uint32_t yy = 0u; yy < nrows; yy++) {
        const uint8_t *srow = src + (size_t)yy * in_pitch;
        uint8_t *drow = dst + (size_t)yy * out_pitch;
        for (uint32_t xx = 0u; xx < co->outsize; xx++) {
            const uint8_t *s = srow + (size_t)(uint32_t)co->bounds[(size_t)xx * 2u] * 4u;
            int32_t count = co->bounds[(size_t)xx * 2u + 1u];
            const int32_t *k = co->kk_i32 + (size_t)xx * ksize;
            int32_t ss0 = 1 << 21, ss1 = 1 << 21, ss2 = 1 << 21, ss3 = 1 << 21;
            for (int32_t x = 0; x < count; x++, s += 4) {
                int32_t kv = k[x];
                ss0 += (int32_t)s[0] * kv; ss1 += (int32_t)s[1] * kv;
                ss2 += (int32_t)s[2] * kv; ss3 += (int32_t)s[3] * kv;
            }
            drow[(size_t)xx * 4u + 0u] = timg_clip8(ss0); drow[(size_t)xx * 4u + 1u] = timg_clip8(ss1);
            drow[(size_t)xx * 4u + 2u] = timg_clip8(ss2); drow[(size_t)xx * 4u + 3u] = timg_clip8(ss3);
        }
    }
}

static void timg_h8_1ch_scalar(const uint8_t *src, uint8_t *dst, uint32_t nrows, const timg_co *co)
{
    const size_t ksize = (size_t)(uint32_t)co->ksize;
    for (uint32_t yy = 0u; yy < nrows; yy++) {
        const uint8_t *srow = src + (size_t)yy * (size_t)co->insize;
        uint8_t *drow = dst + (size_t)yy * (size_t)co->outsize;
        for (uint32_t xx = 0u; xx < co->outsize; xx++) {
            const uint8_t *s = srow + (size_t)(uint32_t)co->bounds[(size_t)xx * 2u];
            int32_t count = co->bounds[(size_t)xx * 2u + 1u];
            const int32_t *k = co->kk_i32 + (size_t)xx * ksize;
            int32_t ss = 1 << 21;
            for (int32_t x = 0; x < count; x++) { ss += (int32_t)s[x] * k[x]; }
            drow[xx] = timg_clip8(ss);
        }
    }
}

static void timg_h8_i16_4ch_scalar(const uint8_t *src, uint8_t *dst, uint32_t nrows, const timg_co *co)
{
    const size_t in_pitch = (size_t)co->insize * 4u, out_pitch = (size_t)co->outsize * 4u;
    const size_t ksize2 = (size_t)(uint32_t)co->ksize2;
    const int p = co->shift_p;
    const int32_t rnd = 1 << (p - 1);
    for (uint32_t yy = 0u; yy < nrows; yy++) {
        const uint8_t *srow = src + (size_t)yy * in_pitch;
        uint8_t *drow = dst + (size_t)yy * out_pitch;
        for (uint32_t xx = 0u; xx < co->outsize; xx++) {
            const uint8_t *s = srow + (size_t)(uint32_t)co->bounds[(size_t)xx * 2u] * 4u;
            int32_t count = co->bounds[(size_t)xx * 2u + 1u];
            const int16_t *k = co->kk_i16 + (size_t)xx * ksize2;
            int32_t ss0 = rnd, ss1 = rnd, ss2 = rnd, ss3 = rnd;
            for (int32_t t = 0; t < count; t++, s += 4) {
                int32_t kv = (int32_t)k[t];
                ss0 += (int32_t)s[0] * kv; ss1 += (int32_t)s[1] * kv;
                ss2 += (int32_t)s[2] * kv; ss3 += (int32_t)s[3] * kv;
            }
            drow[(size_t)xx * 4u + 0u] = timg_clip8_p(ss0, p); drow[(size_t)xx * 4u + 1u] = timg_clip8_p(ss1, p);
            drow[(size_t)xx * 4u + 2u] = timg_clip8_p(ss2, p); drow[(size_t)xx * 4u + 3u] = timg_clip8_p(ss3, p);
        }
    }
}

/* ---- 8bpc resampling kernels: arm64 NEON (bit-identical to scalar) ----------------------------------- */

#if defined(TIMG_ARCH_ARM64)

static inline int32x4_t timg_neon_u8x4_to_s32(const uint8_t *p)
{
    uint32_t u;
    memcpy(&u, p, 4u);
    return vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u))))));
}

static inline int16x4_t timg_neon_u8x4_to_s16(const uint8_t *p)
{
    uint32_t u;
    memcpy(&u, p, 4u);
    return vreinterpret_s16_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u)))));
}

static inline void timg_neon_store4_px(uint8_t *d0, uint8_t *d1, uint8_t *d2, uint8_t *d3, size_t off,
                                       int32x4_t r0, int32x4_t r1, int32x4_t r2, int32x4_t r3)
{
    int16x8_t s01 = vcombine_s16(vqmovn_s32(r0), vqmovn_s32(r1));
    int16x8_t s23 = vcombine_s16(vqmovn_s32(r2), vqmovn_s32(r3));
    uint32x4_t pk = vreinterpretq_u32_u8(vcombine_u8(vqmovun_s16(s01), vqmovun_s16(s23)));
    uint32_t u0 = vgetq_lane_u32(pk, 0), u1 = vgetq_lane_u32(pk, 1);
    uint32_t u2 = vgetq_lane_u32(pk, 2), u3 = vgetq_lane_u32(pk, 3);
    memcpy(d0 + off, &u0, 4u); memcpy(d1 + off, &u1, 4u);
    memcpy(d2 + off, &u2, 4u); memcpy(d3 + off, &u3, 4u);
}

static inline void timg_neon_store1_px(uint8_t *d0, size_t off, int32x4_t r0)
{
    int16x4_t s16 = vqmovn_s32(r0);
    uint32_t u0 = vget_lane_u32(vreinterpret_u32_u8(vqmovun_s16(vcombine_s16(s16, s16))), 0);
    memcpy(d0 + off, &u0, 4u);
}

#define TIMG_NEON_H32_4TAPS(ACC, P, KV)                                                             \
    do {                                                                                            \
        uint16x8_t _lo = vmovl_u8(vget_low_u8(P)), _hi = vmovl_high_u8(P);                          \
        (ACC) = vmlaq_laneq_s32((ACC), vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(_lo))), (KV), 0); \
        (ACC) = vmlaq_laneq_s32((ACC), vreinterpretq_s32_u32(vmovl_high_u16(_lo)), (KV), 1);        \
        (ACC) = vmlaq_laneq_s32((ACC), vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(_hi))), (KV), 2); \
        (ACC) = vmlaq_laneq_s32((ACC), vreinterpretq_s32_u32(vmovl_high_u16(_hi)), (KV), 3);        \
    } while (0)

#define TIMG_NEON_H16_4TAPS(ACC, P, KV)                                                             \
    do {                                                                                            \
        int16x8_t _lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(P)));                            \
        int16x8_t _hi = vreinterpretq_s16_u16(vmovl_high_u8(P));                                    \
        (ACC) = vmlal_lane_s16((ACC), vget_low_s16(_lo), (KV), 0);                                  \
        (ACC) = vmlal_high_lane_s16((ACC), _lo, (KV), 1);                                           \
        (ACC) = vmlal_lane_s16((ACC), vget_low_s16(_hi), (KV), 2);                                  \
        (ACC) = vmlal_high_lane_s16((ACC), _hi, (KV), 3);                                           \
    } while (0)

static void timg_h8_4ch_neon(const uint8_t *src, uint8_t *dst, uint32_t nrows, const timg_co *co)
{
    const size_t in_pitch = (size_t)co->insize * 4u, out_pitch = (size_t)co->outsize * 4u;
    const size_t ksize = (size_t)(uint32_t)co->ksize;
    const int32_t *bounds = co->bounds, *kk = co->kk_i32;
    const int32x4_t vinit = vdupq_n_s32(1 << 21);

    uint32_t yy = 0u;
    for (; yy + 4u <= nrows; yy += 4u) {
        const uint8_t *sr0 = src + (size_t)yy * in_pitch, *sr1 = sr0 + in_pitch, *sr2 = sr1 + in_pitch, *sr3 = sr2 + in_pitch;
        uint8_t *dr0 = dst + (size_t)yy * out_pitch, *dr1 = dr0 + out_pitch, *dr2 = dr1 + out_pitch, *dr3 = dr2 + out_pitch;
        for (uint32_t xx = 0u; xx < co->outsize; xx++) {
            size_t xoff = (size_t)(uint32_t)bounds[(size_t)xx * 2u] * 4u;
            int32_t count = bounds[(size_t)xx * 2u + 1u], t = 0;
            const int32_t *k = kk + (size_t)xx * ksize;
            int32x4_t a0 = vinit, a1 = vinit, a2 = vinit, a3 = vinit;
            for (; t + 4 <= count; t += 4) {
                int32x4_t kv = vld1q_s32(k + t);
                size_t toff = xoff + (size_t)(uint32_t)t * 4u;
                TIMG_NEON_H32_4TAPS(a0, vld1q_u8(sr0 + toff), kv);
                TIMG_NEON_H32_4TAPS(a1, vld1q_u8(sr1 + toff), kv);
                TIMG_NEON_H32_4TAPS(a2, vld1q_u8(sr2 + toff), kv);
                TIMG_NEON_H32_4TAPS(a3, vld1q_u8(sr3 + toff), kv);
            }
            for (; t < count; t++) {
                int32x4_t kv = vdupq_n_s32(k[t]);
                size_t toff = xoff + (size_t)(uint32_t)t * 4u;
                a0 = vmlaq_s32(a0, timg_neon_u8x4_to_s32(sr0 + toff), kv);
                a1 = vmlaq_s32(a1, timg_neon_u8x4_to_s32(sr1 + toff), kv);
                a2 = vmlaq_s32(a2, timg_neon_u8x4_to_s32(sr2 + toff), kv);
                a3 = vmlaq_s32(a3, timg_neon_u8x4_to_s32(sr3 + toff), kv);
            }
            timg_neon_store4_px(dr0, dr1, dr2, dr3, (size_t)xx * 4u,
                                vshrq_n_s32(a0, 22), vshrq_n_s32(a1, 22),
                                vshrq_n_s32(a2, 22), vshrq_n_s32(a3, 22));
        }
    }
    for (; yy < nrows; yy++) {
        const uint8_t *srow = src + (size_t)yy * in_pitch;
        uint8_t *drow = dst + (size_t)yy * out_pitch;
        for (uint32_t xx = 0u; xx < co->outsize; xx++) {
            const uint8_t *s = srow + (size_t)(uint32_t)bounds[(size_t)xx * 2u] * 4u;
            int32_t count = bounds[(size_t)xx * 2u + 1u], t = 0;
            const int32_t *k = kk + (size_t)xx * ksize;
            int32x4_t a0 = vinit;
            for (; t + 4 <= count; t += 4) {
                TIMG_NEON_H32_4TAPS(a0, vld1q_u8(s + (size_t)(uint32_t)t * 4u), vld1q_s32(k + t));
            }
            for (; t < count; t++) {
                a0 = vmlaq_s32(a0, timg_neon_u8x4_to_s32(s + (size_t)(uint32_t)t * 4u), vdupq_n_s32(k[t]));
            }
            timg_neon_store1_px(drow, (size_t)xx * 4u, vshrq_n_s32(a0, 22));
        }
    }
}

/* Native int16 horizontal 4-row SIMD kernel (vmlal_s16, zero vmovl_u16, zero 32-bit multiply). */
static void timg_h8_i16_4ch_neon(const uint8_t *src, uint8_t *dst, uint32_t nrows, const timg_co *co)
{
    const size_t in_pitch = (size_t)co->insize * 4u, out_pitch = (size_t)co->outsize * 4u;
#if defined(__linux__)
    /* A one-pixel row has one normalized tap at every output position. */
    if (co->insize == 1u) {
        for (uint32_t row = 0; row < nrows; ++row) {
            uint32_t pixel;
            memcpy(&pixel, src + (size_t)row * 4u, sizeof(pixel));
            uint8_t *out = dst + (size_t)row * out_pitch;
            for (uint32_t x = 0; x < co->outsize; ++x)
                memcpy(out + (size_t)x * 4u, &pixel, sizeof(pixel));
        }
        return;
    }
#endif
    const size_t ksize2 = (size_t)(uint32_t)co->ksize2;
    const int32_t *bounds = co->bounds;
    const int16_t *kk = co->kk_i16;
    const int32x4_t vinit = vdupq_n_s32(1 << (co->shift_p - 1)), vnegp = vdupq_n_s32(-co->shift_p);

    uint32_t yy = 0u;
    for (; yy + 4u <= nrows; yy += 4u) {
        const uint8_t *sr0 = src + (size_t)yy * in_pitch, *sr1 = sr0 + in_pitch, *sr2 = sr1 + in_pitch, *sr3 = sr2 + in_pitch;
        uint8_t *dr0 = dst + (size_t)yy * out_pitch, *dr1 = dr0 + out_pitch, *dr2 = dr1 + out_pitch, *dr3 = dr2 + out_pitch;
        for (uint32_t xx = 0u; xx < co->outsize; xx++) {
            size_t xoff = (size_t)(uint32_t)bounds[(size_t)xx * 2u] * 4u;
            int32_t count = bounds[(size_t)xx * 2u + 1u], t = 0;
            const int16_t *k = kk + (size_t)xx * ksize2;
            int32x4_t a0 = vinit, a1 = vinit, a2 = vinit, a3 = vinit;
            for (; t + 4 <= count; t += 4) {
                int16x4_t kv = vld1_s16(k + t);
                size_t toff = xoff + (size_t)(uint32_t)t * 4u;
                TIMG_NEON_H16_4TAPS(a0, vld1q_u8(sr0 + toff), kv);
                TIMG_NEON_H16_4TAPS(a1, vld1q_u8(sr1 + toff), kv);
                TIMG_NEON_H16_4TAPS(a2, vld1q_u8(sr2 + toff), kv);
                TIMG_NEON_H16_4TAPS(a3, vld1q_u8(sr3 + toff), kv);
            }
            for (; t < count; t++) {
                int16x4_t vk = vdup_n_s16(k[t]);
                size_t toff = xoff + (size_t)(uint32_t)t * 4u;
                a0 = vmlal_s16(a0, timg_neon_u8x4_to_s16(sr0 + toff), vk);
                a1 = vmlal_s16(a1, timg_neon_u8x4_to_s16(sr1 + toff), vk);
                a2 = vmlal_s16(a2, timg_neon_u8x4_to_s16(sr2 + toff), vk);
                a3 = vmlal_s16(a3, timg_neon_u8x4_to_s16(sr3 + toff), vk);
            }
            timg_neon_store4_px(dr0, dr1, dr2, dr3, (size_t)xx * 4u,
                                vshlq_s32(a0, vnegp), vshlq_s32(a1, vnegp),
                                vshlq_s32(a2, vnegp), vshlq_s32(a3, vnegp));
        }
    }
    for (; yy < nrows; yy++) {
        const uint8_t *srow = src + (size_t)yy * in_pitch;
        uint8_t *drow = dst + (size_t)yy * out_pitch;
        for (uint32_t xx = 0u; xx < co->outsize; xx++) {
            const uint8_t *s = srow + (size_t)(uint32_t)bounds[(size_t)xx * 2u] * 4u;
            int32_t count = bounds[(size_t)xx * 2u + 1u], t = 0;
            const int16_t *k = kk + (size_t)xx * ksize2;
            int32x4_t a0 = vinit;
            for (; t + 4 <= count; t += 4) {
                TIMG_NEON_H16_4TAPS(a0, vld1q_u8(s + (size_t)(uint32_t)t * 4u), vld1_s16(k + t));
            }
            for (; t < count; t++) {
                a0 = vmlal_s16(a0, timg_neon_u8x4_to_s16(s + (size_t)(uint32_t)t * 4u), vdup_n_s16(k[t]));
            }
            timg_neon_store1_px(drow, (size_t)xx * 4u, vshlq_s32(a0, vnegp));
        }
    }
}

#undef TIMG_NEON_H32_4TAPS
#undef TIMG_NEON_H16_4TAPS

static void timg_h8_1ch_neon(const uint8_t *src, uint8_t *dst, uint32_t nrows, const timg_co *co)
{
    const size_t ksize = (size_t)(uint32_t)co->ksize;
    const int32x4_t vzero = vdupq_n_s32(0);
    for (uint32_t yy = 0u; yy < nrows; yy++) {
        const uint8_t *srow = src + (size_t)yy * (size_t)co->insize;
        uint8_t *drow = dst + (size_t)yy * (size_t)co->outsize;
        for (uint32_t xx = 0u; xx < co->outsize; xx++) {
            const uint8_t *s = srow + (size_t)(uint32_t)co->bounds[(size_t)xx * 2u];
            int32_t count = co->bounds[(size_t)xx * 2u + 1u], t = 0;
            const int32_t *k = co->kk_i32 + (size_t)xx * ksize;
            int32x4_t acc = vzero;
            for (; t + 8 <= count; t += 8) {
                uint16x8_t w = vmovl_u8(vld1_u8(s + t));
                acc = vmlaq_s32(acc, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(w))), vld1q_s32(k + t));
                acc = vmlaq_s32(acc, vreinterpretq_s32_u32(vmovl_high_u16(w)), vld1q_s32(k + t + 4));
            }
            if (t + 4 <= count) { acc = vmlaq_s32(acc, timg_neon_u8x4_to_s32(s + t), vld1q_s32(k + t)); t += 4; }
            int32_t ss = (1 << 21) + vaddvq_s32(acc);
            for (; t < count; t++) { ss += (int32_t)s[t] * k[t]; }
            drow[xx] = timg_clip8(ss);
        }
    }
}

static size_t timg_v8_row_neon(const uint8_t * const *rows, int32_t count, const int32_t *k,
                               uint8_t *drow, size_t row_bytes)
{
    const int32x4_t vinit = vdupq_n_s32(1 << 21);
    size_t x = 0u;
    for (; x + 16u <= row_bytes; x += 16u) {
        int32x4_t a0 = vinit, a1 = vinit, a2 = vinit, a3 = vinit;
        for (int32_t t = 0; t < count; t++) {
            uint8x16_t v = vld1q_u8(rows[t] + x);
            int32x4_t vk = vdupq_n_s32(k[t]);
            uint16x8_t lo16 = vmovl_u8(vget_low_u8(v)), hi16 = vmovl_high_u8(v);
            a0 = vmlaq_s32(a0, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo16))), vk);
            a1 = vmlaq_s32(a1, vreinterpretq_s32_u32(vmovl_high_u16(lo16)), vk);
            a2 = vmlaq_s32(a2, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi16))), vk);
            a3 = vmlaq_s32(a3, vreinterpretq_s32_u32(vmovl_high_u16(hi16)), vk);
        }
        int16x8_t s01 = vcombine_s16(vqmovn_s32(vshrq_n_s32(a0, 22)), vqmovn_s32(vshrq_n_s32(a1, 22)));
        int16x8_t s23 = vcombine_s16(vqmovn_s32(vshrq_n_s32(a2, 22)), vqmovn_s32(vshrq_n_s32(a3, 22)));
        vst1q_u8(drow + x, vcombine_u8(vqmovun_s16(s01), vqmovun_s16(s23)));
    }
    return x;
}

#define TIMG_NEON_V16_TAP16(A0, A1, A2, A3, S_PTR, KV, LANE)                                       \
    do {                                                                                           \
        uint8x16_t _v = vld1q_u8((S_PTR));                                                         \
        int16x8_t _lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(_v)));                          \
        int16x8_t _hi = vreinterpretq_s16_u16(vmovl_high_u8(_v));                                  \
        (A0) = vmlal_lane_s16((A0), vget_low_s16(_lo), (KV), (LANE));                              \
        (A1) = vmlal_high_lane_s16((A1), _lo, (KV), (LANE));                                       \
        (A2) = vmlal_lane_s16((A2), vget_low_s16(_hi), (KV), (LANE));                              \
        (A3) = vmlal_high_lane_s16((A3), _hi, (KV), (LANE));                                       \
    } while (0)

#define TIMG_NEON_V16_TAP32(S_PTR, KV, LANE)                                                       \
    do {                                                                                           \
        TIMG_NEON_V16_TAP16(a0, a1, a2, a3, (S_PTR), (KV), (LANE));                                \
        TIMG_NEON_V16_TAP16(a4, a5, a6, a7, (S_PTR) + 16u, (KV), (LANE));                          \
    } while (0)

static size_t timg_v8_i16_row_neon(const uint8_t * const *rows, int32_t count, const int16_t *k,
                                   int p, uint8_t *drow, size_t row_bytes, int jpeg_rows)
{
    const int32x4_t vinit = vdupq_n_s32(1 << (p - 1)), vnegp = vdupq_n_s32(-p);
    size_t x = 0u;
    if (jpeg_rows && count == 4) {
        const int16x4_t weights = vld1_s16(k);
        const uint8_t *r0 = rows[0], *r1 = rows[1], *r2 = rows[2], *r3 = rows[3];
        for (; x + 16u <= row_bytes; x += 16u) {
            int32x4_t a0 = vinit, a1 = vinit, a2 = vinit, a3 = vinit;
            TIMG_NEON_V16_TAP16(a0, a1, a2, a3, r0 + x, weights, 0);
            TIMG_NEON_V16_TAP16(a0, a1, a2, a3, r1 + x, weights, 1);
            TIMG_NEON_V16_TAP16(a0, a1, a2, a3, r2 + x, weights, 2);
            TIMG_NEON_V16_TAP16(a0, a1, a2, a3, r3 + x, weights, 3);
            int16x8_t lo = vcombine_s16(vqmovn_s32(vshlq_s32(a0, vnegp)), vqmovn_s32(vshlq_s32(a1, vnegp)));
            int16x8_t hi = vcombine_s16(vqmovn_s32(vshlq_s32(a2, vnegp)), vqmovn_s32(vshlq_s32(a3, vnegp)));
            vst1q_u8(drow + x, vcombine_u8(vqmovun_s16(lo), vqmovun_s16(hi)));
        }
        return x;
    }
    /* Bilinear enlargement needs at most two input rows. Keep their
     * coefficients live across the whole output scanline. */
    if (count == 2) {
        const int16x4_t k0 = vdup_n_s16(k[0]), k1 = vdup_n_s16(k[1]);
        for (; x + 16u <= row_bytes; x += 16u) {
            int32x4_t a0 = vinit, a1 = vinit, a2 = vinit, a3 = vinit;
            TIMG_NEON_V16_TAP16(a0, a1, a2, a3, rows[0] + x, k0, 0);
            TIMG_NEON_V16_TAP16(a0, a1, a2, a3, rows[1] + x, k1, 0);
            int16x8_t lo = vcombine_s16(vqmovn_s32(vshlq_s32(a0, vnegp)), vqmovn_s32(vshlq_s32(a1, vnegp)));
            int16x8_t hi = vcombine_s16(vqmovn_s32(vshlq_s32(a2, vnegp)), vqmovn_s32(vshlq_s32(a3, vnegp)));
            vst1q_u8(drow + x, vcombine_u8(vqmovun_s16(lo), vqmovun_s16(hi)));
        }
        return x;
    }
    for (; x + 32u <= row_bytes; x += 32u) {
        int32x4_t a0 = vinit, a1 = vinit, a2 = vinit, a3 = vinit;
        int32x4_t a4 = vinit, a5 = vinit, a6 = vinit, a7 = vinit;
        int32_t t = 0;
        for (; t + 4 <= count; t += 4) {
            int16x4_t kv = vld1_s16(k + t);
            TIMG_NEON_V16_TAP32(rows[t + 0] + x, kv, 0);
            TIMG_NEON_V16_TAP32(rows[t + 1] + x, kv, 1);
            TIMG_NEON_V16_TAP32(rows[t + 2] + x, kv, 2);
            TIMG_NEON_V16_TAP32(rows[t + 3] + x, kv, 3);
        }
        for (; t < count; t++) { TIMG_NEON_V16_TAP32(rows[t] + x, vdup_n_s16(k[t]), 0); }
        int16x8_t s01 = vcombine_s16(vqmovn_s32(vshlq_s32(a0, vnegp)), vqmovn_s32(vshlq_s32(a1, vnegp)));
        int16x8_t s23 = vcombine_s16(vqmovn_s32(vshlq_s32(a2, vnegp)), vqmovn_s32(vshlq_s32(a3, vnegp)));
        int16x8_t s45 = vcombine_s16(vqmovn_s32(vshlq_s32(a4, vnegp)), vqmovn_s32(vshlq_s32(a5, vnegp)));
        int16x8_t s67 = vcombine_s16(vqmovn_s32(vshlq_s32(a6, vnegp)), vqmovn_s32(vshlq_s32(a7, vnegp)));
        vst1q_u8(drow + x,       vcombine_u8(vqmovun_s16(s01), vqmovun_s16(s23)));
        vst1q_u8(drow + x + 16u, vcombine_u8(vqmovun_s16(s45), vqmovun_s16(s67)));
    }
    for (; x + 16u <= row_bytes; x += 16u) {
        int32x4_t a0 = vinit, a1 = vinit, a2 = vinit, a3 = vinit;
        int32_t t = 0;
        for (; t + 4 <= count; t += 4) {
            int16x4_t kv = vld1_s16(k + t);
            TIMG_NEON_V16_TAP16(a0, a1, a2, a3, rows[t + 0] + x, kv, 0);
            TIMG_NEON_V16_TAP16(a0, a1, a2, a3, rows[t + 1] + x, kv, 1);
            TIMG_NEON_V16_TAP16(a0, a1, a2, a3, rows[t + 2] + x, kv, 2);
            TIMG_NEON_V16_TAP16(a0, a1, a2, a3, rows[t + 3] + x, kv, 3);
        }
        for (; t < count; t++) { TIMG_NEON_V16_TAP16(a0, a1, a2, a3, rows[t] + x, vdup_n_s16(k[t]), 0); }
        int16x8_t s01 = vcombine_s16(vqmovn_s32(vshlq_s32(a0, vnegp)), vqmovn_s32(vshlq_s32(a1, vnegp)));
        int16x8_t s23 = vcombine_s16(vqmovn_s32(vshlq_s32(a2, vnegp)), vqmovn_s32(vshlq_s32(a3, vnegp)));
        vst1q_u8(drow + x, vcombine_u8(vqmovun_s16(s01), vqmovun_s16(s23)));
    }
    return x;
}

#undef TIMG_NEON_V16_TAP32
#undef TIMG_NEON_V16_TAP16

#endif /* TIMG_ARCH_ARM64 */

/* ---- 8bpc resampling kernels: x86-64 AVX2 (bit-identical to scalar) ---------------------------------- */

#if defined(TIMG_ARCH_X86_64)

static TIMG_TARGET_AVX2 inline __m128i timg_avx2_u8x4_to_epi32(const uint8_t *p)
{
    uint32_t u;
    memcpy(&u, p, 4u);
    return _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)u));
}

static TIMG_TARGET_AVX2 inline void timg_avx2_store1_px(uint8_t *d, size_t off, __m128i shifted)
{
    __m128i s16 = _mm_packs_epi32(shifted, shifted);
    uint32_t out0 = (uint32_t)_mm_cvtsi128_si32(_mm_packus_epi16(s16, s16));
    memcpy(d + off, &out0, 4u);
}

static TIMG_TARGET_AVX2 void timg_h8_4ch_avx2(const uint8_t *src, uint8_t *dst,
                                              uint32_t nrows, const timg_co *co)
{
    const size_t in_pitch = (size_t)co->insize * 4u, out_pitch = (size_t)co->outsize * 4u;
    const size_t ksize = (size_t)(uint32_t)co->ksize;
    const int32_t *bounds = co->bounds, *kk = co->kk_i32;
    const __m256i vinit = _mm256_setr_epi32(1 << 21, 1 << 21, 1 << 21, 1 << 21, 0, 0, 0, 0);
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i perm01 = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
    const __m256i perm23 = _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3);

    uint32_t yy = 0u;
    for (; yy + 4u <= nrows; yy += 4u) {
        const uint8_t *sr0 = src + (size_t)yy * in_pitch, *sr1 = sr0 + in_pitch, *sr2 = sr1 + in_pitch, *sr3 = sr2 + in_pitch;
        uint8_t *dr0 = dst + (size_t)yy * out_pitch, *dr1 = dr0 + out_pitch, *dr2 = dr1 + out_pitch, *dr3 = dr2 + out_pitch;
        for (uint32_t xx = 0u; xx < co->outsize; xx++) {
            size_t xoff = (size_t)(uint32_t)bounds[(size_t)xx * 2u] * 4u;
            int32_t count = bounds[(size_t)xx * 2u + 1u], t = 0;
            const int32_t *k = kk + (size_t)xx * ksize;
            __m256i a0 = vinit, a1 = vinit, a2 = vinit, a3 = vinit;
            for (; t + 4 <= count; t += 4) {
                __m256i kdup = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(const void *)(k + t)));
                __m256i kv01 = _mm256_permutevar8x32_epi32(kdup, perm01);
                __m256i kv23 = _mm256_permutevar8x32_epi32(kdup, perm23);
                size_t toff = xoff + (size_t)(uint32_t)t * 4u;
                __m128i p0 = _mm_loadu_si128((const __m128i *)(const void *)(sr0 + toff));
                __m128i p1 = _mm_loadu_si128((const __m128i *)(const void *)(sr1 + toff));
                __m128i p2 = _mm_loadu_si128((const __m128i *)(const void *)(sr2 + toff));
                __m128i p3 = _mm_loadu_si128((const __m128i *)(const void *)(sr3 + toff));
                a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(p0), kv01));
                a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(p1), kv01));
                a2 = _mm256_add_epi32(a2, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(p2), kv01));
                a3 = _mm256_add_epi32(a3, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(p3), kv01));
                a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(p0, 8)), kv23));
                a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(p1, 8)), kv23));
                a2 = _mm256_add_epi32(a2, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(p2, 8)), kv23));
                a3 = _mm256_add_epi32(a3, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(p3, 8)), kv23));
            }
            __m128i sum0 = _mm_add_epi32(_mm256_castsi256_si128(a0), _mm256_extracti128_si256(a0, 1));
            __m128i sum1 = _mm_add_epi32(_mm256_castsi256_si128(a1), _mm256_extracti128_si256(a1, 1));
            __m128i sum2 = _mm_add_epi32(_mm256_castsi256_si128(a2), _mm256_extracti128_si256(a2, 1));
            __m128i sum3 = _mm_add_epi32(_mm256_castsi256_si128(a3), _mm256_extracti128_si256(a3, 1));
            for (; t < count; t++) {
                __m128i kv = _mm_set1_epi32(k[t]);
                size_t toff = xoff + (size_t)(uint32_t)t * 4u;
                sum0 = _mm_add_epi32(sum0, _mm_mullo_epi32(timg_avx2_u8x4_to_epi32(sr0 + toff), kv));
                sum1 = _mm_add_epi32(sum1, _mm_mullo_epi32(timg_avx2_u8x4_to_epi32(sr1 + toff), kv));
                sum2 = _mm_add_epi32(sum2, _mm_mullo_epi32(timg_avx2_u8x4_to_epi32(sr2 + toff), kv));
                sum3 = _mm_add_epi32(sum3, _mm_mullo_epi32(timg_avx2_u8x4_to_epi32(sr3 + toff), kv));
            }
            __m128i u8 = _mm_packus_epi16(_mm_packs_epi32(_mm_srai_epi32(sum0, 22), _mm_srai_epi32(sum1, 22)),
                                          _mm_packs_epi32(_mm_srai_epi32(sum2, 22), _mm_srai_epi32(sum3, 22)));
            uint32_t out0 = (uint32_t)_mm_cvtsi128_si32(u8), out1 = (uint32_t)_mm_extract_epi32(u8, 1);
            uint32_t out2 = (uint32_t)_mm_extract_epi32(u8, 2), out3 = (uint32_t)_mm_extract_epi32(u8, 3);
            memcpy(dr0 + (size_t)xx * 4u, &out0, 4u); memcpy(dr1 + (size_t)xx * 4u, &out1, 4u);
            memcpy(dr2 + (size_t)xx * 4u, &out2, 4u); memcpy(dr3 + (size_t)xx * 4u, &out3, 4u);
        }
    }
    for (; yy < nrows; yy++) {
        const uint8_t *srow = src + (size_t)yy * in_pitch;
        uint8_t *drow = dst + (size_t)yy * out_pitch;
        for (uint32_t xx = 0u; xx < co->outsize; xx++) {
            const uint8_t *s = srow + (size_t)(uint32_t)bounds[(size_t)xx * 2u] * 4u;
            int32_t count = bounds[(size_t)xx * 2u + 1u], t = 0;
            const int32_t *k = kk + (size_t)xx * ksize;
            __m256i a0 = vinit, b0 = vzero;
            for (; t + 4 <= count; t += 4) {
                __m256i kdup = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(const void *)(k + t)));
                __m128i p0 = _mm_loadu_si128((const __m128i *)(const void *)(s + (size_t)(uint32_t)t * 4u));
                a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(p0), _mm256_permutevar8x32_epi32(kdup, perm01)));
                b0 = _mm256_add_epi32(b0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(p0, 8)), _mm256_permutevar8x32_epi32(kdup, perm23)));
            }
            a0 = _mm256_add_epi32(a0, b0);
            __m128i sum0 = _mm_add_epi32(_mm256_castsi256_si128(a0), _mm256_extracti128_si256(a0, 1));
            for (; t < count; t++) {
                sum0 = _mm_add_epi32(sum0, _mm_mullo_epi32(timg_avx2_u8x4_to_epi32(s + (size_t)(uint32_t)t * 4u), _mm_set1_epi32(k[t])));
            }
            timg_avx2_store1_px(drow, (size_t)xx * 4u, _mm_srai_epi32(sum0, 22));
        }
    }
}

static TIMG_TARGET_AVX2 void timg_h8_1ch_avx2(const uint8_t *src, uint8_t *dst,
                                              uint32_t nrows, const timg_co *co)
{
    const size_t ksize = (size_t)(uint32_t)co->ksize;
    for (uint32_t yy = 0u; yy < nrows; yy++) {
        const uint8_t *srow = src + (size_t)yy * (size_t)co->insize;
        uint8_t *drow = dst + (size_t)yy * (size_t)co->outsize;
        for (uint32_t xx = 0u; xx < co->outsize; xx++) {
            const uint8_t *s = srow + (size_t)(uint32_t)co->bounds[(size_t)xx * 2u];
            int32_t count = co->bounds[(size_t)xx * 2u + 1u], t = 0;
            const int32_t *k = co->kk_i32 + (size_t)xx * ksize;
            __m256i acc = _mm256_setzero_si256();
            for (; t + 8 <= count; t += 8) {
                __m256i px = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)(s + t)));
                acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(px, _mm256_loadu_si256((const __m256i *)(const void *)(k + t))));
            }
            __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
            if (t + 4 <= count) {
                s128 = _mm_add_epi32(s128, _mm_mullo_epi32(timg_avx2_u8x4_to_epi32(s + t),
                                                           _mm_loadu_si128((const __m128i *)(const void *)(k + t))));
                t += 4;
            }
            s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
            s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
            int32_t ss = (1 << 21) + _mm_cvtsi128_si32(s128);
            for (; t < count; t++) { ss += (int32_t)s[t] * k[t]; }
            drow[xx] = timg_clip8(ss);
        }
    }
}

static TIMG_TARGET_AVX2 size_t timg_v8_row_avx2(const uint8_t * const *rows, int32_t count, const int32_t *k,
                                                uint8_t *drow, size_t row_bytes)
{
    const __m256i vinit = _mm256_set1_epi32(1 << 21);
    const __m256i perm32 = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    size_t x = 0u;
    for (; x + 32u <= row_bytes; x += 32u) {
        __m256i a0 = vinit, a1 = vinit, a2 = vinit, a3 = vinit;
        for (int32_t t = 0; t < count; t++) {
            const uint8_t *s = rows[t] + x;
            __m128i v0 = _mm_loadu_si128((const __m128i *)(const void *)s);
            __m128i v1 = _mm_loadu_si128((const __m128i *)(const void *)(s + 16));
            __m256i vk = _mm256_set1_epi32(k[t]);
            a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(v0), vk));
            a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(v0, 8)), vk));
            a2 = _mm256_add_epi32(a2, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(v1), vk));
            a3 = _mm256_add_epi32(a3, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(v1, 8)), vk));
        }
        __m256i p16_0 = _mm256_packs_epi32(_mm256_srai_epi32(a0, 22), _mm256_srai_epi32(a1, 22));
        __m256i p16_1 = _mm256_packs_epi32(_mm256_srai_epi32(a2, 22), _mm256_srai_epi32(a3, 22));
        _mm256_storeu_si256((__m256i *)(void *)(drow + x), _mm256_permutevar8x32_epi32(_mm256_packus_epi16(p16_0, p16_1), perm32));
    }
    for (; x + 16u <= row_bytes; x += 16u) {
        __m256i a0 = vinit, a1 = vinit;
        for (int32_t t = 0; t < count; t++) {
            __m128i v0 = _mm_loadu_si128((const __m128i *)(const void *)(rows[t] + x));
            __m256i vk = _mm256_set1_epi32(k[t]);
            a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(v0), vk));
            a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(v0, 8)), vk));
        }
        __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_srai_epi32(a0, 22), _mm256_srai_epi32(a1, 22)), 0xD8);
        _mm_storeu_si128((__m128i *)(void *)(drow + x), _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1)));
    }
    return x;
}

static TIMG_TARGET_AVX2 inline __m256i timg_avx2_pair_madd(__m128i q, __m128i shuf, __m256i vk)
{
    return _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_shuffle_epi8(q, shuf)), vk);
}

/* Native int16 horizontal 4-row SIMD kernel (_mm256_madd_epi16: 16 MACs/instruction, paired taps). */
static TIMG_TARGET_AVX2 void timg_h8_i16_4ch_avx2(const uint8_t *src, uint8_t *dst,
                                                  uint32_t nrows, const timg_co *co)
{
    const size_t in_pitch = (size_t)co->insize * 4u, out_pitch = (size_t)co->outsize * 4u;
    const size_t ksize2 = (size_t)(uint32_t)co->ksize2;
    const int32_t *bounds = co->bounds;
    const int16_t *kk = co->kk_i16;
    const int32_t rnd = 1 << (co->shift_p - 1);
    const __m256i vinit = _mm256_set1_epi32(rnd), vzero = _mm256_setzero_si256();
    const __m128i vshift = _mm_cvtsi32_si128(co->shift_p);
    const __m128i shuf_pair = _mm_setr_epi8(0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15);

    uint32_t yy = 0u;
    for (; yy + 4u <= nrows; yy += 4u) {
        const uint8_t *sr0 = src + (size_t)yy * in_pitch, *sr1 = sr0 + in_pitch, *sr2 = sr1 + in_pitch, *sr3 = sr2 + in_pitch;
        uint8_t *dr0 = dst + (size_t)yy * out_pitch, *dr1 = dr0 + out_pitch, *dr2 = dr1 + out_pitch, *dr3 = dr2 + out_pitch;
        for (uint32_t xx = 0u; xx < co->outsize; xx++) {
            size_t xoff = (size_t)(uint32_t)bounds[(size_t)xx * 2u] * 4u;
            int32_t count = bounds[(size_t)xx * 2u + 1u], t = 0;
            const int16_t *k = kk + (size_t)xx * ksize2;
            __m256i a01 = vinit, b01 = vzero, a23 = vinit, b23 = vzero;
            for (; t + 4 <= count; t += 4) {
                uint32_t kp0 = 0u, kp1 = 0u;
                memcpy(&kp0, k + t, 4u); memcpy(&kp1, k + t + 2, 4u);
                __m256i vk0 = _mm256_set1_epi32((int32_t)kp0), vk1 = _mm256_set1_epi32((int32_t)kp1);
                size_t toff = xoff + (size_t)(uint32_t)t * 4u;
                __m128i p0 = _mm_loadu_si128((const __m128i *)(const void *)(sr0 + toff));
                __m128i p1 = _mm_loadu_si128((const __m128i *)(const void *)(sr1 + toff));
                __m128i p2 = _mm_loadu_si128((const __m128i *)(const void *)(sr2 + toff));
                __m128i p3 = _mm_loadu_si128((const __m128i *)(const void *)(sr3 + toff));
                a01 = _mm256_add_epi32(a01, timg_avx2_pair_madd(_mm_unpacklo_epi64(p0, p1), shuf_pair, vk0));
                b01 = _mm256_add_epi32(b01, timg_avx2_pair_madd(_mm_unpackhi_epi64(p0, p1), shuf_pair, vk1));
                a23 = _mm256_add_epi32(a23, timg_avx2_pair_madd(_mm_unpacklo_epi64(p2, p3), shuf_pair, vk0));
                b23 = _mm256_add_epi32(b23, timg_avx2_pair_madd(_mm_unpackhi_epi64(p2, p3), shuf_pair, vk1));
            }
            a01 = _mm256_add_epi32(a01, b01);
            a23 = _mm256_add_epi32(a23, b23);
            if (t + 2 <= count) {
                uint32_t kp0 = 0u;
                memcpy(&kp0, k + t, 4u);
                __m256i vk0 = _mm256_set1_epi32((int32_t)kp0);
                size_t toff = xoff + (size_t)(uint32_t)t * 4u;
                __m128i p0 = _mm_loadl_epi64((const __m128i *)(const void *)(sr0 + toff));
                __m128i p1 = _mm_loadl_epi64((const __m128i *)(const void *)(sr1 + toff));
                __m128i p2 = _mm_loadl_epi64((const __m128i *)(const void *)(sr2 + toff));
                __m128i p3 = _mm_loadl_epi64((const __m128i *)(const void *)(sr3 + toff));
                a01 = _mm256_add_epi32(a01, timg_avx2_pair_madd(_mm_unpacklo_epi64(p0, p1), shuf_pair, vk0));
                a23 = _mm256_add_epi32(a23, timg_avx2_pair_madd(_mm_unpacklo_epi64(p2, p3), shuf_pair, vk0));
                t += 2;
            }
            if (t < count) {
                __m256i vk0 = _mm256_set1_epi32((int32_t)(uint32_t)(uint16_t)k[t]);
                size_t toff = xoff + (size_t)(uint32_t)t * 4u;
                uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
                memcpy(&u0, sr0 + toff, 4u); memcpy(&u1, sr1 + toff, 4u);
                memcpy(&u2, sr2 + toff, 4u); memcpy(&u3, sr3 + toff, 4u);
                a01 = _mm256_add_epi32(a01, timg_avx2_pair_madd(_mm_set_epi32(0, (int)u1, 0, (int)u0), shuf_pair, vk0));
                a23 = _mm256_add_epi32(a23, timg_avx2_pair_madd(_mm_set_epi32(0, (int)u3, 0, (int)u2), shuf_pair, vk0));
            }
            __m256i p8 = _mm256_packus_epi16(_mm256_packs_epi32(_mm256_sra_epi32(a01, vshift),
                                                                _mm256_sra_epi32(a23, vshift)), vzero);
            __m128i lo = _mm256_castsi256_si128(p8), hi = _mm256_extracti128_si256(p8, 1);
            uint32_t out0 = (uint32_t)_mm_cvtsi128_si32(lo), out2 = (uint32_t)_mm_extract_epi32(lo, 1);
            uint32_t out1 = (uint32_t)_mm_cvtsi128_si32(hi), out3 = (uint32_t)_mm_extract_epi32(hi, 1);
            memcpy(dr0 + (size_t)xx * 4u, &out0, 4u); memcpy(dr1 + (size_t)xx * 4u, &out1, 4u);
            memcpy(dr2 + (size_t)xx * 4u, &out2, 4u); memcpy(dr3 + (size_t)xx * 4u, &out3, 4u);
        }
    }
    const __m128i vinit128 = _mm_set1_epi32(rnd), vzero128 = _mm_setzero_si128();
    for (; yy < nrows; yy++) {
        const uint8_t *srow = src + (size_t)yy * in_pitch;
        uint8_t *drow = dst + (size_t)yy * out_pitch;
        for (uint32_t xx = 0u; xx < co->outsize; xx++) {
            const uint8_t *s = srow + (size_t)(uint32_t)bounds[(size_t)xx * 2u] * 4u;
            int32_t count = bounds[(size_t)xx * 2u + 1u], t = 0;
            const int16_t *k = kk + (size_t)xx * ksize2;
            __m128i a0 = vinit128, b0 = vzero128;
            for (; t + 4 <= count; t += 4) {
                uint32_t kp0 = 0u, kp1 = 0u;
                memcpy(&kp0, k + t, 4u); memcpy(&kp1, k + t + 2, 4u);
                __m128i p0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(const void *)(s + (size_t)(uint32_t)t * 4u)), shuf_pair);
                a0 = _mm_add_epi32(a0, _mm_madd_epi16(_mm_cvtepu8_epi16(p0), _mm_set1_epi32((int32_t)kp0)));
                b0 = _mm_add_epi32(b0, _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_srli_si128(p0, 8)), _mm_set1_epi32((int32_t)kp1)));
            }
            a0 = _mm_add_epi32(a0, b0);
            for (; t < count; t++) {
                uint32_t u0 = 0u;
                memcpy(&u0, s + (size_t)(uint32_t)t * 4u, 4u);
                __m128i p0 = _mm_shuffle_epi8(_mm_cvtsi32_si128((int)u0), shuf_pair);
                a0 = _mm_add_epi32(a0, _mm_madd_epi16(_mm_cvtepu8_epi16(p0), _mm_set1_epi32((int32_t)(uint32_t)(uint16_t)k[t])));
            }
            timg_avx2_store1_px(drow, (size_t)xx * 4u, _mm_sra_epi32(a0, vshift));
        }
    }
}

#define TIMG_AVX2_V16_MADD16(A0, A1, R0, R1, VK)                                                   \
    do {                                                                                           \
        (A0) = _mm256_add_epi32((A0), _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_unpacklo_epi8((R0), (R1))), (VK))); \
        (A1) = _mm256_add_epi32((A1), _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_unpackhi_epi8((R0), (R1))), (VK))); \
    } while (0)

/* Native int16 vertical row SIMD kernel (_mm256_madd_epi16: paired rows, 16 MACs/instruction). */
static inline TIMG_TARGET_AVX2 __attribute__((always_inline)) size_t timg_v8_avx2_taps(const uint8_t * const *rows, int32_t count,
                                                    const int16_t *k, int p,
                                                    uint8_t *drow, size_t row_bytes)
{
    const __m256i vinit = _mm256_set1_epi32(1 << (p - 1));
    const __m128i vshift = _mm_cvtsi32_si128(p), vzero128 = _mm_setzero_si128();
    const __m256i perm32 = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    size_t x = 0u;
    for (; x + 32u <= row_bytes; x += 32u) {
        __m256i a0 = vinit, a1 = vinit, a2 = vinit, a3 = vinit;
        int32_t t = 0;
        for (; t + 2 <= count; t += 2) {
            uint32_t kp = 0u;
            memcpy(&kp, k + t, 4u);
            __m256i vk = _mm256_set1_epi32((int32_t)kp);
            const uint8_t *s0 = rows[t] + x, *s1 = rows[t + 1] + x;
            TIMG_AVX2_V16_MADD16(a0, a1, _mm_loadu_si128((const __m128i *)(const void *)s0),
                                 _mm_loadu_si128((const __m128i *)(const void *)s1), vk);
            TIMG_AVX2_V16_MADD16(a2, a3, _mm_loadu_si128((const __m128i *)(const void *)(s0 + 16)),
                                 _mm_loadu_si128((const __m128i *)(const void *)(s1 + 16)), vk);
        }
        if (t < count) {
            __m256i vk = _mm256_set1_epi32((int32_t)(uint32_t)(uint16_t)k[t]);
            const uint8_t *s0 = rows[t] + x;
            TIMG_AVX2_V16_MADD16(a0, a1, _mm_loadu_si128((const __m128i *)(const void *)s0), vzero128, vk);
            TIMG_AVX2_V16_MADD16(a2, a3, _mm_loadu_si128((const __m128i *)(const void *)(s0 + 16)), vzero128, vk);
        }
        __m256i p16_0 = _mm256_packs_epi32(_mm256_sra_epi32(a0, vshift), _mm256_sra_epi32(a1, vshift));
        __m256i p16_1 = _mm256_packs_epi32(_mm256_sra_epi32(a2, vshift), _mm256_sra_epi32(a3, vshift));
        _mm256_storeu_si256((__m256i *)(void *)(drow + x), _mm256_permutevar8x32_epi32(_mm256_packus_epi16(p16_0, p16_1), perm32));
    }
    for (; x + 16u <= row_bytes; x += 16u) {
        __m256i a0 = vinit, a1 = vinit;
        int32_t t = 0;
        for (; t + 2 <= count; t += 2) {
            uint32_t kp = 0u;
            memcpy(&kp, k + t, 4u);
            TIMG_AVX2_V16_MADD16(a0, a1, _mm_loadu_si128((const __m128i *)(const void *)(rows[t] + x)),
                                 _mm_loadu_si128((const __m128i *)(const void *)(rows[t + 1] + x)),
                                 _mm256_set1_epi32((int32_t)kp));
        }
        if (t < count) {
            TIMG_AVX2_V16_MADD16(a0, a1, _mm_loadu_si128((const __m128i *)(const void *)(rows[t] + x)),
                                 vzero128, _mm256_set1_epi32((int32_t)(uint32_t)(uint16_t)k[t]));
        }
        __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_sra_epi32(a0, vshift), _mm256_sra_epi32(a1, vshift)), 0xD8);
        _mm_storeu_si128((__m128i *)(void *)(drow + x), _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1)));
    }
    return x;
}

static TIMG_TARGET_AVX2 size_t timg_v8_i16_row_avx2(const uint8_t * const *rows, int32_t count,
                                                    const int16_t *k, int p,
                                                    uint8_t *drow, size_t row_bytes, int jpeg_rows)
{
    if (jpeg_rows) {
        /* Fixed tap counts keep coefficients in registers across the row.
         * Both specializations retain the 16-byte tail for narrow outputs. */
        if (count == 2) return timg_v8_avx2_taps(rows, 2, k, p, drow, row_bytes);
        if (count == 4) return timg_v8_avx2_taps(rows, 4, k, p, drow, row_bytes);
    }
    return timg_v8_avx2_taps(rows, count, k, p, drow, row_bytes);
}

#undef TIMG_AVX2_V16_MADD16

#endif /* TIMG_ARCH_X86_64 */

/* ---- tier dispatch for 8bpc kernels ------------------------------------------------------------------ */

#if defined(TIMG_ARCH_ARM64)
static inline int timg_use_neon(const toks_img_ctx *ctx)
{
    return ctx->tier == TOKS_IMG_TIER_NEON ||
           (ctx->tier == TOKS_IMG_TIER_AUTO && (ctx->cpu_features & TOKS_ARM64_NEON) != 0ull);
}
#endif

#if defined(TIMG_ARCH_X86_64)
static inline int timg_use_avx2(const toks_img_ctx *ctx)
{
    return ctx->tier == TOKS_IMG_TIER_AVX2 ||
           (ctx->tier == TOKS_IMG_TIER_AUTO && (ctx->cpu_features & TOKS_X86_AVX2) != 0ull);
}
#endif

static void timg_h8(const toks_img_ctx *ctx, const uint8_t *src, uint8_t *dst,
                    uint32_t nrows, uint32_t bpp, const timg_co *co)
{
    if (bpp == 4u) {
        if (co->kk_i16 != NULL) {
#if defined(TIMG_ARCH_ARM64)
            if (timg_use_neon(ctx)) { timg_h8_i16_4ch_neon(src, dst, nrows, co); return; }
#elif defined(TIMG_ARCH_X86_64)
            if (timg_use_avx2(ctx)) { timg_h8_i16_4ch_avx2(src, dst, nrows, co); return; }
#else
            (void)ctx;
#endif
            timg_h8_i16_4ch_scalar(src, dst, nrows, co);
            return;
        }
#if defined(TIMG_ARCH_ARM64)
        if (timg_use_neon(ctx)) { timg_h8_4ch_neon(src, dst, nrows, co); return; }
#elif defined(TIMG_ARCH_X86_64)
        if (timg_use_avx2(ctx)) { timg_h8_4ch_avx2(src, dst, nrows, co); return; }
#else
        (void)ctx;
#endif
        timg_h8_4ch_scalar(src, dst, nrows, co);
    } else {
#if defined(TIMG_ARCH_ARM64)
        if (timg_use_neon(ctx)) { timg_h8_1ch_neon(src, dst, nrows, co); return; }
#elif defined(TIMG_ARCH_X86_64)
        if (timg_use_avx2(ctx)) { timg_h8_1ch_avx2(src, dst, nrows, co); return; }
#else
        (void)ctx;
#endif
        timg_h8_1ch_scalar(src, dst, nrows, co);
    }
}

/* On Apple silicon the equality probes cost more than the SIMD resize on
 * mixed scanlines. GB10 benefits from skipping identical screen regions. */
#if defined(TIMG_ARCH_ARM64) && !defined(__APPLE__)
#define TIMG_JPEG_REUSE_ROWS 1
/* Across adjacent scanlines, reuse the horizontal result only when every
 * source byte covered by this tile's filter agrees. */
static int jpeg_reuse_horizontal(const toks_img_ctx *ctx, const uint8_t *src, uint8_t *dst, uint32_t rows,
                                 const timg_co *co)
{
    size_t pitch = (size_t)co->insize * 4, op = (size_t)co->outsize * 4;
    if (rows != 4 || co->outsize < 256 || co->insize < 256 ||
        co->insize > 3ull * co->outsize || ctx->resample == TOKS_IMG_RESAMPLE_TORCH_U8_BILINEAR_AA)
        return 0;
    int same = 0;
    for (unsigned j = 0; j < 8; j++) {
        size_t off = (pitch - 64) * j / 7;
        same += memcmp(src + off, src + pitch + off, 64) == 0;
    }
    if (same < 4)
        return 0;
    timg_h8(ctx, src, dst, 1, 4, co);
    for (uint32_t y = 1; y < rows; y++) {
        src += pitch;
        dst += op;
        if (!memcmp(src, src - pitch, pitch)) {
            memcpy(dst, dst - op, op);
            continue;
        }
        for (uint32_t x = 0; x < co->outsize; x += 64) {
            uint32_t n = co->outsize - x;
            if (n > 64)
                n = 64;
            uint32_t last = x + n - 1;
            size_t left = (size_t)co->bounds[2u * x] * 4;
            size_t right = (size_t)(co->bounds[2u * last] + co->bounds[2u * last + 1]) * 4;
            size_t offset = (size_t)x * 4;
            if (!memcmp(src + left, src - pitch + left, right - left)) {
                memcpy(dst + offset, dst - op + offset, (size_t)n * 4);
            } else {
                timg_co t = *co;
                t.outsize = n;
                t.bounds += 2 * x;
                t.kk_i32 += (size_t)x * (size_t)t.ksize;
                if (t.kk_i16)
                    t.kk_i16 += (size_t)x * (size_t)t.ksize2;
                timg_h8(ctx, src, dst + offset, 1, 4, &t);
            }
        }
    }
    return 1;
}

#endif

#if defined(TIMG_JPEG_NATIVE)
/* Four adjacent four-tap outputs use seven source pixels. Pack the weights
 * once for the whole image; retain the generic filter for edge pixels and
 * groups where the source bounds do not advance by exactly one. */
typedef struct {
    int32_t start;
#if defined(TIMG_ARCH_ARM64)
    int16_t weights[4][4];
#else
    /* VNNI multiplies unsigned pixels by signed bytes: weight = 256 * high + low. */
    int8_t high[4][4], low[4][4];
#endif
} jpeg_filter_group;

static jpeg_filter_group *jpeg_make_filter_groups(const toks_img_ctx *ctx, const timg_co *co)
{
#if defined(TIMG_ARCH_ARM64)
    if (co->shift_p != 14 && co->shift_p != 15)
        return NULL;
#elif defined(TIMG_ARCH_X86_64)
    if (ctx->jpeg_ops != &timg_jpeg_native_ops || !__builtin_cpu_supports("avx512vnni"))
        return NULL;
#else
    return NULL;
#endif
    if (ctx->tier == TOKS_IMG_TIER_SCALAR || !co->kk_i16 || co->outsize < 128 ||
        (uint64_t)co->insize * 100 < (uint64_t)co->outsize * 98 ||
        (uint64_t)co->insize * 100 > (uint64_t)co->outsize * 102)
        return NULL;
    jpeg_filter_group *groups = malloc(sizeof(*groups) * (co->outsize / 4u));
    if (!groups)
        return NULL;
    uint32_t usable = 0;
    for (uint32_t i = 0; i < co->outsize / 4u; i++) {
        jpeg_filter_group *g = groups + i;
        uint32_t x = i * 4u;
        g->start = co->bounds[2u * x];
        for (unsigned j = 0; j < 4; j++) {
            if (co->bounds[2u * (x + j)] != g->start + (int32_t)j || co->bounds[2u * (x + j) + 1] != 4 ||
                (uint32_t)g->start + 8u > co->insize) {
                g->start = -1;
                break;
            }
            const int16_t *w = co->kk_i16 + (size_t)(x + j) * (size_t)co->ksize2;
#if defined(TIMG_ARCH_ARM64)
            memcpy(g->weights[j], w, sizeof(g->weights[j]));
#else
            for (unsigned t = 0; t < 4; t++) {
                int low = (int)(uint8_t)w[t];
                if (low >= 128)
                    low -= 256;
                int high = (w[t] - low) / 256;
                if (high > 127) {
                    g->start = -1;
                    break;
                }
                g->high[j][t] = (int8_t)high;
                g->low[j][t] = (int8_t)low;
            }
            if (g->start < 0)
                break;
#endif
        }
        usable += g->start >= 0;
    }
    /* Uncommon bounds can leave most groups on the generic tail. In that case
     * run the existing batched kernel over whole rows. */
    if (usable < (co->outsize / 4u) * 3u / 4u) {
        free(groups);
        return NULL;
    }
    return groups;
}

#if defined(TIMG_ARCH_ARM64)
static inline uint8x16_t jpeg_short_four(const uint8_t *src, const jpeg_filter_group *g, int p)
{
    uint8x16_t a = vld1q_u8(src), b = vld1q_u8(src + 16);
    int16x8_t p01 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(a)));
    int16x8_t p23 = vreinterpretq_s16_u16(vmovl_high_u8(a));
    int16x8_t p45 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(b)));
    int16x8_t p67 = vreinterpretq_s16_u16(vmovl_high_u8(b));
    int16x4_t px[7] = {vget_low_s16(p01), vget_high_s16(p01), vget_low_s16(p23), vget_high_s16(p23),
                       vget_low_s16(p45), vget_high_s16(p45), vget_low_s16(p67)};
    int32x4_t sum[4];
    for (int j = 0; j < 4; j++) {
        int16x4_t k = vld1_s16(g->weights[j]);
        sum[j] = vmull_lane_s16(px[j], k, 0);
        sum[j] = vmlal_lane_s16(sum[j], px[j + 1], k, 1);
        sum[j] = vmlal_lane_s16(sum[j], px[j + 2], k, 2);
        sum[j] = vmlal_lane_s16(sum[j], px[j + 3], k, 3);
    }
    uint16x8_t lo, hi;
    if (p == 14) {
        lo = vcombine_u16(vqrshrun_n_s32(sum[0], 14), vqrshrun_n_s32(sum[1], 14));
        hi = vcombine_u16(vqrshrun_n_s32(sum[2], 14), vqrshrun_n_s32(sum[3], 14));
    } else {
        lo = vcombine_u16(vqrshrun_n_s32(sum[0], 15), vqrshrun_n_s32(sum[1], 15));
        hi = vcombine_u16(vqrshrun_n_s32(sum[2], 15), vqrshrun_n_s32(sum[3], 15));
    }
    return vcombine_u8(vqmovn_u16(lo), vqmovn_u16(hi));
}
#define JPEG_FILTER_TARGET
#elif defined(TIMG_ARCH_X86_64)
#define JPEG_FILTER_TARGET __attribute__((target("avx512f,avx512bw,avx512vnni")))
#endif

static JPEG_FILTER_TARGET void jpeg_filter_rows(const toks_img_ctx *ctx, const uint8_t *src, uint8_t *dst,
                                                uint32_t batch, const timg_co *co, const jpeg_filter_group *groups)
{
    for (uint32_t y = 0; y < batch; y++, src += (size_t)co->insize * 4, dst += (size_t)co->outsize * 4) {
        for (uint32_t x = 0; x < co->outsize; x += 4) {
            uint32_t n = co->outsize - x;
            if (n >= 4 && groups[x / 4].start >= 0) {
                const jpeg_filter_group *g = groups + x / 4;
                const uint8_t *s = src + (size_t)g->start * 4;
#if defined(TIMG_ARCH_ARM64)
                vst1q_u8(dst + (size_t)x * 4, jpeg_short_four(s, g, co->shift_p));
#elif defined(TIMG_ARCH_X86_64)
                const __m512i offsets = _mm512_setr_epi32(0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6);
                const __m512i transpose =
                    _mm512_broadcast_i32x4(_mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
                const __m512i lanes = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
                __m512i pixels = _mm512_shuffle_epi8(
                    _mm512_permutexvar_epi32(offsets,
                                             _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)s))),
                    transpose);
                __m512i hi = _mm512_permutexvar_epi32(
                    lanes, _mm512_castsi128_si512(_mm_loadu_si128((const __m128i *)g->high)));
                __m512i lo = _mm512_permutexvar_epi32(
                    lanes, _mm512_castsi128_si512(_mm_loadu_si128((const __m128i *)g->low)));
                __m512i h = _mm512_dpbusd_epi32(_mm512_setzero_si512(), pixels, hi);
                __m512i v = _mm512_dpbusd_epi32(
                    _mm512_add_epi32(_mm512_slli_epi32(h, 8), _mm512_set1_epi32(1 << (co->shift_p - 1))), pixels,
                    lo);
                v = _mm512_max_epi32(_mm512_sra_epi32(v, _mm_cvtsi32_si128(co->shift_p)), _mm512_setzero_si512());
                _mm_storeu_si128((__m128i *)(dst + (size_t)x * 4), _mm512_cvtusepi32_epi8(v));
#endif
                continue;
            }
            timg_co tail = *co;
            tail.outsize = n < 4 ? n : 4;
            tail.bounds += 2u * x;
            tail.kk_i16 += (size_t)x * (size_t)co->ksize2;
            tail.kk_i32 += (size_t)x * (size_t)co->ksize;
            timg_h8(ctx, src, dst + (size_t)x * 4, 1, 4, &tail);
        }
    }
}

#if defined(TIMG_ARCH_ARM64) && (defined(__linux__) || defined(__APPLE__))
#define TIMG_JPEG_I8MM 1
/* Each column of the 8x2 weight matrix is one output pixel's filter, offset
 * into the same eight source pixels. A second matrix extends the window to 16.
 * The high and low signed bytes reconstruct the exact int16 coefficients. */
typedef struct {
    uint32_t start;
    int8_t high[2][16], low[2][16];
} jpeg_matrix_pair;

static jpeg_matrix_pair *jpeg_matrix_filter(const toks_img_ctx *ctx, const timg_co *co, unsigned *width)
{
    if (!(ctx->cpu_features & TOKS_ARM64_I8MM) || ctx->tier == TOKS_IMG_TIER_SCALAR ||
        !co->kk_i16 || co->outsize < 256 || co->outsize % 4u ||
        (uint64_t)co->insize * 100u <= (uint64_t)co->outsize * 102u ||
        co->insize > 3ull * co->outsize)
        return NULL;

    unsigned window = 2ull * co->insize <= 3ull * co->outsize ? 8u : 16u;
    jpeg_matrix_pair *pairs = calloc(co->outsize / 2u, sizeof(*pairs));
    if (!pairs) return NULL;
    unsigned x = 0;
    for (; x < co->outsize; x += 2) {
        jpeg_matrix_pair *pair = pairs + x / 2u;
        pair->start = (uint32_t)co->bounds[2u * x];
        /* The final pairs use the existing bounded horizontal filter. */
        if (pair->start + window > co->insize) break;
        for (unsigned j = 0; j < 2; j++) {
            unsigned i = x + j, offset = (unsigned)co->bounds[2u * i] - pair->start;
            unsigned count = (unsigned)co->bounds[2u * i + 1u];
            if (offset + count > window) goto unsupported;
            const int16_t *weights = co->kk_i16 + (size_t)i * (size_t)co->ksize2;
            for (unsigned t = 0; t < count; t++) {
                int w = weights[t], low = ((w + 128) & 255) - 128, high = (w - low) / 256;
                if (high > 127) goto unsupported;
                unsigned pos = offset + t, lane = 8u * j + pos % 8u;
                pair->high[pos / 8u][lane] = (int8_t)high;
                pair->low[pos / 8u][lane] = (int8_t)low;
            }
        }
    }
    if (x) {
        *width = x;
        return pairs;
    }
unsupported:
    free(pairs);
    return NULL;
}

#if defined(__clang__)
#define JPEG_I8MM_TARGET __attribute__((target("i8mm")))
#else
#define JPEG_I8MM_TARGET __attribute__((target("+i8mm")))
#endif

static inline JPEG_I8MM_TARGET __attribute__((always_inline))
void jpeg_matrix_kernel(const jpeg_matrix_pair *pairs, const uint8_t *src, uint8_t *dst, unsigned rows,
                        const timg_co *co, unsigned width, unsigned chunks)
{
    /* Gather eight consecutive red samples and eight green samples. Each matrix
     * multiply produces R0, R1, G0, G1. Repeat for blue and the fourth byte. */
    const uint8x16_t rg_index = {0,4,8,12,16,20,24,28,1,5,9,13,17,21,25,29};
    const uint8x16_t bx_index = vaddq_u8(rg_index, vdupq_n_u8(2));
    const uint8x8_t interleave = {0,2,4,6,1,3,5,7};
    const int32x4_t rounding = vdupq_n_s32(1 << (co->shift_p - 1)), shift = vdupq_n_s32(-co->shift_p);
    for (unsigned x = 0; x < width; x += 2) {
        const jpeg_matrix_pair *pair = pairs + x / 2u;
        int8x16_t hi[2], lo[2];
        for (unsigned t = 0; t < chunks; t++) {
            hi[t] = vld1q_s8(pair->high[t]);
            lo[t] = vld1q_s8(pair->low[t]);
        }
        for (unsigned y = 0; y < rows; y++) {
            const uint8_t *p = src + ((size_t)y * co->insize + pair->start) * 4u;
            int32x4_t rg_hi = vdupq_n_s32(0), bx_hi = rg_hi, rg_lo = rounding, bx_lo = rounding;
            for (unsigned t = 0; t < chunks; t++, p += 32) {
                uint8x16x2_t pixels = {{vld1q_u8(p), vld1q_u8(p + 16)}};
                uint8x16_t rg = vqtbl2q_u8(pixels, rg_index), bx = vqtbl2q_u8(pixels, bx_index);
                rg_hi = vusmmlaq_s32(rg_hi, rg, hi[t]);
                bx_hi = vusmmlaq_s32(bx_hi, bx, hi[t]);
                rg_lo = vusmmlaq_s32(rg_lo, rg, lo[t]);
                bx_lo = vusmmlaq_s32(bx_lo, bx, lo[t]);
            }
            int32x4_t rg = vshlq_s32(vaddq_s32(vshlq_n_s32(rg_hi, 8), rg_lo), shift);
            int32x4_t bx = vshlq_s32(vaddq_s32(vshlq_n_s32(bx_hi, 8), bx_lo), shift);
            uint8x8_t packed = vqmovn_u16(vcombine_u16(vqmovun_s32(rg), vqmovun_s32(bx)));
            vst1_u8(dst + ((size_t)y * co->outsize + x) * 4u, vtbl1_u8(packed, interleave));
        }
    }
}

static JPEG_I8MM_TARGET void jpeg_matrix_rows(const jpeg_matrix_pair *pairs, const uint8_t *src, uint8_t *dst,
                                              unsigned rows, const timg_co *co, unsigned width)
{
    if (2ull * co->insize <= 3ull * co->outsize)
        jpeg_matrix_kernel(pairs, src, dst, rows, co, width, 1u);
    else
        jpeg_matrix_kernel(pairs, src, dst, rows, co, width, 2u);
}
#undef JPEG_I8MM_TARGET
#endif

/* Four outputs, each with at most twelve taps. Pack the signed weights once.
 * high * 256 + low reconstructs the original int16 coefficient exactly. */
typedef struct {
    unsigned start;
    int32_t index[16];
    int8_t high[3][16], low[3][16];
    int32_t bias[4];
} jpeg_long_weights;

static jpeg_long_weights *jpeg_pack_long_weights(const timg_co *co)
{
    if (co->outsize % 4u || !co->kk_i16)
        return NULL;
    jpeg_long_weights *weights = calloc(co->outsize / 4u, sizeof(*weights));
    if (!weights)
        return NULL;
    for (unsigned x = 0; x < co->outsize; x += 4) {
        jpeg_long_weights *g = weights + x / 4u;
        g->start = (unsigned)co->bounds[x * 2u];
        for (unsigned j = 0; j < 4; j++) {
            unsigned pos = x + j, n = (unsigned)co->bounds[pos * 2u + 1u];
            unsigned offset = (unsigned)co->bounds[pos * 2u] - g->start;
            if (n > 12 || offset > 12)
                goto unsupported;
            for (unsigned t = 0; t < 4; t++)
                g->index[4 * j + t] = (int32_t)(offset + t);
            /* Signed ARM dot products use pixels offset by -128. */
            g->bias[j] = 1 << (co->shift_p - 1);
            for (unsigned t = 0; t < n; t++) {
                int w = co->kk_i16[(size_t)pos * (size_t)co->ksize2 + t];
                int lo = ((w + 128) & 255) - 128, hi = (w - lo) / 256;
                if (hi > 127)
                    goto unsupported;
                g->high[t / 4][4 * j + t % 4] = (int8_t)hi;
                g->low[t / 4][4 * j + t % 4] = (int8_t)lo;
                g->bias[j] += 128 * w;
            }
        }
    }
    return weights;
unsupported:
    free(weights);
    return NULL;
}

#if defined(TIMG_ARCH_X86_64)
static inline __attribute__((always_inline, target("avx512f,avx512bw,avx512vnni")))
void jpeg_x86_dot(const jpeg_long_weights *weights, const uint8_t *src, unsigned pitch, unsigned rows,
                  int shift, uint8_t *dst, size_t stride, unsigned width, unsigned chunks)
{
    const __m512i transpose =
        _mm512_broadcast_i32x4(_mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
    const __m512i lanes = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    for (unsigned x = 0; x < width; x += 4) {
        const jpeg_long_weights *g = weights + x / 4;
        __m512i idx = _mm512_loadu_si512(g->index), hi[3], lo[3];
        for (unsigned t = 0; t < chunks; t++) {
            hi[t] = _mm512_permutexvar_epi32(lanes, _mm512_castsi128_si512(_mm_loadu_si128((const void *)g->high[t])));
            lo[t] = _mm512_permutexvar_epi32(lanes, _mm512_castsi128_si512(_mm_loadu_si128((const void *)g->low[t])));
        }
        for (unsigned y = 0; y < rows; y++) {
            const uint8_t *p = src + ((size_t)y * pitch + g->start) * 4u;
            __m512i a = _mm512_setzero_si512(), b = _mm512_set1_epi32(1 << (shift - 1));
            for (unsigned t = 0; t < chunks; t++) {
                __m512i v =
                    _mm512_shuffle_epi8(_mm512_permutexvar_epi32(idx, _mm512_loadu_si512(p + 16 * t)), transpose);
                a = _mm512_dpbusd_epi32(a, v, hi[t]);
                b = _mm512_dpbusd_epi32(b, v, lo[t]);
            }
            __m512i v = _mm512_sra_epi32(_mm512_add_epi32(_mm512_slli_epi32(a, 8), b), _mm_cvtsi32_si128(shift));
            _mm_storeu_si128((void *)(dst + (size_t)y * stride + 4 * x),
                             _mm512_cvtusepi32_epi8(_mm512_max_epi32(v, _mm512_setzero_si512())));
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vnni")))
static void jpeg_long_dot(const jpeg_long_weights *weights, const uint8_t *src, unsigned pitch, unsigned rows,
                          int shift, uint8_t *dst, size_t stride, unsigned width, unsigned chunks)
{
    if (chunks == 2u)
        jpeg_x86_dot(weights, src, pitch, rows, shift, dst, stride, width, 2u);
    else
        jpeg_x86_dot(weights, src, pitch, rows, shift, dst, stride, width, 3u);
}
#else
#if defined(__clang__)
__attribute__((target("dotprod")))
#else
__attribute__((target("arch=armv8.2-a+dotprod")))
#endif
static void jpeg_long_dot(const jpeg_long_weights *weights, const uint8_t *src, unsigned pitch, unsigned rows,
                          int shift, uint8_t *dst, size_t stride, unsigned width)
{
    const uint8x16_t transpose = {0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};
    for (unsigned x = 0; x < width; x++) {
        const jpeg_long_weights *g = weights + x / 4;
        unsigned j = x % 4, start = g->start + (unsigned)g->index[4 * j];
        int8x16_t hi[3], lo[3];
        for (unsigned t = 0; t < 3; t++) {
            int32_t a, b;
            memcpy(&a, g->high[t] + 4 * j, 4);
            memcpy(&b, g->low[t] + 4 * j, 4);
            hi[t] = vreinterpretq_s8_s32(vdupq_n_s32(a));
            lo[t] = vreinterpretq_s8_s32(vdupq_n_s32(b));
        }
        for (unsigned y = 0; y < rows; y++) {
            const uint8_t *p = src + ((size_t)y * pitch + start) * 4u;
            int32x4_t a = vdupq_n_s32(0), b = vdupq_n_s32(g->bias[j]);
            for (unsigned t = 0; t < 3; t++) {
                uint8x16_t v = vqtbl1q_u8(vld1q_u8(p + 16 * t), transpose);
                int8x16_t z = vreinterpretq_s8_u8(veorq_u8(v, vdupq_n_u8(128)));
                a = vdotq_s32(a, z, hi[t]);
                b = vdotq_s32(b, z, lo[t]);
            }
            int32x4_t v = vshlq_s32(vaddq_s32(vshlq_n_s32(a, 8), b), vdupq_n_s32(-shift));
            timg_neon_store1_px(dst + (size_t)y * stride, 4 * x, v);
        }
    }
}
#endif

static jpeg_long_weights *jpeg_long_filter(const toks_img_ctx *ctx, const timg_co *co, unsigned *width)
{
    /* Larger reductions require more than twelve taps. The smaller input at
     * the right edge gets the ordinary bounded SIMD tail. */
    if (co->insize < 256 || co->outsize < 4 || co->insize > 3ull * co->outsize ||
        ctx->tier == TOKS_IMG_TIER_SCALAR)
        return NULL;
#if defined(TIMG_ARCH_ARM64)
#if defined(__APPLE__)
    /* On Apple silicon the existing NEON filter is cheaper for thumbnail widths. */
    if (co->outsize < 256u)
        return NULL;
#endif
    if (2ull * co->outsize > co->insize || !(ctx->cpu_features & TOKS_ARM64_DOTPROD))
        return NULL;
#else
    if ((uint64_t)co->insize * 100u <= (uint64_t)co->outsize * 102u ||
        ctx->jpeg_ops != &timg_jpeg_native_ops || !__builtin_cpu_supports("avx512vnni"))
        return NULL;
#endif
    jpeg_long_weights *weights = jpeg_pack_long_weights(co);
    if (weights)
        while (*width < co->outsize && weights[*width / 4u].start + 24u <= co->insize)
            *width += 4u;
    return weights;
}

static void jpeg_long_rows(
#if defined(TIMG_JPEG_I8MM)
                           const jpeg_matrix_pair *matrix_pairs,
#endif
                           const jpeg_long_weights *weights, unsigned width, const uint8_t *src, uint8_t *dst,
                           unsigned rows, const timg_co *co)
{
    size_t stride = (size_t)co->outsize * 4u;
#if defined(TIMG_JPEG_I8MM)
    if (matrix_pairs)
        jpeg_matrix_rows(matrix_pairs, src, dst, rows, co, width);
    else
#endif
#if defined(TIMG_ARCH_X86_64)
    /* ksize bounds the number of nonzero taps for every output. */
    jpeg_long_dot(weights, src, co->insize, rows, co->shift_p, dst, stride, width, co->ksize <= 8 ? 2u : 3u);
#else
        jpeg_long_dot(weights, src, co->insize, rows, co->shift_p, dst, stride, width);
#endif
    if (width == co->outsize)
        return;
    timg_co tail = *co;
    tail.bounds += 2u * width;
    tail.kk_i16 += (size_t)width * (size_t)tail.ksize2;
    tail.outsize -= width;
    for (unsigned row = 0; row < rows; row++) {
        const uint8_t *in = src + (size_t)row * co->insize * 4u;
        uint8_t *out = dst + (size_t)row * stride + 4u * width;
#if defined(TIMG_ARCH_ARM64)
        timg_h8_i16_4ch_neon(in, out, 1, &tail);
#else
        timg_h8_i16_4ch_avx2(in, out, 1, &tail);
#endif
    }
}

#undef JPEG_FILTER_TARGET
#else
typedef struct jpeg_filter_group jpeg_filter_group;
#endif

static inline void jpeg_horizontal_rows(const toks_img_ctx *ctx, const uint8_t *src, uint8_t *dst,
                                        uint32_t batch, const timg_co *co, const jpeg_filter_group *groups)
{
#if defined(TIMG_JPEG_REUSE_ROWS)
    if (jpeg_reuse_horizontal(ctx, src, dst, batch, co)) return;
#endif
#if defined(TIMG_JPEG_NATIVE)
    if (groups) {
        jpeg_filter_rows(ctx, src, dst, batch, co, groups);
        return;
    }
#else
    (void)groups;
#endif
    timg_h8(ctx, src, dst, batch, 4u, co);
}

#if defined(TIMG_JPEG_NATIVE) && defined(TIMG_ARCH_ARM64)
/* Tile-local horizontal filter at the JPEG color conversion boundary.
 * Coefficients are computed for the original full image. Tile-local bounds
 * only rebase the source indices; the per-pixel integer rounding is identical. */
enum { JPEG_TILE = 64 };
struct timg_jpeg_filter {
    timg_co co;
    const toks_img_ctx *ctx;
    uint8_t *rgbx;
    int constant_exact;
    uint32_t starts[];
};
void timg_jpeg_filter_free(timg_jpeg_filter *f)
{
    if (f) {
        timg_co_free(&f->co);
        free(f->rgbx);
        free(f);
    }
}
timg_jpeg_filter *timg_jpeg_filter_make(const toks_img_ctx *ctx, uint32_t w, uint32_t nw)
{
    unsigned groups = (nw + JPEG_TILE - 1u) / JPEG_TILE;
    timg_jpeg_filter *f = calloc(1, sizeof(*f) + (size_t)groups * sizeof(uint32_t));
    if (!f)
        return NULL;
    int linear = ctx->resample == TOKS_IMG_RESAMPLE_TORCH_U8_BILINEAR_AA;
    if (timg_co_build(w, nw, 2, linear, &f->co)) {
        timg_jpeg_filter_free(f);
        return NULL;
    }
    f->constant_exact = 1;
    for (unsigned x = 0; x < nw; x++) {
        int64_t sum = 0;
        const int32_t *k = f->co.kk_i32 + (size_t)x * (size_t)f->co.ksize;
        for (int t = 0; t < f->co.bounds[2 * x + 1]; t++)
            sum += k[t];
        if (llabs(sum - (1 << 22)) * 255 >= (1 << 21)) {
            f->constant_exact = 0;
            break;
        }
    }
    uint32_t max_span = 0;
    f->ctx = ctx;
    for (unsigned g = 0; g < groups; g++) {
        unsigned x = g * JPEG_TILE, last = x + JPEG_TILE < nw ? x + JPEG_TILE - 1 : nw - 1;
        int32_t *b = f->co.bounds;
        unsigned start = (unsigned)b[2 * x], end = (unsigned)(b[2 * last] + b[2 * last + 1]);
        unsigned span = end - start;
        f->starts[g] = start;
        if (span > max_span)
            max_span = span;
        for (unsigned j = x; j <= last; j++)
            b[2 * j] -= (int32_t)start;
    }
    f->rgbx = malloc(4u * (size_t)max_span);
    if (!f->rgbx) {
        timg_jpeg_filter_free(f);
        return NULL;
    }
    return f;
}
void timg_jpeg_filter_row(timg_jpeg_filter *f, void *user, timg_jpeg_span emit, timg_jpeg_uniform uniform,
                          uint8_t *out)
{
    for (unsigned x = 0; x < f->co.outsize; x += JPEG_TILE) {
        unsigned n = f->co.outsize - x;
        if (n > JPEG_TILE)
            n = JPEG_TILE;
        timg_co t = f->co;
        t.bounds += 2 * x;
        t.kk_i32 += (size_t)x * (size_t)t.ksize;
        if (t.kk_i16)
            t.kk_i16 += (size_t)x * (size_t)t.ksize2;
        t.outsize = n;
        t.insize = (uint32_t)(t.bounds[2 * (n - 1)] + t.bounds[2 * (n - 1) + 1]);
        uint32_t color;
        if (f->constant_exact && uniform(user, f->starts[x / JPEG_TILE], t.insize, &color)) {
            for (unsigned i = 0; i < n; i++)
                memcpy(out + (size_t)(x + i) * 4, &color, 4);
            continue;
        }
        emit(user, f->starts[x / JPEG_TILE], t.insize, f->rgbx);
        timg_h8(f->ctx, f->rgbx, out + (size_t)x * 4, 1u, 4u, &t);
    }
}

#endif

static void timg_v8_row(const toks_img_ctx *ctx, const uint8_t * const *rows, int32_t count,
                        const int32_t *k, uint8_t *drow, size_t row_bytes)
{
    size_t x = 0u;
#if defined(TIMG_ARCH_ARM64)
    if (timg_use_neon(ctx)) { x = timg_v8_row_neon(rows, count, k, drow, row_bytes); }
#elif defined(TIMG_ARCH_X86_64)
    if (timg_use_avx2(ctx)) { x = timg_v8_row_avx2(rows, count, k, drow, row_bytes); }
#else
    (void)ctx;
#endif
    for (; x < row_bytes; x++) {
        int32_t ss = 1 << 21;
        for (int32_t t = 0; t < count; t++) { ss += (int32_t)rows[t][x] * k[t]; }
        drow[x] = timg_clip8(ss);
    }
}

static void timg_v8_i16_row(const toks_img_ctx *ctx, const uint8_t * const *rows, int32_t count,
                            const int16_t *k, int p, uint8_t *drow, size_t row_bytes, int jpeg_rows)
{
    (void)jpeg_rows;
    size_t x = 0u;
#if defined(TIMG_ARCH_ARM64)
    if (timg_use_neon(ctx)) { x = timg_v8_i16_row_neon(rows, count, k, p, drow, row_bytes, jpeg_rows); }
#elif defined(TIMG_ARCH_X86_64)
    if (timg_use_avx2(ctx)) { x = timg_v8_i16_row_avx2(rows, count, k, p, drow, row_bytes, jpeg_rows); }
#else
    (void)ctx;
#endif
    const int32_t rnd = 1 << (p - 1);
    for (; x < row_bytes; x++) {
        int32_t ss = rnd;
        for (int32_t t = 0; t < count; t++) { ss += (int32_t)rows[t][x] * (int32_t)k[t]; }
        drow[x] = timg_clip8_p(ss, p);
    }
}

static int64_t timg_v8(const toks_img_ctx *ctx, const uint8_t *src, uint8_t *dst,
                       uint32_t width, uint32_t bpp, const timg_co *co)
{
    const size_t row_bytes = (size_t)width * (size_t)bpp;
    const size_t ksize = (size_t)(uint32_t)co->ksize, ksize2 = (size_t)(uint32_t)co->ksize2;
    const uint8_t *stack_ptrs[64];
    const uint8_t **row_ptrs = stack_ptrs;
    if (ksize > 64u) {
        row_ptrs = (const uint8_t **)malloc(ksize * sizeof(const uint8_t *));
        if (row_ptrs == NULL) { return TOKS_IMG_E_NOMEM; }
    }
    for (uint32_t yy = 0u; yy < co->outsize; yy++) {
        int32_t ymin = co->bounds[(size_t)yy * 2u], count = co->bounds[(size_t)yy * 2u + 1u];
        const uint8_t *sbase = src + (size_t)(uint32_t)ymin * row_bytes;
        for (int32_t t = 0; t < count; t++) { row_ptrs[t] = sbase + (size_t)(uint32_t)t * row_bytes; }
        uint8_t *drow = dst + (size_t)yy * row_bytes;
        if (co->kk_i16 != NULL) {
            timg_v8_i16_row(ctx, row_ptrs, count, co->kk_i16 + (size_t)yy * ksize2, co->shift_p, drow, row_bytes, 0);
        } else {
            timg_v8_row(ctx, row_ptrs, count, co->kk_i32 + (size_t)yy * ksize, drow, row_bytes);
        }
    }
    if (row_ptrs != stack_ptrs) { free((void *)row_ptrs); }
    return 0;
}

/* ---- I;16 kernels (unquantized double precision) & full-frame fallback driver ------------------------ */

static void timg_h16(const uint8_t *src, uint8_t *dst, uint32_t nrows, const timg_co *co)
{
    const size_t in_pitch = (size_t)co->insize * 2u, out_pitch = (size_t)co->outsize * 2u;
    const size_t ksize = (size_t)(uint32_t)co->ksize;
    for (uint32_t yy = 0u; yy < nrows; yy++) {
        const uint8_t *srow = src + (size_t)yy * in_pitch;
        uint8_t *drow = dst + (size_t)yy * out_pitch;
        for (uint32_t xx = 0u; xx < co->outsize; xx++) {
            const uint8_t *s = srow + (size_t)(uint32_t)co->bounds[(size_t)xx * 2u] * 2u;
            int32_t count = co->bounds[(size_t)xx * 2u + 1u];
            const double *k = co->kk_f64 + (size_t)xx * ksize;
            double ss = 0.0;
            for (int32_t x = 0; x < count; x++, s += 2) { ss += (double)timg_le16(s) * k[x]; }
            uint16_t u = timg_clip_u16(ss);
            drow[(size_t)xx * 2u + 0u] = (uint8_t)(u & 0xFFu);
            drow[(size_t)xx * 2u + 1u] = (uint8_t)(u >> 8);
        }
    }
}

static void timg_v16(const uint8_t *src, uint8_t *dst, uint32_t width, const timg_co *co)
{
    const size_t pitch = (size_t)width * 2u, ksize = (size_t)(uint32_t)co->ksize;
    for (uint32_t yy = 0u; yy < co->outsize; yy++) {
        const uint8_t *sbase = src + (size_t)(uint32_t)co->bounds[(size_t)yy * 2u] * pitch;
        int32_t count = co->bounds[(size_t)yy * 2u + 1u];
        const double *k = co->kk_f64 + (size_t)yy * ksize;
        uint8_t *drow = dst + (size_t)yy * pitch;
        for (uint32_t xx = 0u; xx < width; xx++) {
            const uint8_t *s = sbase + (size_t)xx * 2u;
            double ss = 0.0;
            for (int32_t t = 0; t < count; t++, s += pitch) { ss += (double)timg_le16(s) * k[t]; }
            uint16_t u = timg_clip_u16(ss);
            drow[(size_t)xx * 2u + 0u] = (uint8_t)(u & 0xFFu);
            drow[(size_t)xx * 2u + 1u] = (uint8_t)(u >> 8);
        }
    }
}

static int64_t timg_resample(const toks_img_ctx *ctx, const uint8_t *src,
                             uint32_t w, uint32_t h, uint32_t nw, uint32_t nh,
                             uint32_t bpp, int is_i16, int quant_8bpc, int filter_kind, uint8_t **out_res)
{
    *out_res = NULL;
    timg_co co_v = {0}, co_h = {0};
    uint8_t *tmp = NULL, *fin = NULL;
    int64_t rc = 0;
    const int need_h = (w != nw), need_v = (h != nh), quant = is_i16 ? 0 : quant_8bpc;
    const int vertical_first = (quant == 1 && (uint64_t)h > 100ull * (uint64_t)w && need_v);

    if (need_v && (rc = timg_co_build(h, nh, quant, filter_kind, &co_v)) != 0) { goto cleanup; }

    if (vertical_first) {
        if ((rc = timg_alloc_raster(w, nh, bpp, &tmp)) != 0) { goto cleanup; }
        if (is_i16) { timg_v16(src, tmp, w, &co_v); }
        else if ((rc = timg_v8(ctx, src, tmp, w, bpp, &co_v)) != 0) { goto cleanup; }
        if (!need_h) { fin = tmp; tmp = NULL; goto cleanup; }
        if ((rc = timg_co_build(w, nw, quant, filter_kind, &co_h)) != 0) { goto cleanup; }
        if ((rc = timg_alloc_raster(nw, nh, bpp, &fin)) != 0) { goto cleanup; }
        if (is_i16) { timg_h16(tmp, fin, nh, &co_h); } else { timg_h8(ctx, tmp, fin, nh, bpp, &co_h); }
    } else if (!need_h) {
        if ((rc = timg_alloc_raster(w, nh, bpp, &fin)) != 0) { goto cleanup; }
        if (is_i16) { timg_v16(src, fin, w, &co_v); }
        else if ((rc = timg_v8(ctx, src, fin, w, bpp, &co_v)) != 0) { goto cleanup; }
    } else {
        if ((rc = timg_co_build(w, nw, quant, filter_kind, &co_h)) != 0) { goto cleanup; }
        int32_t ybox_first = 0, ybox_last = (int32_t)h;
        if (need_v) {
            ybox_first = co_v.bounds[0];
            ybox_last = co_v.bounds[(size_t)(nh - 1u) * 2u] + co_v.bounds[(size_t)(nh - 1u) * 2u + 1u];
            if (ybox_first < 0 || ybox_last <= ybox_first || (uint32_t)ybox_last > h) {
                rc = TOKS_IMG_E_LIMIT; goto cleanup;
            }
        }
        uint32_t needed_rows = (uint32_t)(ybox_last - ybox_first);
        if ((rc = timg_alloc_raster(nw, needed_rows, bpp, &tmp)) != 0) { goto cleanup; }
        const uint8_t *src_win = src + (size_t)(uint32_t)ybox_first * (size_t)w * (size_t)bpp;
        if (is_i16) { timg_h16(src_win, tmp, needed_rows, &co_h); }
        else { timg_h8(ctx, src_win, tmp, needed_rows, bpp, &co_h); }
        if (!need_v) { fin = tmp; tmp = NULL; goto cleanup; }
        if (ybox_first != 0) {
            for (uint32_t y = 0u; y < nh; y++) { co_v.bounds[(size_t)y * 2u] -= ybox_first; }
        }
        if ((rc = timg_alloc_raster(nw, nh, bpp, &fin)) != 0) { goto cleanup; }
        if (is_i16) { timg_v16(tmp, fin, nw, &co_v); }
        else if ((rc = timg_v8(ctx, tmp, fin, nw, bpp, &co_v)) != 0) { goto cleanup; }
    }

cleanup:
    timg_co_free(&co_h); timg_co_free(&co_v); free(tmp);
    if (rc != 0) { free(fin); return rc; }
    *out_res = fin;
    return 0;
}

static int64_t timg_nearest(const uint8_t *src, uint32_t w, uint32_t h,
                            uint32_t nw, uint32_t nh, uint8_t **out_res)
{
    *out_res = NULL;
    uint8_t *dst = NULL;
    int64_t rc = timg_alloc_raster(nw, nh, 1u, &dst);
    if (rc != 0) { return rc; }
    if ((uint64_t)nw > (uint64_t)SIZE_MAX / sizeof(int32_t)) { free(dst); return TOKS_IMG_E_LIMIT; }
    int32_t *xtab = (int32_t *)malloc((size_t)nw * sizeof(int32_t));
    if (xtab == NULL) { free(dst); return TOKS_IMG_E_NOMEM; }

    double ax = (double)(float)w / (double)nw, xo = ax * 0.5;
    for (uint32_t x = 0u; x < nw; x++, xo += ax) { int32_t xi = (int32_t)xo; xtab[x] = (xi < 0) ? -1 : xi; }
    double ay = (double)(float)h / (double)nh, yo = ay * 0.5;
    for (uint32_t y = 0u; y < nh; y++, yo += ay) {
        uint8_t *drow = dst + (size_t)y * (size_t)nw;
        int32_t yi = (int32_t)yo;
        if (yi < 0 || (uint32_t)yi >= h) { memset(drow, 0, (size_t)nw); }
        else {
            const uint8_t *srow = src + (size_t)(uint32_t)yi * (size_t)w;
            for (uint32_t x = 0u; x < nw; x++) {
                int32_t xi = xtab[x];
                drow[x] = (xi < 0 || (uint32_t)xi >= w) ? 0u : srow[(uint32_t)xi];
            }
        }
    }
    free(xtab);
    *out_res = dst;
    return 0;
}

/* ---- expand / premultiply & convert / alpha-composite emit stage ------------------------------------- */

#if defined(TIMG_ARCH_X86_64)
static TIMG_TARGET_AVX2 void timg_expand_row_rgb_avx2(const uint8_t *s, uint8_t *d, uint32_t w)
{
    const __m128i shuf = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
    uint32_t x = 0u;
    /* x + 6 <= w guarantees >= 18 bytes readable from s (>= 16B load) and >= 24 bytes writable in d. */
    for (; x + 6u <= w; x += 4u, s += 12, d += 16) {
        _mm_storeu_si128((__m128i *)(void *)d, _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(const void *)s), shuf));
    }
    for (; x < w; x++, s += 3, d += 4) { d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = 0u; }
}
#endif

static void timg_expand_row_rgb(const toks_img_ctx *ctx, const uint8_t *s, uint8_t *d, uint32_t w)
{
    uint32_t x = 0u;
#if defined(TIMG_ARCH_ARM64)
    if (timg_use_neon(ctx)) {
        const uint8x16_t z = vdupq_n_u8(0);
        for (; x + 16u <= w; x += 16u, s += 48, d += 64) {
            uint8x16x3_t v = vld3q_u8(s);
            uint8x16x4_t o = {{v.val[0], v.val[1], v.val[2], z}};
            vst4q_u8(d, o);
        }
    }
#elif defined(TIMG_ARCH_X86_64)
    if (timg_use_avx2(ctx)) { timg_expand_row_rgb_avx2(s, d, w); return; }
#else
    (void)ctx;
#endif
    for (; x < w; x++, s += 3, d += 4) { d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = 0u; }
}

static void timg_expand_src_row(const toks_img_ctx *ctx, uint32_t mode, const uint8_t *s,
                                uint32_t w, uint8_t *d)
{
    if (mode == TOKS_IMG_MODE_RGB) { timg_expand_row_rgb(ctx, s, d, w); return; }
    if (mode == TOKS_IMG_MODE_RGBA) {
        for (uint32_t i = 0u; i < w; i++, s += 4, d += 4) {
            uint32_t a = s[3];
            if (a == 255u) { d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = 255u; }
            else if (a == 0u) { d[0] = d[1] = d[2] = d[3] = 0u; }
            else {
                d[0] = timg_muldiv255(s[0], a); d[1] = timg_muldiv255(s[1], a);
                d[2] = timg_muldiv255(s[2], a); d[3] = (uint8_t)a;
            }
        }
        return;
    }
    for (uint32_t i = 0u; i < w; i++, s += 2, d += 4) {
        uint32_t l = s[0], a = s[1];
        uint8_t lp = (a == 255u) ? (uint8_t)l : (a == 0u) ? 0u : timg_muldiv255(l, a);
        d[0] = d[1] = d[2] = lp; d[3] = (uint8_t)a;
    }
}

static int64_t timg_expand_prepare(const toks_img_ctx *ctx, const toks_img_raw *raw, uint8_t **out_prep)
{
    *out_prep = NULL;
    uint8_t *prep = NULL;
    int64_t rc = timg_alloc_raster(raw->w, raw->h, 4u, &prep);
    if (rc != 0) { return rc; }
    const size_t sp = (size_t)raw->w * (size_t)timg_mode_bpp(raw->mode), dp = (size_t)raw->w * 4u;
    for (uint32_t y = 0u; y < raw->h; y++) {
        timg_expand_src_row(ctx, raw->mode, raw->pix + (size_t)y * sp, raw->w, prep + (size_t)y * dp);
    }
    *out_prep = prep;
    return 0;
}

static inline void timg_store_px(uint8_t *dst, uint8_t r, uint8_t g, uint8_t b, uint32_t out_bpp)
{
    dst[0] = r; dst[1] = g; dst[2] = b;
    if (out_bpp == 4u) { dst[3] = 0u; }
}

static inline void timg_store_gray(uint8_t *dst, uint8_t v, uint32_t out_bpp)
{
    dst[0] = v; dst[1] = v; dst[2] = v;
    if (out_bpp == 4u) { dst[3] = 0u; }
}

static inline uint8_t timg_blend_pil_white(uint8_t fg, uint32_t a)
{
    return (uint8_t)(((uint32_t)fg * a + 255u * (255u - a) + 127u) / 255u);
}

static inline uint8_t timg_blend1(uint8_t fg, float af, float bg_part)
{
    float prod = af * (float)fg;
    return (uint8_t)(int32_t)(prod + bg_part);
}

static inline void timg_store_blend_rgb(uint8_t *d, uint8_t r, uint8_t g, uint8_t b, uint32_t a,
                                        float af, float bgp, int pil_white, uint32_t out_bpp)
{
    if (pil_white) {
        timg_store_px(d, timg_blend_pil_white(r, a), timg_blend_pil_white(g, a), timg_blend_pil_white(b, a), out_bpp);
    } else {
        timg_store_px(d, timg_blend1(r, af, bgp), timg_blend1(g, af, bgp), timg_blend1(b, af, bgp), out_bpp);
    }
}

#if defined(TIMG_ARCH_X86_64)
static TIMG_TARGET_AVX2 void timg_emit_rgbx_row_avx2(const uint8_t *s, uint8_t *d, uint32_t w)
{
    const __m128i shuf = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    uint32_t x = 0u;
    /* x + 6 <= w guarantees >= 18 bytes writable in [0, w*3), never touching trailing stride bytes. */
    for (; x + 6u <= w; x += 4u, s += 16, d += 12) {
        _mm_storeu_si128((__m128i *)(void *)d, _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(const void *)s), shuf));
    }
    for (; x < w; x++, s += 4, d += 3) { d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; }
}
#endif

static void timg_emit_rgbx_to_rgb3(const toks_img_ctx *ctx, const uint8_t *src, uint32_t w, uint32_t h,
                                   uint8_t *out, uint64_t stride)
{
    const size_t src_pitch = (size_t)w * 4u;
#if defined(TIMG_ARCH_ARM64)
    const int use_neon = timg_use_neon(ctx);
#elif defined(TIMG_ARCH_X86_64)
    const int use_avx2 = timg_use_avx2(ctx);
#else
    (void)ctx;
#endif
    for (uint32_t y = 0u; y < h; y++) {
        const uint8_t *s = src + (size_t)y * src_pitch;
        uint8_t *d = out + (size_t)y * (size_t)stride;
        uint32_t x = 0u;
#if defined(TIMG_ARCH_ARM64)
        if (use_neon) {
            for (; x + 16u <= w; x += 16u, s += 64, d += 48) {
                uint8x16x4_t v = vld4q_u8(s);
                uint8x16x3_t o = {{v.val[0], v.val[1], v.val[2]}};
                vst3q_u8(d, o);
            }
        }
#elif defined(TIMG_ARCH_X86_64)
        if (use_avx2) { timg_emit_rgbx_row_avx2(s, d, w); continue; }
#endif
        for (; x < w; x++, s += 4, d += 3) { d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; }
    }
}

typedef struct timg_emit_luts {
    uint64_t m255[256];
    float    a_lut[256];
    float    inv_lut[256];
    int      do_comp;
} timg_emit_luts;

static void timg_emit_luts_init(const toks_img_ctx *ctx, const toks_img_raw *raw, int same,
                                timg_emit_luts *luts)
{
    const uint32_t mode = raw->mode;
    luts->do_comp = (ctx->bg_pattern != TOKS_IMG_BG_NONE) &&
        (mode == TOKS_IMG_MODE_LA || mode == TOKS_IMG_MODE_RGBA ||
         (raw->has_trns != 0u && (mode == TOKS_IMG_MODE_1 || mode == TOKS_IMG_MODE_L ||
                                  mode == TOKS_IMG_MODE_P || mode == TOKS_IMG_MODE_I16)));
    if (!same && (mode == TOKS_IMG_MODE_LA || mode == TOKS_IMG_MODE_RGBA)) { timg_init_unpremul_lut(luts->m255); }
    if (luts->do_comp) {
        for (uint32_t i = 0u; i < 256u; i++) {
            luts->a_lut[i] = (float)i / 255.0f;
            luts->inv_lut[i] = 1.0f - luts->a_lut[i];
        }
    }
}

/* Emit converted/composited pixels into out (pitch = stride, out_bpp in {3, 4}); bytes [w*out_bpp, stride) untouched. */
static void timg_emit_rows(const toks_img_ctx *ctx, const toks_img_raw *raw, const timg_emit_luts *luts,
                           const uint8_t *src, uint32_t w, uint32_t h, int same, uint8_t *out,
                           uint64_t stride, uint32_t out_bpp, uint32_t y_offset)
{
    const uint32_t mode = raw->mode;
    if (mode == TOKS_IMG_MODE_RGB && out_bpp == 3u) {
        if (same) {
            const size_t rb = (size_t)w * 3u;
            for (uint32_t y = 0u; y < h; y++) { memcpy(out + (size_t)y * (size_t)stride, src + (size_t)y * rb, rb); }
        } else {
            timg_emit_rgbx_to_rgb3(ctx, src, w, h, out, stride);
        }
        return;
    }

    const uint64_t *m255 = luts->m255;
    size_t src_bpp = same ? (size_t)timg_mode_bpp(mode)
                   : (mode == TOKS_IMG_MODE_1 || mode == TOKS_IMG_MODE_L || mode == TOKS_IMG_MODE_P) ? 1u
                   : (mode == TOKS_IMG_MODE_I16) ? 2u : 4u;
    const size_t src_pitch = (size_t)w * src_bpp;

    if (!luts->do_comp) {
        for (uint32_t y = 0u; y < h; y++) {
            const uint8_t *s = src + (size_t)y * src_pitch;
            uint8_t *d = out + (size_t)y * (size_t)stride;
            switch (mode) {
            case TOKS_IMG_MODE_1:
                for (uint32_t x = 0u; x < w; x++, d += out_bpp) { timg_store_gray(d, s[x] ? 255u : 0u, out_bpp); }
                break;
            case TOKS_IMG_MODE_L:
                for (uint32_t x = 0u; x < w; x++, d += out_bpp) { timg_store_gray(d, s[x], out_bpp); }
                break;
            case TOKS_IMG_MODE_P:
                for (uint32_t x = 0u; x < w; x++, d += out_bpp) {
                    const uint8_t *p = raw->pal + (size_t)s[x] * 4u;
                    timg_store_px(d, p[0], p[1], p[2], out_bpp);
                }
                break;
            case TOKS_IMG_MODE_I16:
                for (uint32_t x = 0u; x < w; x++, s += 2, d += out_bpp) {
                    uint16_t u = timg_le16(s);
                    timg_store_gray(d, (u > 255u) ? 255u : (uint8_t)u, out_bpp);
                }
                break;
            case TOKS_IMG_MODE_RGB:
                for (uint32_t x = 0u; x < w; x++, s += src_bpp, d += out_bpp) { timg_store_px(d, s[0], s[1], s[2], out_bpp); }
                break;
            case TOKS_IMG_MODE_CMYK:
                for (uint32_t x = 0u; x < w; x++, s += 4, d += out_bpp) {
                    uint32_t nk = 255u - (uint32_t)s[3];
                    timg_store_px(d, (uint8_t)(nk - (uint32_t)timg_muldiv255(s[0], nk)),
                                  (uint8_t)(nk - (uint32_t)timg_muldiv255(s[1], nk)),
                                  (uint8_t)(nk - (uint32_t)timg_muldiv255(s[2], nk)), out_bpp);
                }
                break;
            case TOKS_IMG_MODE_LA:
                for (uint32_t x = 0u; x < w; x++, s += src_bpp, d += out_bpp) {
                    timg_store_gray(d, same ? s[0] : timg_unpremul(s[0], s[3], m255), out_bpp);
                }
                break;
            case TOKS_IMG_MODE_RGBA:
                for (uint32_t x = 0u; x < w; x++, s += 4, d += out_bpp) {
                    if (same) { timg_store_px(d, s[0], s[1], s[2], out_bpp); }
                    else {
                        uint32_t a = s[3];
                        timg_store_px(d, timg_unpremul(s[0], a, m255), timg_unpremul(s[1], a, m255),
                                      timg_unpremul(s[2], a, m255), out_bpp);
                    }
                }
                break;
            default: break;
            }
        }
        return;
    }

    const float *a_lut = luts->a_lut, *inv_lut = luts->inv_lut;
    const int pil_white = (ctx->norm_mode == TIMG_NORM_TORCH && ctx->bg_pattern == TOKS_IMG_BG_WHITE);
    const uint32_t sq = (ctx->bg_pattern == TOKS_IMG_BG_CHESSBOARD) ? (ctx->bg_square ? ctx->bg_square : 8u) : w;
    const uint32_t flip_par = ctx->bg_top_left ? 1u : 0u;
    const uint8_t bg_white = (uint8_t)ctx->bg_white, bg_gray = (uint8_t)ctx->bg_gray;
    const uint8_t trns_byte = (uint8_t)(raw->trns_v & 0xFFu);
    const uint8_t solid_bg = (ctx->bg_pattern == TOKS_IMG_BG_WHITE) ? 255u
                           : (ctx->bg_pattern == TOKS_IMG_BG_GRAY)  ? 128u : 0u;

    for (uint32_t y = 0u; y < h; y++) {
        const uint8_t *srow = src + (size_t)y * src_pitch;
        uint8_t *drow = out + (size_t)y * (size_t)stride;
        uint8_t bg0 = solid_bg, bg1 = solid_bg;
        if (ctx->bg_pattern == TOKS_IMG_BG_CHESSBOARD) {
            uint32_t row_par = ((y + y_offset) / sq) & 1u;
            bg0 = (row_par == flip_par) ? bg_gray : bg_white;
            bg1 = (row_par == flip_par) ? bg_white : bg_gray;
        }
        for (uint32_t bx = 0u, bidx = 0u; bx < w; bx += sq, bidx++) {
            uint32_t blen = (w - bx < sq) ? (w - bx) : sq;
            uint8_t bg = (bidx & 1u) ? bg1 : bg0;
            float bg_f = (float)bg;
            const uint8_t *s = srow + (size_t)bx * src_bpp;
            uint8_t *d = drow + (size_t)bx * (size_t)out_bpp;
            if (mode == TOKS_IMG_MODE_RGBA) {
                for (uint32_t i = 0u; i < blen; i++, s += 4, d += out_bpp) {
                    uint32_t a = s[3];
                    if (a == 255u) { timg_store_px(d, s[0], s[1], s[2], out_bpp); }
                    else if (a == 0u) { timg_store_gray(d, bg, out_bpp); }
                    else {
                        uint8_t r = same ? s[0] : timg_unpremul(s[0], a, m255);
                        uint8_t g = same ? s[1] : timg_unpremul(s[1], a, m255);
                        uint8_t b = same ? s[2] : timg_unpremul(s[2], a, m255);
                        timg_store_blend_rgb(d, r, g, b, a, a_lut[a], inv_lut[a] * bg_f, pil_white, out_bpp);
                    }
                }
            } else if (mode == TOKS_IMG_MODE_LA) {
                for (uint32_t i = 0u; i < blen; i++, s += src_bpp, d += out_bpp) {
                    uint32_t a = same ? s[1] : s[3];
                    if (a == 255u) { timg_store_gray(d, s[0], out_bpp); }
                    else if (a == 0u) { timg_store_gray(d, bg, out_bpp); }
                    else {
                        uint8_t l = same ? s[0] : timg_unpremul(s[0], a, m255);
                        uint8_t v = pil_white ? timg_blend_pil_white(l, a) : timg_blend1(l, a_lut[a], inv_lut[a] * bg_f);
                        timg_store_gray(d, v, out_bpp);
                    }
                }
            } else if (mode == TOKS_IMG_MODE_P) {
                for (uint32_t i = 0u; i < blen; i++, d += out_bpp) {
                    const uint8_t *p = raw->pal + (size_t)s[i] * 4u;
                    uint32_t a = p[3];
                    if (a == 255u) { timg_store_px(d, p[0], p[1], p[2], out_bpp); }
                    else if (a == 0u) { timg_store_gray(d, bg, out_bpp); }
                    else { timg_store_blend_rgb(d, p[0], p[1], p[2], a, a_lut[a], inv_lut[a] * bg_f, pil_white, out_bpp); }
                }
            } else {
                for (uint32_t i = 0u; i < blen; i++, s += src_bpp, d += out_bpp) {
                    uint8_t v = (mode == TOKS_IMG_MODE_1) ? (s[0] ? 255u : 0u)
                              : (mode == TOKS_IMG_MODE_L) ? s[0]
                              : (uint8_t)(timg_le16(s) > 255u ? 255u : timg_le16(s));
                    timg_store_gray(d, (v == trns_byte) ? bg : v, out_bpp);
                }
            }
        }
    }
}

static void timg_emit(const toks_img_ctx *ctx, const toks_img_raw *raw, const uint8_t *src,
                      uint32_t w, uint32_t h, int same, uint8_t *out, uint64_t stride,
                      uint32_t out_bpp, uint32_t y_offset)
{
    timg_emit_luts luts;
    if (!(raw->mode == TOKS_IMG_MODE_RGB && out_bpp == 3u)) { timg_emit_luts_init(ctx, raw, same, &luts); }
    timg_emit_rows(ctx, raw, &luts, src, w, h, same, out, stride, out_bpp, y_offset);
}

/* ---- PyTorch antialiased float32 bicubic resizer (TORCH_F32_BICUBIC_AA) ------------------------------ */

static inline uint8_t timg_f32_to_u8_rne(float v)
{
    if (!(v > 0.0f)) { return 0u; }
    if (v >= 255.0f) { return 255u; }
    return (uint8_t)(int32_t)nearbyintf(v);
}

static inline float timg_norm_one_f32(float v, int do_rescale, int use_div_255, float rf_f,
                                      int do_normalize, float mean, float std)
{
    if (do_rescale) { v = use_div_255 ? (v / 255.0f) : (v * rf_f); }
    if (do_normalize) { v = (v - mean) / std; }
    return v;
}

typedef struct timg_fco {
    int32_t *bounds;
    float   *kk;
    int32_t  ksize;
    uint32_t insize;
    uint32_t outsize;
} timg_fco;

static void timg_fco_free(timg_fco *co)
{
    free(co->bounds); free(co->kk); memset(co, 0, sizeof(*co));
}

static int64_t timg_torch_co_build(uint32_t insize, uint32_t outsize, timg_fco *co)
{
    memset(co, 0, sizeof(*co));
    co->insize = insize; co->outsize = outsize;

    const float scale = (float)insize / (float)outsize;
    const float support = (scale >= 1.0f) ? (2.0f * scale) : 2.0f;
    const float invscale = (scale >= 1.0f) ? (1.0f / scale) : 1.0f;
    const double ceil_sup = ceil((double)support);
    if (!(ceil_sup >= 0.0) || ceil_sup > (double)0x3fffffffll) { return TOKS_IMG_E_LIMIT; }

    const int32_t max_interp = (int32_t)((int64_t)ceil_sup * 2ll + 1ll);
    uint64_t total_elems = 0ull;
    if (max_interp <= 0 || !timg_mul_u64((uint64_t)outsize, (uint64_t)(uint32_t)max_interp, &total_elems) ||
        total_elems > (uint64_t)SIZE_MAX / sizeof(float) ||
        (uint64_t)outsize > (uint64_t)SIZE_MAX / (2ull * sizeof(int32_t))) {
        return TOKS_IMG_E_LIMIT;
    }
    co->ksize = max_interp;

    float *kk = (float *)malloc((size_t)total_elems * sizeof(float));
    int32_t *bounds = (kk != NULL) ? (int32_t *)malloc((size_t)outsize * 2u * sizeof(int32_t)) : NULL;
    if (kk == NULL || bounds == NULL) { free(kk); free(bounds); return TOKS_IMG_E_NOMEM; }

    const double scale_d = (double)scale, invscale_d = (double)invscale;
    for (uint32_t i = 0u; i < outsize; i++) {
        float center = (float)(((double)i + 0.5) * scale_d);
        int64_t xmin64 = (int64_t)((double)(center - support) + 0.5);
        int64_t xend64 = (int64_t)((double)(center + support) + 0.5);
        if (xmin64 < 0) { xmin64 = 0; }
        if (xend64 > (int64_t)insize) { xend64 = (int64_t)insize; }
        int64_t xsize64 = xend64 - xmin64;
        if (xsize64 < 0) { xsize64 = 0; }
        if (xsize64 > (int64_t)max_interp) { xsize64 = (int64_t)max_interp; }
        int32_t xmin = (int32_t)xmin64, xsize = (int32_t)xsize64;
        bounds[(size_t)i * 2u + 0u] = xmin; bounds[(size_t)i * 2u + 1u] = xsize;

        float *wrow = kk + (size_t)i * (size_t)(uint32_t)max_interp, total = 0.0f;
        for (int32_t j = 0; j < xsize; j++) {
            float x = fabsf((float)(((double)((float)(xmin + j) - center) + 0.5) * invscale_d));
            float w = 0.0f;
            if (x < 1.0f) { w = fmaf(x, x * fmaf(x, 1.5f, -2.5f), 1.0f); }
            else if (x < 2.0f) { w = fmaf(x, fmaf(x, fmaf(x, -0.5f, 2.5f), -4.0f), 2.0f); }
            wrow[j] = w; total += w;
        }
        if (total != 0.0f) { for (int32_t j = 0; j < xsize; j++) { wrow[j] /= total; } }
        for (int32_t j = xsize; j < max_interp; j++) { wrow[j] = 0.0f; }
    }
    co->bounds = bounds; co->kk = kk;
    return 0;
}

static void timg_hf32_scalar(const uint8_t *src_rgbx, float *dst, uint32_t nrows, const timg_fco *co)
{
    const size_t in_pitch = (size_t)co->insize * 4u, out_pitch = (size_t)co->outsize * 4u;
    const size_t ksize = (size_t)(uint32_t)co->ksize;
    for (uint32_t yy = 0u; yy < nrows; yy++) {
        const uint8_t *srow = src_rgbx + (size_t)yy * in_pitch;
        float *drow = dst + (size_t)yy * out_pitch;
        for (uint32_t xx = 0u; xx < co->outsize; xx++) {
            const uint8_t *s = srow + (size_t)(uint32_t)co->bounds[(size_t)xx * 2u] * 4u;
            int32_t count = co->bounds[(size_t)xx * 2u + 1u];
            const float *k = co->kk + (size_t)xx * ksize;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int32_t t = 0; t < count; t++, s += 4) {
                float kv = k[t];
                r = r + (float)s[0] * kv; g = g + (float)s[1] * kv; b = b + (float)s[2] * kv;
            }
            drow[(size_t)xx * 4u + 0u] = r; drow[(size_t)xx * 4u + 1u] = g;
            drow[(size_t)xx * 4u + 2u] = b; drow[(size_t)xx * 4u + 3u] = 0.0f;
        }
    }
}

#if defined(TIMG_ARCH_ARM64)

static inline float32x4_t timg_neon_u8x4_to_f32(const uint8_t *p)
{
    uint32_t u;
    memcpy(&u, p, 4u);
    return vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u))))));
}

static inline uint16x4_t timg_neon_f32_to_bf16_rne(float32x4_t f)
{
    uint32x4_t bits = vreinterpretq_u32_f32(f);
    uint32x4_t is_nan = vcgtq_u32(vandq_u32(bits, vdupq_n_u32(0x7FFFFFFFu)), vdupq_n_u32(0x7F800000u));
    uint32x4_t sh = vshrq_n_u32(bits, 16);
    uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x00007FFFu), vandq_u32(sh, vdupq_n_u32(1u)));
    return vmovn_u32(vbslq_u32(is_nan, vorrq_u32(sh, vdupq_n_u32(0x0040u)), vshrq_n_u32(vaddq_u32(bits, bias), 16)));
}

#define TIMG_NEON_HF32_4TAPS(ACC, P, KV)                                                           \
    do {                                                                                           \
        uint16x8_t _lo = vmovl_u8(vget_low_u8(P)), _hi = vmovl_high_u8(P);                         \
        (ACC) = vaddq_f32((ACC), vmulq_laneq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(_lo))), (KV), 0)); \
        (ACC) = vaddq_f32((ACC), vmulq_laneq_f32(vcvtq_f32_u32(vmovl_high_u16(_lo)), (KV), 1));    \
        (ACC) = vaddq_f32((ACC), vmulq_laneq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(_hi))), (KV), 2)); \
        (ACC) = vaddq_f32((ACC), vmulq_laneq_f32(vcvtq_f32_u32(vmovl_high_u16(_hi)), (KV), 3));    \
    } while (0)

static void timg_hf32_neon(const uint8_t *src_rgbx, float *dst, uint32_t nrows, const timg_fco *co)
{
    const size_t in_pitch = (size_t)co->insize * 4u, out_pitch = (size_t)co->outsize * 4u;
    const size_t ksize = (size_t)(uint32_t)co->ksize;
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    uint32_t yy = 0u;
    for (; yy + 1u < nrows; yy += 2u) {
        const uint8_t *sr0 = src_rgbx + (size_t)yy * in_pitch, *sr1 = sr0 + in_pitch;
        float *dr0 = dst + (size_t)yy * out_pitch, *dr1 = dr0 + out_pitch;
        for (uint32_t xx = 0u; xx < co->outsize; xx++) {
            size_t xoff = (size_t)(uint32_t)co->bounds[(size_t)xx * 2u] * 4u;
            int32_t count = co->bounds[(size_t)xx * 2u + 1u], t = 0;
            const float *k = co->kk + (size_t)xx * ksize;
            float32x4_t a0 = vzero, a1 = vzero;
            for (; t + 4 <= count; t += 4) {
                float32x4_t kv = vld1q_f32(k + t);
                size_t toff = xoff + (size_t)(uint32_t)t * 4u;
                TIMG_NEON_HF32_4TAPS(a0, vld1q_u8(sr0 + toff), kv);
                TIMG_NEON_HF32_4TAPS(a1, vld1q_u8(sr1 + toff), kv);
            }
            for (; t < count; t++) {
                float32x4_t kv = vdupq_n_f32(k[t]);
                size_t toff = xoff + (size_t)(uint32_t)t * 4u;
                a0 = vaddq_f32(a0, vmulq_f32(timg_neon_u8x4_to_f32(sr0 + toff), kv));
                a1 = vaddq_f32(a1, vmulq_f32(timg_neon_u8x4_to_f32(sr1 + toff), kv));
            }
            vst1q_f32(dr0 + (size_t)xx * 4u, vsetq_lane_f32(0.0f, a0, 3));
            vst1q_f32(dr1 + (size_t)xx * 4u, vsetq_lane_f32(0.0f, a1, 3));
        }
    }
    for (; yy < nrows; yy++) {
        const uint8_t *srow = src_rgbx + (size_t)yy * in_pitch;
        float *drow = dst + (size_t)yy * out_pitch;
        for (uint32_t xx = 0u; xx < co->outsize; xx++) {
            const uint8_t *s = srow + (size_t)(uint32_t)co->bounds[(size_t)xx * 2u] * 4u;
            int32_t count = co->bounds[(size_t)xx * 2u + 1u], t = 0;
            const float *k = co->kk + (size_t)xx * ksize;
            float32x4_t a0 = vzero;
            for (; t + 4 <= count; t += 4) { TIMG_NEON_HF32_4TAPS(a0, vld1q_u8(s + (size_t)(uint32_t)t * 4u), vld1q_f32(k + t)); }
            for (; t < count; t++) { a0 = vaddq_f32(a0, vmulq_f32(timg_neon_u8x4_to_f32(s + (size_t)(uint32_t)t * 4u), vdupq_n_f32(k[t]))); }
            vst1q_f32(drow + (size_t)xx * 4u, vsetq_lane_f32(0.0f, a0, 3));
        }
    }
}

#undef TIMG_NEON_HF32_4TAPS

static size_t timg_vf32_row_neon(const float * const *rows, int32_t count, const float *k,
                                 float *drow, size_t nfloats)
{
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    size_t x = 0u;
    for (; x + 16u <= nfloats; x += 16u) {
        float32x4_t a0 = vzero, a1 = vzero, a2 = vzero, a3 = vzero;
        for (int32_t t = 0; t < count; t++) {
            const float *r = rows[t] + x;
            float32x4_t vk = vdupq_n_f32(k[t]);
            a0 = vaddq_f32(a0, vmulq_f32(vld1q_f32(r + 0),  vk));
            a1 = vaddq_f32(a1, vmulq_f32(vld1q_f32(r + 4),  vk));
            a2 = vaddq_f32(a2, vmulq_f32(vld1q_f32(r + 8),  vk));
            a3 = vaddq_f32(a3, vmulq_f32(vld1q_f32(r + 12), vk));
        }
        vst1q_f32(drow + x + 0, a0); vst1q_f32(drow + x + 4, a1);
        vst1q_f32(drow + x + 8, a2); vst1q_f32(drow + x + 12, a3);
    }
    for (; x + 4u <= nfloats; x += 4u) {
        float32x4_t a0 = vzero;
        for (int32_t t = 0; t < count; t++) { a0 = vaddq_f32(a0, vmulq_f32(vld1q_f32(rows[t] + x), vdupq_n_f32(k[t]))); }
        vst1q_f32(drow + x, a0);
    }
    return x;
}

static inline uint32_t timg_emit_f32_norm_chw_neon(const toks_img_ctx *ctx, const float *s, uint32_t w,
                                                   int is_bf16, float *fr, float *fg, float *fb,
                                                   uint16_t *br, uint16_t *bg, uint16_t *bb)
{
    const int do_rescale = (ctx->do_rescale != 0u), do_normalize = (ctx->do_normalize != 0u);
    const int use_div_255 = do_rescale && (ctx->rescale_factor == 1.0 / 255.0);
    const float32x4_t v255 = vdupq_n_f32(255.0f), vrf = vdupq_n_f32((float)ctx->rescale_factor);
    const float32x4_t vm0 = vdupq_n_f32(ctx->mean_f[0]), vs0 = vdupq_n_f32(ctx->std_f[0]);
    const float32x4_t vm1 = vdupq_n_f32(ctx->mean_f[1]), vs1 = vdupq_n_f32(ctx->std_f[1]);
    const float32x4_t vm2 = vdupq_n_f32(ctx->mean_f[2]), vs2 = vdupq_n_f32(ctx->std_f[2]);
    uint32_t x = 0u;
    for (; x + 4u <= w; x += 4u, s += 16) {
        float32x4x4_t p = vld4q_f32(s);
        float32x4_t r = p.val[0], g = p.val[1], b = p.val[2];
        if (do_rescale) {
            if (use_div_255) { r = vdivq_f32(r, v255); g = vdivq_f32(g, v255); b = vdivq_f32(b, v255); }
            else { r = vmulq_f32(r, vrf); g = vmulq_f32(g, vrf); b = vmulq_f32(b, vrf); }
        }
        if (do_normalize) {
            r = vdivq_f32(vsubq_f32(r, vm0), vs0); g = vdivq_f32(vsubq_f32(g, vm1), vs1);
            b = vdivq_f32(vsubq_f32(b, vm2), vs2);
        }
        if (is_bf16) {
            vst1_u16(br + x, timg_neon_f32_to_bf16_rne(r));
            vst1_u16(bg + x, timg_neon_f32_to_bf16_rne(g));
            vst1_u16(bb + x, timg_neon_f32_to_bf16_rne(b));
        } else {
            vst1q_f32(fr + x, r); vst1q_f32(fg + x, g); vst1q_f32(fb + x, b);
        }
    }
    return x;
}

#endif /* TIMG_ARCH_ARM64 */

#if defined(TIMG_ARCH_X86_64)

static TIMG_TARGET_AVX2 inline __m128i timg_avx2_f32x8_to_bf16_rne(__m256 f)
{
    __m256i bits = _mm256_castps_si256(f);
    __m256i is_nan = _mm256_cmpgt_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x7FFFFFFF)), _mm256_set1_epi32(0x7F800000));
    __m256i sh = _mm256_srli_epi32(bits, 16);
    __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x00007FFF), _mm256_and_si256(sh, _mm256_set1_epi32(1)));
    __m256i res32 = _mm256_blendv_epi8(_mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16),
                                       _mm256_or_si256(sh, _mm256_set1_epi32(0x0040)), is_nan);
    return _mm_packus_epi32(_mm256_castsi256_si128(res32), _mm256_extracti128_si256(res32, 1));
}

static TIMG_TARGET_AVX2 void timg_hf32_avx2(const uint8_t *src_rgbx, float *dst,
                                            uint32_t nrows, const timg_fco *co)
{
    const size_t in_pitch = (size_t)co->insize * 4u, out_pitch = (size_t)co->outsize * 4u;
    const size_t ksize = (size_t)(uint32_t)co->ksize;
    const __m256 vzero = _mm256_setzero_ps();
    const __m128 mask_rgb = _mm_castsi128_ps(_mm_setr_epi32(-1, -1, -1, 0));

    uint32_t yy = 0u;
    for (; yy + 1u < nrows; yy += 2u) {
        const uint8_t *sr0 = src_rgbx + (size_t)yy * in_pitch, *sr1 = sr0 + in_pitch;
        float *dr0 = dst + (size_t)yy * out_pitch, *dr1 = dr0 + out_pitch;
        for (uint32_t xx = 0u; xx < co->outsize; xx++) {
            size_t xoff = (size_t)(uint32_t)co->bounds[(size_t)xx * 2u] * 4u;
            int32_t count = co->bounds[(size_t)xx * 2u + 1u], t = 0;
            const float *k = co->kk + (size_t)xx * ksize;
            __m256 acc = vzero;
            for (; t + 4 <= count; t += 4) {
                size_t toff = xoff + (size_t)(uint32_t)t * 4u;
                __m128i p0 = _mm_loadu_si128((const __m128i *)(const void *)(sr0 + toff));
                __m128i p1 = _mm_loadu_si128((const __m128i *)(const void *)(sr1 + toff));
                __m128i u01 = _mm_unpacklo_epi32(p0, p1), u23 = _mm_unpackhi_epi32(p0, p1);
                acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(u01)), _mm256_broadcast_ss(k + t + 0)));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(u01, 8))), _mm256_broadcast_ss(k + t + 1)));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(u23)), _mm256_broadcast_ss(k + t + 2)));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(u23, 8))), _mm256_broadcast_ss(k + t + 3)));
            }
            for (; t < count; t++) {
                uint32_t px0, px1;
                size_t toff = xoff + (size_t)(uint32_t)t * 4u;
                memcpy(&px0, sr0 + toff, 4u); memcpy(&px1, sr1 + toff, 4u);
                acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, (int)px1, (int)px0))),
                                                       _mm256_broadcast_ss(k + t)));
            }
            _mm_storeu_ps(dr0 + (size_t)xx * 4u, _mm_and_ps(_mm256_castps256_ps128(acc), mask_rgb));
            _mm_storeu_ps(dr1 + (size_t)xx * 4u, _mm_and_ps(_mm256_extractf128_ps(acc, 1), mask_rgb));
        }
    }
    for (; yy < nrows; yy++) {
        const uint8_t *srow = src_rgbx + (size_t)yy * in_pitch;
        float *drow = dst + (size_t)yy * out_pitch;
        for (uint32_t xx = 0u; xx < co->outsize; xx++) {
            const uint8_t *s = srow + (size_t)(uint32_t)co->bounds[(size_t)xx * 2u] * 4u;
            int32_t count = co->bounds[(size_t)xx * 2u + 1u], t = 0;
            const float *k = co->kk + (size_t)xx * ksize;
            __m128 acc = _mm_setzero_ps();
            for (; t + 4 <= count; t += 4) {
                __m128i p0 = _mm_loadu_si128((const __m128i *)(const void *)(s + (size_t)(uint32_t)t * 4u));
                acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(p0)), _mm_set1_ps(k[t + 0])));
                acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(p0, 4))), _mm_set1_ps(k[t + 1])));
                acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(p0, 8))), _mm_set1_ps(k[t + 2])));
                acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(p0, 12))), _mm_set1_ps(k[t + 3])));
            }
            for (; t < count; t++) {
                acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(timg_avx2_u8x4_to_epi32(s + (size_t)(uint32_t)t * 4u)), _mm_set1_ps(k[t])));
            }
            _mm_storeu_ps(drow + (size_t)xx * 4u, _mm_and_ps(acc, mask_rgb));
        }
    }
}

static TIMG_TARGET_AVX2 size_t timg_vf32_row_avx2(const float * const *rows, int32_t count,
                                                  const float *k, float *drow, size_t nfloats)
{
    const __m256 vzero = _mm256_setzero_ps();
    size_t x = 0u;
    for (; x + 32u <= nfloats; x += 32u) {
        __m256 a0 = vzero, a1 = vzero, a2 = vzero, a3 = vzero;
        for (int32_t t = 0; t < count; t++) {
            const float *r = rows[t] + x;
            __m256 vk = _mm256_broadcast_ss(k + t);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_loadu_ps(r + 0),  vk));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_loadu_ps(r + 8),  vk));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(_mm256_loadu_ps(r + 16), vk));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(_mm256_loadu_ps(r + 24), vk));
        }
        _mm256_storeu_ps(drow + x + 0, a0); _mm256_storeu_ps(drow + x + 8, a1);
        _mm256_storeu_ps(drow + x + 16, a2); _mm256_storeu_ps(drow + x + 24, a3);
    }
    for (; x + 8u <= nfloats; x += 8u) {
        __m256 a0 = vzero;
        for (int32_t t = 0; t < count; t++) { a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_loadu_ps(rows[t] + x), _mm256_broadcast_ss(k + t))); }
        _mm256_storeu_ps(drow + x, a0);
    }
    return x;
}

static TIMG_TARGET_AVX2 inline uint32_t timg_emit_f32_norm_chw_avx2(const toks_img_ctx *ctx, const float *s,
                                                                    uint32_t w, int is_bf16,
                                                                    float *fr, float *fg, float *fb,
                                                                    uint16_t *br, uint16_t *bg, uint16_t *bb)
{
    const int do_rescale = (ctx->do_rescale != 0u), do_normalize = (ctx->do_normalize != 0u);
    const int use_div_255 = do_rescale && (ctx->rescale_factor == 1.0 / 255.0);
    const __m256 v255 = _mm256_set1_ps(255.0f), vrf = _mm256_set1_ps((float)ctx->rescale_factor);
    const __m256 vm0 = _mm256_set1_ps(ctx->mean_f[0]), vs0 = _mm256_set1_ps(ctx->std_f[0]);
    const __m256 vm1 = _mm256_set1_ps(ctx->mean_f[1]), vs1 = _mm256_set1_ps(ctx->std_f[1]);
    const __m256 vm2 = _mm256_set1_ps(ctx->mean_f[2]), vs2 = _mm256_set1_ps(ctx->std_f[2]);
    /* Division by one half is exact doubling for the resized samples. */
    const int half_std = ctx->std_f[0] == 0.5f && ctx->std_f[1] == 0.5f && ctx->std_f[2] == 0.5f;
    uint32_t x = 0u;
    for (; x + 8u <= w; x += 8u, s += 32) {
        __m128 t0 = _mm_unpacklo_ps(_mm_loadu_ps(s + 0), _mm_loadu_ps(s + 4));
        __m128 t1 = _mm_unpacklo_ps(_mm_loadu_ps(s + 8), _mm_loadu_ps(s + 12));
        __m128 t2 = _mm_unpackhi_ps(_mm_loadu_ps(s + 0), _mm_loadu_ps(s + 4));
        __m128 t3 = _mm_unpackhi_ps(_mm_loadu_ps(s + 8), _mm_loadu_ps(s + 12));
        __m128 u0 = _mm_unpacklo_ps(_mm_loadu_ps(s + 16), _mm_loadu_ps(s + 20));
        __m128 u1 = _mm_unpacklo_ps(_mm_loadu_ps(s + 24), _mm_loadu_ps(s + 28));
        __m128 u2 = _mm_unpackhi_ps(_mm_loadu_ps(s + 16), _mm_loadu_ps(s + 20));
        __m128 u3 = _mm_unpackhi_ps(_mm_loadu_ps(s + 24), _mm_loadu_ps(s + 28));
        __m256 r = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_movelh_ps(t0, t1)), _mm_movelh_ps(u0, u1), 1);
        __m256 g = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_movehl_ps(t1, t0)), _mm_movehl_ps(u1, u0), 1);
        __m256 b = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_movelh_ps(t2, t3)), _mm_movelh_ps(u2, u3), 1);
        if (do_rescale) {
            if (use_div_255) { r = _mm256_div_ps(r, v255); g = _mm256_div_ps(g, v255); b = _mm256_div_ps(b, v255); }
            else { r = _mm256_mul_ps(r, vrf); g = _mm256_mul_ps(g, vrf); b = _mm256_mul_ps(b, vrf); }
        }
        if (do_normalize) {
            r = _mm256_sub_ps(r, vm0); g = _mm256_sub_ps(g, vm1); b = _mm256_sub_ps(b, vm2);
            if (half_std) {
                r = _mm256_add_ps(r, r); g = _mm256_add_ps(g, g); b = _mm256_add_ps(b, b);
            } else {
                r = _mm256_div_ps(r, vs0); g = _mm256_div_ps(g, vs1); b = _mm256_div_ps(b, vs2);
            }
        }
        if (is_bf16) {
            _mm_storeu_si128((__m128i *)(void *)(br + x), timg_avx2_f32x8_to_bf16_rne(r));
            _mm_storeu_si128((__m128i *)(void *)(bg + x), timg_avx2_f32x8_to_bf16_rne(g));
            _mm_storeu_si128((__m128i *)(void *)(bb + x), timg_avx2_f32x8_to_bf16_rne(b));
        } else {
            _mm256_storeu_ps(fr + x, r); _mm256_storeu_ps(fg + x, g); _mm256_storeu_ps(fb + x, b);
        }
    }
    return x;
}

#endif /* TIMG_ARCH_X86_64 */

static void timg_hf32(const toks_img_ctx *ctx, const uint8_t *src_rgbx, float *dst,
                      uint32_t nrows, const timg_fco *co)
{
#if defined(TIMG_ARCH_ARM64)
    if (timg_use_neon(ctx)) { timg_hf32_neon(src_rgbx, dst, nrows, co); return; }
#elif defined(TIMG_ARCH_X86_64)
    if (timg_use_avx2(ctx)) { timg_hf32_avx2(src_rgbx, dst, nrows, co); return; }
#else
    (void)ctx;
#endif
    timg_hf32_scalar(src_rgbx, dst, nrows, co);
}

static void timg_vf32_row(const toks_img_ctx *ctx, const float * const *rows, int32_t count,
                          const float *k, float *drow, size_t nfloats)
{
    size_t x = 0u;
#if defined(TIMG_ARCH_ARM64)
    if (timg_use_neon(ctx)) { x = timg_vf32_row_neon(rows, count, k, drow, nfloats); }
#elif defined(TIMG_ARCH_X86_64)
    if (timg_use_avx2(ctx)) { x = timg_vf32_row_avx2(rows, count, k, drow, nfloats); }
#else
    (void)ctx;
#endif
    for (; x < nfloats; x++) {
        float acc = 0.0f;
        for (int32_t t = 0; t < count; t++) { acc = acc + rows[t][x] * k[t]; }
        drow[x] = acc;
    }
}

static void timg_torch_prep_rgbx_row(const toks_img_ctx *ctx, const toks_img_raw *raw,
                                     uint32_t sy, uint8_t *dst_rgbx)
{
    const uint32_t w = raw->w;
    if (raw->mode == TOKS_IMG_MODE_RGB) {
        timg_expand_row_rgb(ctx, raw->pix + (size_t)sy * (size_t)w * 3u, dst_rgbx, w);
    } else {
        const size_t sp = (size_t)w * (size_t)timg_mode_bpp(raw->mode);
        timg_emit(ctx, raw, raw->pix + (size_t)sy * sp, w, 1u, 1, dst_rgbx, (uint64_t)w * 4ull, 4u, sy);
    }
}

#define TIMG_SINK_RGB8     0
#define TIMG_SINK_CHW_F32  1
#define TIMG_SINK_CHW_BF16 2

static void timg_torch_sink_row(const toks_img_ctx *ctx, const float *frow, uint32_t yy,
                                uint32_t nw, uint32_t nh, int sink_kind,
                                uint8_t *out_rgb, uint64_t stride, float *out_f32, uint16_t *out_bf16)
{
    if (sink_kind == TIMG_SINK_RGB8) {
        uint8_t *d = out_rgb + (size_t)yy * (size_t)stride;
        for (uint32_t x = 0u; x < nw; x++, frow += 4, d += 3) {
            d[0] = timg_f32_to_u8_rne(frow[0]); d[1] = timg_f32_to_u8_rne(frow[1]); d[2] = timg_f32_to_u8_rne(frow[2]);
        }
        return;
    }
    const size_t plane = (size_t)nw * (size_t)nh, roff = (size_t)yy * (size_t)nw;
    const int is_bf16 = (sink_kind == TIMG_SINK_CHW_BF16);
    float *fr = is_bf16 ? NULL : (out_f32 + roff), *fg = is_bf16 ? NULL : (out_f32 + plane + roff);
    float *fb = is_bf16 ? NULL : (out_f32 + plane * 2u + roff);
    uint16_t *br = is_bf16 ? (out_bf16 + roff) : NULL, *bg = is_bf16 ? (out_bf16 + plane + roff) : NULL;
    uint16_t *bb = is_bf16 ? (out_bf16 + plane * 2u + roff) : NULL;
    uint32_t x = 0u;
#if defined(TIMG_ARCH_ARM64)
    if (timg_use_neon(ctx)) {
        x = is_bf16 ? timg_emit_f32_norm_chw_neon(ctx, frow, nw, 1, NULL, NULL, NULL, br, bg, bb)
                    : timg_emit_f32_norm_chw_neon(ctx, frow, nw, 0, fr, fg, fb, NULL, NULL, NULL);
    }
#elif defined(TIMG_ARCH_X86_64)
    if (timg_use_avx2(ctx)) {
        x = is_bf16 ? timg_emit_f32_norm_chw_avx2(ctx, frow, nw, 1, NULL, NULL, NULL, br, bg, bb)
                    : timg_emit_f32_norm_chw_avx2(ctx, frow, nw, 0, fr, fg, fb, NULL, NULL, NULL);
    }
#endif
    const int do_rescale = (ctx->do_rescale != 0u), do_normalize = (ctx->do_normalize != 0u);
    const int use_div_255 = do_rescale && (ctx->rescale_factor == 1.0 / 255.0);
    const float rf_f = (float)ctx->rescale_factor;
    for (frow += (size_t)x * 4u; x < nw; x++, frow += 4) {
        float r = timg_norm_one_f32(frow[0], do_rescale, use_div_255, rf_f, do_normalize, ctx->mean_f[0], ctx->std_f[0]);
        float g = timg_norm_one_f32(frow[1], do_rescale, use_div_255, rf_f, do_normalize, ctx->mean_f[1], ctx->std_f[1]);
        float b = timg_norm_one_f32(frow[2], do_rescale, use_div_255, rf_f, do_normalize, ctx->mean_f[2], ctx->std_f[2]);
        if (is_bf16) { br[x] = timg_f32_to_bf16_rne(r); bg[x] = timg_f32_to_bf16_rne(g); bb[x] = timg_f32_to_bf16_rne(b); }
        else { fr[x] = r; fg[x] = g; fb[x] = b; }
    }
}

/* Keep opaque grayscale in a single plane through the separable filter.
 * RGB normalization can still differ by output channel. */
static void timg_torch_gray_hrow(const uint8_t *src, float *dst, const timg_fco *co)
{
    for (uint32_t x = 0; x < co->outsize; x++) {
        int32_t begin = co->bounds[2u*x], count = co->bounds[2u*x + 1u];
        const float *weights = co->kk + (size_t)x * (size_t)co->ksize;
        float value = 0.0f;
        for (int32_t i = 0; i < count; i++)
            value += src[begin + i] * weights[i];
        dst[x] = value;
    }
}

#if defined(TIMG_ARCH_X86_64)
static TIMG_TARGET_AVX2 size_t timg_gray_norm_avx2(const toks_img_ctx *ctx, unsigned c,
                                                   const float *src, size_t width,
                                                   float *f32, uint16_t *bf16)
{
    const __m256 rf = _mm256_set1_ps((float)ctx->rescale_factor);
    const __m256 mean = _mm256_set1_ps(ctx->mean_f[c]), std = _mm256_set1_ps(ctx->std_f[c]);
    size_t x = 0;
    for (; x + 8 <= width; x += 8) {
        __m256 v = _mm256_loadu_ps(src + x);
        if (ctx->do_rescale)
            v = ctx->rescale_factor == 1.0 / 255.0 ? _mm256_div_ps(v, _mm256_set1_ps(255.0f)) : _mm256_mul_ps(v, rf);
        if (ctx->do_normalize)
            v = _mm256_div_ps(_mm256_sub_ps(v, mean), std);
        if (f32) _mm256_storeu_ps(f32 + x, v);
        else _mm_storeu_si128((__m128i *)(void *)(bf16 + x), timg_avx2_f32x8_to_bf16_rne(v));
    }
    return x;
}
#endif

static void timg_torch_gray_chw(const toks_img_ctx *ctx, const float *src, size_t width,
                                size_t plane, size_t offset, float *f32, uint16_t *bf16)
{
    int scale = ctx->do_rescale != 0u, norm = ctx->do_normalize != 0u;
    int div255 = scale && ctx->rescale_factor == 1.0 / 255.0;
    for (unsigned c = 0; c < 3; c++) {
        size_t start = c * plane + offset;
        if (c && (!norm || (memcmp(ctx->mean_f + c, ctx->mean_f, sizeof(float)) == 0 &&
                            memcmp(ctx->std_f + c, ctx->std_f, sizeof(float)) == 0))) {
            if (f32) memcpy(f32 + start, f32 + offset, width * sizeof(float));
            else memcpy(bf16 + start, bf16 + offset, width * sizeof(uint16_t));
            continue;
        }
        size_t x = 0;
#if defined(TIMG_ARCH_X86_64)
        if (timg_use_avx2(ctx))
            x = timg_gray_norm_avx2(ctx, c, src, width, f32 ? f32 + start : NULL, bf16 ? bf16 + start : NULL);
#endif
        for (; x < width; x++) {
            float v = timg_norm_one_f32(src[x], scale, div255, (float)ctx->rescale_factor,
                                        norm, ctx->mean_f[c], ctx->std_f[c]);
            if (f32) f32[start + x] = v;
            else bf16[start + x] = timg_f32_to_bf16_rne(v);
        }
    }
}

static int64_t timg_torch_resize_stream(const toks_img_ctx *ctx, const toks_img_raw *raw,
                                        uint32_t nw, uint32_t nh, int sink_kind,
                                        uint8_t *out_rgb, uint64_t stride, float *out_f32, uint16_t *out_bf16)
{
    const uint32_t w = raw->w, h = raw->h;
    const int need_h = (w != nw), need_v = (h != nh);

    if (!need_h && !need_v) {
        if (sink_kind == TIMG_SINK_RGB8) { timg_emit(ctx, raw, raw->pix, nw, nh, 1, out_rgb, stride, 3u, 0u); return 0; }
        const int do_rescale = (ctx->do_rescale != 0u), do_normalize = (ctx->do_normalize != 0u);
        const int use_div_255 = do_rescale && (ctx->rescale_factor == 1.0 / 255.0);
        const float rf_f = (float)ctx->rescale_factor;
        float lut_f[3][256];
        uint16_t lut_b[3][256];
        for (uint32_t c = 0u; c < 3u; c++) {
            for (uint32_t px = 0u; px < 256u; px++) {
                lut_f[c][px] = timg_norm_one_f32((float)px, do_rescale, use_div_255, rf_f, do_normalize, ctx->mean_f[c], ctx->std_f[c]);
                lut_b[c][px] = timg_f32_to_bf16_rne(lut_f[c][px]);
            }
        }
        uint8_t *scratch = NULL;
        if (raw->mode != TOKS_IMG_MODE_RGB) {
            int64_t rc = timg_alloc_buf((uint64_t)w * 3ull, &scratch);
            if (rc != 0) { return rc; }
        }
        const size_t plane = (size_t)nw * (size_t)nh, sp = (size_t)w * (size_t)timg_mode_bpp(raw->mode);
        for (uint32_t yy = 0u; yy < nh; yy++) {
            const uint8_t *s = raw->pix + (size_t)yy * sp;
            if (raw->mode != TOKS_IMG_MODE_RGB) { timg_emit(ctx, raw, s, w, 1u, 1, scratch, (uint64_t)w * 3ull, 3u, yy); s = scratch; }
            const size_t roff = (size_t)yy * (size_t)nw;
            if (sink_kind == TIMG_SINK_CHW_F32) {
                for (uint32_t x = 0u; x < nw; x++, s += 3) {
                    out_f32[roff + x] = lut_f[0][s[0]]; out_f32[plane + roff + x] = lut_f[1][s[1]];
                    out_f32[plane * 2u + roff + x] = lut_f[2][s[2]];
                }
            } else {
                for (uint32_t x = 0u; x < nw; x++, s += 3) {
                    out_bf16[roff + x] = lut_b[0][s[0]]; out_bf16[plane + roff + x] = lut_b[1][s[1]];
                    out_bf16[plane * 2u + roff + x] = lut_b[2][s[2]];
                }
            }
        }
        free(scratch);
        return 0;
    }

    timg_fco co_h = {0}, co_v = {0};
    uint8_t *prep_rgbx = NULL, *ring_raw = NULL, *out_row_raw = NULL;
    const float **row_ptrs = NULL;
    int64_t rc = 0;
    const int gray = need_v && raw->mode == TOKS_IMG_MODE_L && !raw->has_trns && sink_kind != TIMG_SINK_RGB8;
    const size_t in_rgbx_bytes = (size_t)w * 4u, out_row_floats = (size_t)nw * (gray ? 1u : 4u);

    if (need_h && (rc = timg_torch_co_build(w, nw, &co_h)) != 0) { goto cleanup; }

    if (!need_v) {
        uint64_t pb = 0ull, fb = 0ull;
        if (!timg_mul_u64((uint64_t)in_rgbx_bytes, 2ull, &pb) ||
            !timg_mul_u64((uint64_t)out_row_floats * 2ull, sizeof(float), &fb)) { rc = TOKS_IMG_E_LIMIT; goto cleanup; }
        if ((rc = timg_alloc_buf(pb, &prep_rgbx)) != 0 || (rc = timg_alloc_buf(fb, &out_row_raw)) != 0) { goto cleanup; }
        float *out_row = (float *)(void *)out_row_raw;
        for (uint32_t yy = 0u; yy < nh; ) {
            uint32_t batch = (yy + 1u < nh) ? 2u : 1u;
            for (uint32_t bi = 0u; bi < batch; bi++) {
                timg_torch_prep_rgbx_row(ctx, raw, yy + bi, prep_rgbx + (size_t)bi * in_rgbx_bytes);
            }
            timg_hf32(ctx, prep_rgbx, out_row, batch, &co_h);
            for (uint32_t bi = 0u; bi < batch; bi++) {
                timg_torch_sink_row(ctx, out_row + (size_t)bi * out_row_floats, yy + bi,
                                    nw, nh, sink_kind, out_rgb, stride, out_f32, out_bf16);
            }
            yy += batch;
        }
        goto cleanup;
    }

    if ((rc = timg_torch_co_build(h, nh, &co_v)) != 0) { goto cleanup; }
    int32_t ybox_last = 0;
    for (uint32_t yy = 0u; yy < nh; yy++) {
        int32_t ym = co_v.bounds[(size_t)yy * 2u], cnt = co_v.bounds[(size_t)yy * 2u + 1u];
        if (ym < 0 || cnt < 0 || ym > (int32_t)h - cnt) { rc = TOKS_IMG_E_LIMIT; goto cleanup; }
        if (ym + cnt > ybox_last) { ybox_last = ym + cnt; }
    }

    const size_t ksize_v = (size_t)(uint32_t)co_v.ksize, ring_cap = ksize_v + 4u;
    uint64_t rf = 0ull, rb = 0ull, ob = 0ull, pb = 0ull;
    if (!timg_mul_u64((uint64_t)ring_cap, (uint64_t)out_row_floats, &rf) ||
        !timg_mul_u64(rf, sizeof(float), &rb) || !timg_mul_u64((uint64_t)out_row_floats, sizeof(float), &ob) ||
        !timg_mul_u64((uint64_t)in_rgbx_bytes, need_h ? 2ull : 1ull, &pb)) { rc = TOKS_IMG_E_LIMIT; goto cleanup; }
    if ((rc = timg_alloc_buf(rb, &ring_raw)) != 0 || (rc = timg_alloc_buf(ob, &out_row_raw)) != 0 ||
        (!gray && (rc = timg_alloc_buf(pb, &prep_rgbx)) != 0)) { goto cleanup; }
    row_ptrs = (const float **)malloc(ksize_v * sizeof(const float *));
    if (row_ptrs == NULL) { rc = TOKS_IMG_E_NOMEM; goto cleanup; }

    float *ring = (float *)(void *)ring_raw, *out_row = (float *)(void *)out_row_raw;
    int32_t next_sy = co_v.bounds[0];
    for (uint32_t yy = 0u; yy < nh; yy++) {
        int32_t ymin = co_v.bounds[(size_t)yy * 2u], count = co_v.bounds[(size_t)yy * 2u + 1u];
        if (ymin > next_sy) { next_sy = ymin; }
        while (next_sy < ymin + count) {
            size_t slot0 = (size_t)(uint32_t)next_sy % ring_cap;
            if (gray) {
                const uint8_t *src = raw->pix + (size_t)next_sy * w;
                float *dst = ring + slot0 * out_row_floats;
                if (need_h) timg_torch_gray_hrow(src, dst, &co_h);
                else for (uint32_t x = 0; x < w; x++) dst[x] = (float)src[x];
                next_sy++;
            } else if (need_h) {
                int pair = (next_sy + 1 < ybox_last) && (slot0 + 1u < ring_cap) &&
                           ((size_t)(uint32_t)(next_sy + 1 - ymin) < ring_cap);
                timg_torch_prep_rgbx_row(ctx, raw, (uint32_t)next_sy, prep_rgbx);
                if (pair) { timg_torch_prep_rgbx_row(ctx, raw, (uint32_t)(next_sy + 1), prep_rgbx + in_rgbx_bytes); }
                timg_hf32(ctx, prep_rgbx, ring + slot0 * out_row_floats, pair ? 2u : 1u, &co_h);
                next_sy += pair ? 2 : 1;
            } else {
                timg_torch_prep_rgbx_row(ctx, raw, (uint32_t)next_sy, prep_rgbx);
                float *df = ring + slot0 * out_row_floats;
                for (uint32_t x = 0u; x < w; x++) {
                    const uint8_t *p = prep_rgbx + (size_t)x * 4u;
                    df[(size_t)x * 4u + 0u] = (float)p[0]; df[(size_t)x * 4u + 1u] = (float)p[1];
                    df[(size_t)x * 4u + 2u] = (float)p[2]; df[(size_t)x * 4u + 3u] = 0.0f;
                }
                next_sy += 1;
            }
        }
        for (int32_t t = 0; t < count; t++) { row_ptrs[t] = ring + ((size_t)(uint32_t)(ymin + t) % ring_cap) * out_row_floats; }
        timg_vf32_row(ctx, row_ptrs, count, co_v.kk + (size_t)yy * ksize_v, out_row, out_row_floats);
        if (gray)
            timg_torch_gray_chw(ctx, out_row, nw, (size_t)nw * nh, (size_t)yy * nw, out_f32, out_bf16);
        else
            timg_torch_sink_row(ctx, out_row, yy, nw, nh, sink_kind, out_rgb, stride, out_f32, out_bf16);
    }

cleanup:
    free((void *)row_ptrs); free(prep_rgbx); free(out_row_raw); free(ring_raw);
    timg_fco_free(&co_h); timg_fco_free(&co_v);
    return rc;
}

/* ---- internal helpers: direct float32/bf16 CHW resize+norm & center crop ----------------------------- */

int64_t timg_resize_norm_chw(const toks_img_ctx *ctx, const toks_img_raw *raw,
                             uint32_t nw, uint32_t nh, int kind, void *out, uint64_t cap_elems)
{
    if (ctx == NULL || raw == NULL || out == NULL || raw->pix == NULL ||
        raw->w == 0u || raw->h == 0u || nw == 0u || nh == 0u ||
        raw->mode < TOKS_IMG_MODE_1 || raw->mode > TOKS_IMG_MODE_CMYK ||
        ctx->bg_pattern > TOKS_IMG_BG_CHESSBOARD ||
        (ctx->bg_stage != TOKS_IMG_BG_AFTER_RESIZE && ctx->bg_stage != TOKS_IMG_BG_BEFORE_RESIZE)) {
        return TOKS_IMG_E_ARG;
    }
    if (ctx->resample != TOKS_IMG_RESAMPLE_TORCH_F32_BICUBIC_AA) { return TOKS_IMG_E_UNSUPPORTED; }
    if (ctx->do_normalize != 0u &&
        (ctx->std_f[0] == 0.0f || ctx->std_f[1] == 0.0f || ctx->std_f[2] == 0.0f)) {
        return TOKS_IMG_E_ARG;
    }
    if (raw->w > (uint32_t)INT32_MAX || raw->h > (uint32_t)INT32_MAX ||
        nw > (uint32_t)INT32_MAX || nh > (uint32_t)INT32_MAX ||
        (uint64_t)raw->w * (uint64_t)raw->h > TOKS_IMG_MAX_PIXELS ||
        (uint64_t)nw * (uint64_t)nh > TOKS_IMG_MAX_PIXELS) {
        return TOKS_IMG_E_LIMIT;
    }
    uint64_t need_elems = (uint64_t)nw * (uint64_t)nh * 3ull;
    if (cap_elems < need_elems) { return TOKS_IMG_E_CAP; }
    int64_t rc;
    if (kind == TIMG_OUT_F32)
        rc = timg_torch_resize_stream(ctx, raw, nw, nh, TIMG_SINK_CHW_F32, NULL, 0, out, NULL);
    else
        rc = timg_torch_resize_stream(ctx, raw, nw, nh, TIMG_SINK_CHW_BF16, NULL, 0, NULL, out);
    return rc != 0 ? rc : (int64_t)need_elems;
}

int64_t timg_center_crop_rgb(const uint8_t *src, uint32_t sw, uint32_t sh, uint64_t src_stride,
                             uint32_t cw, uint32_t ch, uint8_t *dst, uint64_t dst_stride)
{
    if (src == NULL || dst == NULL || sw == 0u || sh == 0u || cw == 0u || ch == 0u) { return TOKS_IMG_E_ARG; }
    const uint64_t srb = (uint64_t)sw * 3ull, srm1 = (uint64_t)(sh - 1u);
    const uint64_t drb = (uint64_t)cw * 3ull, drm1 = (uint64_t)(ch - 1u);
    if (src_stride < srb || (srm1 > 0ull && src_stride > UINT64_MAX / srm1) || srm1 * src_stride > UINT64_MAX - srb ||
        dst_stride < drb || (drm1 > 0ull && dst_stride > UINT64_MAX / drm1) || drm1 * dst_stride > UINT64_MAX - drb) {
        return TOKS_IMG_E_ARG;
    }
    const uint32_t pad_l = (cw > sw) ? ((cw - sw) / 2u) : 0u, pad_t = (ch > sh) ? ((ch - sh) / 2u) : 0u;
    const uint32_t src_x0 = (cw > sw) ? 0u : ((sw - cw) / 2u), src_y0 = (ch > sh) ? 0u : ((sh - ch) / 2u);
    const uint32_t copy_w = (cw > sw) ? sw : cw, copy_h = (ch > sh) ? sh : ch;
    const size_t lb = (size_t)pad_l * 3u, cb = (size_t)copy_w * 3u, rb = (size_t)drb - lb - cb;

    for (uint32_t y = 0u; y < pad_t; y++) { memset(dst + (size_t)y * (size_t)dst_stride, 0, (size_t)drb); }
    for (uint32_t y = 0u; y < copy_h; y++) {
        uint8_t *drow = dst + (size_t)(pad_t + y) * (size_t)dst_stride;
        const uint8_t *srow = src + (size_t)(src_y0 + y) * (size_t)src_stride + (size_t)src_x0 * 3u;
        if (lb > 0u) { memset(drow, 0, lb); }
        memcpy(drow + lb, srow, cb);
        if (rb > 0u) { memset(drow + lb + cb, 0, rb); }
    }
    for (uint32_t y = pad_t + copy_h; y < ch; y++) { memset(dst + (size_t)y * (size_t)dst_stride, 0, (size_t)drb); }
    return 0;
}

/* ---- normalization, tensor validation & non-temporal streaming stores -------------------------------- */

TOKS_IMG_API int64_t toks_img_normalize_u8(const toks_img_ctx *ctx, uint32_t channel, uint8_t value, float *out)
{
    if (ctx == NULL || out == NULL || channel >= 3u) { return TOKS_IMG_E_ARG; }
    *out = ctx->norm_f32[channel][value];
    return 0;
}

static int64_t timg_validate_geo_tensor(const toks_img_ctx *ctx, const toks_img_geo *geo,
                                        uint64_t cap_elems, uint64_t *out_elems)
{
    if (ctx == NULL || geo == NULL || geo->padded_w == 0u || geo->padded_h == 0u) { return TOKS_IMG_E_ARG; }
    uint64_t need_elems = 0ull;
    if (geo->layout == TOKS_IMG_LAYOUT_CHW) {
        uint64_t plane = 0ull;
        if (!timg_mul_u64((uint64_t)geo->padded_h, (uint64_t)geo->padded_w, &plane) ||
            !timg_mul_u64(plane, 3ull, &need_elems) || need_elems > (uint64_t)INT64_MAX) {
            return TOKS_IMG_E_LIMIT;
        }
    } else if (geo->layout == TOKS_IMG_LAYOUT_PATCH_CHW ||
               geo->layout == TOKS_IMG_LAYOUT_PATCH_MERGE2_TCHW ||
               geo->layout == TOKS_IMG_LAYOUT_PATCH_HWC_PAD) {
        if (geo->patch_size == 0u || geo->grid_h == 0u || geo->grid_w == 0u || geo->grid_t == 0u) { return TOKS_IMG_E_ARG; }
        if (geo->grid_t != 1u) { return TOKS_IMG_E_UNSUPPORTED; }
        if ((uint64_t)geo->grid_h * (uint64_t)geo->patch_size != (uint64_t)geo->padded_h ||
            (uint64_t)geo->grid_w * (uint64_t)geo->patch_size != (uint64_t)geo->padded_w) { return TOKS_IMG_E_ARG; }
        uint64_t p = (uint64_t)geo->patch_size, pp = 0ull, tpp = 0ull, pe = 0ull, np = 0ull;
        if (!timg_mul_u64(p, p, &pp) || !timg_mul_u64((uint64_t)geo->grid_h, (uint64_t)geo->grid_w, &np)) { return TOKS_IMG_E_LIMIT; }
        uint64_t mult = 1ull, cp = np;
        if (geo->layout == TOKS_IMG_LAYOUT_PATCH_MERGE2_TCHW) {
            if (ctx->merge_size == 0u || ctx->temporal_patch_size == 0u ||
                (geo->grid_h % ctx->merge_size) != 0u || (geo->grid_w % ctx->merge_size) != 0u) { return TOKS_IMG_E_ARG; }
            mult = (uint64_t)ctx->temporal_patch_size;
        } else if (geo->layout == TOKS_IMG_LAYOUT_PATCH_HWC_PAD) {
            if ((uint64_t)ctx->max_patches < np) { return TOKS_IMG_E_ARG; }
            cp = (uint64_t)ctx->max_patches;
        }
        if (!timg_mul_u64(pp, mult, &tpp) || !timg_mul_u64(tpp, 3ull, &pe) ||
            !timg_mul_u64(cp, pe, &need_elems) || need_elems > (uint64_t)INT64_MAX) { return TOKS_IMG_E_LIMIT; }
    } else {
        return TOKS_IMG_E_ARG;
    }
    if (geo->tensor_elems != need_elems) { return TOKS_IMG_E_ARG; }
    if (cap_elems < need_elems) { return TOKS_IMG_E_CAP; }
    *out_elems = need_elems;
    return 0;
}

static int64_t timg_validate_patchify(const toks_img_ctx *ctx, const toks_img_geo *geo,
                                      const uint8_t *rgb, uint64_t stride,
                                      const void *out, uint64_t cap_elems, uint64_t *out_elems)
{
    if (ctx == NULL || geo == NULL || rgb == NULL || out == NULL || geo->padded_w == 0u || geo->padded_h == 0u) {
        return TOKS_IMG_E_ARG;
    }
    uint64_t rb = (uint64_t)geo->padded_w * 3ull, rm1 = (uint64_t)(geo->padded_h - 1u);
    if (stride < rb || (rm1 > 0ull && stride > UINT64_MAX / rm1) || rm1 * stride > UINT64_MAX - rb) { return TOKS_IMG_E_ARG; }
    return timg_validate_geo_tensor(ctx, geo, cap_elems, out_elems);
}

#if defined(TIMG_ARCH_ARM64)
/* The reciprocal modes (TORCH_RCP, DIV255_RCP_SUB_MUL) trade the vector divide for 2-3 multiplies. That pays only
 * where the divide is the limit: on Cortex-X925 normalize runs 39-45% faster, but on Cortex-A725 (the other half
 * of the same GB10 chip) and Apple M2/M5 the divide keeps up and the extra multiplies make it 13-47% slower. So
 * check the core the calling thread is on, once per strip: MIDR_EL1 (implementer 0x41 Arm, part 0xd85
 * Cortex-X925). Linux emulates the read (~60-90 ns) and reports the core it ran on. A thread that migrates
 * mid-strip gets the same bits either way: both modes are proven equal at load. */
static inline uint32_t timg_simd_norm_here(const toks_img_ctx *ctx)
{
#if defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
    if (ctx->simd_norm_rcp_mode != TIMG_SIMD_NORM_NONE) {
        uint64_t midr = 0u;
        __asm__ volatile("mrs %0, midr_el1" : "=r"(midr));
        if (((midr >> 24) & 0xffu) == 0x41u && ((midr >> 4) & 0xfffu) == 0xd85u) { return ctx->simd_norm_rcp_mode; }
    }
#endif
    return ctx->simd_norm_mode;
}
#endif

/* The SIMD normalize mode for this call (TIMG_SIMD_NORM_*), or 0 for the LUT. */
static inline uint32_t timg_use_simd_norm(const toks_img_ctx *ctx)
{
    if (ctx->simd_norm_mode < TIMG_SIMD_NORM_TORCH_DIV ||
        ctx->simd_norm_mode > TIMG_SIMD_NORM_DIV255_SUB_MUL || ctx->tier == TOKS_IMG_TIER_SCALAR) { return 0u; }
#if defined(TIMG_ARCH_ARM64)
    return timg_use_neon(ctx) ? timg_simd_norm_here(ctx) : 0u;
#elif defined(TIMG_ARCH_X86_64)
    return timg_use_avx2(ctx) ? ctx->simd_norm_mode : 0u;
#else
    return 0u;
#endif
}

static inline int timg_use_nt_stores(const toks_img_ctx *ctx, uint64_t total_out_bytes)
{
    if (total_out_bytes < (4ull << 20) || ctx->tier == TOKS_IMG_TIER_SCALAR) { return 0; }
#if defined(TIMG_ARCH_ARM64)
    return timg_use_neon(ctx);
#elif defined(TIMG_ARCH_X86_64)
    return timg_use_avx2(ctx);
#else
    return 0;
#endif
}

static inline void timg_nt_fence(int use_nt)
{
#if defined(TIMG_ARCH_X86_64)
    if (use_nt) { _mm_sfence(); }
#else
    (void)use_nt;
#endif
}

#if defined(TIMG_ARCH_ARM64) && defined(__has_builtin)
#  if __has_builtin(__builtin_nontemporal_store)
#    define TIMG_HAVE_ARM64_NT_STORE 1
typedef float timg_f32x8_v __attribute__((vector_size(32)));
#  endif
#endif

#if defined(TIMG_ARCH_X86_64)
static TIMG_TARGET_AVX2 void timg_store_nt_bytes_avx2(uint8_t *d, const uint8_t *s, size_t bytes)
{
    if (bytes < 128u) { memcpy(d, s, bytes); return; }
    size_t head = (size_t)((64u - ((uintptr_t)d & 63u)) & 63u), i = 0u;
    if (head > 0u) { memcpy(d, s, head); d += head; s += head; bytes -= head; }
    for (; i + 128u <= bytes; i += 128u) {
        __m256 v0, v1, v2, v3;
        memcpy(&v0, s + i + 0u, 32u);  memcpy(&v1, s + i + 32u, 32u);
        memcpy(&v2, s + i + 64u, 32u); memcpy(&v3, s + i + 96u, 32u);
        _mm256_stream_ps((float *)(void *)(d + i + 0u),  v0); _mm256_stream_ps((float *)(void *)(d + i + 32u), v1);
        _mm256_stream_ps((float *)(void *)(d + i + 64u), v2); _mm256_stream_ps((float *)(void *)(d + i + 96u), v3);
    }
    if (i + 64u <= bytes) {
        __m256 v0, v1;
        memcpy(&v0, s + i + 0u, 32u); memcpy(&v1, s + i + 32u, 32u);
        _mm256_stream_ps((float *)(void *)(d + i + 0u), v0); _mm256_stream_ps((float *)(void *)(d + i + 32u), v1);
        i += 64u;
    }
    if (i < bytes) { memcpy(d + i, s + i, bytes - i); }
}

/* The 14x14 FP32 plane has 196 elements. Two temporal copies occupy exactly
 * 49 AVX2 vectors. Join the end and beginning in the one straddling vector
 * so that both copies can be streamed from the original normalized plane. */
static TIMG_TARGET_AVX2 void timg_stream_patch14_pair(float *dst, const float *src)
{
    const unsigned plane = 14u * 14u;
    for (unsigned c = 0; c < 3; c++, src += 2u * plane, dst += 2u * plane) {
        for (unsigned i = 0; i < plane - 4u; i += 8)
            _mm256_stream_ps(dst + i, _mm256_loadu_ps(src + i));
        __m256 edge = _mm256_castps128_ps256(_mm_loadu_ps(src + plane - 4u));
        edge = _mm256_insertf128_ps(edge, _mm_loadu_ps(src), 1);
        _mm256_stream_ps(dst + plane - 4u, edge);
        for (unsigned i = 4; i < plane; i += 8)
            _mm256_stream_ps(dst + plane + i, _mm256_loadu_ps(src + i));
    }
}

static TIMG_TARGET_AVX2 void timg_zero_nt_bytes_avx2(uint8_t *d, size_t bytes)
{
    if (bytes < 128u) { memset(d, 0, bytes); return; }
    size_t head = (size_t)((64u - ((uintptr_t)d & 63u)) & 63u), i = 0u;
    if (head > 0u) { memset(d, 0, head); d += head; bytes -= head; }
    const __m256 vz = _mm256_setzero_ps();
    for (; i + 128u <= bytes; i += 128u) {
        _mm256_stream_ps((float *)(void *)(d + i + 0u),  vz); _mm256_stream_ps((float *)(void *)(d + i + 32u), vz);
        _mm256_stream_ps((float *)(void *)(d + i + 64u), vz); _mm256_stream_ps((float *)(void *)(d + i + 96u), vz);
    }
    if (i + 64u <= bytes) {
        _mm256_stream_ps((float *)(void *)(d + i + 0u), vz); _mm256_stream_ps((float *)(void *)(d + i + 32u), vz);
        i += 64u;
    }
    if (i < bytes) { memset(d + i, 0, bytes - i); }
}
#endif /* TIMG_ARCH_X86_64 */

static void timg_store_nt_bytes(void *dst, const void *src, size_t bytes, int use_nt)
{
    if (bytes == 0u) { return; }
    if (!use_nt) { memcpy(dst, src, bytes); return; }
#if defined(TIMG_ARCH_X86_64)
    timg_store_nt_bytes_avx2((uint8_t *)dst, (const uint8_t *)src, bytes);
#elif defined(TIMG_HAVE_ARM64_NT_STORE)
    uint8_t *d = (uint8_t *)dst; const uint8_t *s = (const uint8_t *)src;
    if (bytes < 128u) { memcpy(d, s, bytes); return; }
    size_t head = (size_t)((64u - ((uintptr_t)d & 63u)) & 63u), i = 0u;
    if (head > 0u) { memcpy(d, s, head); d += head; s += head; bytes -= head; }
    for (; i + 64u <= bytes; i += 64u) {
        timg_f32x8_v v0, v1;
        memcpy(&v0, s + i + 0u, 32u); memcpy(&v1, s + i + 32u, 32u);
        __builtin_nontemporal_store(v0, (timg_f32x8_v *)(void *)(d + i + 0u));
        __builtin_nontemporal_store(v1, (timg_f32x8_v *)(void *)(d + i + 32u));
    }
    if (i < bytes) { memcpy(d + i, s + i, bytes - i); }
#else
    memcpy(dst, src, bytes);
#endif
}

static void timg_zero_nt_bytes(void *dst, size_t bytes, int use_nt)
{
    if (bytes == 0u) { return; }
    if (!use_nt) { memset(dst, 0, bytes); return; }
#if defined(TIMG_ARCH_X86_64)
    timg_zero_nt_bytes_avx2((uint8_t *)dst, bytes);
#elif defined(TIMG_HAVE_ARM64_NT_STORE)
    uint8_t *d = (uint8_t *)dst;
    if (bytes < 128u) { memset(d, 0, bytes); return; }
    size_t head = (size_t)((64u - ((uintptr_t)d & 63u)) & 63u), i = 0u;
    if (head > 0u) { memset(d, 0, head); d += head; bytes -= head; }
    const timg_f32x8_v vz = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (; i + 64u <= bytes; i += 64u) {
        __builtin_nontemporal_store(vz, (timg_f32x8_v *)(void *)(d + i + 0u));
        __builtin_nontemporal_store(vz, (timg_f32x8_v *)(void *)(d + i + 32u));
    }
    if (i < bytes) { memset(d + i, 0, bytes - i); }
#else
    memset(dst, 0, bytes);
#endif
}

static inline void timg_store_f32_line(float *d, const float *s, size_t n, int nt) { timg_store_nt_bytes(d, s, n * 4u, nt); }
static inline void timg_zero_f32_line(float *d, size_t n, int nt) { timg_zero_nt_bytes(d, n * 4u, nt); }
static inline void timg_store_u16_line(uint16_t *d, const uint16_t *s, size_t n, int nt) { timg_store_nt_bytes(d, s, n * 2u, nt); }
static inline void timg_zero_u16_line(uint16_t *d, size_t n, int nt) { timg_zero_nt_bytes(d, n * 2u, nt); }

/* ---- SIMD vector normalize row primitives (bit-exact to ctx->norm_f32; L1 LUT for bf16) -------------- */

#if defined(TIMG_ARCH_ARM64)

static inline float32x4_t timg_neon_norm4(float32x4_t f, uint32_t mode,
                                          float32x4_t vm, float32x4_t vs, float32x4_t vr, float32x4_t v255)
{
    if (mode == TIMG_SIMD_NORM_TORCH_RCP) {
        /* q = x/s rounded via one Newton-style correction; proven equal to x/s for all 768 inputs at load */
        float32x4_t x = vsubq_f32(f, vm), q = vmulq_f32(x, vr);
        return vfmaq_f32(q, vfmsq_f32(x, q, vs), vr);
    }
    if (mode == TIMG_SIMD_NORM_TORCH_DIV) { return vdivq_f32(vsubq_f32(f, vm), vs); }
    if (mode == TIMG_SIMD_NORM_MUL) { return vmulq_f32(f, vs); }
    if (mode == TIMG_SIMD_NORM_DIV255_RCP_SUB_MUL) {
        /* d = f / 255 via 1/255 and one correction step; proven equal to the divide for all 768 inputs at load */
        const float32x4_t vi = vdupq_n_f32(1.0f / 255.0f);
        float32x4_t d = vmulq_f32(f, vi);
        d = vfmaq_f32(d, vfmsq_f32(f, d, v255), vi);
        return vmulq_f32(vsubq_f32(d, vm), vs);
    }
    return vmulq_f32(vsubq_f32(vdivq_f32(f, v255), vm), vs);
}

static inline void timg_neon_emit8_f32(uint8x8_t ur, uint8x8_t ug, uint8x8_t ub, uint32_t mode,
                                       float32x4_t vm0, float32x4_t vs0, float32x4_t vm1, float32x4_t vs1,
                                       float32x4_t vm2, float32x4_t vs2,
                                       float32x4_t vr0, float32x4_t vr1, float32x4_t vr2, float32x4_t v255,
                                       int is_hwc, float *dr, float *dg, float *db, uint32_t pos)
{
    uint16x8_t wr = vmovl_u8(ur), wg = vmovl_u8(ug), wb = vmovl_u8(ub);
    float32x4_t r0 = timg_neon_norm4(vcvtq_f32_u32(vmovl_u16(vget_low_u16(wr))), mode, vm0, vs0, vr0, v255);
    float32x4_t r1 = timg_neon_norm4(vcvtq_f32_u32(vmovl_high_u16(wr)), mode, vm0, vs0, vr0, v255);
    float32x4_t g0 = timg_neon_norm4(vcvtq_f32_u32(vmovl_u16(vget_low_u16(wg))), mode, vm1, vs1, vr1, v255);
    float32x4_t g1 = timg_neon_norm4(vcvtq_f32_u32(vmovl_high_u16(wg)), mode, vm1, vs1, vr1, v255);
    float32x4_t b0 = timg_neon_norm4(vcvtq_f32_u32(vmovl_u16(vget_low_u16(wb))), mode, vm2, vs2, vr2, v255);
    float32x4_t b1 = timg_neon_norm4(vcvtq_f32_u32(vmovl_high_u16(wb)), mode, vm2, vs2, vr2, v255);
    if (is_hwc) {
        float32x4x3_t o0 = {{r0, g0, b0}}, o1 = {{r1, g1, b1}};
        vst3q_f32(dr + (size_t)pos * 3u, o0); vst3q_f32(dr + (size_t)pos * 3u + 12u, o1);
    } else {
        vst1q_f32(dr + pos, r0); vst1q_f32(dr + pos + 4u, r1);
        vst1q_f32(dg + pos, g0); vst1q_f32(dg + pos + 4u, g1);
        vst1q_f32(db + pos, b0); vst1q_f32(db + pos + 4u, b1);
    }
}

static inline void timg_neon_load8_emit_f32(const uint8_t *s, uint32_t pos, uint32_t src_bpp, uint32_t mode,
                                            float32x4_t vm0, float32x4_t vs0, float32x4_t vm1, float32x4_t vs1,
                                            float32x4_t vm2, float32x4_t vs2,
                                            float32x4_t vr0, float32x4_t vr1, float32x4_t vr2, float32x4_t v255,
                                            int is_hwc, float *dr, float *dg, float *db)
{
    uint8x8_t r, g, b;
    if (src_bpp == 4u) { uint8x8x4_t v = vld4_u8(s + (size_t)pos * 4u); r = v.val[0]; g = v.val[1]; b = v.val[2]; }
    else { uint8x8x3_t v = vld3_u8(s + (size_t)pos * 3u); r = v.val[0]; g = v.val[1]; b = v.val[2]; }
    timg_neon_emit8_f32(r, g, b, mode, vm0, vs0, vm1, vs1, vm2, vs2, vr0, vr1, vr2, v255, is_hwc, dr, dg, db, pos);
}

/* dg == NULL: interleaved (HWC) output in dr. (8 arguments, so all pass in registers on arm64.) */
static inline void timg_norm_row_f32_neon_body(const toks_img_ctx *ctx, uint32_t mode, const uint8_t *s,
                                               uint32_t src_bpp, uint32_t n,
                                               float *dr, float *dg, float *db)
{
    const int is_hwc = (dg == NULL);
    const float32x4_t v255 = vdupq_n_f32(255.0f);
    const float32x4_t vm0 = vdupq_n_f32(ctx->simd_m[0]), vs0 = vdupq_n_f32(ctx->simd_s[0]);
    const float32x4_t vm1 = vdupq_n_f32(ctx->simd_m[1]), vs1 = vdupq_n_f32(ctx->simd_s[1]);
    const float32x4_t vm2 = vdupq_n_f32(ctx->simd_m[2]), vs2 = vdupq_n_f32(ctx->simd_s[2]);
    const float32x4_t vr0 = vdupq_n_f32(ctx->simd_r[0]), vr1 = vdupq_n_f32(ctx->simd_r[1]), vr2 = vdupq_n_f32(ctx->simd_r[2]);
    uint32_t x = 0u;
    for (; x + 16u <= n; x += 16u) {
        uint8x16_t r, g, b;
        if (src_bpp == 4u) { uint8x16x4_t v = vld4q_u8(s + (size_t)x * 4u); r = v.val[0]; g = v.val[1]; b = v.val[2]; }
        else { uint8x16x3_t v = vld3q_u8(s + (size_t)x * 3u); r = v.val[0]; g = v.val[1]; b = v.val[2]; }
        timg_neon_emit8_f32(vget_low_u8(r),  vget_low_u8(g),  vget_low_u8(b),  mode, vm0, vs0, vm1, vs1, vm2, vs2, vr0, vr1, vr2, v255, is_hwc, dr, dg, db, x);
        timg_neon_emit8_f32(vget_high_u8(r), vget_high_u8(g), vget_high_u8(b), mode, vm0, vs0, vm1, vs1, vm2, vs2, vr0, vr1, vr2, v255, is_hwc, dr, dg, db, x + 8u);
    }
    if (x + 8u <= n) {
        timg_neon_load8_emit_f32(s, x, src_bpp, mode, vm0, vs0, vm1, vs1, vm2, vs2, vr0, vr1, vr2, v255, is_hwc, dr, dg, db);
        x += 8u;
    }
    if (x < n && n >= 8u) {
        timg_neon_load8_emit_f32(s, n - 8u, src_bpp, mode, vm0, vs0, vm1, vs1, vm2, vs2, vr0, vr1, vr2, v255, is_hwc, dr, dg, db);
        return;
    }
    const float *lr = ctx->norm_f32[0], *lg = ctx->norm_f32[1], *lb = ctx->norm_f32[2];
    for (; x < n; x++) {
        const uint8_t *p = s + (size_t)x * (size_t)src_bpp;
        if (is_hwc) { float *o = dr + (size_t)x * 3u; o[0] = lr[p[0]]; o[1] = lg[p[1]]; o[2] = lb[p[2]]; }
        else { dr[x] = lr[p[0]]; dg[x] = lg[p[1]]; db[x] = lb[p[2]]; }
    }
}

static void timg_norm_row_planar_f32_neon(const toks_img_ctx *ctx, uint32_t mode, const uint8_t *s, uint32_t src_bpp,
                                          uint32_t n, float *dr, float *dg, float *db)
{
    if (src_bpp == 4u) { timg_norm_row_f32_neon_body(ctx, mode, s, 4u, n, dr, dg, db); }
    else { timg_norm_row_f32_neon_body(ctx, mode, s, 3u, n, dr, dg, db); }
}

static void timg_norm_row_hwc_f32_neon(const toks_img_ctx *ctx, uint32_t mode, const uint8_t *s, uint32_t src_bpp,
                                       uint32_t n, float *d)
{
    if (mode == TIMG_SIMD_NORM_MUL && src_bpp == 4u &&
        ctx->simd_s[0] == ctx->simd_s[1] && ctx->simd_s[0] == ctx->simd_s[2]) {
        /* Four RGBX pixels become twelve adjacent tensor elements. */
        static const uint8_t pack[16] = {0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 255, 255, 255, 255};
        uint8x16_t ids = vld1q_u8(pack);
        for (; n >= 4; n -= 4, s += 16, d += 12) {
            uint8x16_t bytes = vqtbl1q_u8(vld1q_u8(s), ids);
            uint16x8_t lo = vmovl_u8(vget_low_u8(bytes)), hi = vmovl_high_u8(bytes);
            vst1q_f32(d, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), ctx->simd_s[0]));
            vst1q_f32(d + 4, vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(lo)), ctx->simd_s[0]));
            vst1q_f32(d + 8, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), ctx->simd_s[0]));
        }
        if (!n)
            return;
    }
    if (src_bpp == 4u) { timg_norm_row_f32_neon_body(ctx, mode, s, 4u, n, d, NULL, NULL); }
    else { timg_norm_row_f32_neon_body(ctx, mode, s, 3u, n, d, NULL, NULL); }
}

#endif /* TIMG_ARCH_ARM64 */

#if defined(TIMG_ARCH_X86_64)

static TIMG_TARGET_AVX2 inline __m256 timg_avx2_norm8(__m256 f, uint32_t mode,
                                                      __m256 vm, __m256 vs, __m256 v255)
{
    if (mode == TIMG_SIMD_NORM_TORCH_DIV) { return _mm256_div_ps(_mm256_sub_ps(f, vm), vs); }
    if (mode == TIMG_SIMD_NORM_MUL) { return _mm256_mul_ps(f, vs); }
    return _mm256_mul_ps(_mm256_sub_ps(_mm256_div_ps(f, v255), vm), vs);
}

static TIMG_TARGET_AVX2 inline void timg_avx2_emit8_f32(const uint8_t *s, uint32_t pos, uint32_t src_bpp,
                                                        uint32_t mode, __m256 vm0, __m256 vs0, __m256 vm1, __m256 vs1,
                                                        __m256 vm2, __m256 vs2, __m256 v255, int is_hwc,
                                                        float *dr, float *dg, float *db)
{
    const uint8_t *p = s + (size_t)pos * (size_t)src_bpp;
    __m256 f0, f1, f2;
    if (is_hwc) {
        if (src_bpp == 3u) {
            f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)(p + 0u))));
            f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)(p + 8u))));
            f2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)(p + 16u))));
        } else {
            const __m128i shuf = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
            __m128i lo = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + 0u)), shuf);
            __m128i hi = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(const void *)(p + 16u)), shuf);
            __m128i tail = _mm_alignr_epi8(hi, _mm_slli_si128(lo, 4), 12);
            f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo));
            f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(tail));
            f2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(tail, 8)));
        }
    } else if (src_bpp == 4u) {
        const __m256i mask = _mm256_set1_epi32(0xFF);
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)p);
        f0 = _mm256_cvtepi32_ps(_mm256_and_si256(v, mask));
        f1 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(v, 8), mask));
        f2 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(v, 16), mask));
    } else {
        const __m128i sr0 = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        const __m128i sr1 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, -1, -1, -1, -1, -1, -1, -1, -1);
        const __m128i sg0 = _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        const __m128i sg1 = _mm_setr_epi8(-1, -1, -1, -1, -1, 0, 3, 6, -1, -1, -1, -1, -1, -1, -1, -1);
        const __m128i sb0 = _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        const __m128i sb1 = _mm_setr_epi8(-1, -1, -1, -1, -1, 1, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1);
        __m128i lo = _mm_loadu_si128((const __m128i *)(const void *)p);
        __m128i hi = _mm_loadl_epi64((const __m128i *)(const void *)(p + 16));
        f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_or_si128(_mm_shuffle_epi8(lo, sr0), _mm_shuffle_epi8(hi, sr1))));
        f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_or_si128(_mm_shuffle_epi8(lo, sg0), _mm_shuffle_epi8(hi, sg1))));
        f2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_or_si128(_mm_shuffle_epi8(lo, sb0), _mm_shuffle_epi8(hi, sb1))));
    }
    __m256 o0 = timg_avx2_norm8(f0, mode, vm0, vs0, v255);
    __m256 o1 = timg_avx2_norm8(f1, mode, vm1, vs1, v255);
    __m256 o2 = timg_avx2_norm8(f2, mode, vm2, vs2, v255);
    if (is_hwc) {
        float *o = dr + (size_t)pos * 3u;
        _mm256_storeu_ps(o + 0u, o0); _mm256_storeu_ps(o + 8u, o1); _mm256_storeu_ps(o + 16u, o2);
    } else {
        _mm256_storeu_ps(dr + pos, o0); _mm256_storeu_ps(dg + pos, o1); _mm256_storeu_ps(db + pos, o2);
    }
}

static TIMG_TARGET_AVX2 inline void timg_norm_row_f32_avx2_body(const toks_img_ctx *ctx, const uint8_t *s,
                                                                uint32_t src_bpp, uint32_t n, int is_hwc,
                                                                float *dr, float *dg, float *db)
{
    const uint32_t mode = ctx->simd_norm_mode;
    const __m256 v255 = _mm256_set1_ps(255.0f);
    const float m0 = ctx->simd_m[0], m1 = ctx->simd_m[1], m2 = ctx->simd_m[2];
    const float s0 = ctx->simd_s[0], s1 = ctx->simd_s[1], s2 = ctx->simd_s[2];
    const __m256 vm0 = is_hwc ? _mm256_setr_ps(m0, m1, m2, m0, m1, m2, m0, m1) : _mm256_set1_ps(m0);
    const __m256 vs0 = is_hwc ? _mm256_setr_ps(s0, s1, s2, s0, s1, s2, s0, s1) : _mm256_set1_ps(s0);
    const __m256 vm1 = is_hwc ? _mm256_setr_ps(m2, m0, m1, m2, m0, m1, m2, m0) : _mm256_set1_ps(m1);
    const __m256 vs1 = is_hwc ? _mm256_setr_ps(s2, s0, s1, s2, s0, s1, s2, s0) : _mm256_set1_ps(s1);
    const __m256 vm2 = is_hwc ? _mm256_setr_ps(m1, m2, m0, m1, m2, m0, m1, m2) : _mm256_set1_ps(m2);
    const __m256 vs2 = is_hwc ? _mm256_setr_ps(s1, s2, s0, s1, s2, s0, s1, s2) : _mm256_set1_ps(s2);
    uint32_t x = 0u;
    for (; x + 8u <= n; x += 8u) {
        timg_avx2_emit8_f32(s, x, src_bpp, mode, vm0, vs0, vm1, vs1, vm2, vs2, v255, is_hwc, dr, dg, db);
    }
    if (x < n && n >= 8u) {
        timg_avx2_emit8_f32(s, n - 8u, src_bpp, mode, vm0, vs0, vm1, vs1, vm2, vs2, v255, is_hwc, dr, dg, db);
        return;
    }
    const float *lr = ctx->norm_f32[0], *lg = ctx->norm_f32[1], *lb = ctx->norm_f32[2];
    for (; x < n; x++) {
        const uint8_t *p = s + (size_t)x * (size_t)src_bpp;
        if (is_hwc) { float *o = dr + (size_t)x * 3u; o[0] = lr[p[0]]; o[1] = lg[p[1]]; o[2] = lb[p[2]]; }
        else { dr[x] = lr[p[0]]; dg[x] = lg[p[1]]; db[x] = lb[p[2]]; }
    }
}

static TIMG_TARGET_AVX2 void timg_norm_row_planar_f32_avx2(const toks_img_ctx *ctx, const uint8_t *s,
                                                           uint32_t src_bpp, uint32_t n,
                                                           float *dr, float *dg, float *db)
{
    if (src_bpp == 4u) { timg_norm_row_f32_avx2_body(ctx, s, 4u, n, 0, dr, dg, db); }
    else { timg_norm_row_f32_avx2_body(ctx, s, 3u, n, 0, dr, dg, db); }
}

static TIMG_TARGET_AVX2 void timg_norm_row_hwc_f32_avx2(const toks_img_ctx *ctx, const uint8_t *s,
                                                        uint32_t src_bpp, uint32_t n, float *d)
{
    if (src_bpp == 4u) { timg_norm_row_f32_avx2_body(ctx, s, 4u, n, 1, d, NULL, NULL); }
    else { timg_norm_row_f32_avx2_body(ctx, s, 3u, n, 1, d, NULL, NULL); }
}

#endif /* TIMG_ARCH_X86_64 */

#define TIMG_NORM_LUT_PLANAR(T, LUT, S, BPP, N, DR, DG, DB)                                         \
    do {                                                                                            \
        const T *_lr = (LUT)[0], *_lg = (LUT)[1], *_lb = (LUT)[2];                                  \
        const uint8_t *_s = (S); uint32_t _x = 0u; const size_t _b = (size_t)(BPP);                 \
        for (; _x + 4u <= (N); _x += 4u, _s += _b * 4u) {                                           \
            (DR)[_x + 0u] = _lr[_s[0]];       (DG)[_x + 0u] = _lg[_s[1]];       (DB)[_x + 0u] = _lb[_s[2]];       \
            (DR)[_x + 1u] = _lr[_s[_b]];      (DG)[_x + 1u] = _lg[_s[_b + 1]];  (DB)[_x + 1u] = _lb[_s[_b + 2]];  \
            (DR)[_x + 2u] = _lr[_s[_b * 2]];  (DG)[_x + 2u] = _lg[_s[_b * 2 + 1]]; (DB)[_x + 2u] = _lb[_s[_b * 2 + 2]]; \
            (DR)[_x + 3u] = _lr[_s[_b * 3]];  (DG)[_x + 3u] = _lg[_s[_b * 3 + 1]]; (DB)[_x + 3u] = _lb[_s[_b * 3 + 2]]; \
        }                                                                                           \
        for (; _x < (N); _x++, _s += _b) { (DR)[_x] = _lr[_s[0]]; (DG)[_x] = _lg[_s[1]]; (DB)[_x] = _lb[_s[2]]; } \
    } while (0)

#define TIMG_NORM_LUT_HWC(T, LUT, S, BPP, N, D)                                                     \
    do {                                                                                            \
        const T *_lr = (LUT)[0], *_lg = (LUT)[1], *_lb = (LUT)[2];                                  \
        const uint8_t *_s = (S); T *_d = (D); uint32_t _x = 0u; const size_t _b = (size_t)(BPP);    \
        for (; _x + 4u <= (N); _x += 4u, _s += _b * 4u, _d += 12) {                                 \
            _d[0] = _lr[_s[0]];      _d[1]  = _lg[_s[1]];          _d[2]  = _lb[_s[2]];             \
            _d[3] = _lr[_s[_b]];     _d[4]  = _lg[_s[_b + 1]];     _d[5]  = _lb[_s[_b + 2]];        \
            _d[6] = _lr[_s[_b * 2]]; _d[7]  = _lg[_s[_b * 2 + 1]]; _d[8]  = _lb[_s[_b * 2 + 2]];    \
            _d[9] = _lr[_s[_b * 3]]; _d[10] = _lg[_s[_b * 3 + 1]]; _d[11] = _lb[_s[_b * 3 + 2]];    \
        }                                                                                           \
        for (; _x < (N); _x++, _s += _b, _d += 3) { _d[0] = _lr[_s[0]]; _d[1] = _lg[_s[1]]; _d[2] = _lb[_s[2]]; } \
    } while (0)

static void timg_norm_row_planar_f32(const toks_img_ctx *ctx, const uint8_t *s, uint32_t src_bpp,
                                     uint32_t n, float *dr, float *dg, float *db, uint32_t simd_norm)
{
    if (simd_norm) {
#if defined(TIMG_ARCH_ARM64)
        timg_norm_row_planar_f32_neon(ctx, simd_norm, s, src_bpp, n, dr, dg, db); return;
#elif defined(TIMG_ARCH_X86_64)
        timg_norm_row_planar_f32_avx2(ctx, s, src_bpp, n, dr, dg, db); return;
#endif
    }
    if (src_bpp == 4u) { TIMG_NORM_LUT_PLANAR(float, ctx->norm_f32, s, 4u, n, dr, dg, db); }
    else { TIMG_NORM_LUT_PLANAR(float, ctx->norm_f32, s, 3u, n, dr, dg, db); }
}

static void timg_norm_row_planar_bf16(const toks_img_ctx *ctx, const uint8_t *s, uint32_t src_bpp,
                                      uint32_t n, uint16_t *dr, uint16_t *dg, uint16_t *db, uint32_t simd_norm)
{
    (void)simd_norm;
    if (src_bpp == 4u) { TIMG_NORM_LUT_PLANAR(uint16_t, ctx->norm_bf16, s, 4u, n, dr, dg, db); }
    else { TIMG_NORM_LUT_PLANAR(uint16_t, ctx->norm_bf16, s, 3u, n, dr, dg, db); }
}

static void timg_norm_row_hwc_f32(const toks_img_ctx *ctx, const uint8_t *s, uint32_t src_bpp,
                                  uint32_t n, float *d, uint32_t simd_norm)
{
    if (simd_norm) {
#if defined(TIMG_ARCH_ARM64)
        timg_norm_row_hwc_f32_neon(ctx, simd_norm, s, src_bpp, n, d); return;
#elif defined(TIMG_ARCH_X86_64)
        timg_norm_row_hwc_f32_avx2(ctx, s, src_bpp, n, d); return;
#endif
    }
    if (src_bpp == 4u) { TIMG_NORM_LUT_HWC(float, ctx->norm_f32, s, 4u, n, d); }
    else { TIMG_NORM_LUT_HWC(float, ctx->norm_f32, s, 3u, n, d); }
}

static void timg_norm_row_hwc_bf16(const toks_img_ctx *ctx, const uint8_t *s, uint32_t src_bpp,
                                   uint32_t n, uint16_t *d, uint32_t simd_norm)
{
    (void)simd_norm;
    if (src_bpp == 4u) { TIMG_NORM_LUT_HWC(uint16_t, ctx->norm_bf16, s, 4u, n, d); }
    else { TIMG_NORM_LUT_HWC(uint16_t, ctx->norm_bf16, s, 3u, n, d); }
}

#undef TIMG_NORM_LUT_PLANAR
#undef TIMG_NORM_LUT_HWC

/* ---- unified strip patchifiers (L1 patch buffer + SIMD/LUT norm + optional NT stores) ---------------- */

/* ARM writes planar rows and FP32 interleaved patches directly to the tensor. */
#if defined(TIMG_ARCH_ARM64)
#define TIMG_DIRECT_ARM_ROWS 1
#else
#define TIMG_DIRECT_ARM_ROWS 0
#endif

/* Apple benefits from normalizing large FP32 patches directly into the output.
 * GB10 streams the complete patch from the small hot buffer. */
#if defined(TIMG_ARCH_ARM64) && defined(__APPLE__)
#define TIMG_DIRECT_APPLE_PATCH 1
#else
#define TIMG_DIRECT_APPLE_PATCH 0
#endif

static inline int timg_try_stream_patch14_pair(void *dst, const void *src, int use_nt)
{
#if defined(TIMG_ARCH_X86_64)
    if (use_nt && ((uintptr_t)dst & 31u) == 0) {
        timg_stream_patch14_pair(dst, src);
        return 1;
    }
#else
    (void)dst; (void)src; (void)use_nt;
#endif
    return 0;
}

#if defined(TIMG_ARCH_ARM64) && defined(__linux__)
/* On GB10, large outputs benefit from normalizing short rows through the
 * three 256-entry tables, then streaming the tile. Small outputs use cached writes. */
static int timg_try_patch14_f32(const toks_img_ctx *ctx, const toks_img_geo *geo,
                                const uint8_t *strip, size_t stride, uint32_t src_bpp,
                                uint32_t y_start, uint32_t rows, float *out, int use_nt)
{
    enum { side = 14, plane = side * side, elements = 3 * plane };
    if (geo->patch_size != side || geo->layout != TOKS_IMG_LAYOUT_PATCH_CHW)
        return 0;
    const uint32_t mode = use_nt ? 0u : timg_use_simd_norm(ctx);
    _Alignas(64) float tile[elements];
    float *dst = out + (size_t)(y_start / side) * geo->grid_w * elements;
    for (uint32_t y = 0; y < rows; y += side) {
        const uint8_t *band = strip + (size_t)y * stride;
        for (uint32_t x = 0; x < geo->grid_w; x++, dst += elements) {
            const uint8_t *src = band + (size_t)x * side * src_bpp;
            float *base = use_nt ? tile : dst;
            for (uint32_t dy = 0; dy < side; dy++) {
                float *r = base + dy * side;
                timg_norm_row_planar_f32(ctx, src + dy * stride, src_bpp, side, r, r + plane, r + 2 * plane, mode);
            }
            if (use_nt) timg_store_f32_line(dst, tile, elements, use_nt);
        }
    }
    return 1;
}
#else
#define timg_try_patch14_f32(...) 0
#endif

#define TIMG_PATCHIFY_STRIP_IMPL(NAME, T, SIMD_NORM, NORM_PLANAR, NORM_HWC, STORE_LINE, ZERO_LINE)      \
static void NAME(const toks_img_ctx *ctx, const toks_img_geo *geo,                                      \
                 const uint8_t *strip, uint64_t strip_stride, uint32_t src_bpp,                         \
                 uint32_t y_start, uint32_t strip_h, T *out, int use_nt)                                \
{                                                                                                       \
    if (sizeof(T) == sizeof(float) && timg_try_patch14_f32(ctx, geo, strip, (size_t)strip_stride,       \
            src_bpp, y_start, strip_h, (float *)(void *)out, use_nt)) return;                           \
    const uint32_t simd_norm = SIMD_NORM;                                                               \
    const size_t stride_sz = (size_t)strip_stride;                                                      \
    _Alignas(64) T pbuf[3072];                                                                          \
    if (geo->layout == TOKS_IMG_LAYOUT_PATCH_CHW) {                                                     \
        const uint32_t gw = geo->grid_w, p = geo->patch_size;                                           \
        const size_t pp = (size_t)p * (size_t)p, p_bytes = (size_t)p * (size_t)src_bpp;                 \
        T *patch_out = out + (size_t)(y_start / p) * (size_t)gw * (pp * 3u);                            \
        for (uint32_t py = 0u; py < strip_h / p; py++) {                                                \
            const uint8_t *band = strip + (size_t)py * (size_t)p * stride_sz;                           \
            for (uint32_t px = 0u; px < gw; px++, patch_out += pp * 3u) {                               \
                const uint8_t *s = band + (size_t)px * p_bytes;                                         \
                if (TIMG_DIRECT_APPLE_PATCH && sizeof(T) == sizeof(float) && use_nt && p == 14u) {         \
                    T *dr = patch_out, *dg = dr + pp, *db = dg + pp;                                    \
                    for (uint32_t dy = 0; dy < p; dy++, dr += p, dg += p, db += p, s += stride_sz) {    \
                        NORM_PLANAR(ctx, s, src_bpp, p, dr, dg, db, simd_norm);                         \
                    }                                                                                   \
                    continue;                                                                           \
                }                                                                                       \
                if (p <= 32u) {                                                                         \
                    T *dr = pbuf, *dg = pbuf + pp, *db = pbuf + pp * 2u;                                \
                    for (uint32_t dy = 0u; dy < p; dy++, dr += p, dg += p, db += p, s += stride_sz) {   \
                        NORM_PLANAR(ctx, s, src_bpp, p, dr, dg, db, simd_norm);                         \
                    }                                                                                   \
                    STORE_LINE(patch_out, pbuf, pp * 3u, use_nt);                                       \
                } else {                                                                                \
                    T *dr = patch_out, *dg = patch_out + pp, *db = patch_out + pp * 2u;                 \
                    for (uint32_t dy = 0u; dy < p; dy++, dr += p, dg += p, db += p, s += stride_sz) {   \
                        for (uint32_t x0 = 0u; x0 < p; x0 += 1024u) {                                   \
                            uint32_t cn = (p - x0 < 1024u) ? (p - x0) : 1024u;                          \
                            NORM_PLANAR(ctx, s + (size_t)x0 * (size_t)src_bpp, src_bpp, cn,             \
                                        pbuf, pbuf + 1024, pbuf + 2048, simd_norm);                     \
                            STORE_LINE(dr + x0, pbuf, cn, use_nt);                                      \
                            STORE_LINE(dg + x0, pbuf + 1024, cn, use_nt);                               \
                            STORE_LINE(db + x0, pbuf + 2048, cn, use_nt);                               \
                        }                                                                               \
                    }                                                                                   \
                }                                                                                       \
            }                                                                                           \
        }                                                                                               \
    } else if (geo->layout == TOKS_IMG_LAYOUT_PATCH_MERGE2_TCHW) {                                      \
        const uint32_t gw = geo->grid_w, p = geo->patch_size, m = ctx->merge_size;                      \
        const uint32_t tp = ctx->temporal_patch_size, tw = gw / m, pm = p * m;                          \
        const size_t pp = (size_t)p * (size_t)p, tpp = (size_t)tp * pp, pb = (size_t)p * (size_t)src_bpp; \
        T *patch_out = out + (size_t)(y_start / pm) * (size_t)tw * (size_t)m * (size_t)m * (tpp * 3u);  \
        for (uint32_t a = 0u; a < strip_h / pm; a++) {                                                  \
            for (uint32_t b = 0u; b < tw; b++) {                                                        \
                for (uint32_t mh = 0u; mh < m; mh++) {                                                  \
                    const uint8_t *band = strip + (size_t)(a * m + mh) * (size_t)p * stride_sz;         \
                    for (uint32_t mw = 0u; mw < m; mw++, patch_out += tpp * 3u) {                       \
                        const uint8_t *s = band + (size_t)(b * m + mw) * pb;                            \
                        if (TIMG_DIRECT_APPLE_PATCH && sizeof(T) == sizeof(float) && use_nt &&             \
                            tp == 2u && (p == 14u || p == 16u)) {                                       \
                            T *dr = patch_out, *dg = dr + tpp, *db = dg + tpp;                          \
                            for (uint32_t dy = 0; dy < p; dy++, dr += p, dg += p, db += p, s += stride_sz) {\
                                NORM_PLANAR(ctx, s, src_bpp, p, dr, dg, db, simd_norm);                 \
                            }                                                                           \
                            for (uint32_t c = 0; c < 3; c++) {                                          \
                                T *base = patch_out + c * tpp;                                          \
                                memcpy(base + pp, base, pp * sizeof(T));                                \
                            }                                                                           \
                            continue;                                                                   \
                        }                                                                               \
                        if (tpp * 3u <= 3072u) {                                                        \
                            T *dr = pbuf, *dg = pbuf + tpp, *db = pbuf + tpp * 2u;                      \
                            for (uint32_t dy = 0u; dy < p; dy++, dr += p, dg += p, db += p, s += stride_sz) { \
                                NORM_PLANAR(ctx, s, src_bpp, p, dr, dg, db, simd_norm);                 \
                            }                                                                           \
                            if (sizeof(T) == sizeof(float) && tp == 2u && p == 14u &&                   \
                                timg_try_stream_patch14_pair(patch_out, pbuf, use_nt)) {                \
                                continue;                                                               \
                            }                                                                           \
                            for (uint32_t c = 0u; c < 3u; c++) {                                        \
                                T *base = pbuf + (size_t)c * tpp;                                       \
                                for (uint32_t ti = 1u; ti < tp; ti++) {                                 \
                                    memcpy(base + (size_t)ti * pp, base, pp * sizeof(T));               \
                                }                                                                       \
                            }                                                                           \
                            STORE_LINE(patch_out, pbuf, tpp * 3u, use_nt);                              \
                        } else if (p <= 32u) {                                                          \
                            T *dr = pbuf, *dg = pbuf + pp, *db = pbuf + pp * 2u;                        \
                            for (uint32_t dy = 0u; dy < p; dy++, dr += p, dg += p, db += p, s += stride_sz) { \
                                NORM_PLANAR(ctx, s, src_bpp, p, dr, dg, db, simd_norm);                 \
                            }                                                                           \
                            for (uint32_t c = 0u; c < 3u; c++) {                                        \
                                for (uint32_t ti = 0u; ti < tp; ti++) {                                 \
                                    STORE_LINE(patch_out + (size_t)c * tpp + (size_t)ti * pp,           \
                                               pbuf + (size_t)c * pp, pp, use_nt);                      \
                                }                                                                       \
                            }                                                                           \
                        } else {                                                                        \
                            T *dr0 = patch_out, *dg0 = patch_out + tpp, *db0 = patch_out + tpp * 2u;    \
                            for (uint32_t dy = 0u; dy < p; dy++, s += stride_sz) {                      \
                                for (uint32_t x0 = 0u; x0 < p; x0 += 1024u) {                           \
                                    uint32_t cn = (p - x0 < 1024u) ? (p - x0) : 1024u;                  \
                                    NORM_PLANAR(ctx, s + (size_t)x0 * (size_t)src_bpp, src_bpp, cn,     \
                                                pbuf, pbuf + 1024, pbuf + 2048, simd_norm);             \
                                    for (uint32_t ti = 0u; ti < tp; ti++) {                             \
                                        size_t toff = (size_t)ti * pp + (size_t)dy * (size_t)p + x0;    \
                                        STORE_LINE(dr0 + toff, pbuf, cn, use_nt);                       \
                                        STORE_LINE(dg0 + toff, pbuf + 1024, cn, use_nt);                \
                                        STORE_LINE(db0 + toff, pbuf + 2048, cn, use_nt);                \
                                    }                                                                   \
                                }                                                                       \
                            }                                                                           \
                        }                                                                               \
                    }                                                                                   \
                }                                                                                       \
            }                                                                                           \
        }                                                                                               \
    } else if (geo->layout == TOKS_IMG_LAYOUT_CHW) {                                                    \
        const uint32_t W = geo->padded_w;                                                               \
        const size_t plane = (size_t)W * (size_t)geo->padded_h;                                         \
        for (uint32_t dy = 0u; dy < strip_h; dy++) {                                                    \
            const uint8_t *s = strip + (size_t)dy * stride_sz;                                          \
            const size_t roff = (size_t)(y_start + dy) * (size_t)W;                                     \
            if (TIMG_DIRECT_ARM_ROWS) {                                                                 \
                NORM_PLANAR(ctx, s, src_bpp, W, out + roff, out + plane + roff,                         \
                            out + 2u * plane + roff, simd_norm);                                        \
                continue;                                                                               \
            }                                                                                           \
            for (uint32_t x0 = 0u; x0 < W; x0 += 1024u) {                                               \
                uint32_t cn = (W - x0 < 1024u) ? (W - x0) : 1024u;                                      \
                NORM_PLANAR(ctx, s + (size_t)x0 * (size_t)src_bpp, src_bpp, cn,                         \
                            pbuf, pbuf + 1024, pbuf + 2048, simd_norm);                                 \
                STORE_LINE(out + roff + x0,              pbuf,        cn, use_nt);                      \
                STORE_LINE(out + plane + roff + x0,      pbuf + 1024, cn, use_nt);                      \
                STORE_LINE(out + plane * 2u + roff + x0, pbuf + 2048, cn, use_nt);                      \
            }                                                                                           \
        }                                                                                               \
    } else {                                                                                            \
        const uint32_t gw = geo->grid_w, p = geo->patch_size;                                           \
        const size_t pb = (size_t)p * (size_t)src_bpp, pe = (size_t)p * (size_t)p * 3u;                 \
        T *patch_out = out + (size_t)(y_start / p) * (size_t)gw * pe;                                   \
        for (uint32_t py = 0u; py < strip_h / p; py++) {                                                \
            const uint8_t *band = strip + (size_t)py * (size_t)p * stride_sz;                           \
            for (uint32_t px = 0u; px < gw; px++, patch_out += pe) {                                    \
                const uint8_t *s = band + (size_t)px * pb;                                              \
                if (TIMG_DIRECT_ARM_ROWS && sizeof(T) == sizeof(float)) {                               \
                    T *d = patch_out;                                                                   \
                    for (uint32_t dy = 0; dy < p; dy++, s += stride_sz, d += (size_t)p * 3u) {          \
                        NORM_HWC(ctx, s, src_bpp, p, d, simd_norm);                                     \
                    }                                                                                   \
                    continue;                                                                           \
                }                                                                                       \
                if (p <= 32u) {                                                                         \
                    T *d = pbuf;                                                                        \
                    for (uint32_t dy = 0u; dy < p; dy++, s += stride_sz, d += (size_t)p * 3u) {         \
                        NORM_HWC(ctx, s, src_bpp, p, d, simd_norm);                                     \
                    }                                                                                   \
                    STORE_LINE(patch_out, pbuf, pe, use_nt);                                            \
                } else {                                                                                \
                    T *d = patch_out;                                                                   \
                    for (uint32_t dy = 0u; dy < p; dy++, s += stride_sz) {                              \
                        for (uint32_t x0 = 0u; x0 < p; x0 += 1024u) {                                   \
                            uint32_t cn = (p - x0 < 1024u) ? (p - x0) : 1024u;                          \
                            NORM_HWC(ctx, s + (size_t)x0 * (size_t)src_bpp, src_bpp, cn, pbuf, simd_norm); \
                            STORE_LINE(d, pbuf, (size_t)cn * 3u, use_nt); d += (size_t)cn * 3u;         \
                        }                                                                               \
                    }                                                                                   \
                }                                                                                       \
            }                                                                                           \
        }                                                                                               \
        if (y_start + strip_h == geo->padded_h) {                                                       \
            uint64_t np = (uint64_t)geo->grid_h * (uint64_t)geo->grid_w;                                \
            if ((uint64_t)ctx->max_patches > np) {                                                      \
                ZERO_LINE(out + (size_t)np * pe, (size_t)((uint64_t)ctx->max_patches - np) * pe, use_nt); \
            }                                                                                           \
        }                                                                                               \
    }                                                                                                   \
}

TIMG_PATCHIFY_STRIP_IMPL(timg_patchify_strip_f32, float, timg_use_simd_norm(ctx), timg_norm_row_planar_f32, timg_norm_row_hwc_f32,
                         timg_store_f32_line, timg_zero_f32_line)
TIMG_PATCHIFY_STRIP_IMPL(timg_patchify_strip_bf16, uint16_t, 0u, timg_norm_row_planar_bf16, timg_norm_row_hwc_bf16,
                         timg_store_u16_line, timg_zero_u16_line)
#undef timg_try_patch14_f32
#undef TIMG_DIRECT_ARM_ROWS
#undef TIMG_DIRECT_APPLE_PATCH
#undef TIMG_PATCHIFY_STRIP_IMPL

TOKS_IMG_API int64_t toks_img_patchify_f32(const toks_img_ctx *ctx, const toks_img_geo *geo,
                                           const uint8_t *rgb, uint64_t stride, float *out, uint64_t cap_elems)
{
    uint64_t need_elems = 0ull;
    int64_t rc = timg_validate_patchify(ctx, geo, rgb, stride, out, cap_elems, &need_elems);
    if (rc != 0) { return rc; }
    const int use_nt = timg_use_nt_stores(ctx, need_elems * sizeof(float));
    timg_patchify_strip_f32(ctx, geo, rgb, stride, 3u, 0u, geo->padded_h, out, use_nt);
    timg_nt_fence(use_nt);
    return (int64_t)need_elems;
}

TOKS_IMG_API int64_t toks_img_patchify_bf16(const toks_img_ctx *ctx, const toks_img_geo *geo,
                                            const uint8_t *rgb, uint64_t stride, uint16_t *out, uint64_t cap_elems)
{
    uint64_t need_elems = 0ull;
    int64_t rc = timg_validate_patchify(ctx, geo, rgb, stride, out, cap_elems, &need_elems);
    if (rc != 0) { return rc; }
    const int use_nt = timg_use_nt_stores(ctx, need_elems * sizeof(uint16_t));
    timg_patchify_strip_bf16(ctx, geo, rgb, stride, 3u, 0u, geo->padded_h, out, use_nt);
    timg_nt_fence(use_nt);
    return (int64_t)need_elems;
}

/* ---- unified fused zero-frame-alloc streaming pipeline (timg_stream_encode) -------------------------- */

typedef struct timg_src_puller {
    const timg_stream_src *src;
    const uint8_t *direct_pix;
    uint8_t *buf;
    size_t   pitch;
    uint32_t cap_rows, cur_sy, pos, n_avail, pulled;
} timg_src_puller;

static int64_t timg_puller_ensure(timg_src_puller *p, uint32_t sy, uint32_t want_rows)
{
    if (sy >= p->src->h) { return TOKS_IMG_E_FORMAT; }
    if (p->direct_pix != NULL) { p->cur_sy = sy; return 0; }
    if (sy < p->cur_sy) { return TOKS_IMG_E_FORMAT; }
    if (sy > p->cur_sy) {
        uint32_t skip = sy - p->cur_sy, take = (skip < p->n_avail) ? skip : p->n_avail;
        p->pos += take; p->n_avail -= take; p->cur_sy += take; skip -= take;
        if (skip > 0u) {
            p->pos = p->n_avail = 0u;
            while (skip > 0u) {
                uint32_t req = (skip < p->cap_rows) ? skip : p->cap_rows, got = 0u;
                if (req > p->src->h - p->pulled) { return TOKS_IMG_E_FORMAT; }
                int64_t rc = p->src->next_rows(p->src->ud, p->buf, req, &got);
                if (rc != 0) { return rc; }
                if (got == 0u || got > req) { return TOKS_IMG_E_FORMAT; }
                p->pulled += got; p->cur_sy += got; skip -= got;
            }
        }
    }
    uint32_t max_from = p->src->h - sy;
    if (want_rows > max_from) { want_rows = max_from; }
    if (want_rows > p->cap_rows) { want_rows = p->cap_rows; }
    if (p->n_avail < want_rows) {
        if (p->pos > 0u && p->n_avail > 0u) { memmove(p->buf, p->buf + (size_t)p->pos * p->pitch, (size_t)p->n_avail * p->pitch); }
        p->pos = 0u;
        while (p->n_avail < want_rows) {
            uint32_t room = p->cap_rows - p->n_avail, rem = p->src->h - p->pulled;
            uint32_t req = (room < rem) ? room : rem, got = 0u;
            if (req == 0u) { return TOKS_IMG_E_FORMAT; }
            int64_t rc = p->src->next_rows(p->src->ud, p->buf + (size_t)p->n_avail * p->pitch, req, &got);
            if (rc != 0) { return rc; }
            if (got == 0u || got > req) { return TOKS_IMG_E_FORMAT; }
            p->n_avail += got; p->pulled += got;
        }
    }
    return 0;
}

static inline const uint8_t *timg_puller_ptr(const timg_src_puller *p)
{
    return (p->direct_pix != NULL) ? (p->direct_pix + (size_t)p->cur_sy * p->pitch)
                                   : (p->buf + (size_t)p->pos * p->pitch);
}

static inline void timg_puller_consume(timg_src_puller *p, uint32_t n)
{
    if (p->direct_pix != NULL) { p->cur_sy += n; return; }
    p->pos += n; p->n_avail -= n; p->cur_sy += n;
}

static int64_t timg_puller_drain(timg_src_puller *p)
{
    if (p->direct_pix != NULL) { return 0; }
    while (p->pulled < p->src->h) {
        uint32_t rem = p->src->h - p->pulled, req = (rem < p->cap_rows) ? rem : p->cap_rows, got = 0u;
        int64_t rc = p->src->next_rows(p->src->ud, p->buf, req, &got);
        if (rc != 0) { return rc; }
        if (got == 0u || got > req) { return TOKS_IMG_E_FORMAT; }
        p->pulled += got;
    }
    return 0;
}

static inline void timg_stream_flush_strip(const toks_img_ctx *ctx, const toks_img_geo *geo,
                                           const uint8_t *strip, uint64_t strip_stride, uint32_t strip_bpp,
                                           uint32_t y_base, uint32_t strip_h, int out_kind, void *out, int use_nt)
{
    if (out_kind == TIMG_OUT_F32) {
        timg_patchify_strip_f32(ctx, geo, strip, strip_stride, strip_bpp, y_base, strip_h, (float *)out, use_nt);
    } else {
        timg_patchify_strip_bf16(ctx, geo, strip, strip_stride, strip_bpp, y_base, strip_h, (uint16_t *)out, use_nt);
    }
}

static inline const uint8_t *timg_stream_prep_h_batch(const toks_img_ctx *ctx, const toks_img_raw *raw_meta,
                                                      const timg_emit_luts *prep_luts, const uint8_t *raw_batch,
                                                      size_t src_pitch, uint8_t *prep_rows, size_t in_row_bytes,
                                                      uint32_t sy0, uint32_t batch, int need_prep, int torch_rgbx)
{
    if (!need_prep) { return raw_batch; }
    if (torch_rgbx && raw_meta->mode != TOKS_IMG_MODE_RGB) {
        for (uint32_t bi = 0u; bi < batch; bi++) {
            timg_emit_rows(ctx, raw_meta, prep_luts, raw_batch + (size_t)bi * src_pitch, raw_meta->w, 1u, 1,
                           prep_rows + (size_t)bi * in_row_bytes, (uint64_t)in_row_bytes, 4u, sy0 + bi);
        }
    } else {
        for (uint32_t bi = 0u; bi < batch; bi++) {
            timg_expand_src_row(ctx, raw_meta->mode, raw_batch + (size_t)bi * src_pitch,
                                raw_meta->w, prep_rows + (size_t)bi * in_row_bytes);
        }
    }
    return prep_rows;
}

static inline void timg_stream_sink_row(const toks_img_ctx *ctx, const toks_img_geo *geo, const toks_img_raw *raw_meta,
                                        const timg_emit_luts *out_luts, const uint8_t *v_row, size_t out_row_bytes,
                                        uint32_t yy, int out_kind, int torch_rgbx, int direct_rgbx_out, int already_in_strip,
                                        uint8_t *strip, size_t strip_stride, uint32_t strip_h,
                                        uint32_t *strip_y, uint32_t *y_base, void *out, uint64_t rgb_stride, int use_nt)
{
    const uint32_t nw = geo->resized_w, pw = geo->padded_w;
    if (out_kind == TIMG_OUT_RGB8) {
        uint8_t *drow = (uint8_t *)out + (size_t)yy * (size_t)rgb_stride;
        if (torch_rgbx || raw_meta->mode == TOKS_IMG_MODE_RGB) {
            timg_emit_rgbx_to_rgb3(ctx, v_row, nw, 1u, drow, rgb_stride);
        } else {
            timg_emit_rows(ctx, raw_meta, out_luts, v_row, nw, 1u, 0, drow, rgb_stride, 3u, yy);
        }
        if (pw > nw) { memset(drow + (size_t)nw * 3u, 0, (size_t)(pw - nw) * 3u); }
        return;
    }
    if (!already_in_strip) {
        uint8_t *srow = strip + (size_t)(*strip_y) * strip_stride;
        if (direct_rgbx_out) { memcpy(srow, v_row, out_row_bytes); }
        else { timg_emit_rows(ctx, raw_meta, out_luts, v_row, nw, 1u, 0, srow, (uint64_t)strip_stride, 4u, yy); }
    }
    if (++(*strip_y) == strip_h) {
        timg_stream_flush_strip(ctx, geo, strip, (uint64_t)strip_stride, 4u, *y_base, strip_h, out_kind, out, use_nt);
        *y_base += strip_h; *strip_y = 0u;
    }
}

static int64_t timg_stream_encode_ex(const toks_img_ctx *ctx, const timg_stream_src *src,
                                     const toks_img_geo *geo, int out_kind, void *out, uint64_t cap,
                                     uint64_t rgb_stride_override, const uint8_t *direct_pix)
{
    if (ctx == NULL || src == NULL || geo == NULL || out == NULL ||
        (direct_pix == NULL && src->next_rows == NULL) ||
        (out_kind != TIMG_OUT_RGB8 && out_kind != TIMG_OUT_F32 && out_kind != TIMG_OUT_BF16) ||
        src->w == 0u || src->h == 0u || geo->resized_w == 0u || geo->resized_h == 0u ||
        geo->padded_w == 0u || geo->padded_h == 0u ||
        src->mode < TOKS_IMG_MODE_1 || src->mode > TOKS_IMG_MODE_CMYK ||
        ctx->bg_pattern > TOKS_IMG_BG_CHESSBOARD ||
        (ctx->bg_stage != TOKS_IMG_BG_AFTER_RESIZE && ctx->bg_stage != TOKS_IMG_BG_BEFORE_RESIZE)) {
        return TOKS_IMG_E_ARG;
    }
    if (src->w > (uint32_t)INT32_MAX || src->h > (uint32_t)INT32_MAX ||
        geo->resized_w > (uint32_t)INT32_MAX || geo->resized_h > (uint32_t)INT32_MAX ||
        (uint64_t)src->w * (uint64_t)src->h > TOKS_IMG_MAX_PIXELS ||
        (uint64_t)geo->resized_w * (uint64_t)geo->resized_h > TOKS_IMG_MAX_PIXELS) {
        return TOKS_IMG_E_LIMIT;
    }
    if ((ctx->do_center_crop != 0u && (geo->resized_w != geo->padded_w || geo->resized_h != geo->padded_h)) ||
        geo->padded_w < geo->resized_w || geo->padded_h < geo->resized_h ||
        (ctx->resample != TOKS_IMG_RESAMPLE_PIL_BICUBIC && ctx->resample != TOKS_IMG_RESAMPLE_PIL_BILINEAR &&
         ctx->resample != TOKS_IMG_RESAMPLE_TORCH_U8_BICUBIC_AA && ctx->resample != TOKS_IMG_RESAMPLE_TORCH_U8_BILINEAR_AA) ||
        (src->is_rgbx != 0u && src->mode != TOKS_IMG_MODE_RGB) ||
        (src->mode == TOKS_IMG_MODE_P && src->pal == NULL)) {
        return TIMG_STREAM_FALLBACK;
    }
    const int is_pil = (ctx->resample == TOKS_IMG_RESAMPLE_PIL_BICUBIC || ctx->resample == TOKS_IMG_RESAMPLE_PIL_BILINEAR);
    if (is_pil && (src->pcore != 0u || src->mode == TOKS_IMG_MODE_1 ||
                   src->mode == TOKS_IMG_MODE_P || src->mode == TOKS_IMG_MODE_I16 ||
                   ((uint64_t)src->h > 100ull * (uint64_t)src->w && src->h != geo->resized_h) ||
                   (ctx->bg_stage == TOKS_IMG_BG_BEFORE_RESIZE && src->mode != TOKS_IMG_MODE_RGB))) {
        return TIMG_STREAM_FALLBACK;
    }

    uint64_t need_out = 0ull, rgb_stride = 0ull;
    if (out_kind == TIMG_OUT_RGB8) {
        uint64_t px = 0ull;
        if (!timg_mul_u64((uint64_t)geo->padded_w, (uint64_t)geo->padded_h, &px) ||
            !timg_mul_u64(px, 3ull, &need_out) || need_out > (uint64_t)INT64_MAX) { return TOKS_IMG_E_LIMIT; }
        if (rgb_stride_override != 0ull) { rgb_stride = rgb_stride_override; }
        else {
            if (geo->rgb_bytes != need_out) { return TOKS_IMG_E_ARG; }
            if (cap < need_out) { return TOKS_IMG_E_CAP; }
            rgb_stride = (uint64_t)geo->padded_w * 3ull;
        }
    } else {
        int64_t vrc = timg_validate_geo_tensor(ctx, geo, cap, &need_out);
        if (vrc != 0) { return vrc; }
    }

    const uint32_t w = src->w, h = src->h, nw = geo->resized_w, nh = geo->resized_h;
    const uint32_t pw = geo->padded_w, ph = geo->padded_h;
    const int need_h = (w != nw), need_v = (h != nh);
    const int quant = is_pil ? 1 : 2, torch_rgbx = (quant == 2);
    const int filter_kind = (ctx->resample == TOKS_IMG_RESAMPLE_PIL_BILINEAR ||
                             ctx->resample == TOKS_IMG_RESAMPLE_TORCH_U8_BILINEAR_AA) ? 1 : 0;

    uint32_t strip_h = 1u;
    if (out_kind != TIMG_OUT_RGB8) {
        if (geo->layout == TOKS_IMG_LAYOUT_PATCH_CHW || geo->layout == TOKS_IMG_LAYOUT_PATCH_HWC_PAD) { strip_h = geo->patch_size; }
        else if (geo->layout == TOKS_IMG_LAYOUT_PATCH_MERGE2_TCHW) {
            uint64_t pm = (uint64_t)geo->patch_size * (uint64_t)ctx->merge_size;
            if (pm == 0ull || pm > (uint64_t)ph) { return TIMG_STREAM_FALLBACK; }
            strip_h = (uint32_t)pm;
        }
        if (strip_h == 0u || (ph % strip_h) != 0u) { return TIMG_STREAM_FALLBACK; }
    }

    const uint64_t elem_bytes = (out_kind == TIMG_OUT_F32) ? 4ull : (out_kind == TIMG_OUT_BF16) ? 2ull : 1ull;
    const int use_nt = (out_kind != TIMG_OUT_RGB8) && timg_use_nt_stores(ctx, need_out * elem_bytes);

    toks_img_raw raw_meta = {0};
    raw_meta.w = w; raw_meta.h = h; raw_meta.mode = src->mode;
    raw_meta.has_trns = src->has_trns; raw_meta.trns_v = src->trns_v; raw_meta.pcore = src->pcore;
    if (src->mode == TOKS_IMG_MODE_P) { memcpy(raw_meta.pal, src->pal, 1024u); }

    const uint32_t src_bpp = src->is_rgbx ? 4u : timg_mode_bpp(src->mode), pull_cap = 16u;
    const size_t src_pitch = (size_t)w * (size_t)src_bpp;

    /* ---- Fast path 1: Same-size (w == nw && h == nh), zero resizer ring ---- */
    if (!need_h && !need_v) {
        int64_t rc = 0;
        if (out_kind == TIMG_OUT_RGB8) {
            uint8_t *dst_u8 = (uint8_t *)out, *pull_buf = NULL;
            const int direct_rgb = (direct_pix == NULL && src->mode == TOKS_IMG_MODE_RGB &&
                                    !src->is_rgbx && pw == nw && rgb_stride == (uint64_t)nw * 3ull);
            if (!direct_rgb && direct_pix == NULL) {
                uint64_t pb = 0ull;
                if (!timg_mul_u64((uint64_t)pull_cap, (uint64_t)src_pitch, &pb)) { return TOKS_IMG_E_LIMIT; }
                if ((rc = timg_alloc_buf(pb, &pull_buf)) != 0) { return rc; }
            }
            timg_emit_luts same_luts;
            if (!direct_rgb && !src->is_rgbx) { timg_emit_luts_init(ctx, &raw_meta, 1, &same_luts); }
            for (uint32_t y = 0u; y < nh; ) {
                uint32_t rem = nh - y, req = (rem < pull_cap) ? rem : pull_cap, got = req;
                uint8_t *d = dst_u8 + (size_t)y * (size_t)rgb_stride;
                if (direct_rgb) {
                    got = 0u;
                    if ((rc = src->next_rows(src->ud, d, req, &got)) != 0) { return rc; }
                    if (got == 0u || got > req) { return TOKS_IMG_E_FORMAT; }
                } else {
                    const uint8_t *sptr = (direct_pix != NULL) ? (direct_pix + (size_t)y * src_pitch) : pull_buf;
                    if (direct_pix == NULL) {
                        got = 0u;
                        if ((rc = src->next_rows(src->ud, pull_buf, req, &got)) != 0) { free(pull_buf); return rc; }
                        if (got == 0u || got > req) { free(pull_buf); return TOKS_IMG_E_FORMAT; }
                    }
                    if (src->is_rgbx) { timg_emit_rgbx_to_rgb3(ctx, sptr, nw, got, d, rgb_stride); }
                    else { timg_emit_rows(ctx, &raw_meta, &same_luts, sptr, nw, got, 1, d, rgb_stride, 3u, y); }
                    if (pw > nw) {
                        for (uint32_t bi = 0u; bi < got; bi++) {
                            memset(d + (size_t)bi * (size_t)rgb_stride + (size_t)nw * 3u, 0, (size_t)(pw - nw) * 3u);
                        }
                    }
                }
                y += got;
            }
            free(pull_buf);
            for (uint32_t y = nh; y < ph; y++) { memset(dst_u8 + (size_t)y * (size_t)rgb_stride, 0, (size_t)pw * 3u); }
            return (int64_t)need_out;
        }

        const uint32_t strip_bpp = (src->mode == TOKS_IMG_MODE_RGB && !src->is_rgbx) ? 3u : 4u;
        uint64_t ss64 = 0ull, sb64 = 0ull;
        if (!timg_mul_u64((uint64_t)pw, (uint64_t)strip_bpp, &ss64) ||
            !timg_mul_u64((uint64_t)strip_h, ss64, &sb64)) { return TOKS_IMG_E_LIMIT; }
        if (sb64 > (16ull << 20)) { return TIMG_STREAM_FALLBACK; }
        uint8_t *strip = (uint8_t *)calloc(1u, (size_t)sb64), *pull_buf = NULL;
        if (strip == NULL) { return TOKS_IMG_E_NOMEM; }

        const int direct_pull = direct_pix == NULL && src->mode == TOKS_IMG_MODE_RGB &&
                                strip_bpp == src_bpp && (pw == nw || src->next_strided != NULL);
        if (!direct_pull && direct_pix == NULL) {
            uint64_t pb = 0ull;
            if (!timg_mul_u64((uint64_t)pull_cap, (uint64_t)src_pitch, &pb)) { free(strip); return TOKS_IMG_E_LIMIT; }
            if ((rc = timg_alloc_buf(pb, &pull_buf)) != 0) { free(strip); return rc; }
        }
        timg_emit_luts same_luts;
        if (!direct_pull && src->mode != TOKS_IMG_MODE_RGB) { timg_emit_luts_init(ctx, &raw_meta, 1, &same_luts); }
        uint32_t strip_y = 0u, y_base = 0u;
        if (direct_pull) {
            for (; y_base < ph; y_base += strip_h) {
                uint32_t real = (y_base < nh) ? ((nh - y_base < strip_h) ? (nh - y_base) : strip_h) : 0u;
                for (uint32_t f = 0u; f < real; ) {
                    uint32_t req = real - f, got = 0u;
                    uint8_t *d = strip + (size_t)f * (size_t)ss64;
                    rc = (pw != nw) ? src->next_strided(src->ud, d, (size_t)ss64, req, &got)
                                    : src->next_rows(src->ud, d, req, &got);
                    if (rc != 0) { free(strip); return rc; }
                    if (got == 0u || got > req) { free(strip); return TOKS_IMG_E_FORMAT; }
                    f += got;
                }
                if (real < strip_h) { memset(strip + (size_t)real * (size_t)ss64, 0, (size_t)(strip_h - real) * (size_t)ss64); }
                timg_stream_flush_strip(ctx, geo, strip, ss64, strip_bpp, y_base, strip_h, out_kind, out, use_nt);
            }
        } else {
            for (uint32_t y = 0u; y < nh; ) {
                uint32_t rem = nh - y, req = (rem < pull_cap) ? rem : pull_cap, got = req;
                const uint8_t *sptr = (direct_pix != NULL) ? (direct_pix + (size_t)y * src_pitch) : pull_buf;
                if (direct_pix == NULL) {
                    got = 0u;
                    if ((rc = src->next_rows(src->ud, pull_buf, req, &got)) != 0) { free(pull_buf); free(strip); return rc; }
                    if (got == 0u || got > req) { free(pull_buf); free(strip); return TOKS_IMG_E_FORMAT; }
                }
                for (uint32_t bi = 0u; bi < got; bi++) {
                    uint8_t *drow = strip + (size_t)strip_y * (size_t)ss64;
                    const uint8_t *srow = sptr + (size_t)bi * src_pitch;
                    if (src->mode == TOKS_IMG_MODE_RGB && strip_bpp == src_bpp) { memcpy(drow, srow, (size_t)nw * (size_t)strip_bpp); }
                    else { timg_emit_rows(ctx, &raw_meta, &same_luts, srow, nw, 1u, 1, drow, ss64, strip_bpp, y + bi); }
                    if (++strip_y == strip_h) {
                        timg_stream_flush_strip(ctx, geo, strip, ss64, strip_bpp, y_base, strip_h, out_kind, out, use_nt);
                        y_base += strip_h; strip_y = 0u;
                    }
                }
                y += got;
            }
            while (y_base < ph) {
                if (strip_y < strip_h) { memset(strip + (size_t)strip_y * (size_t)ss64, 0, (size_t)(strip_h - strip_y) * (size_t)ss64); }
                timg_stream_flush_strip(ctx, geo, strip, ss64, strip_bpp, y_base, strip_h, out_kind, out, use_nt);
                y_base += strip_h; strip_y = 0u;
            }
        }
        free(pull_buf); free(strip); timg_nt_fence(use_nt);
        return (int64_t)need_out;
    }

    /* ---- Resizing paths (2-axis, H-only, or V-only) ---- */
    const uint32_t bpp = (!torch_rgbx && src->mode == TOKS_IMG_MODE_L) ? 1u : 4u;
    const int need_prep = !(src->is_rgbx != 0u || (!torch_rgbx && (src->mode == TOKS_IMG_MODE_L || src->mode == TOKS_IMG_MODE_CMYK)));
    const int direct_rgbx_out = (out_kind != TIMG_OUT_RGB8) && (torch_rgbx || src->mode == TOKS_IMG_MODE_RGB);
    const size_t in_row_bytes = (size_t)w * (size_t)bpp, out_row_bytes = (size_t)nw * (size_t)bpp;

    timg_co co_h = {0}, co_v = {0};
#if defined(TIMG_JPEG_NATIVE)
    jpeg_long_weights *long_weights = NULL;
    unsigned long_width = 0;
#if defined(TIMG_JPEG_I8MM)
    jpeg_matrix_pair *matrix_pairs = NULL;
#endif
#endif
    jpeg_filter_group *filter_groups = NULL;
    uint8_t *pull_buf = NULL, *prep_rows = NULL, *ring = NULL, *work_buf = NULL, *strip = NULL;
    const uint8_t **row_ptrs = NULL;
    int64_t rc = 0;

    if (need_h && (rc = timg_co_build(w, nw, quant, filter_kind, &co_h)) != 0) { goto cleanup; }
    if (need_v && (rc = timg_co_build(h, nh, quant, filter_kind, &co_v)) != 0) { goto cleanup; }
#if defined(TIMG_JPEG_NATIVE)
    if (need_h && need_v && filter_kind == 0 && src->next_strided) {
        if (src->is_rgbx) filter_groups = jpeg_make_filter_groups(ctx, &co_h);
        if (quant == 2) {
#if defined(TIMG_JPEG_I8MM)
            matrix_pairs = jpeg_matrix_filter(ctx, &co_h, &long_width);
            if (!matrix_pairs)
#endif
                long_weights = jpeg_long_filter(ctx, &co_h, &long_width);
        }
    }
#endif
    if (direct_pix == NULL) {
        uint64_t pb = 0ull;
        if (!timg_mul_u64((uint64_t)pull_cap, (uint64_t)src_pitch, &pb)) { rc = TOKS_IMG_E_LIMIT; goto cleanup; }
        if ((rc = timg_alloc_buf(pb, &pull_buf)) != 0) { goto cleanup; }
    }
    timg_src_puller puller = { src, direct_pix, pull_buf, src_pitch, pull_cap, 0u, 0u, 0u, 0u };

    size_t strip_stride = 0u;
    if (out_kind != TIMG_OUT_RGB8) {
        uint64_t ss64 = 0ull, sb64 = 0ull;
        if (!timg_mul_u64((uint64_t)pw, 4ull, &ss64) || !timg_mul_u64((uint64_t)strip_h, ss64, &sb64)) {
            rc = TOKS_IMG_E_LIMIT; goto cleanup;
        }
        if (sb64 > (16ull << 20)) { rc = TIMG_STREAM_FALLBACK; goto cleanup; }
        strip_stride = (size_t)ss64;
        if ((strip = (uint8_t *)calloc(1u, (size_t)sb64)) == NULL) { rc = TOKS_IMG_E_NOMEM; goto cleanup; }
    }

    timg_emit_luts prep_luts, out_luts;
    if (torch_rgbx && src->mode != TOKS_IMG_MODE_RGB) { timg_emit_luts_init(ctx, &raw_meta, 1, &prep_luts); }
    if (!torch_rgbx && src->mode != TOKS_IMG_MODE_RGB) { timg_emit_luts_init(ctx, &raw_meta, 0, &out_luts); }

    uint32_t strip_y = 0u, y_base = 0u;

    if (need_h && need_prep) {
        uint64_t prep_bytes = 0ull;
        if (!timg_mul_u64((uint64_t)in_row_bytes, 4ull, &prep_bytes)) { rc = TOKS_IMG_E_LIMIT; goto cleanup; }
        if ((rc = timg_alloc_buf(prep_bytes, &prep_rows)) != 0) { goto cleanup; }
    }

    if (!need_v) {
        uint64_t wb = 0ull;
        if (!timg_mul_u64((uint64_t)out_row_bytes, 4ull, &wb)) { rc = TOKS_IMG_E_LIMIT; goto cleanup; }
        if ((rc = timg_alloc_buf(wb, &work_buf)) != 0) { goto cleanup; }
        for (uint32_t yy = 0u; yy < nh; ) {
            uint32_t batch = (nh - yy >= 4u) ? 4u : (nh - yy);
            if ((rc = timg_puller_ensure(&puller, yy, batch)) != 0) { goto cleanup; }
            const uint8_t *h_src = timg_stream_prep_h_batch(
                ctx, &raw_meta, &prep_luts, timg_puller_ptr(&puller), src_pitch,
                prep_rows, in_row_bytes, yy, batch, need_prep, torch_rgbx);
            if (direct_rgbx_out && pw == nw && strip_y + batch <= strip_h) {
                timg_h8(ctx, h_src, strip + (size_t)strip_y * strip_stride, batch, bpp, &co_h);
                timg_puller_consume(&puller, batch);
                strip_y += batch;
                if (strip_y == strip_h) {
                    timg_stream_flush_strip(ctx, geo, strip, (uint64_t)strip_stride, 4u, y_base, strip_h, out_kind, out, use_nt);
                    y_base += strip_h; strip_y = 0u;
                }
            } else {
                timg_h8(ctx, h_src, work_buf, batch, bpp, &co_h);
                timg_puller_consume(&puller, batch);
                for (uint32_t bi = 0u; bi < batch; bi++) {
                    timg_stream_sink_row(ctx, geo, &raw_meta, &out_luts, work_buf + (size_t)bi * out_row_bytes,
                                         out_row_bytes, yy + bi, out_kind, torch_rgbx, direct_rgbx_out, 0,
                                         strip, strip_stride, strip_h, &strip_y, &y_base, out, rgb_stride, use_nt);
                }
            }
            yy += batch;
        }
    } else {
        int32_t ybox_last = 0, prev_ymin = 0;
        for (uint32_t yy = 0u; yy < nh; yy++) {
            int32_t ym = co_v.bounds[(size_t)yy * 2u], cnt = co_v.bounds[(size_t)yy * 2u + 1u];
            if (ym < prev_ymin || cnt < 0 || ym > (int32_t)h - cnt) { rc = TOKS_IMG_E_LIMIT; goto cleanup; }
            prev_ymin = ym;
            if (ym + cnt > ybox_last) { ybox_last = ym + cnt; }
        }
        const size_t ksize_v = (size_t)(uint32_t)co_v.ksize, ksize2_v = (size_t)(uint32_t)co_v.ksize2;
        size_t ring_cap = ksize_v + 8u;
#if defined(TIMG_ARCH_ARM64)
        /* Keep four-row horizontal batches intact when the ring wraps. */
        if (need_h && src->next_strided && co_h.kk_i16 && w > nw && nw >= 256)
            ring_cap = (ring_cap + 3u) & ~(size_t)3u;
#endif
        uint64_t ring_bytes = 0ull;
        if (!timg_mul_u64((uint64_t)ring_cap, (uint64_t)out_row_bytes, &ring_bytes)) { rc = TOKS_IMG_E_LIMIT; goto cleanup; }
        if ((rc = timg_alloc_buf(ring_bytes, &ring)) != 0) { goto cleanup; }
        if (!direct_rgbx_out && (rc = timg_alloc_buf((uint64_t)out_row_bytes, &work_buf)) != 0) { goto cleanup; }
        if ((row_ptrs = (const uint8_t **)malloc(ksize_v * sizeof(const uint8_t *))) == NULL) { rc = TOKS_IMG_E_NOMEM; goto cleanup; }

        int32_t next_sy = co_v.bounds[0];
        for (uint32_t yy = 0u; yy < nh; yy++) {
            int32_t ymin = co_v.bounds[(size_t)yy * 2u], count = co_v.bounds[(size_t)yy * 2u + 1u];
            if (ymin > next_sy) { next_sy = ymin; }
            while (next_sy < ymin + count) {
                size_t slot0 = (size_t)(uint32_t)next_sy % ring_cap;
                if (!need_h && !need_prep && src->next_strided && direct_pix == NULL &&
                    puller.pulled == (uint32_t)next_sy && !puller.n_avail) {
                    size_t room = ring_cap - (size_t)(next_sy - ymin);
                    if (room > ring_cap - slot0) room = ring_cap - slot0;
                    uint32_t batch = (uint32_t)(ybox_last - next_sy), got = 0;
                    if (batch > room) batch = (uint32_t)room;
                    rc = src->next_strided(src->ud, ring + slot0 * out_row_bytes, out_row_bytes, batch, &got);
                    if (rc != 0) goto cleanup;
                    if (!got || got > batch) { rc = TOKS_IMG_E_FORMAT; goto cleanup; }
                    puller.pulled += got;
                    puller.cur_sy += got;
                    next_sy += (int32_t)got;
                } else if (need_h) {
                    size_t avail = (size_t)(uint32_t)(ybox_last - next_sy);
                    size_t av_end = ring_cap - slot0, av_win = ring_cap - (size_t)(uint32_t)(next_sy - ymin);
                    if (av_end < avail) { avail = av_end; }
                    if (av_win < avail) { avail = av_win; }
                    uint32_t batch = (avail >= 4u) ? 4u : (uint32_t)avail;
                    if ((rc = timg_puller_ensure(&puller, (uint32_t)next_sy, batch)) != 0) { goto cleanup; }
                    const uint8_t *h_src = timg_stream_prep_h_batch(
                        ctx, &raw_meta, &prep_luts, timg_puller_ptr(&puller), src_pitch,
                        prep_rows, in_row_bytes, (uint32_t)next_sy, batch, need_prep, torch_rgbx);
                    uint8_t *destination = ring + slot0 * out_row_bytes;
#if defined(TIMG_JPEG_NATIVE)
                    if (long_width) {
#if defined(TIMG_JPEG_REUSE_ROWS)
                        if (!jpeg_reuse_horizontal(ctx, h_src, destination, batch, &co_h))
#endif
                            jpeg_long_rows(
#if defined(TIMG_JPEG_I8MM)
                                matrix_pairs,
#endif
                                long_weights, long_width, h_src, destination, batch, &co_h);
                    } else
#endif
                    if (src->next_strided && src->is_rgbx) {
                        jpeg_horizontal_rows(ctx, h_src, destination, batch, &co_h, filter_groups);
                    } else {
                        timg_h8(ctx, h_src, destination, batch, bpp, &co_h);
                    }
                    timg_puller_consume(&puller, batch);
                    next_sy += (int32_t)batch;
                } else {
                    if ((rc = timg_puller_ensure(&puller, (uint32_t)next_sy, 1u)) != 0) { goto cleanup; }
                    const uint8_t *srow = timg_puller_ptr(&puller);
                    uint8_t *rslot = ring + slot0 * out_row_bytes;
                    if (!need_prep) { memcpy(rslot, srow, out_row_bytes); }
                    else if (torch_rgbx && src->mode != TOKS_IMG_MODE_RGB) {
                        timg_emit_rows(ctx, &raw_meta, &prep_luts, srow, w, 1u, 1, rslot, (uint64_t)out_row_bytes, 4u, (uint32_t)next_sy);
                    } else { timg_expand_src_row(ctx, src->mode, srow, w, rslot); }
                    timg_puller_consume(&puller, 1u);
                    next_sy += 1;
                }
            }
            for (int32_t t = 0; t < count; t++) { row_ptrs[t] = ring + ((size_t)(uint32_t)(ymin + t) % ring_cap) * out_row_bytes; }
            uint8_t *v_dst = direct_rgbx_out ? (strip + (size_t)strip_y * strip_stride) : work_buf;
            if (co_v.kk_i16 != NULL) {
                timg_v8_i16_row(ctx, row_ptrs, count, co_v.kk_i16 + (size_t)yy * ksize2_v, co_v.shift_p, v_dst, out_row_bytes, src->next_strided != NULL);
            } else {
                timg_v8_row(ctx, row_ptrs, count, co_v.kk_i32 + (size_t)yy * ksize_v, v_dst, out_row_bytes);
            }
            timg_stream_sink_row(ctx, geo, &raw_meta, &out_luts, v_dst, out_row_bytes, yy, out_kind,
                                 torch_rgbx, direct_rgbx_out, direct_rgbx_out,
                                 strip, strip_stride, strip_h, &strip_y, &y_base, out, rgb_stride, use_nt);
        }
    }

    if (out_kind == TIMG_OUT_RGB8) {
        for (uint32_t y = nh; y < ph; y++) { memset((uint8_t *)out + (size_t)y * (size_t)rgb_stride, 0, (size_t)pw * 3u); }
    } else {
        while (y_base < ph) {
            if (strip_y < strip_h) { memset(strip + (size_t)strip_y * strip_stride, 0, (size_t)(strip_h - strip_y) * strip_stride); }
            timg_stream_flush_strip(ctx, geo, strip, (uint64_t)strip_stride, 4u, y_base, strip_h, out_kind, out, use_nt);
            y_base += strip_h; strip_y = 0u;
        }
    }
    rc = timg_puller_drain(&puller);

cleanup:
#if defined(TIMG_JPEG_NATIVE)
    free(long_weights);
#if defined(TIMG_JPEG_I8MM)
    free(matrix_pairs);
#endif
#endif
    free(filter_groups);
    free((void *)row_ptrs); free(strip); free(work_buf); free(ring); free(prep_rows); free(pull_buf);
    timg_co_free(&co_h); timg_co_free(&co_v);
    timg_nt_fence(use_nt);
    return (rc != 0) ? rc : (int64_t)need_out;
}

int64_t timg_stream_encode(const toks_img_ctx *ctx, const timg_stream_src *src,
                           const toks_img_geo *geo, int out_kind, void *out, uint64_t cap)
{
    return timg_stream_encode_ex(ctx, src, geo, out_kind, out, cap, 0ull, NULL);
}

/* Already-decoded pixels can feed the resizer directly at their original pitch. */
int64_t timg_stream_raw(const toks_img_ctx *ctx, const toks_img_raw *raw, const toks_img_geo *geo,
                        int kind, void *out, uint64_t cap, uint64_t rgb_stride)
{
    timg_stream_src rsrc = {0};
    rsrc.w = raw->w; rsrc.h = raw->h; rsrc.mode = raw->mode;
    rsrc.has_trns = raw->has_trns; rsrc.trns_v = raw->trns_v; rsrc.pcore = raw->pcore;
    rsrc.pal = (raw->mode == TOKS_IMG_MODE_P) ? raw->pal : NULL;

    return timg_stream_encode_ex(ctx, &rsrc, geo, kind, out, cap, rgb_stride, raw->pix);
}

/* ---- public API: toks_img_resize_rgb ----------------------------------------------------------------- */

TOKS_IMG_API int64_t toks_img_resize_rgb(const toks_img_ctx *ctx, const toks_img_raw *raw,
                                         uint32_t nw, uint32_t nh, uint8_t *out, uint64_t stride)
{
    if (ctx == NULL || raw == NULL || out == NULL || raw->pix == NULL ||
        raw->w == 0u || raw->h == 0u || nw == 0u || nh == 0u ||
        raw->mode < TOKS_IMG_MODE_1 || raw->mode > TOKS_IMG_MODE_CMYK ||
        ctx->bg_pattern > TOKS_IMG_BG_CHESSBOARD ||
        (ctx->bg_stage != TOKS_IMG_BG_AFTER_RESIZE && ctx->bg_stage != TOKS_IMG_BG_BEFORE_RESIZE)) {
        return TOKS_IMG_E_ARG;
    }
    if (ctx->resample != TOKS_IMG_RESAMPLE_PIL_BICUBIC && ctx->resample != TOKS_IMG_RESAMPLE_PIL_BILINEAR &&
        ctx->resample != TOKS_IMG_RESAMPLE_TORCH_U8_BICUBIC_AA && ctx->resample != TOKS_IMG_RESAMPLE_TORCH_U8_BILINEAR_AA &&
        ctx->resample != TOKS_IMG_RESAMPLE_TORCH_F32_BICUBIC_AA) {
        return TOKS_IMG_E_UNSUPPORTED;
    }
    if (raw->w > (uint32_t)INT32_MAX || raw->h > (uint32_t)INT32_MAX ||
        nw > (uint32_t)INT32_MAX || nh > (uint32_t)INT32_MAX ||
        (uint64_t)raw->w * (uint64_t)raw->h > TOKS_IMG_MAX_PIXELS ||
        (uint64_t)nw * (uint64_t)nh > TOKS_IMG_MAX_PIXELS) {
        return TOKS_IMG_E_LIMIT;
    }
    const uint64_t row_bytes = (uint64_t)nw * 3ull, rows_m1 = (uint64_t)(nh - 1u);
    if (stride < row_bytes || (rows_m1 > 0ull && stride > UINT64_MAX / rows_m1) ||
        rows_m1 * stride > UINT64_MAX - row_bytes) { return TOKS_IMG_E_ARG; }

    const int same = (raw->w == nw && raw->h == nh);
    const int is_pil = (ctx->resample == TOKS_IMG_RESAMPLE_PIL_BICUBIC || ctx->resample == TOKS_IMG_RESAMPLE_PIL_BILINEAR);
    if (is_pil && raw->pcore != 0u && !same) { return TOKS_IMG_E_UNSUPPORTED; }
    if (same) { timg_emit(ctx, raw, raw->pix, nw, nh, 1, out, stride, 3u, 0u); return 0; }
    if (ctx->resample == TOKS_IMG_RESAMPLE_TORCH_F32_BICUBIC_AA) {
        return timg_torch_resize_stream(ctx, raw, nw, nh, TIMG_SINK_RGB8, out, stride, NULL, NULL);
    }

    toks_img_geo g = {0};
    g.src_w = raw->w; g.src_h = raw->h; g.resized_w = g.padded_w = nw; g.resized_h = g.padded_h = nh;
    g.rgb_bytes = (uint64_t)nw * (uint64_t)nh * 3ull;

    int64_t rc = timg_stream_raw(ctx, raw, &g, TIMG_OUT_RGB8, out, 0, stride);
    if (rc != TIMG_STREAM_FALLBACK) { return (rc < 0) ? rc : 0; }

    const int pil_filter = (ctx->resample == TOKS_IMG_RESAMPLE_PIL_BILINEAR) ? 1 : 0;
    uint8_t *prep = NULL, *res = NULL;
    if (ctx->bg_stage == TOKS_IMG_BG_BEFORE_RESIZE && raw->mode != TOKS_IMG_MODE_RGB) {
        if ((rc = timg_alloc_raster(raw->w, raw->h, 4u, &prep)) != 0) { return rc; }
        timg_emit(ctx, raw, raw->pix, raw->w, raw->h, 1, prep, (uint64_t)raw->w * 4ull, 4u, 0u);
        rc = timg_resample(ctx, prep, raw->w, raw->h, nw, nh, 4u, 0, 1, pil_filter, &res);
        free(prep);
        if (rc != 0) { return rc; }
        timg_emit_rgbx_to_rgb3(ctx, res, nw, nh, out, stride);
        free(res);
        return 0;
    }

    if (raw->mode == TOKS_IMG_MODE_1 || raw->mode == TOKS_IMG_MODE_P) { rc = timg_nearest(raw->pix, raw->w, raw->h, nw, nh, &res); }
    else if (raw->mode == TOKS_IMG_MODE_I16) { rc = timg_resample(ctx, raw->pix, raw->w, raw->h, nw, nh, 2u, 1, 1, pil_filter, &res); }
    else if (raw->mode == TOKS_IMG_MODE_L) { rc = timg_resample(ctx, raw->pix, raw->w, raw->h, nw, nh, 1u, 0, 1, pil_filter, &res); }
    else if (raw->mode == TOKS_IMG_MODE_CMYK) { rc = timg_resample(ctx, raw->pix, raw->w, raw->h, nw, nh, 4u, 0, 1, pil_filter, &res); }
    else {
        rc = timg_expand_prepare(ctx, raw, &prep);
        if (rc == 0) { rc = timg_resample(ctx, prep, raw->w, raw->h, nw, nh, 4u, 0, 1, pil_filter, &res); }
        free(prep);
    }
    if (rc != 0) { free(res); return rc; }
    timg_emit(ctx, raw, res, nw, nh, 0, out, stride, 3u, 0u);
    free(res);
    return 0;
}
