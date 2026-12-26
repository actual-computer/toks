/* SPDX-License-Identifier: Apache-2.0 */
/*
 * img.h: internal shared declarations for libtoks_img (src/img/).
 *
 * libtoks_img is standalone: zero link dependency on libtoks.a, zero writable globals.
 * All internal symbols use the timg_ prefix and hidden visibility.
 */
#ifndef TOKS_IMG_INTERNAL_H
#define TOKS_IMG_INTERNAL_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "toks_img.h"

/* ---- architecture & CPU feature bits (matching src/platform/cpu.h layout) ---------------------------- */

#if defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__) || defined(_M_ARM64)
#  include "../platform/cpu.h"
#  if defined(TOKS_ARCH_X86_64)
#    define TIMG_ARCH_X86_64 1
#    define TIMG_X86_AVX2 TOKS_X86_AVX2
#    define TIMG_X86_BMI2 TOKS_X86_BMI2
#  else
#    define TIMG_ARCH_ARM64 1
#  endif
#else
#  define TIMG_ARCH_GENERIC 1
#endif

/* ---- unaligned endian helpers ------------------------------------------------------------------------ */

static inline uint16_t timg_be16(const uint8_t *p)
{
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

static inline uint32_t timg_be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  | (uint32_t)p[3];
}

static inline uint16_t timg_le16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t timg_le32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint32_t timg_mode_bpp(uint32_t mode)
{
    switch (mode) {
    case TOKS_IMG_MODE_1:
    case TOKS_IMG_MODE_L:
    case TOKS_IMG_MODE_P:    return 1u;
    case TOKS_IMG_MODE_LA:
    case TOKS_IMG_MODE_I16:  return 2u;
    case TOKS_IMG_MODE_RGB:  return 3u;
    case TOKS_IMG_MODE_RGBA:
    case TOKS_IMG_MODE_CMYK: return 4u;
    default:                 return 0u;
    }
}

static inline void timg_set_diag(toks_img_diag *diag, int64_t code, const char *what)
{
    if (diag == NULL) { return; }
    diag->code = code;
    if (what == NULL) {
        diag->what[0] = '\0';
        return;
    }
    size_t n = strlen(what);
    if (n >= sizeof(diag->what)) { n = sizeof(diag->what) - 1u; }
    memcpy(diag->what, what, n);
    diag->what[n] = '\0';
}

/* ---- runtime-bound optional codec tables (stored inside toks_img_ctx; zero globals) ------------------ */

typedef struct timg_webp_vt {
    void    *handle;
    int      (*get_features)(const uint8_t *data, size_t data_size, void *features, int abi_version);
    uint8_t *(*decode_rgba_into)(const uint8_t *data, size_t data_size,
                                 uint8_t *output_buffer, size_t output_buffer_size, int output_stride);
    int      ready;
} timg_webp_vt;

/* ---- immutable context ------------------------------------------------------------------------------- */

#define TIMG_NORM_DIV255    0u  /* (float)(((double)(float)((double)v / 255.0) - mean) * (1.0 / std)) */
#define TIMG_NORM_TORCH     1u  /* ((float)v - mean') / std' where mean'=mean*(1/rf), std'=std*(1/rf) */

/* Load-time-verified bit-exact SIMD float32 normalize formulas (checked across all 3x256 entries). */
#define TIMG_SIMD_NORM_NONE          0u  /* fallback to ctx->norm_f32 LUT */
#define TIMG_SIMD_NORM_TORCH_DIV     1u  /* ((float)v - simd_m[c]) / simd_s[c] */
#define TIMG_SIMD_NORM_MUL           2u  /* (float)v * simd_s[c] */
#define TIMG_SIMD_NORM_DIV255_SUB_MUL 3u /* (((float)v / 255.0f) - simd_m[c]) * simd_s[c] */
#define TIMG_SIMD_NORM_TORCH_RCP     4u  /* TORCH_DIV without the divide: x = (float)v - simd_m[c],
                                          * q = x * simd_r[c], q += simd_r[c] * fma(-q, simd_s[c], x)
                                          * (arm64 only; proven equal to TORCH_DIV for all 768 inputs) */
#define TIMG_SIMD_NORM_DIV255_RCP_SUB_MUL 5u /* DIV255_SUB_MUL without the divide: d = (float)v * (1/255),
                                          * d += (1/255) * fma(-d, 255, v), then (d - simd_m[c]) * simd_s[c]
                                          * (arm64 only; proven equal to DIV255_SUB_MUL for all 768 inputs) */

/* Fused streaming output kinds */
#define TIMG_OUT_RGB8  0
#define TIMG_OUT_F32   1
#define TIMG_OUT_BF16  2

/* Sentinel returned by format streaming hooks when caller should fall back to full decode. */
#define TIMG_STREAM_FALLBACK (-100)

typedef struct timg_stream_src {
    uint32_t w;
    uint32_t h;
    uint32_t mode;      /* TOKS_IMG_MODE_* */
    uint32_t has_trns;
    uint32_t trns_v;
    uint32_t pcore;
    uint32_t is_rgbx;   /* 1 if next_rows writes 4-byte RGBX directly (R,G,B,X) */
    const uint8_t *pal; /* optional 1024-byte palette for MODE_P */
    /* Pull up to max_rows sequential scanlines into dst (row pitch = w * (is_rgbx ? 4 : bpp(mode))).
     * Returns 0 on success (with *got_rows in [1, max_rows]), or negative TOKS_IMG_E_* on error. */
    int64_t (*next_rows)(void *ud, uint8_t *dst, uint32_t max_rows, uint32_t *got_rows);
    /* Optional direct pull into a strip with right padding. */
    int64_t (*next_strided)(void *ud, uint8_t *dst, size_t stride, uint32_t max_rows, uint32_t *got_rows);
    void    *ud;
} timg_stream_src;

struct toks_img_ctx {
    uint32_t     family;
    uint32_t     layout;
    uint32_t     resample;
    uint32_t     tier;
    uint32_t     codecs;
    uint32_t     patch_size;
    uint32_t     merge_size;
    uint32_t     temporal_patch_size;
    uint32_t     max_patches;
    uint32_t     max_side;
    uint32_t     fixed_tokens;
    uint32_t     bg_pattern;
    uint32_t     bg_stage;
    uint32_t     bg_square;
    uint32_t     bg_top_left;
    uint32_t     bg_white;
    uint32_t     bg_gray;
    /* General multi-family parameters (SMART_RESIZE, SMART_RESIZE_PAD, TARGET_PATCHES, FIXED / Gemma 4) */
    uint32_t     fixed_w;             /* FIXED: explicit target width (0 if aspect-preserving / shortest_edge) */
    uint32_t     fixed_h;             /* FIXED: explicit target height */
    uint32_t     shortest_edge;       /* FIXED (CLIP/LLaVA): target shortest edge before optional crop */
    uint32_t     crop_w;              /* FIXED (CLIP): center crop width (0 if no center crop) */
    uint32_t     crop_h;              /* FIXED (CLIP): center crop height */
    uint32_t     do_center_crop;      /* 1 if center crop enabled */
    uint32_t     do_rescale;          /* 1 if rescale by rescale_factor */
    uint32_t     do_normalize;        /* 1 if normalize by mean/std */
    uint32_t     norm_mode;           /* TIMG_NORM_DIV255 or TIMG_NORM_TORCH */
    uint32_t     simd_norm_mode;      /* TIMG_SIMD_NORM_NONE..DIV255_SUB_MUL (proven bit-exact at load) */
    uint32_t     smart_temporal_mult; /* temporal multiplier in min/max_pixels (1 or temporal_patch_size) */
    uint32_t     min_num_patches;     /* TARGET_PATCHES lower patch bound */
    uint32_t     max_num_patches;     /* TARGET_PATCHES upper patch bound */
    uint32_t     gemma_aspect_budget; /* 1 for aspect-ratio-preserving max_patches mode */
    uint64_t     min_pixels;          /* SMART_RESIZE / SMART_RESIZE_PAD */
    uint64_t     max_pixels;          /* SMART_RESIZE / SMART_RESIZE_PAD */
    uint64_t     cpu_features;
    uint32_t     use_avx2_fma;       /* float bicubic; AVX2 alone does not imply FMA */
    double       rescale_factor;      /* default 1.0 / 255.0 */
    double       mean_d[3];
    double       std_d[3];
    float        mean_f[3];
    float        std_f[3];
    float        simd_m[3];           /* load-verified SIMD normalize parameters */
    float        simd_s[3];
#if defined(TIMG_ARCH_ARM64)
    float        simd_r[3];           /* 1.0f / simd_s[c] (TIMG_SIMD_NORM_TORCH_RCP) */
    uint32_t     simd_norm_rcp_mode;  /* TORCH_RCP or DIV255_RCP_SUB_MUL if proven equal to simd_norm_mode and
                                       * the core can be identified (Linux); used instead of it on the cores
                                       * where it is faster (timg_simd_norm_here in pix.c). arm64 only, so
                                       * other targets keep master's struct layout and code. */
#endif
    float        norm_f32[3][256];
    uint16_t     norm_bf16[3][256];
    timg_webp_vt webp;
    const struct timg_jpeg_ops *jpeg_ops;
};

/* ---- cross-module internal prototypes ---------------------------------------------------------------- */

/* config.c */
uint64_t timg_cpu_features(void);

static inline float timg_norm_one_f32(float v, int do_rescale, int use_div_255, float rf_f,
                                      int do_normalize, float mean, float std)
{
    if (do_rescale) { v = use_div_255 ? (v / 255.0f) : (v * rf_f); }
    if (do_normalize) { v = (v - mean) / std; }
    return v;
}

static inline uint16_t timg_f32_to_bf16_rne(float f)
{
    uint32_t bits = 0u;
    memcpy(&bits, &f, sizeof bits);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) { return (uint16_t)((bits >> 16) | 0x0040u); }
    return (uint16_t)((bits + 0x00007FFFu + ((bits >> 16) & 1u)) >> 16);
}

/* sniff.c */
uint32_t timg_sniff_magic(const uint8_t *buf, uint64_t len);

/* pix.c (internal helpers used by api.c and streaming decoders) */
int64_t timg_center_crop_rgb(const uint8_t *src, uint32_t sw, uint32_t sh, uint64_t src_stride,
                             uint32_t cw, uint32_t ch, uint8_t *dst, uint64_t dst_stride);
int64_t timg_resize_norm_chw(const toks_img_ctx *ctx, const toks_img_raw *raw,
                             uint32_t nw, uint32_t nh, int kind, void *out, uint64_t cap);
int64_t timg_stream_raw(const toks_img_ctx *ctx, const toks_img_raw *raw, const toks_img_geo *geo,
                        int kind, void *out, uint64_t cap, uint64_t rgb_stride);

/* Fused zero-frame-alloc streaming pipeline: pulls rows from src -> L2-ring resize -> L2 strip ->
 * direct RGB8 or SIMD-normalized patchified f32/bf16 (with non-temporal streaming stores for large outputs).
 * Returns written bytes/elems, or TIMG_STREAM_FALLBACK if this mode/config needs full-frame fallback, or < 0. */
int64_t timg_stream_encode(const toks_img_ctx *ctx, const timg_stream_src *src,
                           const toks_img_geo *geo, int out_kind, void *out, uint64_t cap);

/* dec_png.c */
int64_t timg_dec_png(const toks_img_ctx *ctx, const uint8_t *buf, uint64_t len, toks_img_raw *out);
int64_t timg_png_encode_stream(const toks_img_ctx *ctx, const uint8_t *buf, uint64_t len,
                               int out_kind, void *out, uint64_t cap, toks_img_geo *geo);

/* dec_gif.c */
int64_t timg_dec_gif(const toks_img_ctx *ctx, const uint8_t *buf, uint64_t len, toks_img_raw *out);

/* dec_jpeg.c */
int timg_jpeg_wide_block(const int16_t *natural, uint8_t *dst, size_t pitch);
int64_t timg_portable_jpeg_raw(const toks_img_ctx *ctx, const uint8_t *buf, size_t len, toks_img_raw *out);
int64_t timg_progressive_jpeg_encode(const toks_img_ctx *ctx, const uint8_t *buf, size_t len, int kind,
                                     void *out, uint64_t cap, toks_img_geo *geo);
int64_t timg_dec_jpeg(const toks_img_ctx *ctx, const uint8_t *buf, uint64_t len, toks_img_raw *out);
#if (defined(TIMG_ARCH_ARM64) || defined(TIMG_ARCH_X86_64)) && (defined(__clang__) || defined(__GNUC__))
#define TIMG_JPEG_NATIVE 1
typedef struct timg_jpeg_filter timg_jpeg_filter;
typedef void (*timg_jpeg_span)(void *, uint32_t, uint32_t, uint8_t *);
timg_jpeg_filter *timg_jpeg_filter_make(const toks_img_ctx *, uint32_t, uint32_t);
typedef int (*timg_jpeg_uniform)(void *, uint32_t, uint32_t, uint32_t *);
void timg_jpeg_filter_row(timg_jpeg_filter *, void *, timg_jpeg_span, timg_jpeg_uniform, uint8_t *);
void timg_jpeg_filter_free(timg_jpeg_filter *);
/* Sequential scan decoded directly into component planes for the general rasterizer. */
typedef struct {
    unsigned sx, sy, dc, ac;
    size_t pitch;
    uint8_t *pixels;
    const uint16_t *quant;
    const uint8_t *dc_definition, *ac_definition;
    size_t dc_size, ac_size;
} timg_jpeg_scan_plane;
typedef struct timg_jpeg_ops {
    int64_t (*raw)(const uint8_t *, size_t, toks_img_raw *);
    int64_t (*encode)(const toks_img_ctx *, const uint8_t *, size_t, int, void *, uint64_t, toks_img_geo *);
    int (*decode_planes)(const uint8_t **, const uint8_t *, unsigned, unsigned,
                         unsigned, unsigned, const timg_jpeg_scan_plane *);
    int (*reconstruct)(const int16_t *, const uint16_t *, uint8_t *, size_t);
    void (*upsample_420)(uint8_t *, const uint8_t *, const uint8_t *, unsigned);
    void (*rgb_row)(uint8_t *, const uint8_t *, const uint8_t *, const uint8_t *, unsigned);
    void (*rgbx_row)(uint8_t *, const uint8_t *, const uint8_t *, const uint8_t *, unsigned);
    void (*ycck_row)(uint8_t *, const uint8_t *const[4], unsigned);
} timg_jpeg_ops;
extern const timg_jpeg_ops timg_jpeg_native_ops;
#if defined(TIMG_ARCH_X86_64)
extern const timg_jpeg_ops timg_jpeg_avx2_ops;
#endif
const timg_jpeg_ops *timg_jpeg_select_ops(const toks_img_ctx *ctx);
#endif
int64_t timg_jpeg_encode_stream(const toks_img_ctx *ctx, const uint8_t *buf, uint64_t len,
                                int out_kind, void *out, uint64_t cap, toks_img_geo *geo);

/* dec_webp.c */
void    timg_webp_bind(timg_webp_vt *vt);
void    timg_webp_unbind(timg_webp_vt *vt);
int64_t timg_dec_webp(const toks_img_ctx *ctx, const uint8_t *buf, uint64_t len, toks_img_raw *out);

#endif /* TOKS_IMG_INTERNAL_H */
