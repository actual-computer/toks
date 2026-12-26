/* SPDX-License-Identifier: Apache-2.0 */
/*
 * toks_img.h: public C ABI for image preprocessing / patch tokenization (libtoks_img).
 *
 * Separate archive from libtoks.a: text-only consumers link only libtoks.a and pay zero bytes and zero
 * dependencies; multimodal consumers link libtoks_img.a beside it.
 *
 * Rules that hold for every function:
 *  - pointers are valid for their stated lengths and lifetimes; NULL is allowed only where documented.
 *  - no alignment is required of caller buffers; output buffers must not overlap inputs or contexts.
 *  - reentrant: a toks_img_ctx is read-only after load and may be shared concurrently by any number of
 *    threads; the optional WebP codec is bound at load time and stored in the context;
 *    no writable global state exists.
 *  - errors are stable negative codes (TOKS_IMG_E_*); toks_img_strerror() maps any code to a static string.
 *  - assembly includes (toks_img.inc for NASM, toks_img_asm.h for GNU as) are generated from this header.
 */
#ifndef TOKS_IMG_H
#define TOKS_IMG_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TOKS_IMG_ABI_MAJOR 0
#define TOKS_IMG_ABI_MINOR 1

#if defined(_WIN32)
#  if defined(TOKS_BUILD_SHARED)
#    define TOKS_IMG_API __declspec(dllexport)
#  else
#    define TOKS_IMG_API
#  endif
#else
#  define TOKS_IMG_API __attribute__((visibility("default")))
#endif

/* ---- errors (negative; stable within TOKS_IMG_ABI_MAJOR) --------------------------------------------- */

#define TOKS_IMG_E_OPEN         (-1)   /* config file or directory could not be opened or read */
#define TOKS_IMG_E_FORMAT       (-2)   /* malformed config JSON or malformed / corrupt / truncated image */
#define TOKS_IMG_E_UNSUPPORTED  (-3)   /* valid config or image feature not supported (details in diag) */
#define TOKS_IMG_E_NOCODEC      (-4)   /* required runtime codec library (libwebp) not loadable */
#define TOKS_IMG_E_TIER         (-5)   /* forced SIMD tier not supported by this machine */
#define TOKS_IMG_E_CAP          (-8)   /* caller output buffer capacity below what the image requires */
#define TOKS_IMG_E_LIMIT        (-9)   /* image exceeds pixel limit (decompression bomb) or geometry limit */
#define TOKS_IMG_E_ARG          (-10)  /* invalid argument (NULL pointer, zero dims, bad stride/mode/flags) */
#define TOKS_IMG_E_NOMEM        (-11)  /* memory allocation failed */

/* ---- limits ------------------------------------------------------------------------------------------ */

/* Pillow's 2 * MAX_IMAGE_PIXELS decompression bomb threshold */
#define TOKS_IMG_MAX_PIXELS       178956970ull
#define TOKS_IMG_MAX_CONFIG_BYTES (16ull << 20)

/* ---- container formats ------------------------------------------------------------------------------- */

#define TOKS_IMG_FMT_NONE       0u
#define TOKS_IMG_FMT_PNG        1u
#define TOKS_IMG_FMT_JPEG       2u
#define TOKS_IMG_FMT_GIF        3u
#define TOKS_IMG_FMT_WEBP       4u

/* ---- PIL pixel modes (preserved through resize before RGB/alpha conversion) -------------------------- */

#define TOKS_IMG_MODE_1         1u     /* 1 B/px: 0 or 255 */
#define TOKS_IMG_MODE_L         2u     /* 1 B/px: grayscale */
#define TOKS_IMG_MODE_P         3u     /* 1 B/px: palette index into pal[256][4] RGBA */
#define TOKS_IMG_MODE_LA        4u     /* 2 B/px: (L, A) */
#define TOKS_IMG_MODE_RGB       5u     /* 3 B/px: (R, G, B) */
#define TOKS_IMG_MODE_RGBA      6u     /* 4 B/px: (R, G, B, A) */
#define TOKS_IMG_MODE_I16       7u     /* 2 B/px: little-endian uint16 grayscale */
#define TOKS_IMG_MODE_CMYK      8u     /* 4 B/px: PIL-normalized CMYK */

/* ---- processor families (data-driven from preprocessor_config.json / processor_config.json) ---------- */

#define TOKS_IMG_FAMILY_NAVIT            1u   /* NaViT dynamic patch grid + pad to merge groups */
#define TOKS_IMG_FAMILY_SMART_RESIZE_PAD 2u   /* smart_resize + right/bottom zero-pad */
#define TOKS_IMG_FAMILY_SMART_RESIZE     3u   /* smart_resize aspect-fit */
#define TOKS_IMG_FAMILY_TARGET_PATCHES   4u   /* target-patches budget */
#define TOKS_IMG_FAMILY_FIXED            5u   /* fixed size, shortest-edge/crop, or aspect-budget patches */

/* ---- output tensor layouts (toks_img_encode_f32 / _bf16 and toks_img_patchify_*) --------------------- */

#define TOKS_IMG_LAYOUT_PATCH_CHW         1u  /* [n_patches][3][P][P] row-major patches */
#define TOKS_IMG_LAYOUT_PATCH_MERGE2_TCHW 2u  /* [n_patches][3*T*P*P] 2x2 merge-window order */
#define TOKS_IMG_LAYOUT_CHW               3u  /* [3][padded_h][padded_w] planar CHW image */
#define TOKS_IMG_LAYOUT_PATCH_HWC_PAD     4u  /* [max_patches][P*P*3] HWC patches zero-padded to max_patches */

/* ---- resizer kernels --------------------------------------------------------------------------------- */

#define TOKS_IMG_RESAMPLE_PIL_BICUBIC          1u  /* Pillow 22-bit cubic in original PIL mode */
#define TOKS_IMG_RESAMPLE_TORCH_U8_BICUBIC_AA  2u  /* Torch v2 uint8 antialiased bicubic */
#define TOKS_IMG_RESAMPLE_TORCH_F32_BICUBIC_AA 3u  /* Torch float32 antialiased bicubic */
#define TOKS_IMG_RESAMPLE_PIL_BILINEAR         4u  /* Pillow 22-bit bilinear */
#define TOKS_IMG_RESAMPLE_TORCH_U8_BILINEAR_AA 5u  /* Torch v2 uint8 antialiased bilinear */

/* ---- transparent background compositing -------------------------------------------------------------- */

#define TOKS_IMG_BG_NONE        0u     /* drop alpha / convert directly to RGB */
#define TOKS_IMG_BG_BLACK       1u     /* composite over solid (0, 0, 0) */
#define TOKS_IMG_BG_WHITE       2u     /* composite over solid (255, 255, 255) */
#define TOKS_IMG_BG_GRAY        3u     /* composite over solid (128, 128, 128) */
#define TOKS_IMG_BG_CHESSBOARD  4u     /* composite over chessboard (square_size, white, gray, top_left) */

#define TOKS_IMG_BG_AFTER_RESIZE  0u   /* resize in original PIL mode, then composite to RGB */
#define TOKS_IMG_BG_BEFORE_RESIZE 1u   /* composite to RGB first, then resize */

/* ---- runtime codec availability bitmask (toks_img_info.codecs) --------------------------------------- */

#define TOKS_IMG_CODEC_PNG      1u     /* built-in pure C PNG + deflate */
#define TOKS_IMG_CODEC_JPEG     2u     /* built-in JPEG decoder */
#define TOKS_IMG_CODEC_GIF      4u     /* built-in pure C GIF + LZW */
#define TOKS_IMG_CODEC_WEBP     8u     /* runtime libwebp */

/* ---- SIMD tiers -------------------------------------------------------------------------------------- */

#define TOKS_IMG_TIER_AUTO      0u
#define TOKS_IMG_TIER_SCALAR    1u     /* portable C17 reference twin */
#define TOKS_IMG_TIER_NEON      2u     /* arm64 NEON */
#define TOKS_IMG_TIER_AVX2      3u     /* x86-64 AVX2 */

/* ---- types (zero implicit padding across LP64 and LLP64) --------------------------------------------- */

typedef struct toks_img_ctx toks_img_ctx;   /* opaque; immutable after load */

typedef struct toks_img_diag {
    int64_t code;
    char    what[248];                      /* NUL-terminated reason */
} toks_img_diag;

typedef struct toks_img_load_opts {
    uint32_t       size;                    /* sizeof(toks_img_load_opts) */
    uint32_t       tier;                    /* TOKS_IMG_TIER_* */
    uint32_t       flags;                   /* 0 (nonzero is TOKS_IMG_E_ARG) */
    uint32_t       rsv;                     /* 0 */
    toks_img_diag *diag;                    /* optional */
} toks_img_load_opts;

typedef struct toks_img_info {
    uint32_t size;                          /* in: sizeof(toks_img_info) */
    uint32_t abi_major;
    uint32_t abi_minor;
    uint32_t family;                        /* TOKS_IMG_FAMILY_* */
    uint32_t layout;                        /* TOKS_IMG_LAYOUT_* */
    uint32_t resample;                      /* TOKS_IMG_RESAMPLE_* */
    uint32_t tier;                          /* TOKS_IMG_TIER_* selected */
    uint32_t codecs;                        /* bitmask of TOKS_IMG_CODEC_* available */
    uint32_t patch_size;
    uint32_t merge_size;
    uint32_t temporal_patch_size;
    uint32_t max_patches;
    uint32_t max_side;
    uint32_t fixed_tokens;                  /* 0 if dynamic */
    uint32_t bg_pattern;                    /* TOKS_IMG_BG_* */
    uint32_t bg_stage;                      /* TOKS_IMG_BG_AFTER_RESIZE / _BEFORE_RESIZE */
    uint32_t bg_square;
    uint32_t bg_top_left;
    uint32_t bg_white;
    uint32_t bg_gray;
    uint64_t cpu_features;
    float    image_mean[3];
    float    image_std[3];
} toks_img_info;

/* container header inspect output (zero pixel decode) */
typedef struct toks_img_head {
    uint32_t format;                        /* TOKS_IMG_FMT_* */
    uint32_t width;
    uint32_t height;
    uint32_t rsv;
} toks_img_head;

/* exact geometry and buffer sizing for one source (width, height) */
typedef struct toks_img_geo {
    uint32_t src_w;                         /* source width */
    uint32_t src_h;                         /* source height */
    uint32_t resized_w;                     /* width after resampling, before canvas padding */
    uint32_t resized_h;                     /* height after resampling, before canvas padding */
    uint32_t pad_right;                     /* zero-pad pixels added on the right */
    uint32_t pad_bottom;                    /* zero-pad pixels added on the bottom */
    uint32_t padded_w;                      /* resized_w + pad_right */
    uint32_t padded_h;                      /* resized_h + pad_bottom */
    uint32_t grid_t;                        /* temporal grid size (1 for still images) */
    uint32_t grid_h;                        /* padded_h / patch_size */
    uint32_t grid_w;                        /* padded_w / patch_size */
    uint32_t token_h;                       /* grid_h / merge_size */
    uint32_t token_w;                       /* grid_w / merge_size */
    uint32_t patch_size;
    uint32_t layout;                        /* TOKS_IMG_LAYOUT_* */
    uint32_t n_tiles;                       /* 1 for non-tiled families */
    uint64_t n_patches;                     /* grid_t * grid_h * grid_w */
    uint64_t n_tokens;                      /* expanded media token count */
    uint64_t rgb_bytes;                     /* padded_w * padded_h * 3 (HWC uint8) */
    uint64_t tensor_elems;                  /* total elements written by patchify / encode_f32 / _bf16 */
} toks_img_geo;

/* decoded image in its original PIL mode (caller frees pix via toks_img_raw_free) */
typedef struct toks_img_raw {
    uint32_t w;
    uint32_t h;
    uint32_t mode;                          /* TOKS_IMG_MODE_* */
    uint32_t has_trns;                      /* 1 if PIL image.info carries "transparency" */
    uint32_t trns_v;                        /* color-key value for 1 / L / I;16 */
    uint32_t pcore;                         /* 1 if GIF gray-ramp local over global palette (PIL L/P quirk) */
    uint32_t format;                        /* TOKS_IMG_FMT_* */
    uint32_t rsv;
    uint8_t *pix;                           /* heap-owned tight raster, rows top-down, pitch = w * bpp(mode) */
    uint8_t  pal[1024];                     /* MODE_P only: RGBA[256] palette */
} toks_img_raw;

/* ---- loading & metadata ------------------------------------------------------------------------------ */

/* path: a preprocessor_config.json, a processor_config.json, or a model directory holding one of them.
 * Only directory loads consult config.json for model_type when fixed resize defaults are ambiguous. */
TOKS_IMG_API int64_t     toks_img_load(toks_img_ctx **out, const char *path, const toks_img_load_opts *opts);
TOKS_IMG_API int64_t     toks_img_load_mem(toks_img_ctx **out, const void *data, uint64_t len,
                                           const toks_img_load_opts *opts);
TOKS_IMG_API void        toks_img_unload(toks_img_ctx *ctx);
TOKS_IMG_API int64_t     toks_img_get_info(const toks_img_ctx *ctx, toks_img_info *out);
TOKS_IMG_API const char *toks_img_version(void);
TOKS_IMG_API const char *toks_img_strerror(int64_t code);

/* ---- fast inspect & geometry (zero pixel decode, zero allocation) ------------------------------------ */

/* sniff format magic and source (width, height) from container headers only (PNG/JPEG/GIF/WebP). */
TOKS_IMG_API int64_t toks_img_sniff(const void *buf, uint64_t len, toks_img_head *out);

/* compute exact geometry and token count for any positive (width, height). Zeroes *out on error. */
TOKS_IMG_API int64_t toks_img_geometry(const toks_img_ctx *ctx, uint32_t width, uint32_t height,
                                       toks_img_geo *out);

/* sniff + geometry in one call; head or geo may be NULL if only one is wanted. */
TOKS_IMG_API int64_t toks_img_inspect(const toks_img_ctx *ctx, const void *buf, uint64_t len,
                                      toks_img_head *head, toks_img_geo *geo);

/* ---- exact decode (PIL mode preserved) --------------------------------------------------------------- */

/* decode PNG/JPEG/GIF/WebP bytes to original PIL mode; on error returns < 0 and leaves out->pix == NULL. */
TOKS_IMG_API int64_t toks_img_decode(const toks_img_ctx *ctx, const void *buf, uint64_t len,
                                     toks_img_raw *out);
TOKS_IMG_API void    toks_img_raw_free(toks_img_raw *raw);

/* ---- exact resize + alpha composite -> RGB8 ---------------------------------------------------------- */

/* resize raw in its original PIL mode to (nw, nh) and composite/convert to RGB8.
 * Writes nh rows of nw * 3 bytes at out + y * stride; never touches trailing stride bytes [nw*3, stride). */
TOKS_IMG_API int64_t toks_img_resize_rgb(const toks_img_ctx *ctx, const toks_img_raw *raw,
                                         uint32_t nw, uint32_t nh, uint8_t *out, uint64_t stride);

/* end-to-end: bytes -> decode -> geometry -> resize + composite -> zero-padded HWC RGB8 [padded_h][padded_w][3].
 * If out == NULL && cap == 0, validates/decodes, fills *geo (if non-NULL), and returns required rgb_bytes.
 * Otherwise writes geo.rgb_bytes into out[0, cap) and returns geo.rgb_bytes (or TOKS_IMG_E_CAP if too small). */
TOKS_IMG_API int64_t toks_img_encode_rgb(const toks_img_ctx *ctx, const void *buf, uint64_t len,
                                         uint8_t *out, uint64_t cap, toks_img_geo *geo);

/* ---- exact normalize + patchify -> fp32 / bf16 ------------------------------------------------------- */

/* exact normalized float32 value for one channel (0..2) and uint8 pixel value (0..255). */
TOKS_IMG_API int64_t toks_img_normalize_u8(const toks_img_ctx *ctx, uint32_t channel, uint8_t value,
                                           float *out);

/* padded HWC RGB8 (padded_h rows of padded_w * 3 bytes, row pitch = stride) -> normalized tensor in
 * geo->layout (e.g. [n_patches][3][P][P] fp32 for NAVIT). Returns tensor_elems written, or < 0. */
TOKS_IMG_API int64_t toks_img_patchify_f32(const toks_img_ctx *ctx, const toks_img_geo *geo,
                                           const uint8_t *rgb, uint64_t stride,
                                           float *out, uint64_t cap_elems);

/* same as toks_img_patchify_f32, rounding each element to IEEE round-to-nearest-even bf16 (uint16_t bits). */
TOKS_IMG_API int64_t toks_img_patchify_bf16(const toks_img_ctx *ctx, const toks_img_geo *geo,
                                            const uint8_t *rgb, uint64_t stride,
                                            uint16_t *out, uint64_t cap_elems);

/* one-shot bytes -> normalized tensor fp32 / bf16 in ctx's output layout.
 * If out == NULL && cap_elems == 0, decodes/validates, fills *geo, and returns required tensor_elems. */
TOKS_IMG_API int64_t toks_img_encode_f32(const toks_img_ctx *ctx, const void *buf, uint64_t len,
                                         float *out, uint64_t cap_elems, toks_img_geo *geo);
TOKS_IMG_API int64_t toks_img_encode_bf16(const toks_img_ctx *ctx, const void *buf, uint64_t len,
                                          uint16_t *out, uint64_t cap_elems, toks_img_geo *geo);

/* compute 2D patch position IDs [n][2] (int32_t pairs):
 *  - LAYOUT_PATCH_HWC_PAD (Gemma 4): max_patches pairs (x, y) for real patches then (-1, -1) pad.
 *  - LAYOUT_PATCH_MERGE2_TCHW (GLM/Qwen): n_patches pairs (h, w) in 2x2 merge-window order.
 *  - LAYOUT_PATCH_CHW (NaViT): n_patches pairs (h, w) in row-major order.
 *  - LAYOUT_CHW: 0 pairs.
 * If out_xy == NULL && cap_pairs == 0, returns required pair count. Else writes pairs and returns count. */
TOKS_IMG_API int64_t toks_img_pos_ids(const toks_img_ctx *ctx, const toks_img_geo *geo,
                                      int32_t *out_xy, uint64_t cap_pairs);

#ifdef __cplusplus
}
#endif

#endif /* TOKS_IMG_H */
