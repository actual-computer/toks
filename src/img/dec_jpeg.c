/* SPDX-License-Identifier: Apache-2.0 */
/*
 * dec_jpeg.c: runtime-bound libjpeg-turbo decoder (v80 and v62 ABI, Pillow JpegDecode semantics).
 *
 * Zero writable globals: library handle and function pointers live in ctx->jpeg (timg_jpeg_vt),
 * and per-call decompressor, error manager, and setjmp recovery state live on the stack.
 */
#include "img.h"

#include <limits.h>
#include <setjmp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
typedef unsigned char timg_jbool;
#else
#  include <dlfcn.h>
typedef int timg_jbool;
#endif

/* ---- libjpeg-turbo public ABI mirror structs (v80 and v62, LP64 and LLP64) --------------------------- */

typedef struct timg_jpeg_error_mgr {
    void (*error_exit)(void *cinfo);
    void (*emit_message)(void *cinfo, int msg_level);
    void (*output_message)(void *cinfo);
    void (*format_message)(void *cinfo, char *buffer);
    void (*reset_error_mgr)(void *cinfo);
    int   msg_code;
    union {
        int  i[8];
        char s[80];
    } msg_parm;
    int   trace_level;
    long  num_warnings;
    const char * const *jpeg_message_table;
    int   last_jpeg_message;
    const char * const *addon_message_table;
    int   first_addon_message;
    int   last_addon_message;
} timg_jpeg_error_mgr;

typedef struct timg_jpeg_source_mgr {
    const uint8_t *next_input_byte;
    size_t         bytes_in_buffer;
    void          (*init_source)(void *cinfo);
    timg_jbool    (*fill_input_buffer)(void *cinfo);
    void          (*skip_input_data)(void *cinfo, long num_bytes);
    timg_jbool    (*resync_to_restart)(void *cinfo, int desired);
    void          (*term_source)(void *cinfo);
} timg_jpeg_source_mgr;

#define TIMG_JPEG_DECOMP_PREFIX \
    timg_jpeg_error_mgr  *err; \
    void                 *mem; \
    void                 *progress; \
    void                 *client_data; \
    timg_jbool            is_decompressor; \
    int                   global_state; \
    timg_jpeg_source_mgr *src; \
    uint32_t              image_width; \
    uint32_t              image_height; \
    int                   num_components; \
    int                   jpeg_color_space; \
    int                   out_color_space; \
    unsigned int          scale_num; \
    unsigned int          scale_denom; \
    double                output_gamma; \
    timg_jbool            buffered_image; \
    timg_jbool            raw_data_out; \
    int                   dct_method; \
    timg_jbool            do_fancy_upsampling; \
    timg_jbool            do_block_smoothing; \
    timg_jbool            quantize_colors; \
    int                   dither_mode; \
    timg_jbool            two_pass_quantize; \
    int                   desired_number_of_colors; \
    timg_jbool            enable_1pass_quant; \
    timg_jbool            enable_external_quant; \
    timg_jbool            enable_2pass_quant; \
    uint32_t              output_width; \
    uint32_t              output_height; \
    int                   out_color_components; \
    int                   output_components; \
    int                   rec_outbuf_height; \
    int                   actual_number_of_colors; \
    void                 *colormap; \
    uint32_t              output_scanline; \
    int                   input_scan_number; \
    uint32_t              input_iMCU_row; \
    int                   output_scan_number; \
    uint32_t              output_iMCU_row; \
    void                 *coef_bits; \
    void                 *quant_tbl_ptrs[4]; \
    void                 *dc_huff_tbl_ptrs[4]; \
    void                 *ac_huff_tbl_ptrs[4]; \
    int                   data_precision; \
    void                 *comp_info

typedef struct timg_jpeg_decomp_hdr {
    TIMG_JPEG_DECOMP_PREFIX;
} timg_jpeg_decomp_hdr;

typedef struct timg_jpeg_decomp_v80 {
    TIMG_JPEG_DECOMP_PREFIX;
    timg_jbool   is_baseline;
    timg_jbool   progressive_mode;
    timg_jbool   arith_code;
    uint8_t      arith_dc_L[16];
    uint8_t      arith_dc_U[16];
    uint8_t      arith_ac_K[16];
    unsigned int restart_interval;
    timg_jbool   saw_JFIF_marker;
    uint8_t      JFIF_major_version;
    uint8_t      JFIF_minor_version;
    uint8_t      density_unit;
    uint16_t     X_density;
    uint16_t     Y_density;
    timg_jbool   saw_Adobe_marker;
    uint8_t      Adobe_transform;
    timg_jbool   CCIR601_sampling;
    void        *marker_list;
    int          max_h_samp_factor;
    int          max_v_samp_factor;
    int          min_DCT_h_scaled_size;
    int          min_DCT_v_scaled_size;
    uint32_t     total_iMCU_rows;
    void        *sample_range_limit;
    int          comps_in_scan;
    void        *cur_comp_info[4];
    uint32_t     MCUs_per_row;
    uint32_t     MCU_rows_in_scan;
    int          blocks_in_MCU;
    int          MCU_membership[10];
    int          Ss;
    int          Se;
    int          Ah;
    int          Al;
    int          block_size;
    const int   *natural_order;
    int          lim_Se;
    int          unread_marker;
    void        *subobjects[11];
} timg_jpeg_decomp_v80;

typedef struct timg_jpeg_decomp_v62 {
    TIMG_JPEG_DECOMP_PREFIX;
    timg_jbool   progressive_mode;
    timg_jbool   arith_code;
    uint8_t      arith_dc_L[16];
    uint8_t      arith_dc_U[16];
    uint8_t      arith_ac_K[16];
    unsigned int restart_interval;
    timg_jbool   saw_JFIF_marker;
    uint8_t      JFIF_major_version;
    uint8_t      JFIF_minor_version;
    uint8_t      density_unit;
    uint16_t     X_density;
    uint16_t     Y_density;
    timg_jbool   saw_Adobe_marker;
    uint8_t      Adobe_transform;
    timg_jbool   CCIR601_sampling;
    void        *marker_list;
    int          max_h_samp_factor;
    int          max_v_samp_factor;
    int          min_DCT_scaled_size;
    uint32_t     total_iMCU_rows;
    void        *sample_range_limit;
    int          comps_in_scan;
    void        *cur_comp_info[4];
    uint32_t     MCUs_per_row;
    uint32_t     MCU_rows_in_scan;
    int          blocks_in_MCU;
    int          MCU_membership[10];
    int          Ss;
    int          Se;
    int          Ah;
    int          Al;
    int          unread_marker;
    void        *subobjects[11];
} timg_jpeg_decomp_v62;

#define TIMG_JPEG_CINFO_BUF_BYTES 768u
#define TIMG_JPEG_ERR_BUF_BYTES   256u

_Static_assert(sizeof(timg_jpeg_decomp_v80) <= TIMG_JPEG_CINFO_BUF_BYTES, "v80 cinfo buffer");
_Static_assert(sizeof(timg_jpeg_decomp_v62) <= TIMG_JPEG_CINFO_BUF_BYTES, "v62 cinfo buffer");
_Static_assert(sizeof(timg_jpeg_error_mgr) <= TIMG_JPEG_ERR_BUF_BYTES, "error_mgr buffer");

#if !defined(_WIN32) && defined(__LP64__)
_Static_assert(sizeof(timg_jpeg_decomp_v80) == 656u, "LP64 v80 cinfo size");
_Static_assert(sizeof(timg_jpeg_decomp_v62) == 632u, "LP64 v62 cinfo size");
_Static_assert(offsetof(timg_jpeg_decomp_hdr, err) == 0u, "err offset");
_Static_assert(offsetof(timg_jpeg_decomp_hdr, client_data) == 24u, "client_data offset");
_Static_assert(offsetof(timg_jpeg_decomp_hdr, src) == 40u, "src offset");
_Static_assert(offsetof(timg_jpeg_decomp_hdr, image_width) == 48u, "image_width offset");
_Static_assert(offsetof(timg_jpeg_decomp_hdr, image_height) == 52u, "image_height offset");
_Static_assert(offsetof(timg_jpeg_decomp_hdr, num_components) == 56u, "num_components offset");
_Static_assert(offsetof(timg_jpeg_decomp_hdr, out_color_space) == 64u, "out_color_space offset");
_Static_assert(offsetof(timg_jpeg_decomp_hdr, dct_method) == 96u, "dct_method offset");
_Static_assert(offsetof(timg_jpeg_decomp_hdr, do_fancy_upsampling) == 100u, "fancy offset");
_Static_assert(offsetof(timg_jpeg_decomp_hdr, output_width) == 136u, "output_width offset");
_Static_assert(offsetof(timg_jpeg_decomp_hdr, output_height) == 140u, "output_height offset");
_Static_assert(offsetof(timg_jpeg_decomp_hdr, output_components) == 148u, "output_components offset");
_Static_assert(offsetof(timg_jpeg_error_mgr, num_warnings) == 128u, "num_warnings offset");
_Static_assert(offsetof(timg_jpeg_source_mgr, fill_input_buffer) == 24u, "fill_input offset");
_Static_assert(offsetof(timg_jpeg_source_mgr, skip_input_data) == 32u, "skip_input offset");
#endif

enum {
    TIMG_JCS_GRAYSCALE = 1,
    TIMG_JCS_RGB       = 2,
    TIMG_JCS_YCBCR     = 3,
    TIMG_JCS_CMYK      = 4,
    TIMG_JCS_EXT_RGBX  = 7,
    TIMG_JDCT_ISLOW    = 0
};

typedef struct timg_jpeg_guard {
    jmp_buf env;
} timg_jpeg_guard;

/* ---- libjpeg callbacks (stateless; recover per-call context from cinfo->client_data) ----------------- */

static void timg_jpeg_error_exit(void *cinfo_ptr)
{
    timg_jpeg_decomp_hdr *c = (timg_jpeg_decomp_hdr *)cinfo_ptr;
    timg_jpeg_guard *g = (timg_jpeg_guard *)c->client_data;
    longjmp(g->env, 1);
}

static void timg_jpeg_emit_message(void *cinfo_ptr, int msg_level)
{
    if (msg_level < 0) {
        timg_jpeg_decomp_hdr *c = (timg_jpeg_decomp_hdr *)cinfo_ptr;
        c->err->num_warnings++;
    }
}

static void timg_jpeg_output_message(void *cinfo_ptr)
{
    (void)cinfo_ptr;
}

/*
 * Suspending source callbacks matching Pillow JpegDecode.c:
 * fill_input_buffer returns FALSE on real EOF instead of fabricating EOI bytes, and
 * skip_input_data clamps to buffered bytes so truncated markers cannot spin forever.
 */
static timg_jbool timg_jpeg_fill_input_buffer(void *cinfo_ptr)
{
    (void)cinfo_ptr;
    return 0;
}

static void timg_jpeg_skip_input_data(void *cinfo_ptr, long num_bytes)
{
    if (num_bytes <= 0) {
        return;
    }
    timg_jpeg_decomp_hdr *c = (timg_jpeg_decomp_hdr *)cinfo_ptr;
    timg_jpeg_source_mgr *src = c->src;
    size_t skip = (size_t)num_bytes;
    if (skip > src->bytes_in_buffer) {
        skip = src->bytes_in_buffer;
    }
    src->next_input_byte += skip;
    src->bytes_in_buffer -= skip;
}

/* ---- runtime binding --------------------------------------------------------------------------------- */

typedef struct timg_jpeg_cand {
    char   name[48];
    int    abi_ver;
    size_t cinfo_size;
} timg_jpeg_cand;

static const timg_jpeg_cand TIMG_JPEG_CANDS[] = {
#if defined(_WIN32)
    { "jpeg8.dll",  80, sizeof(timg_jpeg_decomp_v80) },
    { "jpeg62.dll", 62, sizeof(timg_jpeg_decomp_v62) },
#elif defined(__APPLE__)
    { "libjpeg.8.dylib",                  80, sizeof(timg_jpeg_decomp_v80) },
    { "/opt/homebrew/lib/libjpeg.8.dylib", 80, sizeof(timg_jpeg_decomp_v80) },
    { "/usr/local/lib/libjpeg.8.dylib",    80, sizeof(timg_jpeg_decomp_v80) },
    { "libjpeg.62.dylib",                  62, sizeof(timg_jpeg_decomp_v62) },
    { "/opt/homebrew/lib/libjpeg.62.dylib", 62, sizeof(timg_jpeg_decomp_v62) },
    { "/usr/local/lib/libjpeg.62.dylib",    62, sizeof(timg_jpeg_decomp_v62) },
#else
    { "libjpeg.so.8",  80, sizeof(timg_jpeg_decomp_v80) },
    { "libjpeg.so.62", 62, sizeof(timg_jpeg_decomp_v62) },
#endif
};

static int timg_jpeg_load_sym(void *handle, const char *name, void *dst, size_t dst_size)
{
#if defined(_WIN32)
    FARPROC sym = GetProcAddress((HMODULE)handle, name);
#else
    void *sym = dlsym(handle, name);
#endif
    if (sym == NULL) {
        return 0;
    }
    memcpy(dst, &sym, dst_size);
    return 1;
}

static void timg_jpeg_close_lib(void *handle)
{
#if defined(_WIN32)
    FreeLibrary((HMODULE)handle);
#else
    (void)dlclose(handle);
#endif
}

/* Verify that the loaded library accepts (abi_ver, cinfo_size) at load time. */
static int timg_jpeg_probe(const timg_jpeg_vt *vt)
{
    _Alignas(16) uint8_t cinfo_buf[TIMG_JPEG_CINFO_BUF_BYTES];
    _Alignas(16) uint8_t err_buf[TIMG_JPEG_ERR_BUF_BYTES];
    timg_jpeg_guard guard;
    volatile int ok = 0;

    memset(cinfo_buf, 0, sizeof cinfo_buf);
    memset(err_buf, 0, sizeof err_buf);

    timg_jpeg_decomp_hdr *cinfo = (timg_jpeg_decomp_hdr *)(void *)cinfo_buf;
    timg_jpeg_error_mgr *jerr = (timg_jpeg_error_mgr *)(void *)err_buf;
    cinfo->client_data = &guard;
    cinfo->err = (timg_jpeg_error_mgr *)vt->std_error(jerr);
    jerr->error_exit = timg_jpeg_error_exit;
    jerr->emit_message = timg_jpeg_emit_message;
    jerr->output_message = timg_jpeg_output_message;

    if (setjmp(guard.env) == 0) {
        vt->create_decompress(cinfo_buf, vt->abi_ver, vt->cinfo_size);
        ok = 1;
    }
    vt->destroy_decompress(cinfo_buf);
    return ok;
}

void timg_jpeg_bind(timg_jpeg_vt *vt)
{
    if (vt == NULL) {
        return;
    }
    memset(vt, 0, sizeof *vt);

    size_t n = sizeof(TIMG_JPEG_CANDS) / sizeof(TIMG_JPEG_CANDS[0]);
    for (size_t i = 0u; i < n; i++) {
#if defined(_WIN32)
        void *h = (void *)LoadLibraryA(TIMG_JPEG_CANDS[i].name);
#else
        void *h = dlopen(TIMG_JPEG_CANDS[i].name, RTLD_NOW | RTLD_LOCAL);
#endif
        if (h == NULL) {
            continue;
        }

        timg_jpeg_vt tmp;
        memset(&tmp, 0, sizeof tmp);
        tmp.handle = h;
        tmp.abi_ver = TIMG_JPEG_CANDS[i].abi_ver;
        tmp.cinfo_size = TIMG_JPEG_CANDS[i].cinfo_size;

        int ok =
            timg_jpeg_load_sym(h, "jpeg_std_error", &tmp.std_error, sizeof tmp.std_error) &&
            timg_jpeg_load_sym(h, "jpeg_CreateDecompress", &tmp.create_decompress, sizeof tmp.create_decompress) &&
            timg_jpeg_load_sym(h, "jpeg_mem_src", &tmp.mem_src, sizeof tmp.mem_src) &&
            timg_jpeg_load_sym(h, "jpeg_read_header", &tmp.read_header, sizeof tmp.read_header) &&
            timg_jpeg_load_sym(h, "jpeg_start_decompress", &tmp.start_decompress, sizeof tmp.start_decompress) &&
            timg_jpeg_load_sym(h, "jpeg_read_scanlines", &tmp.read_scanlines, sizeof tmp.read_scanlines) &&
            timg_jpeg_load_sym(h, "jpeg_finish_decompress", &tmp.finish_decompress, sizeof tmp.finish_decompress) &&
            timg_jpeg_load_sym(h, "jpeg_destroy_decompress", &tmp.destroy_decompress, sizeof tmp.destroy_decompress);

        if (ok && timg_jpeg_probe(&tmp)) {
            tmp.ready = 1;
            *vt = tmp;
            return;
        }
        timg_jpeg_close_lib(h);
    }
}

void timg_jpeg_unbind(timg_jpeg_vt *vt)
{
    if (vt == NULL) {
        return;
    }
    if (vt->handle != NULL) {
        timg_jpeg_close_lib(vt->handle);
    }
    memset(vt, 0, sizeof *vt);
}

/* ---- decoder ----------------------------------------------------------------------------------------- */

static void jpeg_zero_out(toks_img_raw *out)
{
    memset(out, 0, offsetof(toks_img_raw, pal));
    out->pix = NULL;
}

#if defined(TIMG_JPEG_NATIVE)
static int timg_try_native_jpeg(const toks_img_ctx *ctx, const timg_jpeg_decomp_hdr *header)
{
    /* Building entropy tables dominates small inputs. Use the bound codec there. */
    return ctx->tier == TOKS_IMG_TIER_NEON && header->data_precision == 8 &&
           header->num_components == 3 && header->jpeg_color_space == TIMG_JCS_YCBCR &&
           (uint64_t)header->image_width * header->image_height >= (1u << 20);
}
#endif

int64_t timg_dec_jpeg(const toks_img_ctx *ctx, const uint8_t *buf, uint64_t len, toks_img_raw *out)
{
    if (out == NULL) {
        return TOKS_IMG_E_ARG;
    }
    jpeg_zero_out(out);
    if (buf == NULL && len != 0u) {
        return TOKS_IMG_E_ARG;
    }
    if (ctx == NULL || !ctx->jpeg.ready) {
        return TOKS_IMG_E_NOCODEC;
    }

    /* Pillow JpegImagePlugin._accept requires FF D8 FF before invoking libjpeg. */
    if (len < 3u || buf[0] != 0xFFu || buf[1] != 0xD8u || buf[2] != 0xFFu) {
        return TOKS_IMG_E_FORMAT;
    }
    if (len > (uint64_t)ULONG_MAX) {
        return TOKS_IMG_E_LIMIT;
    }

    const timg_jpeg_vt *vt = &ctx->jpeg;

    _Alignas(16) uint8_t cinfo_buf[TIMG_JPEG_CINFO_BUF_BYTES];
    _Alignas(16) uint8_t err_buf[TIMG_JPEG_ERR_BUF_BYTES];
    timg_jpeg_guard guard;

    memset(cinfo_buf, 0, sizeof cinfo_buf);
    memset(err_buf, 0, sizeof err_buf);

    timg_jpeg_decomp_hdr *cinfo = (timg_jpeg_decomp_hdr *)(void *)cinfo_buf;
    timg_jpeg_error_mgr *jerr = (timg_jpeg_error_mgr *)(void *)err_buf;
    cinfo->client_data = &guard;
    cinfo->err = (timg_jpeg_error_mgr *)vt->std_error(jerr);
    jerr->error_exit = timg_jpeg_error_exit;
    jerr->emit_message = timg_jpeg_emit_message;
    jerr->output_message = timg_jpeg_output_message;

    uint8_t * volatile pix = NULL;
    volatile int64_t rc = TOKS_IMG_E_FORMAT;

    if (setjmp(guard.env) != 0) {
        rc = TOKS_IMG_E_FORMAT;
        goto cleanup;
    }

    vt->create_decompress(cinfo_buf, vt->abi_ver, vt->cinfo_size);
    vt->mem_src(cinfo_buf, buf, (unsigned long)len);
    if (cinfo->src == NULL) {
        rc = TOKS_IMG_E_FORMAT;
        goto cleanup;
    }
    cinfo->src->fill_input_buffer = timg_jpeg_fill_input_buffer;
    cinfo->src->skip_input_data = timg_jpeg_skip_input_data;

    if (vt->read_header(cinfo_buf, 1) != 1) {
        rc = TOKS_IMG_E_FORMAT;
        goto cleanup;
    }

    uint32_t w = cinfo->image_width;
    uint32_t h = cinfo->image_height;
    int comps = cinfo->num_components;
    if (w == 0u || h == 0u) {
        rc = TOKS_IMG_E_FORMAT;
        goto cleanup;
    }
    uint64_t npix = (uint64_t)w * (uint64_t)h;
    if (npix > TOKS_IMG_MAX_PIXELS) {
        rc = TOKS_IMG_E_LIMIT;
        goto cleanup;
    }

#if defined(TIMG_JPEG_NATIVE)
    if (timg_try_native_jpeg(ctx, cinfo)) {
        rc = timg_native_jpeg_raw(buf, (size_t)len, out);
        if (rc != TIMG_STREAM_FALLBACK) { goto cleanup; }
        rc = TOKS_IMG_E_FORMAT;
    }
#endif
    uint32_t mode;
    if (comps == 1) {
        cinfo->out_color_space = TIMG_JCS_GRAYSCALE;
        mode = TOKS_IMG_MODE_L;
    } else if (comps == 3) {
        cinfo->out_color_space = TIMG_JCS_RGB;
        mode = TOKS_IMG_MODE_RGB;
    } else if (comps == 4) {
        cinfo->out_color_space = TIMG_JCS_CMYK;
        mode = TOKS_IMG_MODE_CMYK;
    } else {
        rc = TOKS_IMG_E_UNSUPPORTED;
        goto cleanup;
    }

    cinfo->dct_method = TIMG_JDCT_ISLOW;
    cinfo->do_fancy_upsampling = 1;

    int started = vt->start_decompress(cinfo_buf);
#if defined(_WIN32)
    started = (unsigned char)started;
#endif
    if (started == 0) {
        rc = TOKS_IMG_E_FORMAT;
        goto cleanup;
    }
    if (cinfo->output_width != w || cinfo->output_height != h ||
        cinfo->output_components != comps) {
        rc = TOKS_IMG_E_FORMAT;
        goto cleanup;
    }

    uint64_t pitch = (uint64_t)w * (uint64_t)(uint32_t)comps;
    uint64_t nbytes = npix * (uint64_t)(uint32_t)comps;
    uint8_t *buf_pix = (uint8_t *)malloc((size_t)nbytes);
    if (buf_pix == NULL) {
        rc = TOKS_IMG_E_NOMEM;
        goto cleanup;
    }
    pix = buf_pix;

    for (uint32_t y = 0u; y < h; y++) {
        unsigned char *row = buf_pix + (uint64_t)y * pitch;
        if (vt->read_scanlines(cinfo_buf, &row, 1u) != 1u) {
            rc = TOKS_IMG_E_FORMAT;
            goto cleanup;
        }
    }

    /* Match Pillow JpegDecode.c: accept suspended/zero finish once every row has been decoded. */
    (void)vt->finish_decompress(cinfo_buf);

    /* Match Pillow rawmode CMYK;I: invert every CMYK byte after libjpeg color conversion. */
    if (mode == TOKS_IMG_MODE_CMYK) {
        for (uint64_t i = 0u; i < nbytes; i++) {
            buf_pix[i] = (uint8_t)~buf_pix[i];
        }
    }

    out->w = w;
    out->h = h;
    out->mode = mode;
    out->format = TOKS_IMG_FMT_JPEG;
    out->pix = buf_pix;
    rc = 0;

cleanup:
    vt->destroy_decompress(cinfo_buf);
    if (rc != 0) {
        free(pix);
        jpeg_zero_out(out);
    }
    return rc;
}

/* ---- Zero-frame-allocation streaming encode hook (JCS_EXT_RGBX / JCS_GRAYSCALE 16-row pull) ---------- */

typedef struct timg_jpeg_stream_state {
    const timg_jpeg_vt   *vt;
    uint8_t              *cinfo_buf;
    timg_jpeg_decomp_hdr *cinfo;
    uint32_t              h;
    uint32_t              rows_read;
    uint64_t              row_bytes;
    int64_t               err;
} timg_jpeg_stream_state;

/*
 * Pull up to max_rows sequential scanlines in 16-row batches.
 * Installs a local setjmp guard on cinfo->client_data so libjpeg error_exit never longjmps
 * past timg_stream_encode's stack frame and leaks its L2 ring/strip allocations.
 */
static int64_t timg_jpeg_next_rows(void *ud, uint8_t *dst, uint32_t max_rows, uint32_t *got_rows)
{
    timg_jpeg_stream_state *js = (timg_jpeg_stream_state *)ud;
    if (got_rows != NULL) {
        *got_rows = 0u;
    }
    if (js == NULL || dst == NULL || got_rows == NULL || max_rows == 0u) {
        return TOKS_IMG_E_ARG;
    }
    if (js->err != 0) {
        return js->err;
    }
    if (js->rows_read >= js->h) {
        js->err = TOKS_IMG_E_FORMAT;
        return TOKS_IMG_E_FORMAT;
    }

    uint32_t rem = js->h - js->rows_read;
    uint32_t want = (max_rows < rem) ? max_rows : rem;

    timg_jpeg_guard local_guard;
    void *prev_client = js->cinfo->client_data;
    js->cinfo->client_data = &local_guard;

    if (setjmp(local_guard.env) != 0) {
        js->cinfo->client_data = prev_client;
        js->err = TOKS_IMG_E_FORMAT;
        return TOKS_IMG_E_FORMAT;
    }

    uint32_t delivered = 0u;
    while (delivered < want) {
        uint32_t batch = want - delivered;
        if (batch > 16u) {
            batch = 16u;
        }
        unsigned char *ptrs[16];
        for (uint32_t i = 0u; i < batch; i++) {
            ptrs[i] = (unsigned char *)(dst + (uint64_t)(delivered + i) * js->row_bytes);
        }
        unsigned int got = js->vt->read_scanlines(js->cinfo_buf, ptrs, (unsigned int)batch);
        if (got == 0u || got > (unsigned int)batch) {
            js->cinfo->client_data = prev_client;
            js->err = TOKS_IMG_E_FORMAT;
            return TOKS_IMG_E_FORMAT;
        }
        delivered += (uint32_t)got;
        js->rows_read += (uint32_t)got;
    }

    js->cinfo->client_data = prev_client;
    *got_rows = delivered;
    return 0;
}

/*
 * Drain remaining scanlines [rows_read, h) into an L2-sized scratch buffer (zero full-frame alloc).
 * Must run under the caller's active setjmp guard; any heap allocation is published via *drain_buf_out
 * before calling libjpeg so setjmp error recovery always frees it.
 */
static int64_t timg_jpeg_drain_rows(const timg_jpeg_vt *vt, uint8_t *cinfo_buf,
                                    uint32_t h, uint32_t *rows_read, uint64_t row_bytes,
                                    uint8_t * volatile *drain_buf_out)
{
    uint32_t rem = (h > *rows_read) ? (h - *rows_read) : 0u;
    if (rem == 0u) {
        return 0;
    }

    uint32_t batch_cap = (rem < 16u) ? rem : 16u;
    if (row_bytes > 0ull && (uint64_t)batch_cap * row_bytes > 262144ull) {
        uint64_t fit = 262144ull / row_bytes;
        batch_cap = (fit >= 1ull) ? (uint32_t)fit : 1u;
    }
    uint64_t scratch_bytes = (uint64_t)batch_cap * row_bytes;

    uint8_t stack_buf[4096];
    uint8_t *scratch = stack_buf;
    if (scratch_bytes > sizeof(stack_buf)) {
        if ((uint64_t)(size_t)scratch_bytes != scratch_bytes) {
            return TOKS_IMG_E_NOMEM;
        }
        uint8_t *heap_buf = (uint8_t *)malloc((size_t)scratch_bytes);
        if (heap_buf == NULL) {
            return TOKS_IMG_E_NOMEM;
        }
        *drain_buf_out = heap_buf;
        scratch = heap_buf;
    }

    unsigned char *ptrs[16];
    for (uint32_t i = 0u; i < batch_cap; i++) {
        ptrs[i] = (unsigned char *)(scratch + (uint64_t)i * row_bytes);
    }

    while (*rows_read < h) {
        uint32_t want = h - *rows_read;
        if (want > batch_cap) {
            want = batch_cap;
        }
        unsigned int got = vt->read_scanlines(cinfo_buf, ptrs, (unsigned int)want);
        if (got == 0u || got > (unsigned int)want) {
            return TOKS_IMG_E_FORMAT;
        }
        *rows_read += (uint32_t)got;
    }
    return 0;
}

int64_t timg_jpeg_encode_stream(const toks_img_ctx *ctx, const uint8_t *buf, uint64_t len,
                                int out_kind, void *out, uint64_t cap, toks_img_geo *geo)
{
    if (geo != NULL) {
        memset(geo, 0, sizeof *geo);
    }
    if (ctx == NULL || buf == NULL || (out == NULL && cap != 0u)) {
        return TOKS_IMG_E_ARG;
    }
    if (out_kind != TIMG_OUT_RGB8 && out_kind != TIMG_OUT_F32 && out_kind != TIMG_OUT_BF16) {
        return TOKS_IMG_E_ARG;
    }
    if (!ctx->jpeg.ready) {
        return TOKS_IMG_E_NOCODEC;
    }

    /* Pillow JpegImagePlugin._accept requires FF D8 FF before invoking libjpeg. */
    if (len < 3u || buf[0] != 0xFFu || buf[1] != 0xD8u || buf[2] != 0xFFu) {
        return TOKS_IMG_E_FORMAT;
    }
    if (len > (uint64_t)ULONG_MAX) {
        return TOKS_IMG_E_LIMIT;
    }

    const timg_jpeg_vt *vt = &ctx->jpeg;

    _Alignas(16) uint8_t cinfo_buf[TIMG_JPEG_CINFO_BUF_BYTES];
    _Alignas(16) uint8_t err_buf[TIMG_JPEG_ERR_BUF_BYTES];
    timg_jpeg_guard guard;

    memset(cinfo_buf, 0, sizeof cinfo_buf);
    memset(err_buf, 0, sizeof err_buf);

    timg_jpeg_decomp_hdr *cinfo = (timg_jpeg_decomp_hdr *)(void *)cinfo_buf;
    timg_jpeg_error_mgr *jerr = (timg_jpeg_error_mgr *)(void *)err_buf;
    cinfo->client_data = &guard;
    cinfo->err = (timg_jpeg_error_mgr *)vt->std_error(jerr);
    jerr->error_exit = timg_jpeg_error_exit;
    jerr->emit_message = timg_jpeg_emit_message;
    jerr->output_message = timg_jpeg_output_message;

    uint8_t * volatile drain_buf = NULL;
    volatile int64_t rc = TOKS_IMG_E_FORMAT;

    if (setjmp(guard.env) != 0) {
        rc = TOKS_IMG_E_FORMAT;
        goto cleanup;
    }

    vt->create_decompress(cinfo_buf, vt->abi_ver, vt->cinfo_size);
    vt->mem_src(cinfo_buf, buf, (unsigned long)len);
    if (cinfo->src == NULL) {
        rc = TOKS_IMG_E_FORMAT;
        goto cleanup;
    }
    cinfo->src->fill_input_buffer = timg_jpeg_fill_input_buffer;
    cinfo->src->skip_input_data = timg_jpeg_skip_input_data;

    if (vt->read_header(cinfo_buf, 1) != 1) {
        rc = TOKS_IMG_E_FORMAT;
        goto cleanup;
    }

    uint32_t hdr_w = cinfo->image_width;
    uint32_t hdr_h = cinfo->image_height;
    int comps = cinfo->num_components;
    if (hdr_w == 0u || hdr_h == 0u) {
        rc = TOKS_IMG_E_FORMAT;
        goto cleanup;
    }
    if ((uint64_t)hdr_w * (uint64_t)hdr_h > TOKS_IMG_MAX_PIXELS) {
        rc = TOKS_IMG_E_LIMIT;
        goto cleanup;
    }

#if defined(TIMG_JPEG_NATIVE)
    if (timg_try_native_jpeg(ctx, cinfo)) {
        rc = timg_native_jpeg_encode(ctx, buf, (size_t)len, out_kind, out, cap, geo);
        if (rc != TIMG_STREAM_FALLBACK) { goto cleanup; }
        rc = TOKS_IMG_E_FORMAT;
    }
#endif
    uint32_t mode;
    uint32_t is_rgbx;
    uint32_t row_bpp;
    int expected_out_comps;
    if (comps == 3) {
        cinfo->out_color_space = TIMG_JCS_EXT_RGBX;
        mode = TOKS_IMG_MODE_RGB;
        is_rgbx = 1u;
        row_bpp = 4u;
        expected_out_comps = 4;
    } else if (comps == 1) {
        cinfo->out_color_space = TIMG_JCS_GRAYSCALE;
        mode = TOKS_IMG_MODE_L;
        is_rgbx = 0u;
        row_bpp = 1u;
        expected_out_comps = 1;
    } else {
        /* CMYK (4) and unusual component counts fall back to timg_dec_jpeg. */
        rc = TIMG_STREAM_FALLBACK;
        goto cleanup;
    }

    cinfo->dct_method = TIMG_JDCT_ISLOW;
    cinfo->do_fancy_upsampling = 1;

    int started = vt->start_decompress(cinfo_buf);
#if defined(_WIN32)
    started = (unsigned char)started;
#endif
    if (started == 0) {
        rc = TOKS_IMG_E_FORMAT;
        goto cleanup;
    }

    uint32_t w = cinfo->output_width;
    uint32_t h = cinfo->output_height;
    if (w == 0u || h == 0u || w != hdr_w || h != hdr_h) {
        rc = TOKS_IMG_E_FORMAT;
        goto cleanup;
    }
    if ((uint64_t)w * (uint64_t)h > TOKS_IMG_MAX_PIXELS) {
        rc = TOKS_IMG_E_LIMIT;
        goto cleanup;
    }
    if (cinfo->output_components != expected_out_comps) {
        rc = (comps == 3) ? TIMG_STREAM_FALLBACK : TOKS_IMG_E_FORMAT;
        goto cleanup;
    }

    toks_img_geo g;
    int64_t grc = toks_img_geometry(ctx, w, h, &g);
    if (grc != 0) {
        rc = grc;
        goto cleanup;
    }
    uint64_t required = (out_kind == TIMG_OUT_RGB8) ? g.rgb_bytes : g.tensor_elems;
    if (required > (uint64_t)INT64_MAX) {
        rc = TOKS_IMG_E_LIMIT;
        goto cleanup;
    }

    uint64_t row_bytes = (uint64_t)w * (uint64_t)row_bpp;

    /* Sizing query (out == NULL && cap == 0): validate JPEG bitstream via L2 scratch. */
    if (out == NULL && cap == 0u) {
        uint32_t rows_read = 0u;
        int64_t drc = timg_jpeg_drain_rows(vt, cinfo_buf, h, &rows_read, row_bytes, &drain_buf);
        if (drc != 0) {
            rc = drc;
            goto cleanup;
        }
        int fin = vt->finish_decompress(cinfo_buf);
#if defined(_WIN32)
        fin = (unsigned char)fin;
#endif
        if (fin == 0) {
            rc = TOKS_IMG_E_FORMAT;
            goto cleanup;
        }
        if (geo != NULL) {
            *geo = g;
        }
        rc = (int64_t)required;
        goto cleanup;
    }
    if (out == NULL) {
        rc = TOKS_IMG_E_ARG;
        goto cleanup;
    }
    if (cap < required) {
        if (geo != NULL) {
            *geo = g;
        }
        rc = TOKS_IMG_E_CAP;
        goto cleanup;
    }

    timg_jpeg_stream_state js;
    memset(&js, 0, sizeof js);
    js.vt = vt;
    js.cinfo_buf = cinfo_buf;
    js.cinfo = cinfo;
    js.h = h;
    js.rows_read = 0u;
    js.row_bytes = row_bytes;
    js.err = 0;

    timg_stream_src s;
    memset(&s, 0, sizeof s);
    s.w = w;
    s.h = h;
    s.mode = mode;
    s.has_trns = 0u;
    s.trns_v = 0u;
    s.pcore = 0u;
    s.is_rgbx = is_rgbx;
    s.pal = NULL;
    s.next_rows = timg_jpeg_next_rows;
    s.ud = &js;

    int64_t ret = timg_stream_encode(ctx, &s, &g, out_kind, out, cap);
    if (ret < 0) {
        rc = ret;
        goto cleanup;
    }

    /* Drain any unconsumed trailing rows and verify EOI via finish_decompress. */
    if (js.rows_read < h) {
        int64_t drc = timg_jpeg_drain_rows(vt, cinfo_buf, h, &js.rows_read, row_bytes, &drain_buf);
        if (drc != 0) {
            rc = drc;
            goto cleanup;
        }
    }
    int fin = vt->finish_decompress(cinfo_buf);
#if defined(_WIN32)
    fin = (unsigned char)fin;
#endif
    if (fin == 0) {
        rc = TOKS_IMG_E_FORMAT;
        goto cleanup;
    }

    if (geo != NULL) {
        *geo = g;
    }
    rc = ret;

cleanup:
    vt->destroy_decompress(cinfo_buf);
    free(drain_buf);
    if (geo != NULL && rc < 0 && rc != TOKS_IMG_E_CAP) {
        memset(geo, 0, sizeof *geo);
    }
    return rc;
}
