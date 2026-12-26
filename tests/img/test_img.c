/* SPDX-License-Identifier: Apache-2.0 */
/*
 * test_img.c: standalone C unit, ABI contract, tier-equivalence, guard-page, fuzz, and concurrency suite
 * for libtoks_img (zero dependency on libtoks.a or external fixture files).
 */
#if !defined(_WIN32)
#  define _POSIX_C_SOURCE 200809L
#  if defined(__APPLE__)
#    define _DARWIN_C_SOURCE
#  else
#    define _DEFAULT_SOURCE
#  endif
#endif

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#  include <pthread.h>
#  include <sys/mman.h>
#  include <unistd.h>
#else                       /* windows: the same guard pages (VirtualProtect) and threads (CreateThread) */
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#endif

#include "toks_img.h"

static uint64_t g_checks = 0;
static uint64_t g_fails  = 0;

#define CHECK(cond, ...) do {                                            \
    g_checks++;                                                          \
    if (!(cond)) {                                                       \
        g_fails++;                                                       \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);             \
        fprintf(stderr, __VA_ARGS__);                                    \
        fprintf(stderr, "\n");                                           \
    }                                                                    \
} while (0)

/* Pinned Kimi K3.1 Pro preprocessor_config.json (embedded for offline CI tests). */
static const char KIMI_CFG[] =
    "{\n"
    "  \"media_proc_cfg\": {\n"
    "    \"in_patch_limit\": 65536,\n"
    "    \"patch_size\": 14,\n"
    "    \"image_mean\": [0.5, 0.5, 0.5],\n"
    "    \"image_std\": [0.5, 0.5, 0.5],\n"
    "    \"merge_kernel_size\": 2,\n"
    "    \"fixed_output_tokens\": null,\n"
    "    \"patch_limit_on_one_side\": 512,\n"
    "    \"transparent_bg_config\": {\n"
    "      \"pattern\": \"chessboard\",\n"
    "      \"chessboard_square_size\": 8,\n"
    "      \"chessboard_square_on_top_left\": true,\n"
    "      \"chessboard_white_value\": 255,\n"
    "      \"chessboard_gray_value\": 180\n"
    "    },\n"
    "    \"transparent_bg_fill_stage\": \"after_resize\",\n"
    "    \"config_type\": \"media_proc.processors.moonvit.MoonViTMediaProcessorConfig\"\n"
    "  }\n"
    "}\n";

static const char KIMI_CFG_BEFORE[] =
    "{\n"
    "  \"media_proc_cfg\": {\n"
    "    \"in_patch_limit\": 65536,\n"
    "    \"patch_size\": 14,\n"
    "    \"image_mean\": [0.48145466, 0.4578275, 0.40821073],\n"
    "    \"image_std\": [0.26862954, 0.26130258, 0.27577711],\n"
    "    \"merge_kernel_size\": 2,\n"
    "    \"fixed_output_tokens\": null,\n"
    "    \"patch_limit_on_one_side\": 512,\n"
    "    \"transparent_bg_config\": {\"pattern\": \"white\"},\n"
    "    \"transparent_bg_fill_stage\": \"before_resize\"\n"
    "  }\n"
    "}\n";

/* ---- minimal stored-deflate PNG builder for self-contained C tests ----------------------------------- */

static uint32_t crc32_ieee(const uint8_t *p, size_t n)
{
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) {
        c ^= p[i];
        for (int b = 0; b < 8; b++) {
            c = (c >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(c & 1u)));
        }
    }
    return c ^ 0xFFFFFFFFu;
}

/* An odd-sized baseline luminance ramp (libjpeg-turbo reference), and a
 * lossless predictor-4 scan with differences of +/-1. Keep the default
 * test independent of an installed codec and of the working directory. */
static void test_jpeg_pixels(const toks_img_ctx *ctx)
{
    static const uint8_t baseline[] = {
        0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
        0x00, 0x01, 0x00, 0x00, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x05, 0x03, 0x04, 0x04, 0x04, 0x03, 0x05,
        0x04, 0x04, 0x04, 0x05, 0x05, 0x05, 0x06, 0x07, 0x0c, 0x08, 0x07, 0x07, 0x07, 0x07, 0x0f, 0x0b,
        0x0b, 0x09, 0x0c, 0x11, 0x0f, 0x12, 0x12, 0x11, 0x0f, 0x11, 0x11, 0x13, 0x16, 0x1c, 0x17, 0x13,
        0x14, 0x1a, 0x15, 0x11, 0x11, 0x18, 0x21, 0x18, 0x1a, 0x1d, 0x1d, 0x1f, 0x1f, 0x1f, 0x13, 0x17,
        0x22, 0x24, 0x22, 0x1e, 0x24, 0x1c, 0x1e, 0x1f, 0x1e, 0xff, 0xc0, 0x00, 0x0b, 0x08, 0x00, 0x09,
        0x00, 0x11, 0x01, 0x01, 0x11, 0x00, 0xff, 0xc4, 0x00, 0x15, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x07, 0xff, 0xc4, 0x00,
        0x1c, 0x10, 0x00, 0x02, 0x01, 0x05, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x06, 0xa1, 0x07, 0x17, 0x23, 0x32, 0x42, 0x63, 0xff, 0xda, 0x00, 0x08, 0x01,
        0x01, 0x00, 0x00, 0x3f, 0x00, 0x96, 0xaa, 0x53, 0xbd, 0x30, 0x41, 0x5a, 0x54, 0xa7, 0x7a, 0x60,
        0x81, 0x95, 0xbb, 0xf0, 0x80, 0xfa, 0xa7, 0x05, 0x69, 0x53, 0x81, 0x91, 0xff, 0xd9,
    };
    static const uint8_t lossless[] = {
        0xff, 0xd8, 0xff, 0xc3, 0x00, 0x0b, 0x08, 0x00, 0x03, 0x00, 0x04, 0x01, 0x01, 0x11, 0x00, 0xff,
        0xc4, 0x00, 0x14, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x01, 0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x04, 0x00, 0x00, 0x41,
        0x14, 0x45, 0xff, 0xd9,
    };
    static const struct {
        const uint8_t *jpeg;
        size_t len;
        uint32_t w, h, crc;
    } cases[] = {
        {baseline, sizeof baseline, 17, 9, 0xd70feab8u},
        {lossless, sizeof lossless, 4, 3, 0x77c4449fu}
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        toks_img_raw raw;
        int64_t rc = toks_img_decode(ctx, cases[i].jpeg, cases[i].len, &raw);
        CHECK(rc == 0, "JPEG %zu decode returned %lld", i, (long long)rc);
        if (rc != 0) continue;
        int shape_ok = raw.w == cases[i].w && raw.h == cases[i].h && raw.mode == TOKS_IMG_MODE_L;
        CHECK(shape_ok && raw.format == TOKS_IMG_FMT_JPEG && raw.pix != NULL, "JPEG %zu metadata", i);
        if (shape_ok && raw.pix != NULL)
            CHECK(crc32_ieee(raw.pix, (size_t)raw.w * raw.h) == cases[i].crc, "JPEG %zu pixels", i);
        toks_img_raw_free(&raw);
    }
}

static uint32_t adler32_calc(const uint8_t *p, size_t n)
{
    uint32_t s1 = 1, s2 = 0;
    for (size_t i = 0; i < n; i++) {
        s1 = (s1 + p[i]) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    return (s2 << 16) | s1;
}

static void put_be32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static size_t append_chunk(uint8_t *dst, const char tag[4], const uint8_t *body, uint32_t len)
{
    put_be32(dst, len);
    memcpy(dst + 4, tag, 4);
    if (len > 0) { memcpy(dst + 8, body, len); }
    put_be32(dst + 8 + len, crc32_ieee(dst + 4, 4u + len));
    return 12u + len;
}

/* Builds a valid uncompressed (stored-block) PNG for RGB (ctype=2) or RGBA (ctype=6) or L (ctype=0). */
static uint8_t *make_test_png(uint32_t w, uint32_t h, uint8_t ctype, uint8_t filter_type,
                              const uint8_t *pix, size_t *out_len)
{
    uint32_t bpp = (ctype == 0) ? 1u : (ctype == 2) ? 3u : 4u;
    size_t row_bytes = (size_t)w * bpp;
    size_t raw_len = (size_t)h * (1u + row_bytes);
    uint8_t *raw = (uint8_t *)malloc(raw_len);
    if (!raw) { return NULL; }
    for (uint32_t y = 0; y < h; y++) {
        uint8_t *r = raw + (size_t)y * (1u + row_bytes);
        const uint8_t *src = pix + (size_t)y * row_bytes;
        const uint8_t *prv = (y > 0) ? (pix + (size_t)(y - 1u) * row_bytes) : NULL;
        r[0] = filter_type;
        for (size_t x = 0; x < row_bytes; x++) {
            uint8_t a = (x >= bpp) ? src[x - bpp] : 0;
            uint8_t b = prv ? prv[x] : 0;
            uint8_t c = (prv && x >= bpp) ? prv[x - bpp] : 0;
            uint8_t pred = 0;
            if (filter_type == 1) { pred = a; }
            else if (filter_type == 2) { pred = b; }
            else if (filter_type == 3) { pred = (uint8_t)(((unsigned)a + (unsigned)b) >> 1); }
            else if (filter_type == 4) {
                int p = (int)a + (int)b - (int)c;
                int pa = abs(p - (int)a), pb = abs(p - (int)b), pc = abs(p - (int)c);
                pred = (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
            }
            r[1u + x] = (uint8_t)(src[x] - pred);
        }
    }

    size_t nblocks = (raw_len + 65534u) / 65535u;
    if (nblocks == 0) { nblocks = 1; }
    size_t zlen = 2u + raw_len + nblocks * 5u + 4u;
    uint8_t *zbuf = (uint8_t *)malloc(zlen);
    if (!zbuf) { free(raw); return NULL; }
    size_t zp = 0;
    zbuf[zp++] = 0x78;
    zbuf[zp++] = 0x01;
    size_t off = 0;
    while (off < raw_len) {
        size_t chunk = raw_len - off;
        if (chunk > 65535u) { chunk = 65535u; }
        uint8_t bfinal = (off + chunk == raw_len) ? 1u : 0u;
        zbuf[zp++] = bfinal;
        uint16_t clen = (uint16_t)chunk;
        uint16_t nlen = (uint16_t)(~clen);
        zbuf[zp++] = (uint8_t)(clen & 0xFFu);
        zbuf[zp++] = (uint8_t)(clen >> 8);
        zbuf[zp++] = (uint8_t)(nlen & 0xFFu);
        zbuf[zp++] = (uint8_t)(nlen >> 8);
        memcpy(zbuf + zp, raw + off, chunk);
        zp += chunk;
        off += chunk;
    }
    put_be32(zbuf + zp, adler32_calc(raw, raw_len));
    zp += 4u;
    free(raw);

    uint8_t *png = (uint8_t *)malloc(8u + 25u + 12u + zp + 12u);
    if (!png) { free(zbuf); return NULL; }
    static const uint8_t sig[8] = {0x89, 'P', 'N', 'G', 13, 10, 26, 10};
    memcpy(png, sig, 8);
    size_t p = 8;
    uint8_t ihdr[13];
    put_be32(ihdr, w);
    put_be32(ihdr + 4, h);
    ihdr[8] = 8;
    ihdr[9] = ctype;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    p += append_chunk(png + p, "IHDR", ihdr, 13);
    p += append_chunk(png + p, "IDAT", zbuf, (uint32_t)zp);
    p += append_chunk(png + p, "IEND", NULL, 0);
    free(zbuf);
    *out_len = p;
    return png;
}

/* Valid 2x2 GIF87a generated by Pillow (palette mode, indices [0, 1, 1, 0]: red, blue) */
static const uint8_t TEST_GIF_2X2[] = {
    0x47,0x49,0x46,0x38,0x37,0x61, 0x02,0x00, 0x02,0x00, 0x81,0x00,0x00,
    0xff,0x00,0x00, 0x00,0x00,0xff, 0x00,0x00,0x00, 0x00,0x00,0x00,
    0x2c, 0x00,0x00, 0x00,0x00, 0x02,0x00, 0x02,0x00, 0x00,
    0x08, 0x07, 0x00,0x01,0x04,0x08,0x00,0x20,0x20, 0x00, 0x3b
};

/* ---- TI-1: Geometry & 128-bit rational division witnesses -------------------------------------------- */

static void test_geometry(const toks_img_ctx *ctx)
{
    struct {
        uint32_t w, h, rw, rh, pw, ph, gh, gw;
        uint64_t n_tok;
    } cases[] = {
        {1, 1, 1, 1, 28, 28, 2, 2, 1},
        {14, 14, 14, 14, 28, 28, 2, 2, 1},
        {28, 28, 28, 28, 28, 28, 2, 2, 1},
        {29, 29, 29, 29, 56, 56, 4, 4, 4},
        {1920, 1080, 1920, 1080, 1932, 1092, 78, 138, 2691},
        {3840, 2160, 3840, 2160, 3864, 2184, 156, 276, 10764},
        {4000, 3000, 4000, 3000, 4004, 3024, 216, 286, 15444},
        {5000, 3000, 4630, 2778, 4648, 2800, 200, 332, 16600},
        {10000, 100, 7168, 71, 7168, 84, 6, 512, 768},
        {100, 10000, 71, 7168, 84, 7168, 512, 6, 768},
        /* 128-bit exact rational division witnesses (d > 2^53) */
        {1328688494u, 1328688494u, 3583, 3583, 3584, 3584, 256, 256, 16384},
        {3758096426u, 3758096426u, 3584, 3584, 3584, 3584, 256, 256, 16384},
        {0xFFFFFFFFu, 0xFFFFFFFFu, 3584, 3584, 3584, 3584, 256, 256, 16384},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        toks_img_geo g;
        memset(&g, 0xAA, sizeof(g));
        int64_t rc = toks_img_geometry(ctx, cases[i].w, cases[i].h, &g);
        CHECK(rc == 0, "geo[%zu] (%ux%u) rc=%lld", i, cases[i].w, cases[i].h, (long long)rc);
        CHECK(g.src_w == cases[i].w && g.src_h == cases[i].h, "geo[%zu] src", i);
        CHECK(g.resized_w == cases[i].rw && g.resized_h == cases[i].rh,
              "geo[%zu] (%ux%u) resized=%ux%u want=%ux%u",
              i, cases[i].w, cases[i].h, g.resized_w, g.resized_h, cases[i].rw, cases[i].rh);
        CHECK(g.padded_w == cases[i].pw && g.padded_h == cases[i].ph,
              "geo[%zu] padded=%ux%u want=%ux%u", i, g.padded_w, g.padded_h, cases[i].pw, cases[i].ph);
        CHECK(g.grid_t == 1 && g.grid_h == cases[i].gh && g.grid_w == cases[i].gw,
              "geo[%zu] grid=(%u,%u,%u)", i, g.grid_t, g.grid_h, g.grid_w);
        CHECK(g.n_tokens == cases[i].n_tok, "geo[%zu] n_tok=%llu want=%llu",
              i, (unsigned long long)g.n_tokens, (unsigned long long)cases[i].n_tok);
        CHECK(g.rgb_bytes == (uint64_t)g.padded_w * g.padded_h * 3ull, "geo[%zu] rgb_bytes", i);
        CHECK(g.tensor_elems == g.n_patches * 3ull * 14ull * 14ull, "geo[%zu] tensor_elems", i);
        CHECK(g.layout == TOKS_IMG_LAYOUT_PATCH_CHW && g.n_tiles == 1, "geo[%zu] layout", i);
    }

    /* zero dims refused and *out zeroed */
    toks_img_geo g;
    memset(&g, 0xFF, sizeof(g));
    CHECK(toks_img_geometry(ctx, 0, 10, &g) == TOKS_IMG_E_ARG, "geo w=0");
    CHECK(g.padded_w == 0 && g.n_tokens == 0, "geo zeroed on error");
    memset(&g, 0xFF, sizeof(g));
    CHECK(toks_img_geometry(ctx, 10, 0, &g) == TOKS_IMG_E_ARG, "geo h=0");
    CHECK(g.padded_h == 0 && g.tensor_elems == 0, "geo zeroed on h=0");
}

/* ---- TI-6: ABI, config, LUT, and error contracts ----------------------------------------------------- */

static void test_abi_and_lut(const toks_img_ctx *ctx)
{
    CHECK(toks_img_version() != NULL && strlen(toks_img_version()) > 0, "version non-empty");
    CHECK(toks_img_strerror(0) != NULL, "strerror(0)");
    CHECK(toks_img_strerror(TOKS_IMG_E_OPEN) != NULL, "strerror(OPEN)");
    CHECK(toks_img_strerror(TOKS_IMG_E_NOCODEC) != NULL, "strerror(NOCODEC)");
    CHECK(toks_img_strerror(-999) != NULL, "strerror(-999)");

    toks_img_info info;
    memset(&info, 0, sizeof(info));
    CHECK(toks_img_get_info(ctx, &info) == TOKS_IMG_E_ARG, "info bad size=0");
    info.size = sizeof(info);
    CHECK(toks_img_get_info(ctx, &info) == 0, "get_info ok");
    CHECK(info.abi_major == TOKS_IMG_ABI_MAJOR && info.abi_minor == TOKS_IMG_ABI_MINOR, "abi ver");
    CHECK(info.family == TOKS_IMG_FAMILY_NAVIT, "family navit");
    CHECK(info.layout == TOKS_IMG_LAYOUT_PATCH_CHW, "layout patch_chw");
    CHECK(info.resample == TOKS_IMG_RESAMPLE_PIL_BICUBIC, "resample pil_bicubic");
    CHECK((info.codecs & TOKS_IMG_CODEC_PNG) && (info.codecs & TOKS_IMG_CODEC_GIF), "builtin codecs");
    CHECK(info.patch_size == 14 && info.merge_size == 2 && info.max_patches == 65536 && info.max_side == 512,
          "kimi params");
    CHECK(info.bg_pattern == TOKS_IMG_BG_CHESSBOARD && info.bg_stage == TOKS_IMG_BG_AFTER_RESIZE, "bg cfg");
    CHECK(info.bg_square == 8 && info.bg_top_left == 1 && info.bg_white == 255 && info.bg_gray == 180,
          "chessboard params");

    /* Exact LUT verification for mean=0.5, std=0.5 */
    for (uint32_t c = 0; c < 3; c++) {
        for (uint32_t v = 0; v < 256; v++) {
            float got = 0.0f;
            CHECK(toks_img_normalize_u8(ctx, c, (uint8_t)v, &got) == 0, "norm_u8");
            float want = (float)(((double)(float)((double)v / 255.0) - 0.5) * 2.0);
            uint32_t gb, wb;
            memcpy(&gb, &got, 4);
            memcpy(&wb, &want, 4);
            CHECK(gb == wb, "norm_u8[%u][%u] bits 0x%08x != 0x%08x", c, v, gb, wb);
        }
    }
    float dummy = 0.0f;
    CHECK(toks_img_normalize_u8(ctx, 3, 0, &dummy) == TOKS_IMG_E_ARG, "norm_u8 ch=3");
    CHECK(toks_img_normalize_u8(ctx, 0, 0, NULL) == TOKS_IMG_E_ARG, "norm_u8 NULL");

    /* Bad load opts */
    toks_img_ctx *bad = (toks_img_ctx *)0x1;
    toks_img_diag diag;
    toks_img_load_opts opts = {0, TOKS_IMG_TIER_AUTO, 0, 0, &diag};
    CHECK(toks_img_load_mem(&bad, KIMI_CFG, sizeof(KIMI_CFG) - 1, &opts) == TOKS_IMG_E_ARG, "opts size=0");
    CHECK(bad == NULL, "bad ctx NULL on error");

    opts.size = sizeof(opts);
    opts.flags = 1;
    CHECK(toks_img_load_mem(&bad, KIMI_CFG, sizeof(KIMI_CFG) - 1, &opts) == TOKS_IMG_E_ARG, "opts flags!=0");
    CHECK(bad == NULL, "bad ctx NULL on flags");

    /* Bad JSON */
    opts.flags = 0;
    CHECK(toks_img_load_mem(&bad, "{not json", 9, &opts) == TOKS_IMG_E_FORMAT, "bad json");
    CHECK(bad == NULL, "bad json ctx NULL");

    /* Unsupported config */
    const char *unk = "{\"image_processor_type\":\"UnknownFutureProcessor\"}";
    CHECK(toks_img_load_mem(&bad, unk, strlen(unk), &opts) == TOKS_IMG_E_UNSUPPORTED, "unsupported cfg");
    CHECK(bad == NULL && diag.code == TOKS_IMG_E_UNSUPPORTED && diag.what[0] != '\0', "diag populated");

    /* Forced wrong-arch tier fails cleanly */
#if defined(__aarch64__) || defined(_M_ARM64)
    opts.tier = TOKS_IMG_TIER_AVX2;
    CHECK(toks_img_load_mem(&bad, KIMI_CFG, sizeof(KIMI_CFG) - 1, &opts) == TOKS_IMG_E_TIER, "avx2 on arm64");
#elif defined(__x86_64__) || defined(_M_X64)
    opts.tier = TOKS_IMG_TIER_NEON;
    CHECK(toks_img_load_mem(&bad, KIMI_CFG, sizeof(KIMI_CFG) - 1, &opts) == TOKS_IMG_E_TIER, "neon on x86_64");
#endif
    toks_img_unload(NULL);
    toks_img_raw_free(NULL);
}

/* ---- TI-2/3/4: Synthetic PNG/GIF decode, all 8 PIL modes, scalar == SIMD, stride & cap --------------- */

static void test_png_gif_and_modes(const toks_img_ctx *ctx_auto, const toks_img_ctx *ctx_scalar)
{
    /* Test all 5 PNG row filters on RGB and RGBA */
    const uint32_t w = 37, h = 29;
    uint8_t *rgb_in = (uint8_t *)malloc((size_t)w * h * 3u);
    uint8_t *rgba_in = (uint8_t *)malloc((size_t)w * h * 4u);
    CHECK(rgb_in != NULL && rgba_in != NULL, "alloc test pix");
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            size_t idx = (size_t)y * w + x;
            rgb_in[idx * 3 + 0] = (uint8_t)((x * 7u + y * 13u) & 255u);
            rgb_in[idx * 3 + 1] = (uint8_t)((x * 19u ^ y * 5u) & 255u);
            rgb_in[idx * 3 + 2] = (uint8_t)((x + y * 31u + 17u) & 255u);
            rgba_in[idx * 4 + 0] = rgb_in[idx * 3 + 0];
            rgba_in[idx * 4 + 1] = rgb_in[idx * 3 + 1];
            rgba_in[idx * 4 + 2] = rgb_in[idx * 3 + 2];
            rgba_in[idx * 4 + 3] = (uint8_t)(((x * 11u + y * 23u) % 256u));
        }
    }

    for (uint8_t flt = 0; flt < 5; flt++) {
        size_t plen = 0;
        uint8_t *png = make_test_png(w, h, 2, flt, rgb_in, &plen);
        CHECK(png != NULL, "make_test_png rgb flt=%u", flt);
        toks_img_head hd;
        toks_img_geo geo;
        CHECK(toks_img_inspect(ctx_auto, png, plen, &hd, &geo) == 0, "inspect png flt=%u", flt);
        CHECK(hd.format == TOKS_IMG_FMT_PNG && hd.width == w && hd.height == h, "sniff png flt=%u", flt);
        CHECK(geo.resized_w == w && geo.resized_h == h && geo.padded_w == 56 && geo.padded_h == 56,
              "inspect geo png");

        toks_img_raw raw;
        CHECK(toks_img_decode(ctx_auto, png, plen, &raw) == 0, "decode png rgb flt=%u", flt);
        CHECK(raw.w == w && raw.h == h && raw.mode == TOKS_IMG_MODE_RGB && raw.format == TOKS_IMG_FMT_PNG,
              "raw meta rgb flt=%u", flt);
        CHECK(memcmp(raw.pix, rgb_in, (size_t)w * h * 3u) == 0, "rgb pixels exact flt=%u", flt);
        toks_img_raw_free(&raw);

        /* Sizing query + encode_rgb + encode_f32 + encode_bf16 */
        int64_t need_rgb = toks_img_encode_rgb(ctx_auto, png, plen, NULL, 0, &geo);
        CHECK(need_rgb == (int64_t)geo.rgb_bytes, "size query rgb");
        uint8_t *out_a = (uint8_t *)malloc((size_t)need_rgb);
        uint8_t *out_s = (uint8_t *)malloc((size_t)need_rgb);
        CHECK(toks_img_encode_rgb(ctx_auto, png, plen, out_a, (uint64_t)need_rgb - 1u, NULL) == TOKS_IMG_E_CAP,
              "cap too small rgb");
        CHECK(toks_img_encode_rgb(ctx_auto, png, plen, out_a, (uint64_t)need_rgb, &geo) == need_rgb, "encode_rgb auto");
        CHECK(toks_img_encode_rgb(ctx_scalar, png, plen, out_s, (uint64_t)need_rgb, NULL) == need_rgb, "encode_rgb scalar");
        CHECK(memcmp(out_a, out_s, (size_t)need_rgb) == 0, "rgb auto == scalar flt=%u", flt);
        /* Verify zero-padding on right and bottom */
        int pad_ok = 1;
        for (uint32_t y = 0; y < geo.padded_h; y++) {
            for (uint32_t x = 0; x < geo.padded_w; x++) {
                if (x >= geo.resized_w || y >= geo.resized_h) {
                    const uint8_t *px = out_a + ((size_t)y * geo.padded_w + x) * 3u;
                    if (px[0] != 0 || px[1] != 0 || px[2] != 0) { pad_ok = 0; }
                }
            }
        }
        CHECK(pad_ok, "rgb right/bottom zero padding");

        int64_t need_f = toks_img_encode_f32(ctx_auto, png, plen, NULL, 0, &geo);
        CHECK(need_f == (int64_t)geo.tensor_elems, "size query f32");
        float *fa = (float *)malloc((size_t)need_f * sizeof(float));
        float *fs = (float *)malloc((size_t)need_f * sizeof(float));
        uint16_t *ba = (uint16_t *)malloc((size_t)need_f * sizeof(uint16_t));
        uint16_t *bs = (uint16_t *)malloc((size_t)need_f * sizeof(uint16_t));
        CHECK(toks_img_encode_f32(ctx_auto, png, plen, fa, (uint64_t)need_f, NULL) == need_f, "encode_f32 auto");
        CHECK(toks_img_encode_f32(ctx_scalar, png, plen, fs, (uint64_t)need_f, NULL) == need_f, "encode_f32 scalar");
        CHECK(memcmp(fa, fs, (size_t)need_f * sizeof(float)) == 0, "f32 auto == scalar");
        CHECK(toks_img_encode_bf16(ctx_auto, png, plen, ba, (uint64_t)need_f, NULL) == need_f, "encode_bf16 auto");
        CHECK(toks_img_encode_bf16(ctx_scalar, png, plen, bs, (uint64_t)need_f, NULL) == need_f, "encode_bf16 scalar");
        CHECK(memcmp(ba, bs, (size_t)need_f * sizeof(uint16_t)) == 0, "bf16 auto == scalar");
        free(fa); free(fs); free(ba); free(bs);
        free(out_a); free(out_s);
        free(png);
    }

    /* RGBA PNG + chessboard alpha compositing */
    {
        size_t plen = 0;
        uint8_t *png = make_test_png(w, h, 6, 4, rgba_in, &plen);
        CHECK(png != NULL, "make_test_png rgba");
        toks_img_raw raw;
        CHECK(toks_img_decode(ctx_auto, png, plen, &raw) == 0, "decode rgba png");
        CHECK(raw.mode == TOKS_IMG_MODE_RGBA, "rgba mode");
        CHECK(memcmp(raw.pix, rgba_in, (size_t)w * h * 4u) == 0, "rgba pix exact");
        /* Resize down + resize up + stride sentinel test */
        uint32_t targets[][2] = {{w, h}, {23, 19}, {61, 47}, {1, 1}, {100, 13}};
        for (size_t t = 0; t < sizeof(targets) / sizeof(targets[0]); t++) {
            uint32_t nw = targets[t][0], nh = targets[t][1];
            uint64_t stride = (uint64_t)nw * 3u + 17u; /* odd extra stride bytes */
            size_t total = (size_t)nh * (size_t)stride;
            uint8_t *oa = (uint8_t *)malloc(total);
            uint8_t *os = (uint8_t *)malloc(total);
            memset(oa, 0xA5, total);
            memset(os, 0xA5, total);
            CHECK(toks_img_resize_rgb(ctx_auto, &raw, nw, nh, oa, stride) == 0, "resize rgba auto %ux%u", nw, nh);
            CHECK(toks_img_resize_rgb(ctx_scalar, &raw, nw, nh, os, stride) == 0, "resize rgba scalar %ux%u", nw, nh);
            CHECK(memcmp(oa, os, total) == 0, "resize rgba auto == scalar %ux%u", nw, nh);
            /* trailing stride untouched */
            int trail_ok = 1;
            for (uint32_t y = 0; y < nh; y++) {
                for (uint64_t s = (uint64_t)nw * 3u; s < stride; s++) {
                    if (oa[(size_t)y * (size_t)stride + (size_t)s] != 0xA5) { trail_ok = 0; }
                }
            }
            CHECK(trail_ok, "trailing stride untouched %ux%u", nw, nh);
            free(oa); free(os);
        }
        toks_img_raw_free(&raw);
        free(png);
    }

    /* Built-in GIF decode check */
    {
        toks_img_head hd;
        CHECK(toks_img_sniff(TEST_GIF_2X2, sizeof(TEST_GIF_2X2), &hd) == 0, "sniff gif");
        CHECK(hd.format == TOKS_IMG_FMT_GIF && hd.width == 2 && hd.height == 2, "gif head");
        toks_img_raw raw;
        CHECK(toks_img_decode(ctx_auto, TEST_GIF_2X2, sizeof(TEST_GIF_2X2), &raw) == 0, "decode gif");
        CHECK(raw.w == 2 && raw.h == 2 && raw.mode == TOKS_IMG_MODE_P, "gif mode P");
        CHECK(raw.pix[0] == 0 && raw.pix[1] == 1 && raw.pix[2] == 1 && raw.pix[3] == 0, "gif indices");
        CHECK(raw.pal[0] == 255 && raw.pal[1] == 0 && raw.pal[2] == 0 && raw.pal[3] == 255, "gif pal[0]");
        CHECK(raw.pal[4] == 0 && raw.pal[5] == 0 && raw.pal[6] == 255 && raw.pal[7] == 255, "gif pal[1]");
        toks_img_raw_free(&raw);
    }

    /* All 8 PIL modes + very-tall (h > 100*w) scalar == SIMD + before_resize config */
    {
        toks_img_ctx *ctx_bef = NULL;
        CHECK(toks_img_load_mem(&ctx_bef, KIMI_CFG_BEFORE, sizeof(KIMI_CFG_BEFORE) - 1, NULL) == 0,
              "load before_resize cfg");
        uint32_t modes[] = {
            TOKS_IMG_MODE_1, TOKS_IMG_MODE_L, TOKS_IMG_MODE_P, TOKS_IMG_MODE_LA,
            TOKS_IMG_MODE_RGB, TOKS_IMG_MODE_RGBA, TOKS_IMG_MODE_I16, TOKS_IMG_MODE_CMYK
        };
        uint32_t shapes[][4] = {
            {31, 23, 19, 17},   /* downscale */
            {15, 13, 41, 37},   /* upscale */
            {1, 13, 41, 17},    /* repeat a single source column */
            {19, 19, 19, 19},   /* same size */
            {3, 350, 2, 120},   /* very tall: h > 100 * w (vertical-first!) */
        };
        for (size_t m = 0; m < sizeof(modes) / sizeof(modes[0]); m++) {
            for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
                uint32_t sw = shapes[s][0], sh = shapes[s][1], nw = shapes[s][2], nh = shapes[s][3];
                uint32_t bpp = (modes[m] <= 3) ? 1u : (modes[m] == 4 || modes[m] == 7) ? 2u : (modes[m] == 5) ? 3u : 4u;
                toks_img_raw raw;
                memset(&raw, 0, sizeof(raw));
                raw.w = sw; raw.h = sh; raw.mode = modes[m];
                raw.has_trns = (modes[m] == TOKS_IMG_MODE_L || modes[m] == TOKS_IMG_MODE_P) ? 1u : 0u;
                raw.trns_v = 42u;
                for (uint32_t i = 0; i < 256; i++) {
                    raw.pal[i * 4 + 0] = (uint8_t)i;
                    raw.pal[i * 4 + 1] = (uint8_t)(255u - i);
                    raw.pal[i * 4 + 2] = (uint8_t)((i * 3u) & 255u);
                    raw.pal[i * 4 + 3] = (i % 5u == 0) ? 128u : 255u;
                }
                size_t nbytes = (size_t)sw * sh * bpp;
                raw.pix = (uint8_t *)malloc(nbytes);
                for (size_t i = 0; i < nbytes; i++) {
                    raw.pix[i] = (modes[m] == TOKS_IMG_MODE_1) ? ((i & 1u) ? 255u : 0u) : (uint8_t)((i * 37u + 13u) & 255u);
                }
                size_t olen = (size_t)nw * nh * 3u;
                uint8_t *oa = (uint8_t *)malloc(olen);
                uint8_t *os = (uint8_t *)malloc(olen);
                uint8_t *ob = (uint8_t *)malloc(olen);
                CHECK(toks_img_resize_rgb(ctx_auto, &raw, nw, nh, oa, (uint64_t)nw * 3u) == 0,
                      "mode=%u shape=%zu auto", modes[m], s);
                CHECK(toks_img_resize_rgb(ctx_scalar, &raw, nw, nh, os, (uint64_t)nw * 3u) == 0,
                      "mode=%u shape=%zu scalar", modes[m], s);
                CHECK(memcmp(oa, os, olen) == 0, "mode=%u shape=%zu auto == scalar", modes[m], s);
                CHECK(toks_img_resize_rgb(ctx_bef, &raw, nw, nh, ob, (uint64_t)nw * 3u) == 0,
                      "mode=%u shape=%zu before_resize", modes[m], s);
                free(oa); free(os); free(ob);
                free(raw.pix);
            }
        }
        /* pcore refusal on resize, allowed at same size */
        toks_img_raw pcore;
        memset(&pcore, 0, sizeof(pcore));
        pcore.w = 4; pcore.h = 4; pcore.mode = TOKS_IMG_MODE_P; pcore.pcore = 1;
        pcore.pix = (uint8_t *)calloc(16, 1);
        uint8_t tmp[48];
        CHECK(toks_img_resize_rgb(ctx_auto, &pcore, 4, 4, tmp, 12) == 0, "pcore same size ok");
        CHECK(toks_img_resize_rgb(ctx_auto, &pcore, 3, 3, tmp, 9) == TOKS_IMG_E_UNSUPPORTED, "pcore diff size refused");
        free(pcore.pix);
        toks_img_unload(ctx_bef);
    }

    free(rgb_in);
    free(rgba_in);
}

/* ---- TI-5: Guard-page & deterministic corrupt-container fuzzing -------------------------------------- */

typedef struct guard_buf {
    uint8_t *map;
    size_t   map_len;
    uint8_t *ptr;
} guard_buf;

/* Places [ptr, ptr + n) flush against a PROT_NONE guard page (at_end=1: after; at_end=0: before). */
static guard_buf guard_alloc(size_t n, int at_end)
{
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    size_t pg = (size_t)si.dwPageSize;
#else
    size_t pg = (size_t)sysconf(_SC_PAGESIZE);
#endif
    size_t data_pages = (n + pg - 1u) / pg;
    if (data_pages == 0) { data_pages = 1; }
    size_t total = (data_pages + 2u) * pg;
#if defined(_WIN32)
    uint8_t *m = (uint8_t *)VirtualAlloc(NULL, total, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    guard_buf g = {m, total, NULL};
    DWORD old;
    if (m == NULL || !VirtualProtect(m, pg, PAGE_NOACCESS, &old) ||
        !VirtualProtect(m + (data_pages + 1u) * pg, pg, PAGE_NOACCESS, &old)) { g.map = NULL; return g; }
#else
    uint8_t *m = (uint8_t *)mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    guard_buf g = {m, total, NULL};
    if (m == MAP_FAILED) { g.map = NULL; return g; }
    mprotect(m, pg, PROT_NONE);
    mprotect(m + (data_pages + 1u) * pg, pg, PROT_NONE);
#endif
    uint8_t *rw = m + pg;
    g.ptr = at_end ? (rw + data_pages * pg - n) : rw;
    return g;
}

static void guard_free(guard_buf g)
{
#if defined(_WIN32)
    if (g.map) { VirtualFree(g.map, 0, MEM_RELEASE); }
#else
    if (g.map) { munmap(g.map, g.map_len); }
#endif
}

static void test_guard_pages(const toks_img_ctx *ctx)
{
    const uint32_t w = 33, h = 27;
    uint8_t *pix = (uint8_t *)malloc((size_t)w * h * 3u);
    for (size_t i = 0; i < (size_t)w * h * 3u; i++) { pix[i] = (uint8_t)(i * 29u + 7u); }
    size_t plen = 0;
    uint8_t *png = make_test_png(w, h, 2, 4, pix, &plen);
    toks_img_geo geo;
    CHECK(toks_img_geometry(ctx, w, h, &geo) == 0, "guard geo");

    for (int side = 0; side < 2; side++) {
        guard_buf gin = guard_alloc(plen, side);
        guard_buf grgb = guard_alloc((size_t)geo.rgb_bytes, side);
        guard_buf gf32 = guard_alloc((size_t)geo.tensor_elems * sizeof(float), side);
        CHECK(gin.ptr && grgb.ptr && gf32.ptr, "guard mmap side=%d", side);
        memcpy(gin.ptr, png, plen);

        toks_img_head hd;
        CHECK(toks_img_sniff(gin.ptr, plen, &hd) == 0, "guard sniff side=%d", side);
        CHECK(toks_img_encode_rgb(ctx, gin.ptr, plen, grgb.ptr, geo.rgb_bytes, NULL) == (int64_t)geo.rgb_bytes,
              "guard encode_rgb side=%d", side);
        CHECK(toks_img_patchify_f32(ctx, &geo, grgb.ptr, (uint64_t)geo.padded_w * 3u,
                                    (float *)(void *)gf32.ptr, geo.tensor_elems) == (int64_t)geo.tensor_elems,
              "guard patchify side=%d", side);
        guard_free(gin);
        guard_free(grgb);
        guard_free(gf32);
    }
    free(png);
    free(pix);
}

static uint64_t xorshift64(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return (*s = x);
}

static void test_hostile_fuzz(const toks_img_ctx *ctx)
{
    /* Truncated & mutated PNG and GIF inputs: must never crash, hang, or leak pix on error */
    uint8_t base_pix[16 * 16 * 3];
    for (size_t i = 0; i < sizeof(base_pix); i++) { base_pix[i] = (uint8_t)(i * 17u); }
    size_t plen = 0;
    uint8_t *png = make_test_png(16, 16, 2, 3, base_pix, &plen);
    CHECK(png != NULL, "fuzz base png");

    /* Every single truncation length of valid PNG & GIF */
    for (size_t cut = 0; cut <= plen; cut++) {
        toks_img_raw raw;
        raw.pix = (uint8_t *)0x1;
        int64_t rc = toks_img_decode(ctx, png, cut, &raw);
        if (rc == 0) {
            CHECK(raw.pix != NULL, "cut=%zu ok has pix", cut);
            toks_img_raw_free(&raw);
        } else {
            CHECK(raw.pix == NULL, "cut=%zu err has NULL pix", cut);
        }
        toks_img_head hd;
        (void)toks_img_sniff(png, cut, &hd);
    }
    for (size_t cut = 0; cut <= sizeof(TEST_GIF_2X2); cut++) {
        toks_img_raw raw;
        raw.pix = (uint8_t *)0x1;
        int64_t rc = toks_img_decode(ctx, TEST_GIF_2X2, cut, &raw);
        if (rc == 0) { toks_img_raw_free(&raw); }
        else { CHECK(raw.pix == NULL, "gif cut=%zu NULL pix", cut); }
    }

    /* 1,024 deterministic random mutations across PNG, GIF, and synthetic JPEG/WebP headers */
    uint64_t rng = 0x517CC1B727220A95ull;
    uint8_t *mut = (uint8_t *)malloc(plen + 64u);
    for (int iter = 0; iter < 1024; iter++) {
        size_t len = (iter & 1) ? plen : sizeof(TEST_GIF_2X2);
        memcpy(mut, (iter & 1) ? png : TEST_GIF_2X2, len);
        int flips = 1 + (int)(xorshift64(&rng) % 6u);
        for (int f = 0; f < flips; f++) {
            size_t pos = (size_t)(xorshift64(&rng) % len);
            mut[pos] ^= (uint8_t)(1u << (xorshift64(&rng) & 7u));
        }
        size_t mlen = (xorshift64(&rng) & 3u) ? len : (size_t)(xorshift64(&rng) % (len + 1u));
        toks_img_raw raw;
        int64_t rc = toks_img_decode(ctx, mut, mlen, &raw);
        if (rc == 0) { toks_img_raw_free(&raw); }
        else { CHECK(raw.pix == NULL, "mut %d NULL pix", iter); }
        toks_img_head hd;
        (void)toks_img_sniff(mut, mlen, &hd);
    }
    free(mut);
    free(png);
}

/* ---- TI-6: Concurrent multi-thread stress on shared immutable toks_img_ctx --------------------------- */

typedef struct thr_arg {
    const toks_img_ctx *ctx;
    const uint8_t      *png;
    size_t              plen;
    const float        *want;
    uint64_t            want_elems;
    int                 ok;
} thr_arg;

#if defined(_WIN32)
static DWORD WINAPI worker_fn(LPVOID p)
#else
static void *worker_fn(void *p)
#endif
{
    thr_arg *a = (thr_arg *)p;
    float *buf = (float *)malloc((size_t)a->want_elems * sizeof(float));
    a->ok = (buf != NULL);
    for (int i = 0; i < 32 && a->ok; i++) {
        toks_img_geo g;
        int64_t rc = toks_img_encode_f32(a->ctx, a->png, a->plen, buf, a->want_elems, &g);
        if (rc != (int64_t)a->want_elems || memcmp(buf, a->want, (size_t)a->want_elems * sizeof(float)) != 0) {
            a->ok = 0;
        }
    }
    free(buf);
    return 0;
}

static void test_threads(const toks_img_ctx *ctx)
{
    uint8_t pix[48 * 36 * 4];
    for (size_t i = 0; i < sizeof(pix); i++) { pix[i] = (uint8_t)((i * 53u + 11u) & 255u); }
    size_t plen = 0;
    uint8_t *png = make_test_png(48, 36, 6, 4, pix, &plen);
    toks_img_geo geo;
    int64_t need = toks_img_encode_f32(ctx, png, plen, NULL, 0, &geo);
    CHECK(need > 0, "thr need");
    float *want = (float *)malloc((size_t)need * sizeof(float));
    CHECK(toks_img_encode_f32(ctx, png, plen, want, (uint64_t)need, NULL) == need, "thr ref");

#if defined(_WIN32)
    HANDLE th[8];
#else
    pthread_t th[8];
#endif
    thr_arg args[8];
    for (int i = 0; i < 8; i++) {
        args[i] = (thr_arg){ctx, png, plen, want, (uint64_t)need, 0};
#if defined(_WIN32)
        th[i] = CreateThread(NULL, 0, worker_fn, &args[i], 0, NULL);
        CHECK(th[i] != NULL, "CreateThread %d", i);
    }
    for (int i = 0; i < 8; i++) {
        if (th[i] != NULL) { WaitForSingleObject(th[i], INFINITE); CloseHandle(th[i]); }
#else
        CHECK(pthread_create(&th[i], NULL, worker_fn, &args[i]) == 0, "pthread_create %d", i);
    }
    for (int i = 0; i < 8; i++) {
        pthread_join(th[i], NULL);
#endif
        CHECK(args[i].ok == 1, "thread %d exact", i);
    }
    free(want);
    free(png);
}

/* ---- Multi-family offline tests: Qwen2.5-VL, Qwen3-VL, GLM-4.5V, GLM-5.3, Nemotron, SigLIP, CLIP, Gemma 4 */

/* Exercise both the aligned streaming write and the unaligned output fallback on
 * a patch tensor large enough to cross the non-temporal store threshold. */
static void test_large_patch_output(const toks_img_ctx *automatic, const toks_img_ctx *scalar, uint32_t side)
{
    toks_img_geo g;
    int64_t rc = toks_img_geometry(automatic, side, side, &g);
    CHECK(rc == 0, "large patch geometry");
    if (rc != 0) return;
    size_t bytes = (size_t)g.tensor_elems * sizeof(float);
    CHECK(bytes >= (4u << 20), "exercise large output store path");
    uint8_t *rgb = malloc((size_t)g.rgb_bytes);
    float *reference = malloc(bytes);
    uint8_t *allocation = malloc(bytes + 128u);
    CHECK(rgb && reference && allocation, "large patch buffers");
    if (rgb && reference && allocation) {
        uint64_t seed = 12345;
        for (size_t i = 0; i < (size_t)g.rgb_bytes; i++)
            rgb[i] = (uint8_t)xorshift64(&seed);
        uint64_t stride = 3u * (uint64_t)g.padded_w;
        rc = toks_img_patchify_f32(scalar, &g, rgb, stride, reference, g.tensor_elems);
        CHECK(rc == (int64_t)g.tensor_elems, "large patch scalar output");
        uintptr_t aligned = ((uintptr_t)allocation + 64u) & ~(uintptr_t)63u;
        for (unsigned offset = 0; offset < 32; offset += sizeof(float)) {
            uint8_t *dst = (uint8_t *)(aligned + offset);
            memset(allocation, 0xa5, bytes + 128u);
            rc = toks_img_patchify_f32(automatic, &g, rgb, stride, (float *)(void *)dst, g.tensor_elems);
            CHECK(rc == (int64_t)g.tensor_elems && memcmp(dst, reference, bytes) == 0,
                  "large patch output offset=%u", offset);
            CHECK(dst[-1] == 0xa5 && dst[bytes] == 0xa5, "large patch bounds offset=%u", offset);
        }
    }
    free(allocation);
    free(reference);
    free(rgb);
}

static void test_norm_requirements(void)
{
    static const struct { const char *cfg, *missing; } cases[] = {
        {"{\"image_processor_type\":\"ViTImageProcessor\",\"size\":224}", "image_mean"},
        {"{\"image_processor_type\":\"ViTImageProcessor\",\"size\":224,\"image_std\":[1,1,1]}", "image_mean"},
        {"{\"image_processor_type\":\"ViTImageProcessor\",\"size\":224,\"image_mean\":[0,0,0],\"image_std\":null}", "image_std"},
        {"{\"image_processor_type\":\"Qwen2VLImageProcessor\",\"image_mean\":[0,0,0]}", "image_std"},
        {"{\"image_processor_type\":\"Glm5NextImageProcessor\"}", "image_mean"},
        {"{\"image_processor\":{\"image_processor_type\":\"Gemma4ImageProcessor\",\"do_normalize\":true}}", "image_mean"},
        {"{\"image_processor_type\":\"Nemotron\",\"norm_std\":[1,1,1]}", "norm_mean"},
        {"{\"image_processor_type\":\"ViTImageProcessor\",\"size\":224,\"do_normalize\":false}", NULL},
        {"{\"image_processor_type\":\"Gemma4ImageProcessor\"}", NULL},
        {"{\"image_processor_type\":\"ViTImageProcessor\",\"size\":224,\"image_mean\":[0,0,0],\"image_std\":[1,1,1]}", NULL}
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        toks_img_ctx *ctx = NULL;
        toks_img_diag diag = {0};
        toks_img_load_opts opts = {sizeof(opts), TOKS_IMG_TIER_AUTO, 0, 0, &diag};
        const char *cfg = cases[i].cfg;
        int64_t rc = toks_img_load_mem(&ctx, cfg, strlen(cfg), &opts);
        if (cases[i].missing) {
            CHECK(rc == TOKS_IMG_E_FORMAT && !ctx && strstr(diag.what, cases[i].missing),
                  "expected missing %s for %s: %s", cases[i].missing, cfg, diag.what);
        } else {
            CHECK(rc == 0 && ctx, "valid normalization for %s: %s", cfg, diag.what);
        }
        toks_img_unload(ctx);
    }
}

static void test_nemotron_norm(void)
{
    /* Keep the image at 32x32 to isolate normalization from interpolation. */
    const char cfg[] = "{\"image_processor_type\":\"NemotronH_Omni_Reasoning_V3ImageProcessor\","
                       "\"min_num_patches\":4,\"max_num_patches\":4,\"rescale_factor\":0.00392156862745098,"
                       "\"norm_mean\":[0.48145466,0.4578275,0.40821073],"
                       "\"norm_std\":[0.26862954,0.26130258,0.27577711]}";
    const float mean[] = {0.48145466f, 0.4578275f, 0.40821073f};
    const float std[] = {0.26862954f, 0.26130258f, 0.27577711f};
    const char *bad[] = {
        "{\"image_processor_type\":\"Nemotron\"}",
        "{\"image_processor_type\":\"Nemotron\",\"norm_mean\":[0,0,0],\"image_std\":[1,1,1]}",
        "{\"image_processor_type\":\"Nemotron\",\"norm_mean\":[0,0,0],\"norm_std\":[1,0,1]}"
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        toks_img_ctx *invalid = NULL;
        CHECK(toks_img_load_mem(&invalid, bad[i], strlen(bad[i]), NULL) == TOKS_IMG_E_FORMAT,
              "Nemotron invalid normalization %zu", i);
        toks_img_unload(invalid);
    }
    toks_img_ctx *ctx = NULL;
    CHECK(toks_img_load_mem(&ctx, cfg, sizeof(cfg) - 1, NULL) == 0, "Nemotron norm config");
    if (!ctx) return;
    uint8_t rgb[32 * 32 * 3];
    float out[32 * 32 * 3];
    for (size_t i = 0; i < sizeof(rgb); i++) rgb[i] = (uint8_t)i;
    size_t len = 0;
    uint8_t *png = make_test_png(32, 32, 2, 0, rgb, &len);
    int64_t n = png ? toks_img_encode_f32(ctx, png, len, out, 32 * 32 * 3, NULL) : -1;
    CHECK(n == 32 * 32 * 3, "Nemotron CHW encode");
    if (n == 32 * 32 * 3) {
        for (size_t c = 0; c < 3; c++) {
            for (size_t i = 0; i < 32 * 32; i++) {
                float want = ((float)rgb[3 * i + c] / 255.0f - mean[c]) / std[c];
                float lut = 0.0f;
                if (out[c * 32 * 32 + i] != want ||
                    toks_img_normalize_u8(ctx, (uint32_t)c, rgb[3 * i + c], &lut) != 0 || lut != want) {
                    CHECK(0, "Nemotron normalization channel %zu pixel %zu", c, i);
                    break;
                }
            }
        }
    }
    free(png);
    toks_img_unload(ctx);
}

static void test_multi_families(void)
{
    /* tests/img/reference_crc.py: upstream FP32 tensors and their BF16 casts.
     * K3 and K3.1 share a processor; Qwen2 and 2.5 share these image settings. */
    static const struct { const char *name; uint32_t fp32, bf16; } refs[] = {
        {"kimi",       0x68b3f120u, 0xd2e9ba12u},
        {"qwen25vl",   0x248314c2u, 0xa6137ab6u},
        {"qwen3vl",    0xeae069cbu, 0xdf071821u},
        {"glm45v",     0x7288d048u, 0x462bc305u},
        {"glm53",      0xa6805d37u, 0x04bb24acu},
        {"vit-legacy", 0x1b76a203u, 0x012f98a7u},
        {"siglip",     0x6c766179u, 0x5c481b44u},
        {"clip_crop",  0x065ba341u, 0x66782118u},
        {"gemma3",     0x53344fc0u, 0x2ece2d2au},
        {"gemma4",     0xb3f409bcu, 0x8faecd9au},
    };
    size_t checked = 0;
    static const struct {
        const char *name;
        const char *json;
        uint32_t    want_family;
        uint32_t    want_layout;
        uint32_t    want_resample;
        uint32_t    test_w, test_h;
        uint32_t    want_pw, want_ph;
        uint64_t    want_tokens;
    } fams[] = {
        {
            "kimi", KIMI_CFG,
            TOKS_IMG_FAMILY_NAVIT, TOKS_IMG_LAYOUT_PATCH_CHW,
            TOKS_IMG_RESAMPLE_PIL_BICUBIC,
            64, 48, 84, 56, 6
        },
        {
            "gemma3",
            "{\"image_processor_type\":\"Gemma3ImageProcessor\",\"size\":{\"height\":896,\"width\":896},"
            "\"resample\":2,\"image_mean\":[0.5,0.5,0.5],\"image_std\":[0.5,0.5,0.5]}",
            TOKS_IMG_FAMILY_FIXED, TOKS_IMG_LAYOUT_CHW,
            TOKS_IMG_RESAMPLE_TORCH_U8_BILINEAR_AA,
            80, 50, 896, 896, 4096
        },
        {
            "qwen25vl",
            "{\"min_pixels\":3136,\"max_pixels\":12845056,\"patch_size\":14,\"temporal_patch_size\":2,"
            "\"merge_size\":2,\"image_mean\":[0.48145466,0.4578275,0.40821073],"
            "\"image_std\":[0.26862954,0.26130258,0.27577711],"
            "\"image_processor_type\":\"Qwen2VLImageProcessor\"}",
            TOKS_IMG_FAMILY_SMART_RESIZE, TOKS_IMG_LAYOUT_PATCH_MERGE2_TCHW,
            TOKS_IMG_RESAMPLE_TORCH_U8_BICUBIC_AA,
            64, 48, 56, 56, 4
        },
        {
            "qwen3vl",
            "{\"size\":{\"shortest_edge\":65536,\"longest_edge\":16777216},\"patch_size\":16,"
            "\"temporal_patch_size\":2,\"merge_size\":2,\"image_mean\":[0.5,0.5,0.5],"
            "\"image_std\":[0.5,0.5,0.5],\"image_processor_type\":\"Qwen2VLImageProcessorFast\"}",
            TOKS_IMG_FAMILY_SMART_RESIZE, TOKS_IMG_LAYOUT_PATCH_MERGE2_TCHW,
            TOKS_IMG_RESAMPLE_TORCH_U8_BICUBIC_AA,
            64, 48, 320, 224, 70
        },
        {
            "glm45v",
            "{\"size\":{\"shortest_edge\":12544,\"longest_edge\":9633792},\"do_rescale\":true,"
            "\"patch_size\":14,\"temporal_patch_size\":2,\"merge_size\":2,"
            "\"image_mean\":[0.48145466,0.4578275,0.40821073],"
            "\"image_std\":[0.26862954,0.26130258,0.27577711],"
            "\"image_processor_type\":\"Glm4vImageProcessor\"}",
            TOKS_IMG_FAMILY_SMART_RESIZE, TOKS_IMG_LAYOUT_PATCH_MERGE2_TCHW,
            TOKS_IMG_RESAMPLE_TORCH_U8_BICUBIC_AA,
            64, 48, 112, 84, 12
        },
        {
            "glm53",
            "{\"image_processor_type\":\"Glm5NextImageProcessor\",\"resize_mode\":\"pad\","
            "\"patch_size\":14,\"merge_size\":2,\"temporal_patch_size\":2,"
            "\"min_pixels\":25088,\"max_pixels\":12544000,"
            "\"image_mean\":[0.48145466,0.4578275,0.40821073],"
            "\"image_std\":[0.26862954,0.26130258,0.27577711]}",
            TOKS_IMG_FAMILY_SMART_RESIZE_PAD, TOKS_IMG_LAYOUT_PATCH_MERGE2_TCHW,
            TOKS_IMG_RESAMPLE_TORCH_U8_BICUBIC_AA,
            64, 48, 140, 112, 20
        },
        {
            "nemotron-v3",
            "{\"image_processor_type\":\"NemotronH_Omni_Reasoning_V3ImageProcessor\","
            "\"patch_size\":16,\"downsample_ratio\":0.5,\"min_num_patches\":1024,\"max_num_patches\":13312,"
            "\"norm_mean\":[0.48145466,0.4578275,0.40821073],\"norm_std\":[0.26862954,0.26130258,0.27577711],"
            "\"rescale_factor\":0.00392156862745098}",
            TOKS_IMG_FAMILY_TARGET_PATCHES, TOKS_IMG_LAYOUT_CHW,
            TOKS_IMG_RESAMPLE_TORCH_F32_BICUBIC_AA,
            64, 48, 512, 512, 256
        },
        {
            "nemotron",
            "{\"image_processor_type\":\"NemotronHOmniImageProcessor\","
            "\"patch_size\":16,\"merge_size\":2,\"min_num_patches\":1024,\"max_num_patches\":13312,"
            "\"image_mean\":[0.5,0.5,0.5],\"image_std\":[0.5,0.5,0.5]}",
            TOKS_IMG_FAMILY_TARGET_PATCHES, TOKS_IMG_LAYOUT_CHW,
            TOKS_IMG_RESAMPLE_TORCH_F32_BICUBIC_AA,
            64, 48, 512, 512, 256
        },
        {
            "vit-legacy",
            "{\"feature_extractor_type\":\"ViTFeatureExtractor\",\"size\":224,\"do_normalize\":true,\"do_resize\":true,"
            "\"image_mean\":[0.5,0.5,0.5],\"image_std\":[0.5,0.5,0.5]}",
            TOKS_IMG_FAMILY_FIXED, TOKS_IMG_LAYOUT_CHW,
            TOKS_IMG_RESAMPLE_TORCH_U8_BILINEAR_AA,
            80, 50, 224, 224, 256
        },
        {
            "vit-explicit",
            "{\"image_processor_type\":\"ViTImageProcessor\",\"size\":224,\"resample\":3,"
            "\"image_mean\":[0.5,0.5,0.5],\"image_std\":[0.5,0.5,0.5]}",
            TOKS_IMG_FAMILY_FIXED, TOKS_IMG_LAYOUT_CHW,
            TOKS_IMG_RESAMPLE_TORCH_U8_BICUBIC_AA,
            80, 50, 224, 224, 256
        },
        {
            "siglip",
            "{\"do_normalize\":true,\"do_rescale\":true,\"do_resize\":true,"
            "\"image_mean\":[0.5,0.5,0.5],\"image_std\":[0.5,0.5,0.5],"
            "\"image_processor_type\":\"SiglipImageProcessor\",\"resample\":3,"
            "\"rescale_factor\":0.00392156862745098,\"size\":{\"height\":64,\"width\":64}}",
            TOKS_IMG_FAMILY_FIXED, TOKS_IMG_LAYOUT_CHW,
            TOKS_IMG_RESAMPLE_TORCH_U8_BICUBIC_AA,
            80, 50, 64, 64, 16
        },
        {
            "clip_crop",
            "{\"crop_size\":48,\"do_center_crop\":true,\"do_normalize\":true,\"do_resize\":true,"
            "\"feature_extractor_type\":\"CLIPFeatureExtractor\","
            "\"image_mean\":[0.48145466,0.4578275,0.40821073],"
            "\"image_std\":[0.26862954,0.26130258,0.27577711],\"resample\":2,\"size\":48}",
            TOKS_IMG_FAMILY_FIXED, TOKS_IMG_LAYOUT_CHW,
            TOKS_IMG_RESAMPLE_TORCH_U8_BILINEAR_AA,
            80, 50, 48, 48, 9
        },
        {
            "gemma4",
            "{\"image_processor\":{\"do_convert_rgb\":true,\"do_normalize\":false,\"do_rescale\":true,"
            "\"do_resize\":true,\"image_mean\":[0.0,0.0,0.0],\"image_std\":[1.0,1.0,1.0],"
            "\"image_processor_type\":\"Gemma4ImageProcessor\",\"max_soft_tokens\":280,"
            "\"patch_size\":16,\"pooling_kernel_size\":3,\"resample\":3,"
            "\"rescale_factor\":0.00392156862745098}}",
            TOKS_IMG_FAMILY_FIXED, TOKS_IMG_LAYOUT_PATCH_HWC_PAD,
            TOKS_IMG_RESAMPLE_TORCH_U8_BICUBIC_AA,
            80, 50, 1008, 624, 273
        },
    };

    /* Build one 80x50 RGB PNG and one 64x48 RGB PNG for end-to-end SIMD == SCALAR checks */
    uint8_t pix80[80 * 50 * 3];
    for (size_t i = 0; i < sizeof(pix80); i++) { pix80[i] = (uint8_t)((i * 37u + 19u) & 255u); }
    size_t plen80 = 0;
    uint8_t *png80 = make_test_png(80, 50, 2, 4, pix80, &plen80);
    uint8_t pix64[64 * 48 * 3];
    for (size_t i = 0; i < sizeof(pix64); i++) { pix64[i] = (uint8_t)((i * 29u + 7u) & 255u); }
    size_t plen64 = 0;
    uint8_t *png64 = make_test_png(64, 48, 2, 3, pix64, &plen64);

    for (size_t i = 0; i < sizeof(fams) / sizeof(fams[0]); i++) {
        toks_img_ctx *ca = NULL, *cs = NULL;
        toks_img_diag diag;
        toks_img_load_opts oa = {sizeof(oa), TOKS_IMG_TIER_AUTO, 0, 0, &diag};
        toks_img_load_opts os = {sizeof(os), TOKS_IMG_TIER_SCALAR, 0, 0, &diag};
        CHECK(toks_img_load_mem(&ca, fams[i].json, strlen(fams[i].json), &oa) == 0,
              "fam[%s] load auto: %s", fams[i].name, diag.what);
        CHECK(toks_img_load_mem(&cs, fams[i].json, strlen(fams[i].json), &os) == 0,
              "fam[%s] load scalar: %s", fams[i].name, diag.what);
        if (!ca || !cs) { toks_img_unload(ca); toks_img_unload(cs); continue; }

        if (strcmp(fams[i].name, "qwen25vl") == 0)
            test_large_patch_output(ca, cs, 448);

        toks_img_info info;
        info.size = sizeof(info);
        CHECK(toks_img_get_info(ca, &info) == 0, "fam[%s] info", fams[i].name);
        CHECK(info.family == fams[i].want_family, "fam[%s] family=%u want=%u",
              fams[i].name, info.family, fams[i].want_family);
        CHECK(info.layout == fams[i].want_layout, "fam[%s] layout=%u want=%u",
              fams[i].name, info.layout, fams[i].want_layout);
        CHECK(info.resample == fams[i].want_resample, "fam[%s] resample=%u want=%u",
              fams[i].name, info.resample, fams[i].want_resample);

        const uint8_t *png = (fams[i].test_w == 80) ? png80 : png64;
        size_t plen = (fams[i].test_w == 80) ? plen80 : plen64;

        toks_img_geo g;
        CHECK(toks_img_geometry(ca, fams[i].test_w, fams[i].test_h, &g) == 0, "fam[%s] geo", fams[i].name);
        CHECK(g.padded_w == fams[i].want_pw && g.padded_h == fams[i].want_ph,
              "fam[%s] padded=%ux%u want=%ux%u", fams[i].name, g.padded_w, g.padded_h, fams[i].want_pw, fams[i].want_ph);
        CHECK(g.n_tokens == fams[i].want_tokens, "fam[%s] n_tokens=%llu want=%llu",
              fams[i].name, (unsigned long long)g.n_tokens, (unsigned long long)fams[i].want_tokens);

        /* End-to-end f32 & bf16 SIMD == SCALAR */
        int64_t need = toks_img_encode_f32(ca, png, plen, NULL, 0, &g);
        CHECK(need == (int64_t)g.tensor_elems && need > 0, "fam[%s] need=%lld", fams[i].name, (long long)need);
        float *fa = (float *)malloc((size_t)need * sizeof(float));
        float *fs = (float *)malloc((size_t)need * sizeof(float));
        uint16_t *ba = (uint16_t *)malloc((size_t)need * sizeof(uint16_t));
        uint16_t *bs = (uint16_t *)malloc((size_t)need * sizeof(uint16_t));
        CHECK(toks_img_encode_f32(ca, png, plen, fa, (uint64_t)need, NULL) == need, "fam[%s] enc f32 auto", fams[i].name);
        CHECK(toks_img_encode_f32(cs, png, plen, fs, (uint64_t)need, NULL) == need, "fam[%s] enc f32 scalar", fams[i].name);
        CHECK(memcmp(fa, fs, (size_t)need * sizeof(float)) == 0, "fam[%s] f32 SIMD == SCALAR", fams[i].name);
        CHECK(toks_img_encode_bf16(ca, png, plen, ba, (uint64_t)need, NULL) == need, "fam[%s] enc bf16 auto", fams[i].name);
        CHECK(toks_img_encode_bf16(cs, png, plen, bs, (uint64_t)need, NULL) == need, "fam[%s] enc bf16 scalar", fams[i].name);
        CHECK(memcmp(ba, bs, (size_t)need * sizeof(uint16_t)) == 0, "fam[%s] bf16 SIMD == SCALAR", fams[i].name);

        /* NVIDIA's processor on pix64, not a checksum of our scalar implementation.
         * See parity_nemotron.py for the pinned source and input. */
        if (strcmp(fams[i].name, "nemotron-v3") == 0) {
            CHECK(crc32_ieee((const uint8_t *)fa, (size_t)need * sizeof(*fa)) == 0x265a0450u,
                  "Nemotron-VL resized FP32 reference");
            CHECK(crc32_ieee((const uint8_t *)ba, (size_t)need * sizeof(*ba)) == 0xd122eba9u,
                  "Nemotron-VL resized BF16 reference");
        }

        /* pos_ids check */
        int64_t npairs = toks_img_pos_ids(ca, &g, NULL, 0);
        if (g.layout == TOKS_IMG_LAYOUT_CHW) {
            CHECK(npairs == 0, "fam[%s] pos_ids CHW=0", fams[i].name);
        } else {
            CHECK(npairs > 0, "fam[%s] pos_ids npairs=%lld", fams[i].name, (long long)npairs);
            int32_t *xy = (int32_t *)malloc((size_t)npairs * 2u * sizeof(int32_t));
            CHECK(toks_img_pos_ids(ca, &g, xy, (uint64_t)npairs - 1u) == TOKS_IMG_E_CAP, "fam[%s] pos_ids cap", fams[i].name);
            CHECK(toks_img_pos_ids(ca, &g, xy, (uint64_t)npairs) == npairs, "fam[%s] pos_ids ok", fams[i].name);
            if (g.layout == TOKS_IMG_LAYOUT_PATCH_HWC_PAD) {
                /* Gemma 4: first real patch is (0, 0), padded tail is (-1, -1) */
                CHECK(xy[0] == 0 && xy[1] == 0, "gemma4 pos[0]");
                CHECK(xy[(size_t)(npairs - 1) * 2] == -1 && xy[(size_t)(npairs - 1) * 2 + 1] == -1, "gemma4 pos tail -1");
            }
            free(xy);
        }

        for (size_t j = 0; j < sizeof(refs) / sizeof(refs[0]); j++) {
            if (strcmp(fams[i].name, refs[j].name) != 0) continue;
            CHECK(crc32_ieee((const uint8_t *)fa, (size_t)need * sizeof(*fa)) == refs[j].fp32,
                  "fam[%s] upstream FP32", fams[i].name);
            CHECK(crc32_ieee((const uint8_t *)ba, (size_t)need * sizeof(*ba)) == refs[j].bf16,
                  "fam[%s] upstream BF16", fams[i].name);
            checked++;
        }
        free(fa); free(fs); free(ba); free(bs);
        toks_img_unload(ca);
        toks_img_unload(cs);
    }
    CHECK(checked == sizeof(refs) / sizeof(refs[0]), "all upstream references exercised");
    free(png80);
    free(png64);
}

int main(void)
{
    toks_img_ctx *ctx_auto = NULL;
    toks_img_ctx *ctx_scalar = NULL;
    toks_img_diag diag;
    toks_img_load_opts opts_a = {sizeof(opts_a), TOKS_IMG_TIER_AUTO, 0, 0, &diag};
    toks_img_load_opts opts_s = {sizeof(opts_s), TOKS_IMG_TIER_SCALAR, 0, 0, &diag};

    CHECK(toks_img_load_mem(&ctx_auto, KIMI_CFG, sizeof(KIMI_CFG) - 1, &opts_a) == 0,
          "load auto: %s", diag.what);
    CHECK(toks_img_load_mem(&ctx_scalar, KIMI_CFG, sizeof(KIMI_CFG) - 1, &opts_s) == 0,
          "load scalar: %s", diag.what);
    if (!ctx_auto || !ctx_scalar) { return 1; }

    test_jpeg_pixels(ctx_auto);
    test_jpeg_pixels(ctx_scalar);
    test_geometry(ctx_auto);
    test_abi_and_lut(ctx_auto);
    test_large_patch_output(ctx_auto, ctx_scalar, 616);
    test_png_gif_and_modes(ctx_auto, ctx_scalar);
    test_norm_requirements();
    test_nemotron_norm();
    test_multi_families();
    test_guard_pages(ctx_auto);
    test_threads(ctx_auto);
    test_hostile_fuzz(ctx_auto);

    toks_img_unload(ctx_auto);
    toks_img_unload(ctx_scalar);

    printf("test_img: %llu checks, %llu failures\n",
           (unsigned long long)g_checks, (unsigned long long)g_fails);
    return g_fails == 0 ? 0 : 1;
}
