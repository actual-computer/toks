/* SPDX-License-Identifier: Apache-2.0 */
/*
 * dec_webp.c: runtime-bound libwebp decoder with full RIFF/VP8X/ANIM/ANMF demuxer
 * matching Pillow WebPImagePlugin + WebPAnimDecoder frame-0 semantics.
 *
 * Zero writable globals: library handle and function pointers live in ctx->webp (timg_webp_vt).
 */
#include "img.h"

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

/* Backward-compatible WebPGetFeaturesInternal ABI (libwebp 1.3..1.6+). */
#define TIMG_WEBP_ABI_VERSION      0x0209
#define TIMG_WEBP_MAX_CHUNK_PAY    0xFFFFFFF6u

#define TIMG_FOURCC_RIFF           0x46464952u
#define TIMG_FOURCC_WEBP           0x50424557u
#define TIMG_FOURCC_VP8            0x20385056u
#define TIMG_FOURCC_VP8L           0x4C385056u
#define TIMG_FOURCC_VP8X           0x58385056u
#define TIMG_FOURCC_ALPH           0x48504C41u
#define TIMG_FOURCC_ANIM           0x4D494E41u
#define TIMG_FOURCC_ANMF           0x464D4E41u

#define TIMG_VP8X_ANIMATION_FLAG   0x02u
#define TIMG_VP8X_ALPHA_FLAG       0x10u
#define TIMG_VP8X_ALL_FLAGS        0x3Eu

typedef struct timg_webp_features {
    int      width;
    int      height;
    int      has_alpha;
    int      has_animation;
    int      format;
    uint32_t pad[5];
} timg_webp_features;

_Static_assert(sizeof(timg_webp_features) == 40u, "WebPBitstreamFeatures size");

static inline uint32_t webp_le24(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
}

/* ---- runtime binding --------------------------------------------------------------------------------- */

static const char TIMG_WEBP_CANDS[][48] = {
#if defined(_WIN32)
    "libwebp-7.dll",
    "webp.dll",
#elif defined(__APPLE__)
    "libwebp.7.dylib",
    "/opt/homebrew/lib/libwebp.7.dylib",
    "/usr/local/lib/libwebp.7.dylib",
#else
    "libwebp.so.7",
#endif
};

static int timg_webp_load_sym(void *handle, const char *name, void *dst, size_t dst_size)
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

static void timg_webp_close_lib(void *handle)
{
#if defined(_WIN32)
    FreeLibrary((HMODULE)handle);
#else
    (void)dlclose(handle);
#endif
}

void timg_webp_bind(timg_webp_vt *vt)
{
    if (vt == NULL) {
        return;
    }
    memset(vt, 0, sizeof *vt);

    size_t n = sizeof(TIMG_WEBP_CANDS) / sizeof(TIMG_WEBP_CANDS[0]);
    for (size_t i = 0u; i < n; i++) {
#if defined(_WIN32)
        /* the program's directory, system32 and AddDllDirectory's; never the current directory or PATH */
        void *h = (void *)LoadLibraryExA(TIMG_WEBP_CANDS[i], NULL, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
#else
        void *h = dlopen(TIMG_WEBP_CANDS[i], RTLD_NOW | RTLD_LOCAL);
#endif
        if (h == NULL) {
            continue;
        }

        timg_webp_vt tmp;
        memset(&tmp, 0, sizeof tmp);
        tmp.handle = h;

        int ok =
            timg_webp_load_sym(h, "WebPGetFeaturesInternal", &tmp.get_features, sizeof tmp.get_features) &&
            timg_webp_load_sym(h, "WebPDecodeRGBAInto", &tmp.decode_rgba_into, sizeof tmp.decode_rgba_into);

        if (ok) {
            tmp.ready = 1;
            *vt = tmp;
            return;
        }
        timg_webp_close_lib(h);
    }
}

void timg_webp_unbind(timg_webp_vt *vt)
{
    if (vt == NULL) {
        return;
    }
    if (vt->handle != NULL) {
        timg_webp_close_lib(vt->handle);
    }
    memset(vt, 0, sizeof *vt);
}

/* ---- decoder ----------------------------------------------------------------------------------------- */

static void webp_zero_out(toks_img_raw *out)
{
    memset(out, 0, offsetof(toks_img_raw, pal));
    out->pix = NULL;
}

int64_t timg_dec_webp(const toks_img_ctx *ctx, const uint8_t *buf, uint64_t len, toks_img_raw *out)
{
    if (out == NULL) {
        return TOKS_IMG_E_ARG;
    }
    webp_zero_out(out);
    if (buf == NULL && len != 0u) {
        return TOKS_IMG_E_ARG;
    }
    if (ctx == NULL || !ctx->webp.ready) {
        return TOKS_IMG_E_NOCODEC;
    }

    /* Pillow WebPImagePlugin._accept: RIFF....WEBP followed by VP8 / VP8L / VP8X. */
    if (len < 16u) {
        return TOKS_IMG_E_FORMAT;
    }
    if (timg_le32(buf) != TIMG_FOURCC_RIFF || timg_le32(buf + 8u) != TIMG_FOURCC_WEBP) {
        return TOKS_IMG_E_FORMAT;
    }
    uint32_t first_tag = timg_le32(buf + 12u);
    if (first_tag != TIMG_FOURCC_VP8X && first_tag != TIMG_FOURCC_VP8 && first_tag != TIMG_FOURCC_VP8L) {
        return TOKS_IMG_E_FORMAT;
    }
    if (len > (uint64_t)SIZE_MAX) {
        return TOKS_IMG_E_LIMIT;
    }

    const timg_webp_vt *vt = &ctx->webp;

    timg_webp_features feat;
    memset(&feat, 0, sizeof feat);
    if (vt->get_features(buf, (size_t)len, &feat, TIMG_WEBP_ABI_VERSION) != 0) {
        return TOKS_IMG_E_FORMAT;
    }
    if (feat.width <= 0 || feat.height <= 0) {
        return TOKS_IMG_E_FORMAT;
    }

    uint32_t canvas_w = (uint32_t)feat.width;
    uint32_t canvas_h = (uint32_t)feat.height;
    uint64_t npix = (uint64_t)canvas_w * (uint64_t)canvas_h;
    if (npix > TOKS_IMG_MAX_PIXELS) {
        return TOKS_IMG_E_LIMIT;
    }
    uint64_t canvas_bytes = npix * 4u;
    uint64_t stride = (uint64_t)canvas_w * 4u;
    if (stride > (uint64_t)INT_MAX) {
        return TOKS_IMG_E_LIMIT;
    }

    /* RIFF container extent validation (matching libwebp demux ReadHeader). */
    uint32_t riff_size = timg_le32(buf + 4u);
    if (riff_size < 12u || riff_size > TIMG_WEBP_MAX_CHUNK_PAY) {
        return TOKS_IMG_E_FORMAT;
    }
    uint64_t riff_end = (uint64_t)riff_size + 8u;
    if (riff_end > len) {
        return TOKS_IMG_E_FORMAT;
    }

    int extended = 0;
    uint32_t vp8x_flags = 0u;
    int anim_seen = 0;
    uint32_t frame_count = 0u;
    int still_seen = 0;
    const uint8_t *frag = NULL;
    uint64_t frag_len = 0u;
    uint32_t decode_x = 0u;
    uint32_t decode_y = 0u;
    uint32_t decode_w = 0u;
    uint32_t decode_h = 0u;
    uint64_t pos = 12u;

    if (first_tag == TIMG_FOURCC_VP8X) {
        if (len < 30u || riff_end < 30u) {
            return TOKS_IMG_E_FORMAT;
        }
        vp8x_flags = buf[20];
        if ((vp8x_flags & ~TIMG_VP8X_ALL_FLAGS) != 0u) {
            return TOKS_IMG_E_FORMAT;
        }
        extended = 1;
        pos = 30u;
    }

    while (pos < riff_end) {
        if (riff_end - pos < 8u) {
            return TOKS_IMG_E_FORMAT;
        }
        uint32_t tag = timg_le32(buf + pos);
        uint32_t csize = timg_le32(buf + pos + 4u);
        if (csize > TIMG_WEBP_MAX_CHUNK_PAY) {
            return TOKS_IMG_E_FORMAT;
        }
        uint64_t padded = (uint64_t)csize + (uint64_t)(csize & 1u);
        if (padded > riff_end - pos - 8u) {
            return TOKS_IMG_E_FORMAT;
        }
        uint64_t next = pos + 8u + padded;

        if (tag == TIMG_FOURCC_VP8X) {
            return TOKS_IMG_E_FORMAT;
        }

        if (tag == TIMG_FOURCC_ANIM) {
            /* demux checks padded ANIM size (payload 5 pads to 6). */
            if (padded < 6u) {
                return TOKS_IMG_E_FORMAT;
            }
            anim_seen = 1;
            pos = next;
            continue;
        }

        if (tag == TIMG_FOURCC_ANMF) {
            if ((vp8x_flags & TIMG_VP8X_ANIMATION_FLAG) == 0u || !anim_seen) {
                return TOKS_IMG_E_FORMAT;
            }
            if (padded < 16u) {
                return TOKS_IMG_E_FORMAT;
            }

            /* ParseAnimationFrame rejects nominal width * height >= 2^32. */
            uint32_t nom_w = webp_le24(buf + pos + 14u) + 1u;
            uint32_t nom_h = webp_le24(buf + pos + 17u) + 1u;
            if ((uint64_t)nom_w * (uint64_t)nom_h >= (1ull << 32)) {
                return TOKS_IMG_E_FORMAT;
            }

            uint64_t frame_start = pos;
            uint64_t frame_end = next;
            uint64_t sub = pos + 24u;
            const uint8_t *alpha_ptr = NULL;

            for (;;) {
                if (riff_end - sub < 8u) {
                    return TOKS_IMG_E_FORMAT;
                }
                uint32_t stag = timg_le32(buf + sub);
                uint32_t ssize = timg_le32(buf + sub + 4u);
                if (ssize > TIMG_WEBP_MAX_CHUNK_PAY) {
                    return TOKS_IMG_E_FORMAT;
                }
                uint64_t spadded = (uint64_t)ssize + (uint64_t)(ssize & 1u);
                if (spadded > riff_end - sub - 8u) {
                    return TOKS_IMG_E_FORMAT;
                }
                uint64_t sub_next = sub + 8u + spadded;

                if (stag == TIMG_FOURCC_ALPH) {
                    if (alpha_ptr != NULL) {
                        /* Second ALPH acts as delimiter for an incomplete frame. */
                        return TOKS_IMG_E_FORMAT;
                    }
                    if (sub_next > frame_end) {
                        return TOKS_IMG_E_FORMAT;
                    }
                    alpha_ptr = buf + sub;
                    sub = sub_next;
                    continue;
                }

                if (stag == TIMG_FOURCC_VP8L || stag == TIMG_FOURCC_VP8) {
                    if (stag == TIMG_FOURCC_VP8L && alpha_ptr != NULL) {
                        return TOKS_IMG_E_FORMAT;
                    }
                    if (sub_next > frame_end) {
                        return TOKS_IMG_E_FORMAT;
                    }
                    timg_webp_features ff;
                    memset(&ff, 0, sizeof ff);
                    if (vt->get_features(buf + sub, (size_t)(sub_next - sub),
                                         &ff, TIMG_WEBP_ABI_VERSION) != 0) {
                        return TOKS_IMG_E_FORMAT;
                    }
                    if (ff.width <= 0 || ff.height <= 0) {
                        return TOKS_IMG_E_FORMAT;
                    }
                    uint32_t fw = (uint32_t)ff.width;
                    uint32_t fh = (uint32_t)ff.height;
                    uint32_t fx = webp_le24(buf + frame_start + 8u) << 1;
                    uint32_t fy = webp_le24(buf + frame_start + 11u) << 1;

                    if (fx > canvas_w || fw > canvas_w - fx) {
                        return TOKS_IMG_E_FORMAT;
                    }
                    if (fy > canvas_h || fh > canvas_h - fy) {
                        return TOKS_IMG_E_FORMAT;
                    }

                    if (frame_count == 0u) {
                        const uint8_t *fstart = (alpha_ptr != NULL) ? alpha_ptr : (buf + sub);
                        frag = fstart;
                        frag_len = (uint64_t)((buf + sub_next) - fstart);
                        decode_x = fx;
                        decode_y = fy;
                        decode_w = fw;
                        decode_h = fh;
                    }
                    frame_count++;

                    /* Resume top-level scan right after the image sub-chunk (matching demux StoreFrame). */
                    pos = sub_next;
                    if (pos > frame_end) {
                        return TOKS_IMG_E_FORMAT;
                    }
                    if (pos < riff_end && riff_end - pos < 8u) {
                        return TOKS_IMG_E_FORMAT;
                    }
                    break;
                }

                /* Unknown delimiter inside ANMF: reject if ALPH already seen, else leave for outer loop. */
                if (alpha_ptr != NULL) {
                    return TOKS_IMG_E_FORMAT;
                }
                pos = sub;
                break;
            }
            continue;
        }

        if (tag == TIMG_FOURCC_ALPH || tag == TIMG_FOURCC_VP8 || tag == TIMG_FOURCC_VP8L) {
            if (extended) {
                if ((vp8x_flags & TIMG_VP8X_ANIMATION_FLAG) != 0u || anim_seen || still_seen) {
                    return TOKS_IMG_E_FORMAT;
                }
            }
            const uint8_t *alpha_ptr = NULL;
            if (tag == TIMG_FOURCC_ALPH) {
                if (!extended) {
                    return TOKS_IMG_E_FORMAT;
                }
                if ((vp8x_flags & TIMG_VP8X_ALPHA_FLAG) != 0u) {
                    alpha_ptr = buf + pos;
                }
                pos = next;
                if (riff_end - pos < 8u) {
                    return TOKS_IMG_E_FORMAT;
                }
                tag = timg_le32(buf + pos);
                csize = timg_le32(buf + pos + 4u);
                if (csize > TIMG_WEBP_MAX_CHUNK_PAY) {
                    return TOKS_IMG_E_FORMAT;
                }
                padded = (uint64_t)csize + (uint64_t)(csize & 1u);
                if (padded > riff_end - pos - 8u) {
                    return TOKS_IMG_E_FORMAT;
                }
                next = pos + 8u + padded;
                if (tag != TIMG_FOURCC_VP8) {
                    return TOKS_IMG_E_FORMAT;
                }
            }

            timg_webp_features ff;
            memset(&ff, 0, sizeof ff);
            if (vt->get_features(buf + pos, (size_t)(next - pos),
                                 &ff, TIMG_WEBP_ABI_VERSION) != 0) {
                return TOKS_IMG_E_FORMAT;
            }
            if (ff.width != feat.width || ff.height != feat.height) {
                return TOKS_IMG_E_FORMAT;
            }

            const uint8_t *fstart = (alpha_ptr != NULL) ? alpha_ptr : (buf + pos);
            frag = fstart;
            frag_len = (uint64_t)((buf + next) - fstart);
            decode_x = 0u;
            decode_y = 0u;
            decode_w = canvas_w;
            decode_h = canvas_h;
            still_seen = 1;

            if (!extended) {
                /* Simple StoreFrame validates one trailing delimiter header if present, then finishes. */
                pos = next;
                if (pos < riff_end) {
                    if (riff_end - pos < 8u) {
                        return TOKS_IMG_E_FORMAT;
                    }
                    uint32_t tsize = timg_le32(buf + pos + 4u);
                    if (tsize > TIMG_WEBP_MAX_CHUNK_PAY) {
                        return TOKS_IMG_E_FORMAT;
                    }
                    uint64_t tpadded = (uint64_t)tsize + (uint64_t)(tsize & 1u);
                    if (tpadded > riff_end - pos - 8u) {
                        return TOKS_IMG_E_FORMAT;
                    }
                }
                break;
            }
            pos = next;
            continue;
        }

        /* Skip ICCP / EXIF / XMP and unknown chunks. */
        pos = next;
    }

    if ((vp8x_flags & TIMG_VP8X_ANIMATION_FLAG) != 0u) {
        if (!anim_seen || frame_count == 0u) {
            return TOKS_IMG_E_FORMAT;
        }
    } else {
        if (!still_seen) {
            return TOKS_IMG_E_FORMAT;
        }
    }
    if (frag == NULL || decode_w == 0u || decode_h == 0u) {
        return TOKS_IMG_E_FORMAT;
    }

    uint64_t dst_off = (uint64_t)decode_y * stride + (uint64_t)decode_x * 4u;
    uint64_t min_needed = (uint64_t)(decode_h - 1u) * stride + (uint64_t)decode_w * 4u;
    if (dst_off > canvas_bytes || min_needed > canvas_bytes - dst_off) {
        return TOKS_IMG_E_FORMAT;
    }
    uint64_t avail_out = canvas_bytes - dst_off;

    uint8_t *pix = (uint8_t *)calloc((size_t)canvas_bytes, 1u);
    if (pix == NULL) {
        return TOKS_IMG_E_NOMEM;
    }

    if (vt->decode_rgba_into(frag, (size_t)frag_len, pix + dst_off,
                             (size_t)avail_out, (int)stride) == NULL) {
        free(pix);
        webp_zero_out(out);
        return TOKS_IMG_E_FORMAT;
    }

    if (feat.has_alpha != 0) {
        out->mode = TOKS_IMG_MODE_RGBA;
    } else {
        /* Compact RGBA -> RGB in place (matching Pillow WebPImagePlugin RGBX unpack). */
        const uint8_t *src = pix;
        uint8_t *dst = pix;
        for (uint64_t i = 0u; i < npix; i++) {
            uint8_t r = src[0];
            uint8_t g = src[1];
            uint8_t b = src[2];
            dst[0] = r;
            dst[1] = g;
            dst[2] = b;
            src += 4;
            dst += 3;
        }
        out->mode = TOKS_IMG_MODE_RGB;
    }

    out->w = canvas_w;
    out->h = canvas_h;
    out->format = TOKS_IMG_FMT_WEBP;
    out->pix = pix;
    return 0;
}
