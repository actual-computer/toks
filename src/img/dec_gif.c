/* SPDX-License-Identifier: Apache-2.0 */
/*
 * dec_gif.c: built-in pure C17 GIF frame-0 decoder (Pillow GifImagePlugin + GifDecode.c semantics).
 *
 * Zero external dependencies, zero writable globals. All input reads are bounded by len,
 * LZW tables are fixed-size per call, and the only heap allocation is w * h output bytes.
 */
#include "img.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct timg_gif_state {
    uint8_t *pix;
    uint64_t pitch;
    int32_t  xoff;
    int32_t  yoff;
    int32_t  xsize;
    int32_t  ysize;
    int32_t  x;
    int32_t  y;
    int32_t  state;
    int32_t  bits;
    int32_t  interlace;
    int32_t  step;
    int32_t  repeat;
    uint32_t bitbuffer;
    int32_t  bitcount;
    int32_t  blocksize;
    int32_t  codesize;
    uint32_t codemask;
    int32_t  clear;
    int32_t  end;
    int32_t  lastcode;
    uint8_t  lastdata;
    int32_t  bufindex;
    int32_t  next;
    uint8_t  buffer[4096];
    uint16_t link[4096];
    uint8_t  data[4096];
} timg_gif_state;

static void gif_zero_out(toks_img_raw *out)
{
    memset(out, 0, offsetof(toks_img_raw, pal));
    out->pix = NULL;
}

/* Read one GIF sub-block (Pillow GifImagePlugin.data). Short reads yield available bytes. */
static uint64_t gif_data(const uint8_t *buf, uint64_t len, uint64_t *pos, const uint8_t **out_ptr)
{
    *out_ptr = NULL;
    if (*pos >= len) {
        return 0u;
    }
    uint64_t sz = buf[*pos];
    (*pos)++;
    if (sz == 0u) {
        return 0u;
    }
    uint64_t avail = len - *pos;
    if (avail < sz) {
        sz = avail;
    }
    *out_ptr = buf + *pos;
    *pos += sz;
    return sz;
}

/*
 * Pillow GifImagePlugin._is_palette_needed:
 *   Returns 0 if p is an exact 0,1,2,... gray ramp,
 *           1 if any entry diverges (short-circuiting on first mismatch),
 *          -1 if a matching gray prefix ends in an incomplete RGB triple.
 */
static int gif_palette_needed(const uint8_t *p, uint64_t n)
{
    uint64_t i = 0u;
    uint32_t idx = 0u;
    while (i < n) {
        uint32_t r = p[i];
        if (r != idx) {
            return 1;
        }
        if (i + 1u >= n) {
            return -1;
        }
        if ((uint32_t)p[i + 1u] != r) {
            return 1;
        }
        if (i + 2u >= n) {
            return -1;
        }
        if ((uint32_t)p[i + 2u] != r) {
            return 1;
        }
        i += 3u;
        idx++;
    }
    return 0;
}

/*
 * Pillow GifDecode.c LZW feed step (frame 0, transparency = -1).
 * Returns:
 *   >= 0 : input bytes consumed from buf[0..bytes)
 *   -1   : full frame decoded
 *   -2   : broken LZW stream
 *   -3   : output buffer overrun
 *   -4   : bad LZW configuration
 */
static int64_t gif_lzw(timg_gif_state *s, const uint8_t *buf, uint64_t bytes)
{
    const uint8_t *p = buf;
    uint64_t left = bytes;

    if (s->state == 0) {
        if (s->bits < 0 || s->bits > 12) {
            return -4;
        }
        s->clear = 1 << s->bits;
        s->end = s->clear + 1;
        if (s->interlace != 0) {
            s->interlace = 1;
            s->step = 8;
            s->repeat = 8;
        } else {
            s->step = 1;
        }
        s->state = 1;
    }

    for (;;) {
        if (s->state == 1) {
            s->next = s->clear + 2;
            s->codesize = s->bits + 1;
            s->codemask = (1u << (uint32_t)s->codesize) - 1u;
            s->bufindex = 4096;
            s->state = 2;
        }

        const uint8_t *src;
        int32_t count;

        if (s->bufindex < 4096) {
            count = 4096 - s->bufindex;
            src = s->buffer + s->bufindex;
            s->bufindex = 4096;
        } else {
            while (s->bitcount < s->codesize) {
                if (s->blocksize <= 0) {
                    if (left < 1u) {
                        return (int64_t)(p - buf);
                    }
                    uint64_t blk = p[0];
                    if (left < blk + 1u) {
                        /* Sub-block header stays unconsumed until whole sub-block arrives. */
                        return (int64_t)(p - buf);
                    }
                    s->blocksize = (int32_t)blk;
                    p++;
                    left--;
                } else {
                    uint32_t b = *p++;
                    left--;
                    s->blocksize--;
                    s->bitbuffer |= b << (uint32_t)s->bitcount;
                    s->bitcount += 8;
                }
            }

            int32_t c = (int32_t)(s->bitbuffer & s->codemask);
            s->bitbuffer >>= (uint32_t)s->codesize;
            s->bitcount -= s->codesize;

            if (c == s->clear) {
                if (s->state != 2) {
                    s->state = 1;
                }
                continue;
            }
            if (c == s->end) {
                /* End code terminates only this feed call (matching Pillow GifDecode.c). */
                return (int64_t)(p - buf);
            }

            src = &s->lastdata;
            count = 1;

            if (s->state == 2) {
                if (c > s->clear) {
                    return -2;
                }
                s->lastcode = c;
                s->lastdata = (uint8_t)c;
                s->state = 3;
            } else {
                int32_t thiscode = c;
                if (c > s->next) {
                    return -2;
                }
                if (c == s->next) {
                    if (s->bufindex <= 0) {
                        return -2;
                    }
                    s->buffer[--s->bufindex] = s->lastdata;
                    c = s->lastcode;
                }
                while (c >= s->clear) {
                    if (s->bufindex <= 0 || c >= 4096) {
                        return -2;
                    }
                    s->buffer[--s->bufindex] = s->data[c];
                    c = (int32_t)s->link[c];
                }
                s->lastdata = (uint8_t)c;
                if (s->next < 4096) {
                    s->data[s->next] = (uint8_t)c;
                    s->link[s->next] = (uint16_t)s->lastcode;
                    if ((uint32_t)s->next == s->codemask && s->codesize < 12) {
                        s->codesize++;
                        s->codemask = (1u << (uint32_t)s->codesize) - 1u;
                    }
                    s->next++;
                }
                s->lastcode = thiscode;
            }
        }

        if (s->y >= s->ysize) {
            return -3;
        }
        for (int32_t i = 0; i < count; i++) {
            uint64_t row = (uint64_t)(s->y + s->yoff);
            uint64_t col = (uint64_t)(s->x + s->xoff);
            s->pix[row * s->pitch + col] = src[i];
            s->x++;
            if (s->x >= s->xsize) {
                s->x = 0;
                s->y += s->step;
                while (s->y >= s->ysize) {
                    if (s->interlace == 1) {
                        s->y = 4;
                        s->repeat = 4;
                        s->interlace = 2;
                    } else if (s->interlace == 2) {
                        s->step = 4;
                        s->y = 2;
                        s->repeat = 2;
                        s->interlace = 3;
                    } else if (s->interlace == 3) {
                        s->step = 2;
                        s->y = 1;
                        s->repeat = 1;
                        s->interlace = 0;
                    } else {
                        return -1;
                    }
                }
            }
        }
    }
}

int64_t timg_dec_gif(const toks_img_ctx *ctx, const uint8_t *buf, uint64_t len, toks_img_raw *out)
{
    (void)ctx;
    if (out == NULL) {
        return TOKS_IMG_E_ARG;
    }
    gif_zero_out(out);
    if (buf == NULL && len != 0u) {
        return TOKS_IMG_E_ARG;
    }

    if (len < 13u) {
        return TOKS_IMG_E_FORMAT;
    }
    if (buf[0] != 'G' || buf[1] != 'I' || buf[2] != 'F' || buf[3] != '8' ||
        (buf[4] != '7' && buf[4] != '9') || buf[5] != 'a') {
        return TOKS_IMG_E_FORMAT;
    }

    uint32_t w = timg_le16(buf + 6u);
    uint32_t h = timg_le16(buf + 8u);
    uint64_t pos = 13u;

    const uint8_t *gpal = NULL;
    uint64_t gpal_n = 0u;
    if ((buf[10] & 0x80u) != 0u) {
        uint32_t bits = (uint32_t)(buf[10] & 7u) + 1u;
        uint64_t want = (uint64_t)3u << bits;
        uint64_t avail = len - pos;
        uint64_t n = avail < want ? avail : want;
        int pn = gif_palette_needed(buf + pos, n);
        if (pn < 0) {
            return TOKS_IMG_E_FORMAT;
        }
        if (pn > 0) {
            gpal = buf + pos;
            gpal_n = n;
        }
        pos += n;
    }

    int32_t trns = -1;
    for (;;) {
        if (pos >= len) {
            return TOKS_IMG_E_FORMAT;
        }
        uint8_t tag = buf[pos++];
        if (tag == ';') {
            return TOKS_IMG_E_FORMAT;
        }
        if (tag == ',') {
            break;
        }
        if (tag != '!') {
            continue;
        }

        if (pos >= len) {
            return TOKS_IMG_E_FORMAT;
        }
        uint8_t ext = buf[pos++];
        const uint8_t *blk = NULL;
        uint64_t blen = gif_data(buf, len, &pos, &blk);

        if (ext == 249u) {
            /* Graphic Control Extension */
            if (blen != 0u) {
                if (blen < 3u) {
                    return TOKS_IMG_E_FORMAT;
                }
                if ((blk[0] & 1u) != 0u) {
                    if (blen < 4u) {
                        return TOKS_IMG_E_FORMAT;
                    }
                    trns = (int32_t)blk[3];
                }
            }
            while (gif_data(buf, len, &pos, &blk) != 0u) {
            }
        } else if (ext == 254u) {
            /* Comment Extension: stops directly when initial block is empty. */
            while (blen != 0u) {
                blen = gif_data(buf, len, &pos, &blk);
            }
        } else if (ext == 255u) {
            /* Application Extension */
            if (blen >= 11u && memcmp(blk, "NETSCAPE2.0", 11u) == 0) {
                (void)gif_data(buf, len, &pos, &blk);
            }
            while (gif_data(buf, len, &pos, &blk) != 0u) {
            }
        } else {
            /* Plain Text or other extension */
            while (gif_data(buf, len, &pos, &blk) != 0u) {
            }
        }
    }

    /* Image Descriptor */
    if (len - pos < 9u) {
        return TOKS_IMG_E_FORMAT;
    }
    uint32_t x0 = timg_le16(buf + pos);
    uint32_t y0 = timg_le16(buf + pos + 2u);
    uint32_t iw = timg_le16(buf + pos + 4u);
    uint32_t ih = timg_le16(buf + pos + 6u);
    uint32_t x1 = x0 + iw;
    uint32_t y1 = y0 + ih;
    uint8_t flags = buf[pos + 8u];
    pos += 9u;

    if (x1 > w) {
        w = x1;
    }
    if (y1 > h) {
        h = y1;
    }

    const uint8_t *fpal = NULL;
    uint64_t fpal_n = 0u;
    uint32_t pcore = 0u;
    if ((flags & 0x80u) != 0u) {
        uint32_t lbits = (uint32_t)(flags & 7u) + 1u;
        uint64_t want = (uint64_t)3u << lbits;
        uint64_t avail = len - pos;
        uint64_t n = avail < want ? avail : want;
        int pn = gif_palette_needed(buf + pos, n);
        if (pn < 0) {
            return TOKS_IMG_E_FORMAT;
        }
        const uint8_t *lp = buf + pos;
        pos += n;
        if (pn > 0) {
            fpal = lp;
            fpal_n = n;
        } else {
            /*
             * Exact gray-ramp local table over a real global palette: Pillow sets
             * mode L on the file object, copies global_palette onto self.palette,
             * and realizes it into the core image as P (flagged by pcore = 1).
             */
            fpal = gpal;
            fpal_n = gpal_n;
            if (gpal != NULL) {
                pcore = 1u;
            }
        }
    } else {
        fpal = gpal;
        fpal_n = gpal_n;
    }

    uint32_t mode = (fpal != NULL) ? TOKS_IMG_MODE_P : TOKS_IMG_MODE_L;

    if (pos >= len) {
        return TOKS_IMG_E_FORMAT;
    }
    uint8_t lzw_bits = buf[pos++];

    if (w == 0u || h == 0u) {
        return TOKS_IMG_E_FORMAT;
    }
    uint64_t npix = (uint64_t)w * (uint64_t)h;
    if (npix > TOKS_IMG_MAX_PIXELS) {
        return TOKS_IMG_E_LIMIT;
    }
    if (x1 <= x0 || y1 <= y0) {
        return TOKS_IMG_E_FORMAT;
    }

    uint8_t *pix = (uint8_t *)malloc((size_t)npix);
    if (pix == NULL) {
        return TOKS_IMG_E_NOMEM;
    }
    memset(pix, trns >= 0 ? trns : 0, (size_t)npix);

    timg_gif_state st;
    memset(&st, 0, sizeof st);
    st.pix = pix;
    st.pitch = (uint64_t)w;
    st.xoff = (int32_t)x0;
    st.yoff = (int32_t)y0;
    st.xsize = (int32_t)(x1 - x0);
    st.ysize = (int32_t)(y1 - y0);
    st.interlace = (flags & 0x40u) != 0u ? 1 : 0;
    st.bits = (int32_t)lzw_bits;

    uint64_t bstart = pos;
    uint64_t read_off = pos;
    uint64_t blen = 0u;
    for (;;) {
        if (read_off >= len) {
            free(pix);
            gif_zero_out(out);
            return TOKS_IMG_E_FORMAT;
        }
        uint64_t chunk = len - read_off;
        if (chunk > 65536u) {
            chunk = 65536u;
        }
        read_off += chunk;
        blen += chunk;

        int64_t r = gif_lzw(&st, buf + bstart, blen);
        if (r == -1) {
            break;
        }
        if (r < 0 || (uint64_t)r > blen) {
            free(pix);
            gif_zero_out(out);
            return TOKS_IMG_E_FORMAT;
        }
        bstart += (uint64_t)r;
        blen -= (uint64_t)r;
    }

    out->w = w;
    out->h = h;
    out->mode = mode;
    out->pcore = pcore;
    out->format = TOKS_IMG_FMT_GIF;
    out->pix = pix;
    if (trns >= 0) {
        out->has_trns = 1u;
        if (mode == TOKS_IMG_MODE_L) {
            out->trns_v = (uint32_t)trns;
        }
    }
    if (mode == TOKS_IMG_MODE_P) {
        for (uint32_t i = 0u; i < 256u; i++) {
            out->pal[i * 4u + 0u] = 0u;
            out->pal[i * 4u + 1u] = 0u;
            out->pal[i * 4u + 2u] = 0u;
            out->pal[i * 4u + 3u] = 255u;
        }
        uint64_t pi = 0u;
        uint32_t entry = 0u;
        while (pi < fpal_n && entry < 256u) {
            out->pal[entry * 4u + 0u] = fpal[pi++];
            if (pi >= fpal_n) {
                break;
            }
            out->pal[entry * 4u + 1u] = fpal[pi++];
            if (pi >= fpal_n) {
                break;
            }
            out->pal[entry * 4u + 2u] = fpal[pi++];
            entry++;
        }
        if (trns >= 0) {
            out->pal[(uint32_t)trns * 4u + 3u] = 0u;
        }
    }
    return 0;
}
