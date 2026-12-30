/* SPDX-License-Identifier: Apache-2.0 */
/* Optional bridge: only users of this header need to link libtoks_img. */
#ifndef TOKS_CHAT_IMG_H
#define TOKS_CHAT_IMG_H
#include "toks_chat.h"
#include "toks_img.h"

typedef struct toks_chat_image {
    const void *data;  /* encoded still image */
    uint64_t len;
} toks_chat_image;

/* Build counts-only expansion options from images in prompt order. storage has n entries and must
 * outlive render/encode. Returns a TOKS_IMG_E_* error on failure; no pixel decode or allocation.
 * Callers already producing tensors can instead use their geometry's n_tokens directly. */
static inline int64_t toks_chat_inspect_images(toks_chat_images *out, const toks_img_ctx *ctx,
                                             const toks_chat_image *images, uint32_t n, uint64_t *storage)
{
    if (!out || !ctx || (n && (!images || !storage))) return TOKS_IMG_E_ARG;
    for (uint32_t i = 0; i < n; i++) {
        toks_img_geo geo;
        int64_t rc = toks_img_inspect(ctx, images[i].data, images[i].len, NULL, &geo);
        if (rc) return rc;
        storage[i] = geo.n_tokens;
    }
    toks_chat_images result = {NULL, NULL, NULL, NULL, storage, n};
    *out = result;
    return 0;
}
#endif
