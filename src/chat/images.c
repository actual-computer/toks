/* SPDX-License-Identifier: Apache-2.0 */
/* images.c: use the processor's media-token counts, never infer them from pixels or a model name. */
#include "chat.h"

static void prompt(rstate *r, outbuf *out, const toks_chat_images *im, uint32_t i, size_t used)
{
    size_t a = im->prefix ? strlen(im->prefix) : 0, b = strlen(im->token);
    size_t z = im->suffix ? strlen(im->suffix) : 0;
    uint64_t n = im->counts[i];
    if (!n) r_fail(r, TOKS_E_ARG, 0, "zero image token count");
    if (used > TOKS_MAX_TEXT || a > TOKS_MAX_TEXT - used || z > TOKS_MAX_TEXT - used - a ||
        n > (TOKS_MAX_TEXT - used - a - z) / b)
        r_fail(r, TOKS_E_LIMIT, 0, "image expansion too large");
    ob_put(r, out, im->prefix, a);
    for (uint64_t j = 0; j < n; j++) ob_put(r, out, im->token, b);
    ob_put(r, out, im->suffix, z);
}

/* Kimi encodes image segments separately. Inserting text after rendering would lose the boundaries. */
vlist *chat_image_prompts(rstate *r, const toks_chat_images *im)
{
    vlist *list = l_new(r, 0);
    size_t used = 0;
    for (uint32_t i = 0; i < im->n; i++) {
        outbuf buf = OB_TEMP;
        prompt(r, &buf, im, i, used);
        used += buf.n;
        l_push(r, list, ob_take(r, &buf));
    }
    return list;
}

void chat_expand_images(rstate *r, const toks_chat_images *im)
{
    outbuf *out = r->out;
    size_t n = out->n, m = strlen(im->marker), start = 0;
    uint32_t i = 0;
    if (n > TOKS_MAX_TEXT) r_fail(r, TOKS_E_LIMIT, 0, "prompt too large");
    /* Snapshot before writing into the caller's buffer. Only scan the original, even when marker == token. */
    val src = ob_take(r, out);
    out->n = 0;
    for (size_t p = 0; m <= n - p;) {
        if (memcmp(src.u.s + p, im->marker, m)) { p++; continue; }
        if (i == im->n) r_fail(r, TOKS_E_ARG, 0, "more image markers than counts");
        ob_put(r, out, src.u.s + start, p - start);
        prompt(r, out, im, i++, out->n);
        start = p += m;
    }
    if (i != im->n) r_fail(r, TOKS_E_ARG, 0, "fewer image markers than counts");
    if (n - start > TOKS_MAX_TEXT - out->n) r_fail(r, TOKS_E_LIMIT, 0, "prompt too large");
    ob_put(r, out, src.u.s + start, n - start);
}
