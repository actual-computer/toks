/* SPDX-License-Identifier: Apache-2.0 */
/* api.c: toks_chat.h's functions. */
#include <stdio.h>
#include <stdlib.h>
#include "chat.h"

TOKS_CHAT_API int64_t toks_chat_compile(toks_chat **out, const void *tmpl, uint64_t len, toks_chat_err *err)
{
    if (err) memset(err, 0, sizeof *err);
    if (!out || (!tmpl && len)) return TOKS_E_ARG;
    *out = NULL;
    if (len > (1u << 24)) return TOKS_E_LIMIT;
    toks_chat *c = calloc(1, sizeof *c);
    if (!c) return TOKS_E_NOMEM;
    ctoks tk = {0};
    int64_t rc = chat_lex(c, tmpl ? tmpl : (const void *)"", (size_t)len, &tk, err);
    if (rc == 0) rc = chat_parse(c, &tk, err);
    free(tk.t);
    if (rc != 0) {
        if (err && !err->code) err->code = rc;
        ar_free(&c->ar);
        free(c);
        return rc;
    }
    chat_mark_folds(c);
    c->loop_nm = UINT32_MAX;
    for (uint32_t i = 0; i < c->n_names; i++)
        if (c->name_len[i] == 4 && memcmp(c->names[i], "loop", 4) == 0) c->loop_nm = i;
    *out = c;
    return 0;
}

TOKS_CHAT_API int64_t toks_chat_native(toks_chat **out, uint32_t format, toks_chat_err *err)
{
    if (err) memset(err, 0, sizeof *err);
    if (!out) return TOKS_E_ARG;
    *out = NULL;
    if (format < TOKS_CHAT_DSV32 || format > TOKS_CHAT_DSV41) return TOKS_E_ARG;
    toks_chat *c = calloc(1, sizeof *c);
    if (!c) return TOKS_E_NOMEM;
    c->native = format;
    c->loop_nm = UINT32_MAX;
    *out = c;
    return 0;
}

static int64_t render_any(const toks_chat *c, const void *req, uint64_t len, const toks_chat_opts *opts, outbuf *o,
                          outbuf *segs, toks_chat_err *err)
{
    if (c->native) return chat_native_render(c, req, len, o, segs, err);
    return chat_render(c, req, len, opts, o, err);
}

TOKS_CHAT_API void toks_chat_free(toks_chat *c)
{
    if (!c) return;
    ar_free(&c->ar);
    free(c);
}

TOKS_CHAT_API int64_t toks_chat_render(const toks_chat *c, const void *req, uint64_t len, const toks_chat_opts *opts,
                                       uint8_t *out, uint64_t cap, toks_chat_err *err)
{
    if (err) memset(err, 0, sizeof *err);
    if (!c || (!req && len) || (!out && cap)) return TOKS_E_ARG;
    outbuf o = {out, 0, out ? (size_t)cap : 0, 2}, segs = {0};  /* written in place while it fits */
    int64_t rc = render_any(c, req, len, opts, &o, &segs, err);
    free(segs.p);
    if (rc == 0) {
        if (o.ar != 2) {                                        /* outgrown: the exact prefix */
            uint64_t n = o.n < cap ? o.n : cap;
            if (n) memcpy(out, o.p, (size_t)n);
        }
        rc = (int64_t)o.n;
    } else if (err && !err->code) {
        err->code = rc;
    }
    ob_free(&o);
    return rc;
}

TOKS_CHAT_API int64_t toks_chat_encode(const toks_chat *c, const toks_ctx *ctx, const void *req, uint64_t len,
                                       const toks_chat_opts *opts, uint32_t flags, uint32_t *ids, uint64_t cap,
                                       void *scr, toks_chat_err *err)
{
    if (err) memset(err, 0, sizeof *err);
    if (!c || !ctx || (!req && len) || (!ids && cap)) return TOKS_E_ARG;
    outbuf o = {0}, segs = {0};
    int64_t rc = render_any(c, req, len, opts, &o, &segs, err);
    if (rc != 0) {
        if (err && !err->code) err->code = rc;
    } else if (c->native != TOKS_CHAT_KIMI_K3) {
        rc = toks_encode(ctx, o.p ? o.p : (const uint8_t *)"", o.n, flags | TOKS_NO_POSTPROCESS, ids, cap, scr);
    } else {                                    /* each segment its own encode: tokenization_kimi.py's _encode_chat_segments */
        const uint64_t *sg = (const uint64_t *)segs.p;
        size_t ns = segs.n / sizeof *sg;
        uint64_t total = 0;
        for (size_t i = 0; i < ns && rc >= 0; i++) {
            uint64_t st = sg[i] >> 1, en = i + 1 < ns ? sg[i + 1] >> 1 : o.n;
            uint32_t f = (flags & ~TOKS_ADDED_MASK) | TOKS_NO_POSTPROCESS | ((sg[i] & 1) ? TOKS_ADDED_ALL : TOKS_ADDED_NONE);
            int64_t k = toks_encode(ctx, o.p + st, en - st, f, total < cap ? ids + total : NULL,
                                    total < cap ? cap - total : 0, scr);
            if (k < 0) rc = k; else total += (uint64_t)k;
        }
        if (rc >= 0) rc = (int64_t)total;
    }
    free(segs.p);
    free(o.p);
    return rc;
}
