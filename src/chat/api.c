/* SPDX-License-Identifier: Apache-2.0 */
/* api.c: toks_chat.h's functions. */
#include <stdio.h>
#include <stdlib.h>
#include "chat.h"

_Noreturn static void compile_oom(void *jb) { CH_LONGJMP(*(jmp_buf *)jb, 1); }

TOKS_CHAT_API int64_t toks_chat_compile(toks_chat **out, const void *tmpl, uint64_t len, toks_chat_err *err_in)
{
    toks_chat_err local;                                        /* the lexer and parser report codes through err */
    toks_chat_err *volatile err = err_in ? err_in : &local;     /* volatile: read after a longjmp (gcc -Wclobbered) */
    memset(err, 0, sizeof *err);
    if (!out || (!tmpl && len)) return TOKS_E_ARG;
    *out = NULL;
    if (len > (1u << 24)) return TOKS_E_LIMIT;
    toks_chat *c = calloc(1, sizeof *c);
    ctoks *tk = calloc(1, sizeof *tk);                          /* on the heap: still valid after a longjmp */
    if (!c || !tk) { free(c); free(tk); return TOKS_E_NOMEM; }
    jmp_buf jb;
    int64_t rc;
    if (CH_SETJMP(jb)) {                                        /* the compile arena ran out of memory */
        rc = TOKS_E_NOMEM;
        err->code = rc;
        snprintf(err->msg, sizeof err->msg, "out of memory");
        goto fail;
    }
    c->ar.oom = compile_oom;
    c->ar.oom_ctx = &jb;
    rc = chat_lex(c, tmpl ? tmpl : (const void *)"", (size_t)len, tk, err);
    if (rc == 0) rc = chat_parse(c, tk, err);
    if (rc != 0) {
        if (!err->code) err->code = rc;
        goto fail;
    }
    free(tk->t);
    free(tk);
    c->ar.oom = NULL;                                           /* jb dies here: nothing allocates from c->ar after */
    c->ar.oom_ctx = NULL;
    chat_mark_folds(c);
    c->loop_nm = UINT32_MAX;
    for (uint32_t i = 0; i < c->n_names; i++)
        if (c->name_len[i] == 4 && memcmp(c->names[i], "loop", 4) == 0) c->loop_nm = i;
    *out = c;
    return 0;
fail:
    free(tk->t);
    free(tk);
    ar_free(&c->ar);
    free(c);
    return rc;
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
    const toks_chat_images *im = opts ? opts->images : NULL;
    toks_chat_images resolved;
    toks_chat_opts local;
    if (im && !im->marker && !im->prefix && !im->token && !im->suffix && c->defaults) {
        if (c->image_error.code) {
            if (err) *err = c->image_error;
            return c->image_error.code;
        }
        resolved = c->images;
        resolved.counts = im->counts;
        resolved.n = im->n;
        local = *opts;
        local.images = im = &resolved;
        opts = &local;
    }
    if (im && ((!im->counts && im->n) || !im->token || !*im->token ||
               (c->native == TOKS_CHAT_KIMI_K3 ? im->marker != NULL : !im->marker || !*im->marker))) {
        if (err) { err->code = TOKS_E_ARG; snprintf(err->msg, sizeof err->msg, "invalid image expansion"); }
        return TOKS_E_ARG;
    }
    if (c->native) return chat_native_render(c, req, len, o, segs, im, err);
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
    if (rc < 0 && err && !err->code) {                          /* toks_encode failed: say so through err too */
        err->code = rc;
        snprintf(err->msg, sizeof err->msg, "toks_encode failed (%lld)", (long long)rc);
    }
    free(segs.p);
    free(o.p);
    return rc;
}
