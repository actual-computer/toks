/* SPDX-License-Identifier: Apache-2.0 */
/* Checkpoint metadata is temporary. Keep only the compiled template, referenced tokens and image contract. */
#include <errno.h>
#include <stdio.h>
#include <sys/stat.h>
#include "chat.h"

static val field(val obj, const char *key)
{
    val *v = obj.t == VT_DICT ? d_gets(obj.u.d, key, strlen(key)) : NULL;
    return v ? *v : v_undef();
}

static val asset(rstate *r, const char *dir, const char *name, int json)
{
    size_t n = strlen(dir) + strlen(name) + 2;
    char *path = ar_alloc(&r->ar, n);
    snprintf(path, n, "%s/%s", dir, name);
    struct stat st;
    if (stat(path, &st)) {
        if (errno == ENOENT) return v_undef();
        r_fail(r, TOKS_E_OPEN, 0, "cannot stat %s", name);
    }
    if (!S_ISREG(st.st_mode) || st.st_size < 0) r_fail(r, TOKS_E_OPEN, 0, "not a regular file: %s", name);
    if (st.st_size > (1L << 24)) r_fail(r, TOKS_E_LIMIT, 0, "%s exceeds 16 MiB", name);
    size_t len = (size_t)st.st_size;
    uint8_t *buf = ar_alloc(&r->ar, len + 1);
    FILE *f = fopen(path, "rb");
    if (!f) r_fail(r, TOKS_E_OPEN, 0, "cannot open %s", name);
    size_t got = fread(buf, 1, len, f);
    int failed = got != len || fgetc(f) != EOF || ferror(f);
    fclose(f);
    if (failed) r_fail(r, TOKS_E_OPEN, 0, "cannot read %s", name);
    buf[got] = 0;
    val result;
    if (!json) return v_str(buf, got);
    int rc = json_to_val(r, buf, got, &result);
    if (rc || result.t != VT_DICT) r_fail(r, rc ? rc : TOKS_E_FORMAT, 0, "invalid %s", name);
    return result;
}

static val embedded(rstate *r, val tok)
{
    val t = field(tok, "chat_template");
    if (t.t == VT_DICT) return field(t, "default");
    if (t.t != VT_LIST) return t;
    val result = v_undef(), key = v_cstr("default");
    int found = 0;
    for (uint32_t i = 0; i < t.u.l->n; i++) {
        val entry = t.u.l->v[i], name = field(entry, "name");
        if (!py_eq(&name, &key)) continue;
        if (found++) r_fail(r, TOKS_E_UNSUPPORTED, 0, "ambiguous default chat template");
        result = field(entry, "template");
    }
    return result;
}

static val copy_token(rstate *r, arena *a, val v)
{
    if (v.t == VT_DICT) v = field(v, "content");
    if (v.t != VT_STR) r_fail(r, TOKS_E_FORMAT, 0, "expected special token string or AddedToken");
    uint8_t *p = ar_alloc(a, v.n + 1);
    memcpy(p, v.u.s, v.n);
    p[v.n] = 0;
    return v_str(p, v.n);
}

static void defaults(rstate *r, toks_chat *c, val tok, val map)
{
    arena *a = &c->ar;
    a->oom = r_oom;
    a->oom_ctx = r;
    val extra = field(tok, "extra_special_tokens");
    c->defaults = ar_zalloc(a, (c->n_names + 1) * sizeof(val));
    for (uint32_t i = 0; i < c->n_names; i++) {
        const char *key = (const char *)c->names[i];
        size_t n = c->name_len[i];
        static const char additional[] = "additional_special_tokens";
        int list = n == sizeof additional - 1 && !memcmp(key, additional, n);
        if (!list && (n < 6 || memcmp(key + n - 6, "_token", 6))) continue;
        val *v = tok.t == VT_DICT ? d_gets(tok.u.d, key, n) : NULL;
        if (v && v->t == VT_BOOL) continue; /* add_bos_token and similar settings are not token strings */
        if (!v && extra.t == VT_DICT) v = d_gets(extra.u.d, key, n);
        if (!v) {
            val specific = field(tok, "model_specific_special_tokens");
            if (specific.t == VT_DICT) v = d_gets(specific.u.d, key, n);
        }
        if (!v && map.t == VT_DICT) v = d_gets(map.u.d, key, n);
        if (!v || v->t == VT_NONE) continue;
        if (!list) c->defaults[i] = copy_token(r, a, *v);
        else {
            if (v->t != VT_LIST) r_fail(r, TOKS_E_FORMAT, 0, "expected additional_special_tokens list");
            vlist *l = ar_zalloc(a, sizeof *l);
            l->n = l->cap = v->u.l->n;
            l->v = ar_alloc(a, (l->n + 1) * sizeof(val));
            for (uint32_t j = 0; j < l->n; j++) l->v[j] = copy_token(r, a, v->u.l->v[j]);
            c->defaults[i] = v_list(l);
        }
    }
    a->oom = NULL;
    a->oom_ctx = NULL;
}

TOKS_CHAT_API int64_t toks_chat_load(toks_chat **out, const char *dir, const char *override_template, toks_chat_err *err)
{
    if (err) memset(err, 0, sizeof *err);
    if (!out) return TOKS_E_ARG;
    *out = NULL;
    if (!dir || !*dir) return TOKS_E_ARG;
    struct stat st;
    if (stat(dir, &st) || !S_ISDIR(st.st_mode)) {
        if (err) { err->code = TOKS_E_OPEN; snprintf(err->msg, sizeof err->msg, "cannot open checkpoint directory"); }
        return TOKS_E_OPEN;
    }
    rstate *r = calloc(1, sizeof *r);
    if (!r) return TOKS_E_NOMEM;
    r->err = err;
    r->ar.oom = r_oom;
    r->ar.oom_ctx = r;
    int jump = CH_SETJMP(r->jb);
    if (jump) {
        toks_chat_free(*out);
        *out = NULL;
        ar_free(&r->ar);
        free(r);
        return -jump;
    }
    val tok = asset(r, dir, "tokenizer_config.json", 1);
    val map = asset(r, dir, "special_tokens_map.json", 1);
    val config = asset(r, dir, "config.json", 1);
    val proc = asset(r, dir, "processor_config.json", 1);
    if (proc.t == VT_UNDEF) proc = asset(r, dir, "preprocessor_config.json", 1);
    val file = override_template ? v_undef() : asset(r, dir, "chat_template.jinja", 0);
    val t = override_template ? v_cstr(override_template) : file.t == VT_STR ? file : embedded(r, tok);
    if (t.t != VT_STR || !t.n) r_fail(r, TOKS_E_UNSUPPORTED, 0, "no default chat template; supply explicit Jinja source");
    int64_t rc = toks_chat_compile(out, t.u.s, t.n, err);
    if (!rc) {
        toks_chat *c = *out;
        defaults(r, c, tok, map);
        c->image_error.code = chat_markers(&c->images, config, tok, proc, &c->image_error);
    }
    ar_free(&r->ar);
    free(r);
    return rc;
}
