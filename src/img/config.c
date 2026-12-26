/* SPDX-License-Identifier: Apache-2.0 */
/*
 * config.c: CPU feature detection, exact bf16 rounding, bounded non-recursive RFC 8259 JSON parser,
 * checkpoint config loader (preprocessor_config.json / processor_config.json), normalization LUT
 * compilation, tier selection, and runtime codec binding for libtoks_img.
 */
#pragma STDC FP_CONTRACT OFF
#if !defined(_WIN32)
#  define _DEFAULT_SOURCE 1
#  define _DARWIN_C_SOURCE 1
#  if defined(__linux__)
#    define _GNU_SOURCE 1
#  endif
#endif

#include "img.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__)
#  include <xlocale.h>
#else
#  include <locale.h>
#endif

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  define TIMG_PATH_SEP '\\'
#else
#  include <fcntl.h>
#  include <sys/stat.h>
#  include <unistd.h>
#  define TIMG_PATH_SEP '/'
#endif

/* ---- CPU feature detection (zero globals) ------------------------------------------------------------ */

#if defined(TIMG_ARCH_X86_64) || (defined(TIMG_ARCH_ARM64) && (defined(__APPLE__) || defined(__linux__) || defined(_WIN32)))
#include "../platform/cpu_detect.h"
uint64_t timg_cpu_features(void)
{
#if defined(TIMG_ARCH_ARM64) && defined(__ARM_FEATURE_DOTPROD)
    /* The compile target guarantees dot products. Check I8MM independently. */
    return toks_detect_cpu(TOKS_FEAT_NEON_TIER | TOKS_ARM64_I8MM) | TOKS_ARM64_DOTPROD;
#elif defined(TIMG_ARCH_ARM64)
    return toks_detect_cpu(TOKS_FEAT_NEON_TIER | TOKS_ARM64_DOTPROD | TOKS_ARM64_I8MM);
#else
    return toks_detect_cpu(TOKS_FEAT_AVX512_TIER | TOKS_FEAT_NEON_TIER | TOKS_ARM64_DOTPROD);
#endif
}
#elif defined(TIMG_ARCH_ARM64) && defined(__ARM_NEON)
uint64_t timg_cpu_features(void) { return TOKS_ARM64_NEON; }
#else
uint64_t timg_cpu_features(void) { return 0; }
#endif

/* ---- strict, bounded, non-recursive RFC 8259 JSON parser --------------------------------------------- */

#define JSON_MAX_DEPTH 64u
#define JSON_NO_IDX    0xFFFFFFFFu

enum { JT_NULL = 0, JT_BOOL, JT_INT, JT_NUM, JT_STR, JT_ARR, JT_OBJ };
enum { JF_VALUE = 0, JF_KEY, JF_CONT_END, JF_DONE };

typedef struct jnode {
    uint8_t  type, bval;
    uint16_t pad;
    uint32_t key_off, key_len, str_off, str_len;
    uint32_t first_child, last_child, next_sib, count;
    int64_t  ival;
    double   fval;
} jnode;

typedef struct jdoc {
    jnode   *nodes;
    uint32_t n_nodes, cap_nodes, root;
    uint8_t *strs;
    uint64_t n_strs, cap_strs;
} jdoc;

typedef struct jframe {
    uint32_t container, key_off, key_len;
    uint8_t  phase, has_key;
} jframe;

static void jdoc_free(jdoc *d) { free(d->nodes); free(d->strs); memset(d, 0, sizeof *d); d->root = JSON_NO_IDX; }

static uint32_t jdoc_add(jdoc *d, jframe *f, uint8_t type)
{
    if (d->n_nodes >= d->cap_nodes) {
        uint64_t max_nodes = TOKS_IMG_MAX_CONFIG_BYTES + 1ull;
        if ((uint64_t)d->cap_nodes >= max_nodes) { return JSON_NO_IDX; }
        uint64_t ncap = (d->cap_nodes == 0u) ? 64ull : ((uint64_t)d->cap_nodes * 2ull);
        if (ncap > max_nodes) { ncap = max_nodes; }
        jnode *p = (jnode *)realloc(d->nodes, (size_t)ncap * sizeof(jnode));
        if (p == NULL) { return JSON_NO_IDX; }
        d->nodes = p; d->cap_nodes = (uint32_t)ncap;
    }
    uint32_t idx = d->n_nodes++;
    jnode *n = &d->nodes[idx];
    memset(n, 0, sizeof *n);
    n->type = type;
    n->first_child = n->last_child = n->next_sib = JSON_NO_IDX;
    if (f->container == JSON_NO_IDX) {
        d->root = idx;
    } else {
        jnode *parent = &d->nodes[f->container];
        if (f->has_key) { n->key_off = f->key_off; n->key_len = f->key_len; f->has_key = 0u; }
        if (parent->last_child == JSON_NO_IDX) { parent->first_child = idx; }
        else                                   { d->nodes[parent->last_child].next_sib = idx; }
        parent->last_child = idx; parent->count++;
    }
    return idx;
}

static int jdoc_reserve_str(jdoc *d, uint64_t need)
{
    if (need > TOKS_IMG_MAX_CONFIG_BYTES * 2ull) { return 0; }
    if (d->n_strs + need <= d->cap_strs) { return 1; }
    uint64_t ncap = (d->cap_strs == 0u) ? 256u : d->cap_strs;
    while (ncap < d->n_strs + need) {
        if (ncap > (UINT64_MAX >> 1)) { return 0; }
        ncap <<= 1;
    }
    if ((uint64_t)(size_t)ncap != ncap) { return 0; }
    uint8_t *p = (uint8_t *)realloc(d->strs, (size_t)ncap);
    if (p == NULL) { return 0; }
    d->strs = p; d->cap_strs = ncap;
    return 1;
}

static const uint8_t *skip_ws(const uint8_t *p, const uint8_t *end)
{ while (p < end && (*p == 0x20u || *p == 0x09u || *p == 0x0Au || *p == 0x0Du)) { p++; } return p; }

static const uint8_t *scan_digs(const uint8_t *q, const uint8_t *end)
{ while (q < end && *q >= '0' && *q <= '9') { q++; } return q; }

static int is_cont(uint8_t b) { return (b & 0xC0u) == 0x80u; }

static int parse_hex4(const uint8_t *p, uint32_t *out)
{
    uint32_t v = 0u;
    for (uint32_t i = 0u; i < 4u; i++) {
        uint8_t c = p[i];
        uint32_t d = (c >= '0' && c <= '9') ? (uint32_t)(c - '0')
                   : (c >= 'a' && c <= 'f') ? (uint32_t)(c - 'a' + 10)
                   : (c >= 'A' && c <= 'F') ? (uint32_t)(c - 'A' + 10) : 16u;
        if (d > 15u) { return 0; }
        v = (v << 4) | d;
    }
    *out = v;
    return 1;
}

static uint32_t put_utf8(uint8_t *dst, uint32_t cp)
{
    if (cp <= 0x7Fu)   { dst[0] = (uint8_t)cp; return 1u; }
    if (cp <= 0x7FFu)  { dst[0] = (uint8_t)(0xC0u | (cp >> 6));
                         dst[1] = (uint8_t)(0x80u | (cp & 0x3Fu)); return 2u; }
    if (cp <= 0xFFFFu) { dst[0] = (uint8_t)(0xE0u | (cp >> 12));
                         dst[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
                         dst[2] = (uint8_t)(0x80u | (cp & 0x3Fu)); return 3u; }
    dst[0] = (uint8_t)(0xF0u | (cp >> 18));          dst[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
    dst[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu)); dst[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
    return 4u;
}

static int valid_utf8(const uint8_t *s, uint64_t n)
{
    for (uint64_t i = 0u; i < n; ) {
        uint8_t b0 = s[i];
        if (b0 < 0x80u) { i += 1u; }
        else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1u >= n || !is_cont(s[i + 1u])) { return 0; }
            i += 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2u >= n || !is_cont(s[i + 1u]) || !is_cont(s[i + 2u]) ||
                (b0 == 0xE0u && s[i + 1u] < 0xA0u) || (b0 == 0xEDu && s[i + 1u] >= 0xA0u)) { return 0; }
            i += 3u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3u >= n || !is_cont(s[i + 1u]) || !is_cont(s[i + 2u]) || !is_cont(s[i + 3u]) ||
                (b0 == 0xF0u && s[i + 1u] < 0x90u) || (b0 == 0xF4u && s[i + 1u] > 0x8Fu)) { return 0; }
            i += 4u;
        } else { return 0; }
    }
    return 1;
}

static int64_t parse_string(jdoc *d, const uint8_t *p, const uint8_t *end,
                            uint32_t *out_off, uint32_t *out_len, const uint8_t **next)
{
    if (p >= end || *p != '"') { return TOKS_IMG_E_FORMAT; }
    const uint8_t *q = ++p;
    while (q < end && *q != '"') {
        if (*q < 0x20u || (*q == '\\' && ++q >= end)) { return TOKS_IMG_E_FORMAT; }
        q++;
    }
    if (q >= end) { return TOKS_IMG_E_FORMAT; }
    if (!jdoc_reserve_str(d, (uint64_t)(q - p) + 1u)) { return TOKS_IMG_E_NOMEM; }

    uint64_t start = d->n_strs, n = 0u;
    uint8_t *dst = d->strs + start;
    for (const uint8_t *r = p; r < q; ) {
        if (*r != '\\') { dst[n++] = *r++; continue; }
        uint8_t e = *++r;
        if (e == 'u') {
            uint32_t cp = 0u, lo = 0u;
            if ((uint64_t)(q - r) < 5u || !parse_hex4(r + 1u, &cp)) { return TOKS_IMG_E_FORMAT; }
            r += 5u;
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
                if ((uint64_t)(q - r) < 6u || r[0] != '\\' || r[1] != 'u' ||
                    !parse_hex4(r + 2u, &lo) || lo < 0xDC00u || lo > 0xDFFFu) { return TOKS_IMG_E_FORMAT; }
                cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                r += 6u;
            } else if (cp >= 0xDC00u && cp <= 0xDFFFu) { return TOKS_IMG_E_FORMAT; }
            n += (uint64_t)put_utf8(dst + n, cp);
        } else {
            uint8_t c;
            if (e == '"' || e == '\\' || e == '/') { c = e; }
            else if (e == 'b') { c = 0x08u; } else if (e == 'f') { c = 0x0Cu; }
            else if (e == 'n') { c = '\n'; }  else if (e == 'r') { c = '\r'; }
            else if (e == 't') { c = '\t'; }  else { return TOKS_IMG_E_FORMAT; }
            dst[n++] = c; r++;
        }
    }
    if (!valid_utf8(dst, n)) { return TOKS_IMG_E_FORMAT; }
    dst[n] = '\0';
    d->n_strs = start + n + 1u;
    *out_off = (uint32_t)start; *out_len = (uint32_t)n; *next = q + 1u;
    return 0;
}

/* Locale-independent exact RFC 8259 JSON number parser (C-locale strtod_l + exact int64). */
static const uint8_t *parse_json_double(const uint8_t *p, const uint8_t *end, jnode *node)
{
    const uint8_t *q = p;
    int neg = 0, is_float = 0;
    if (q < end && *q == '-') { neg = 1; q++; }
    if (q >= end) { return NULL; }
    const uint8_t *int_s = q;
    if (*q == '0') { q++; }
    else if (*q >= '1' && *q <= '9') { q = scan_digs(q, end); }
    else { return NULL; }

    const uint8_t *frac_s = q;
    if (q < end && *q == '.') {
        is_float = 1; q++;
        const uint8_t *fs = q;
        if ((q = scan_digs(q, end)) == fs) { return NULL; }
    }
    const uint8_t *exp_s = q;
    if (q < end && (*q == 'e' || *q == 'E')) {
        is_float = 1; q++;
        if (q < end && (*q == '+' || *q == '-')) { q++; }
        const uint8_t *es = q;
        if ((q = scan_digs(q, end)) == es) { return NULL; }
    }

    char buf[128];
    size_t len = (size_t)(q - p);
    if (len < sizeof buf) {
        memcpy(buf, p, len); buf[len] = '\0';
    } else {
        size_t pre = (size_t)(frac_s - p), frac = (size_t)(exp_s - frac_s), exp = (size_t)(q - exp_s);
        if (frac <= 2u || pre + 2u + exp >= sizeof buf) { return NULL; }
        size_t keep = sizeof buf - 1u - pre - exp;
        int kept_nz = 0, drop_nz = 0;
        for (const uint8_t *r = int_s; r < exp_s; r++) {
            if (*r >= '1' && *r <= '9') { if (r < frac_s + keep) { kept_nz = 1; } else { drop_nz = 1; } }
        }
        if (!kept_nz && drop_nz) { return NULL; }
        memcpy(buf, p, pre + keep);
        if (exp != 0u) { memcpy(buf + pre + keep, exp_s, exp); }
        buf[pre + keep + exp] = '\0';
    }

    int saved_errno = errno;
    char *cend = NULL;
    double v = 0.0;
#if defined(__APPLE__)
    v = strtod_l(buf, &cend, NULL); /* NULL locale is C locale on macOS */
#elif defined(_WIN32)
    _locale_t c = _create_locale(LC_NUMERIC, "C");
    if (c == NULL) { errno = saved_errno; return NULL; }
    v = _strtod_l(buf, &cend, c); _free_locale(c);
#else
    locale_t c = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
    if (c == (locale_t)0) { errno = saved_errno; return NULL; }
    v = strtod_l(buf, &cend, c); freelocale(c);
#endif
    errno = saved_errno;
    if (cend == buf || *cend != '\0') { return NULL; }
    node->fval = v;

    if (!is_float) {
        uint64_t limit = neg ? (1ull << 63) : ((1ull << 63) - 1ull), mag = 0u;
        int ovf = 0;
        for (const uint8_t *r = int_s; r < frac_s; r++) {
            uint64_t dg = (uint64_t)(*r - '0');
            if (mag > (limit - dg) / 10ull) { ovf = 1; break; }
            mag = mag * 10ull + dg;
        }
        if (!ovf) { node->type = JT_INT; node->ival = neg ? (int64_t)(0ull - mag) : (int64_t)mag; return q; }
    }
    node->type = JT_NUM; node->ival = 0;
    return q;
}

static int64_t json_parse(const uint8_t *data, uint64_t len, jdoc *d)
{
    memset(d, 0, sizeof *d); d->root = JSON_NO_IDX;
    const uint8_t *end = data + len, *p = skip_ws(data, end);
    if (p >= end) { return TOKS_IMG_E_FORMAT; }

    jframe st[JSON_MAX_DEPTH];
    st[0] = (jframe){ JSON_NO_IDX, 0u, 0u, JF_VALUE, 0u };
    uint32_t depth = 1u;

    for (;;) {
        jframe *f = &st[depth - 1u];
        if (f->phase == JF_VALUE) {
            if (p >= end) { return TOKS_IMG_E_FORMAT; }
            if (*p == '{' || *p == '[') {
                uint8_t ctype = (*p == '{') ? JT_OBJ : JT_ARR;
                uint32_t idx = jdoc_add(d, f, ctype);
                if (idx == JSON_NO_IDX) { return TOKS_IMG_E_NOMEM; }
                const uint8_t *q = skip_ws(p + 1u, end);
                if (q < end && *q == ((*p == '{') ? '}' : ']')) {
                    p = q + 1u; f->phase = (f->container == JSON_NO_IDX) ? JF_DONE : JF_CONT_END; continue;
                }
                if (depth >= JSON_MAX_DEPTH) { return TOKS_IMG_E_FORMAT; }
                st[depth++] = (jframe){ idx, 0u, 0u, (ctype == JT_OBJ) ? JF_KEY : JF_VALUE, 0u };
                p = q; continue;
            }
            uint32_t idx;
            uint64_t rem = (uint64_t)(end - p);
            if (*p == '"') {
                uint32_t off = 0u, slen = 0u; const uint8_t *next = NULL;
                int64_t rc = parse_string(d, p, end, &off, &slen, &next);
                if (rc != 0) { return rc; }
                if ((idx = jdoc_add(d, f, JT_STR)) == JSON_NO_IDX) { return TOKS_IMG_E_NOMEM; }
                d->nodes[idx].str_off = off; d->nodes[idx].str_len = slen; p = next;
            } else if (rem >= 4u && memcmp(p, "true", 4u) == 0) {
                if ((idx = jdoc_add(d, f, JT_BOOL)) == JSON_NO_IDX) { return TOKS_IMG_E_NOMEM; }
                d->nodes[idx].bval = 1u; p += 4u;
            } else if (rem >= 5u && memcmp(p, "false", 5u) == 0) {
                if (jdoc_add(d, f, JT_BOOL) == JSON_NO_IDX) { return TOKS_IMG_E_NOMEM; }
                p += 5u;
            } else if (rem >= 4u && memcmp(p, "null", 4u) == 0) {
                if (jdoc_add(d, f, JT_NULL) == JSON_NO_IDX) { return TOKS_IMG_E_NOMEM; }
                p += 4u;
            } else if (*p == '-' || (*p >= '0' && *p <= '9')) {
                if ((idx = jdoc_add(d, f, JT_NUM)) == JSON_NO_IDX) { return TOKS_IMG_E_NOMEM; }
                if ((p = parse_json_double(p, end, &d->nodes[idx])) == NULL) { return TOKS_IMG_E_FORMAT; }
            } else { return TOKS_IMG_E_FORMAT; }
            f->phase = (f->container == JSON_NO_IDX) ? JF_DONE : JF_CONT_END;
        } else if (f->phase == JF_KEY) {
            const uint8_t *next = NULL;
            int64_t rc = parse_string(d, p, end, &f->key_off, &f->key_len, &next);
            if (rc != 0) { return rc; }
            p = skip_ws(next, end);
            if (p >= end || *p != ':') { return TOKS_IMG_E_FORMAT; }
            p = skip_ws(p + 1u, end); f->has_key = 1u; f->phase = JF_VALUE;
        } else if (f->phase == JF_CONT_END) {
            int is_obj = (d->nodes[f->container].type == JT_OBJ);
            p = skip_ws(p, end);
            if (p >= end) { return TOKS_IMG_E_FORMAT; }
            if (*p == ',') { p = skip_ws(p + 1u, end); f->phase = is_obj ? JF_KEY : JF_VALUE; }
            else if (*p == (is_obj ? '}' : ']')) {
                p++; jframe *pf = &st[--depth - 1u];
                pf->phase = (pf->container == JSON_NO_IDX) ? JF_DONE : JF_CONT_END;
            } else { return TOKS_IMG_E_FORMAT; }
        } else {
            return (skip_ws(p, end) == end) ? 0 : TOKS_IMG_E_FORMAT;
        }
    }
}

/* ---- JSON query helpers ------------------------------------------------------------------------------ */

static int64_t err_why(const char **why, int64_t code, const char *msg) { *why = msg; return code; }

static int jstr_eq(const jdoc *d, uint32_t off, uint32_t len, const char *lit)
{ size_t n = strlen(lit); return (size_t)len == n && (n == 0u || memcmp(d->strs + off, lit, n) == 0); }

static int jstr_starts_with(const jdoc *d, uint32_t off, uint32_t len, const char *pfx)
{ size_t n = strlen(pfx); return (size_t)len >= n && (n == 0u || memcmp(d->strs + off, pfx, n) == 0); }

static int jstr_contains(const jdoc *d, uint32_t off, uint32_t len, const char *sub)
{
    size_t n = strlen(sub);
    if (n == 0u) { return 1; }
    if ((size_t)len < n) { return 0; }
    for (size_t i = 0u, last = (size_t)len - n; i <= last; i++) {
        if (memcmp(d->strs + off + i, sub, n) == 0) { return 1; }
    }
    return 0;
}

static int jnode_str_eq(const jdoc *d, uint32_t idx, const char *lit)
{
    return idx != JSON_NO_IDX && d->nodes[idx].type == JT_STR &&
           jstr_eq(d, d->nodes[idx].str_off, d->nodes[idx].str_len, lit);
}

/* Last-key-wins member lookup (matching Python json.loads). */
static uint32_t jobj_get(const jdoc *d, uint32_t obj_idx, const char *key)
{
    if (obj_idx == JSON_NO_IDX || d->nodes[obj_idx].type != JT_OBJ) { return JSON_NO_IDX; }
    uint32_t found = JSON_NO_IDX;
    for (uint32_t c = d->nodes[obj_idx].first_child; c != JSON_NO_IDX; c = d->nodes[c].next_sib) {
        if (jstr_eq(d, d->nodes[c].key_off, d->nodes[c].key_len, key)) { found = c; }
    }
    return found;
}

static int jnode_u64_range(const jdoc *d, uint32_t idx, uint64_t lo, uint64_t hi, uint64_t *out)
{
    if (idx == JSON_NO_IDX || d->nodes[idx].type != JT_INT || d->nodes[idx].ival < 0) { return 0; }
    uint64_t v = (uint64_t)d->nodes[idx].ival;
    if (v < lo || v > hi) { return 0; }
    *out = v; return 1;
}

static int jnode_u32_range(const jdoc *d, uint32_t idx, uint32_t lo, uint32_t hi, uint32_t *out)
{ uint64_t v = 0u; if (!jnode_u64_range(d, idx, lo, hi, &v)) { return 0; } *out = (uint32_t)v; return 1; }

static int jnode_f64(const jdoc *d, uint32_t idx, double *out)
{
    if (idx == JSON_NO_IDX) { return 0; }
    uint8_t t = d->nodes[idx].type;
    if ((t != JT_INT && t != JT_NUM) || !isfinite(d->nodes[idx].fval)) { return 0; }
    *out = d->nodes[idx].fval; return 1;
}

static int jnode_f64_vec3(const jdoc *d, uint32_t idx, int allow_scalar, double out[3])
{
    if (idx == JSON_NO_IDX) { return 0; }
    if (d->nodes[idx].type == JT_ARR) {
        if (d->nodes[idx].count != 3u) { return 0; }
        uint32_t c = d->nodes[idx].first_child;
        for (uint32_t i = 0u; i < 3u; i++, c = d->nodes[c].next_sib) {
            if (!jnode_f64(d, c, &out[i])) { return 0; }
        }
        return 1;
    }
    double v = 0.0;
    if (!allow_scalar || !jnode_f64(d, idx, &v)) { return 0; }
    out[0] = out[1] = out[2] = v; return 1;
}

static int64_t jnode_opt_u32(const jdoc *d, uint32_t obj, const char *key,
                             uint32_t lo, uint32_t hi, uint32_t def_val, uint32_t *out, const char **why)
{
    uint32_t idx = jobj_get(d, obj, key);
    if (idx == JSON_NO_IDX || d->nodes[idx].type == JT_NULL) { *out = def_val; return 0; }
    return jnode_u32_range(d, idx, lo, hi, out) ? 0 : err_why(why, TOKS_IMG_E_FORMAT, "invalid integer field");
}

static int64_t jnode_opt_bool(const jdoc *d, uint32_t obj, const char *key,
                              uint32_t def_val, uint32_t *out, const char **why)
{
    uint32_t idx = jobj_get(d, obj, key);
    if (idx == JSON_NO_IDX || d->nodes[idx].type == JT_NULL) { *out = def_val; return 0; }
    if (d->nodes[idx].type != JT_BOOL) { return err_why(why, TOKS_IMG_E_FORMAT, "invalid boolean field"); }
    *out = d->nodes[idx].bval ? 1u : 0u; return 0;
}

static int64_t jnode_opt_str(const jdoc *d, uint32_t obj, const char *key, uint32_t *out_idx, const char **why)
{
    uint32_t idx = jobj_get(d, obj, key);
    if (idx == JSON_NO_IDX || d->nodes[idx].type == JT_NULL) { *out_idx = JSON_NO_IDX; return 0; }
    if (d->nodes[idx].type != JT_STR) { return err_why(why, TOKS_IMG_E_FORMAT, "invalid string field"); }
    *out_idx = idx; return 0;
}

static int jnode_hw_obj(const jdoc *d, uint32_t obj, uint32_t *h, uint32_t *w)
{
    return jnode_u32_range(d, jobj_get(d, obj, "height"), 1u, (uint32_t)INT32_MAX, h) &&
           jnode_u32_range(d, jobj_get(d, obj, "width"),  1u, (uint32_t)INT32_MAX, w);
}

/* ---- environment + tier selection -------------------------------------------------------------------- */

static int64_t resolve_tier(uint32_t want, uint64_t feat, const char **why)
{
    if (want == TOKS_IMG_TIER_AUTO) {
        char env[32];
        int el = -1;
#if defined(_WIN32)
        DWORD n = GetEnvironmentVariableA("TOKS_IMG_TIER", env, (DWORD)sizeof env);
        el = (n == 0u) ? -1 : (((size_t)n >= sizeof env) ? -2 : (int)n);
#else
        const char *v = getenv("TOKS_IMG_TIER");
        if (v != NULL && v[0] != '\0') {
            size_t n = strlen(v);
            if (n >= sizeof env) { el = -2; } else { memcpy(env, v, n + 1u); el = (int)n; }
        }
#endif
        if (el == -2) { return err_why(why, TOKS_IMG_E_TIER, "TOKS_IMG_TIER: invalid value"); }
        if (el > 0 && strcmp(env, "auto") != 0) {
            if (strcmp(env, "scalar") == 0)    { want = TOKS_IMG_TIER_SCALAR; }
            else if (strcmp(env, "neon") == 0) { want = TOKS_IMG_TIER_NEON; }
            else if (strcmp(env, "avx2") == 0) { want = TOKS_IMG_TIER_AVX2; }
            else { return err_why(why, TOKS_IMG_E_TIER, "TOKS_IMG_TIER: must be auto, scalar, neon, or avx2"); }
        }
    }

    int have_neon = 0, have_avx2 = 0;
#if defined(TIMG_ARCH_ARM64)
    have_neon = (feat & TOKS_ARM64_NEON) != 0u;
#elif defined(TIMG_ARCH_X86_64)
    have_avx2 = (feat & TOKS_X86_AVX2) != 0u;
#else
    (void)feat;
#endif
    if (want == TOKS_IMG_TIER_AUTO) {
        return have_avx2 ? TOKS_IMG_TIER_AVX2 : (have_neon ? TOKS_IMG_TIER_NEON : TOKS_IMG_TIER_SCALAR);
    }
    if (want == TOKS_IMG_TIER_SCALAR) { return TOKS_IMG_TIER_SCALAR; }
    if (want == TOKS_IMG_TIER_NEON) {
        return have_neon ? TOKS_IMG_TIER_NEON : err_why(why, TOKS_IMG_E_TIER, "neon unsupported");
    }
    if (want == TOKS_IMG_TIER_AVX2) {
        return have_avx2 ? TOKS_IMG_TIER_AVX2 : err_why(why, TOKS_IMG_E_TIER, "avx2 unsupported");
    }
    return err_why(why, TOKS_IMG_E_TIER, "unknown SIMD tier value");
}

/* ---- config validation & compilation ----------------------------------------------------------------- */

static int64_t fail_diag(const toks_img_load_opts *opts, int64_t code, const char *what)
{ if (opts != NULL) { timg_set_diag(opts->diag, code, what); } return code; }

static int64_t check_load_opts(toks_img_ctx **out, const toks_img_load_opts *opts)
{
    if (out == NULL) { return TOKS_IMG_E_ARG; }
    *out = NULL;
    if (opts == NULL) { return 0; }
    if (opts->size != (uint32_t)sizeof(toks_img_load_opts)) { return TOKS_IMG_E_ARG; }
    if (opts->flags != 0u || opts->rsv != 0u) {
        return fail_diag(opts, TOKS_IMG_E_ARG, "toks_img_load_opts: flags and rsv must be 0");
    }
    return 0;
}

static int64_t parse_navit_cfg(const jdoc *doc, uint32_t mcfg, toks_img_ctx *ctx, const char **why)
{
    if (doc->nodes[mcfg].type != JT_OBJ) { return err_why(why, TOKS_IMG_E_FORMAT, "media_proc_cfg must be an object"); }

    ctx->family = TOKS_IMG_FAMILY_NAVIT; ctx->layout = TOKS_IMG_LAYOUT_PATCH_CHW;
    ctx->resample = TOKS_IMG_RESAMPLE_PIL_BICUBIC; ctx->temporal_patch_size = 1u;
    ctx->norm_mode = TIMG_NORM_DIV255; ctx->do_rescale = ctx->do_normalize = 1u;
    ctx->rescale_factor = 1.0 / 255.0;

    if (!jnode_u32_range(doc, jobj_get(doc, mcfg, "patch_size"), 1u, UINT32_MAX, &ctx->patch_size) ||
        !jnode_u32_range(doc, jobj_get(doc, mcfg, "merge_kernel_size"), 1u, UINT32_MAX, &ctx->merge_size) ||
        !jnode_u32_range(doc, jobj_get(doc, mcfg, "in_patch_limit"), 1u, UINT32_MAX, &ctx->max_patches) ||
        !jnode_u32_range(doc, jobj_get(doc, mcfg, "patch_limit_on_one_side"), 1u, UINT32_MAX, &ctx->max_side)) {
        return err_why(why, TOKS_IMG_E_FORMAT, "media_proc_cfg requires positive integer patch/merge/limit fields");
    }
    uint64_t factor = (uint64_t)ctx->patch_size * (uint64_t)ctx->merge_size;
    uint64_t max_px = (uint64_t)ctx->max_side * (uint64_t)ctx->patch_size;
    if (factor > UINT32_MAX || max_px > UINT32_MAX || max_px + factor - 1ull > UINT32_MAX || ctx->patch_size > 65535u) {
        return err_why(why, TOKS_IMG_E_LIMIT, "media_proc_cfg geometry parameters overflow limits");
    }

    int64_t rc = jnode_opt_u32(doc, mcfg, "fixed_output_tokens", 1u, UINT32_MAX, 0u, &ctx->fixed_tokens, why);
    if (rc != 0) { return rc; }
    if (!jnode_f64_vec3(doc, jobj_get(doc, mcfg, "image_mean"), 0, ctx->mean_d) ||
        !jnode_f64_vec3(doc, jobj_get(doc, mcfg, "image_std"),  0, ctx->std_d)) {
        return err_why(why, TOKS_IMG_E_FORMAT, "media_proc_cfg.image_mean/image_std must be 3 finite numbers");
    }
    for (uint32_t c = 0u; c < 3u; c++) {
        if (!(ctx->std_d[c] > 0.0) || !isfinite(1.0 / ctx->std_d[c])) {
            return err_why(why, TOKS_IMG_E_FORMAT, "media_proc_cfg.image_std elements must be finite and > 0");
        }
        ctx->mean_f[c] = (float)ctx->mean_d[c]; ctx->std_f[c] = (float)ctx->std_d[c];
    }

    uint32_t bg_idx = jobj_get(doc, mcfg, "transparent_bg_config");
    if (bg_idx == JSON_NO_IDX || doc->nodes[bg_idx].type == JT_NULL) {
        ctx->bg_pattern = TOKS_IMG_BG_NONE;
    } else if (doc->nodes[bg_idx].type == JT_OBJ) {
        ctx->bg_pattern = TOKS_IMG_BG_BLACK;
        ctx->bg_square = 16u; ctx->bg_top_left = 1u; ctx->bg_white = 255u; ctx->bg_gray = 200u;
        uint32_t idx = jobj_get(doc, bg_idx, "pattern");
        if (idx != JSON_NO_IDX) {
            if (doc->nodes[idx].type != JT_STR) { return err_why(why, TOKS_IMG_E_FORMAT, "bg pattern not string"); }
            if (jnode_str_eq(doc, idx, "black"))           { ctx->bg_pattern = TOKS_IMG_BG_BLACK; }
            else if (jnode_str_eq(doc, idx, "white"))      { ctx->bg_pattern = TOKS_IMG_BG_WHITE; }
            else if (jnode_str_eq(doc, idx, "gray"))       { ctx->bg_pattern = TOKS_IMG_BG_GRAY; }
            else if (jnode_str_eq(doc, idx, "chessboard")) { ctx->bg_pattern = TOKS_IMG_BG_CHESSBOARD; }
            else { return err_why(why, TOKS_IMG_E_UNSUPPORTED, "unsupported transparent_bg_config.pattern"); }
        }
        if (((idx = jobj_get(doc, bg_idx, "chessboard_square_size")) != JSON_NO_IDX &&
             !jnode_u32_range(doc, idx, 1u, UINT32_MAX, &ctx->bg_square)) ||
            ((idx = jobj_get(doc, bg_idx, "chessboard_white_value")) != JSON_NO_IDX &&
             !jnode_u32_range(doc, idx, 0u, 255u, &ctx->bg_white)) ||
            ((idx = jobj_get(doc, bg_idx, "chessboard_gray_value")) != JSON_NO_IDX &&
             !jnode_u32_range(doc, idx, 0u, 255u, &ctx->bg_gray))) {
            return err_why(why, TOKS_IMG_E_FORMAT, "invalid transparent_bg_config chessboard field");
        }
        if ((idx = jobj_get(doc, bg_idx, "chessboard_square_on_top_left")) != JSON_NO_IDX) {
            if (doc->nodes[idx].type != JT_BOOL) { return err_why(why, TOKS_IMG_E_FORMAT, "top_left not bool"); }
            ctx->bg_top_left = doc->nodes[idx].bval;
        }
    } else { return err_why(why, TOKS_IMG_E_FORMAT, "transparent_bg_config must be null or an object"); }

    ctx->bg_stage = TOKS_IMG_BG_BEFORE_RESIZE;
    uint32_t stg_idx = jobj_get(doc, mcfg, "transparent_bg_fill_stage");
    if (stg_idx != JSON_NO_IDX) {
        if (doc->nodes[stg_idx].type != JT_STR) { return err_why(why, TOKS_IMG_E_FORMAT, "bg stage not string"); }
        if (jnode_str_eq(doc, stg_idx, "after_resize"))       { ctx->bg_stage = TOKS_IMG_BG_AFTER_RESIZE; }
        else if (jnode_str_eq(doc, stg_idx, "before_resize")) { ctx->bg_stage = TOKS_IMG_BG_BEFORE_RESIZE; }
        else { return err_why(why, TOKS_IMG_E_UNSUPPORTED, "unsupported transparent_bg_fill_stage"); }
    }

    for (uint32_t c = 0u; c < 3u; c++) {
        double mean_c = ctx->mean_d[c], inv_std_c = 1.0 / ctx->std_d[c];
        for (uint32_t px = 0u; px < 256u; px++) {
            float f = (float)((double)(float)((double)px / 255.0) - mean_c);
            f = (float)((double)f * inv_std_c);
            ctx->norm_f32[c][px] = f; ctx->norm_bf16[c][px] = timg_f32_to_bf16_rne(f);
        }
    }
    return 0;
}

/* Validates PIL resample (2=BILINEAR, 3=BICUBIC), patch_size, and optional merge_size. */
static int64_t parse_resample_and_grid(const jdoc *doc, uint32_t cfg, int resample_mode,
                                       uint32_t def_patch, uint32_t def_merge,
                                       toks_img_ctx *ctx, const char **why)
{
    uint32_t code = 3u, rs_idx = jobj_get(doc, cfg, "resample");
    if (rs_idx != JSON_NO_IDX && doc->nodes[rs_idx].type != JT_NULL) {
        if (!jnode_u32_range(doc, rs_idx, 0u, 10u, &code)) { return err_why(why, TOKS_IMG_E_FORMAT, "bad resample"); }
        if (code != 2u && code != 3u) { return err_why(why, TOKS_IMG_E_UNSUPPORTED, "unsupported resample filter"); }
    }
    if (resample_mode == 1)      { ctx->resample = TOKS_IMG_RESAMPLE_TORCH_U8_BICUBIC_AA; }
    else if (resample_mode == 2) {
        ctx->resample = (code == 2u) ? TOKS_IMG_RESAMPLE_TORCH_U8_BILINEAR_AA : TOKS_IMG_RESAMPLE_TORCH_U8_BICUBIC_AA;
    }
    int64_t rc = jnode_opt_u32(doc, cfg, "patch_size", 1u, 65535u, def_patch, &ctx->patch_size, why);
    if (rc != 0 || def_merge == 0u) { return rc; }
    if ((rc = jnode_opt_u32(doc, cfg, "merge_size", 1u, 65535u, def_merge, &ctx->merge_size, why)) != 0) { return rc; }
    if ((uint64_t)ctx->patch_size * (uint64_t)ctx->merge_size > UINT32_MAX) {
        return err_why(why, TOKS_IMG_E_LIMIT, "patch_size * merge_size overflows limits");
    }
    return 0;
}

static int64_t parse_torch_norm_and_lut(const jdoc *doc, uint32_t cfg, toks_img_ctx *ctx,
                                        uint32_t def_do_normalize, const char **why)
{
    ctx->norm_mode = TIMG_NORM_TORCH;
    int64_t rc;
    if ((rc = jnode_opt_bool(doc, cfg, "do_rescale", 1u, &ctx->do_rescale, why)) != 0 ||
        (rc = jnode_opt_bool(doc, cfg, "do_normalize", def_do_normalize, &ctx->do_normalize, why)) != 0) { return rc; }

    ctx->rescale_factor = 1.0 / 255.0;
    ctx->mean_d[0] = ctx->mean_d[1] = ctx->mean_d[2] = 0.0;
    ctx->std_d[0]  = ctx->std_d[1]  = ctx->std_d[2]  = 1.0;
    uint32_t idx = jobj_get(doc, cfg, "rescale_factor");
    if (idx != JSON_NO_IDX && doc->nodes[idx].type != JT_NULL && !jnode_f64(doc, idx, &ctx->rescale_factor)) {
        return err_why(why, TOKS_IMG_E_FORMAT, "invalid rescale_factor");
    }
    /* Nemotron-VL reads norm_mean/norm_std as a pair. Never mix naming schemes. */
    int target = ctx->family == TOKS_IMG_FAMILY_TARGET_PATCHES;
    int use_norm = target && (jobj_get(doc, cfg, "norm_mean") != JSON_NO_IDX ||
                              jobj_get(doc, cfg, "norm_std") != JSON_NO_IDX);
    uint32_t mean = jobj_get(doc, cfg, use_norm ? "norm_mean" : "image_mean");
    uint32_t std = jobj_get(doc, cfg, use_norm ? "norm_std" : "image_std");
    int has_mean = mean != JSON_NO_IDX && doc->nodes[mean].type != JT_NULL;
    int has_std = std != JSON_NO_IDX && doc->nodes[std].type != JT_NULL;
    if (ctx->do_normalize && (!has_mean || !has_std)) {
        if (target && !use_norm && !has_mean && !has_std) {
            return err_why(why, TOKS_IMG_E_FORMAT, "expected norm_mean/norm_std or image_mean/image_std");
        }
        if (!has_mean) return err_why(why, TOKS_IMG_E_FORMAT, use_norm ? "missing norm_mean" : "missing image_mean");
        return err_why(why, TOKS_IMG_E_FORMAT, use_norm ? "missing norm_std" : "missing image_std");
    }
    if ((has_mean && !jnode_f64_vec3(doc, mean, 1, ctx->mean_d)) ||
        (has_std && !jnode_f64_vec3(doc, std, 1, ctx->std_d))) {
        return err_why(why, TOKS_IMG_E_FORMAT, use_norm ? "invalid norm_mean or norm_std"
                                                       : "invalid image_mean or image_std");
    }
    if (ctx->do_rescale != 0u &&
        (!(ctx->rescale_factor > 0.0) || !isfinite(ctx->rescale_factor) || !isfinite((float)ctx->rescale_factor))) {
        return err_why(why, TOKS_IMG_E_FORMAT, "rescale_factor must be finite and > 0");
    }

    float rf = (ctx->do_rescale != 0u) ? (float)ctx->rescale_factor : 1.0f, inv_rf = 1.0f;
    if (ctx->do_normalize != 0u && ctx->do_rescale != 0u) {
        double inv_rf_d = 1.0 / ctx->rescale_factor;
        inv_rf = (float)inv_rf_d;
        if (!isfinite(inv_rf_d) || !isfinite(inv_rf) || !(inv_rf > 0.0f)) {
            return err_why(why, TOKS_IMG_E_FORMAT, "1 / rescale_factor must be finite and > 0");
        }
    }
    for (uint32_t c = 0u; c < 3u; c++) {
        ctx->mean_f[c] = (float)ctx->mean_d[c]; ctx->std_f[c] = (float)ctx->std_d[c];
        float fm = 0.0f, fs = 1.0f;
        if (ctx->do_normalize != 0u) {
            if (!(ctx->std_d[c] > 0.0) || !isfinite(1.0 / ctx->std_d[c]) ||
                !isfinite(ctx->mean_f[c]) || !isfinite(ctx->std_f[c]) || !(ctx->std_f[c] > 0.0f)) {
                return err_why(why, TOKS_IMG_E_FORMAT, use_norm ? "norm_std elements must be finite and > 0"
                                                               : "image_std elements must be finite and > 0");
            }
            fm = (ctx->do_rescale != 0u) ? (ctx->mean_f[c] * inv_rf) : ctx->mean_f[c];
            fs = (ctx->do_rescale != 0u) ? (ctx->std_f[c] * inv_rf) : ctx->std_f[c];
            if (!isfinite(fm) || !isfinite(fs) || !(fs > 0.0f)) {
                return err_why(why, TOKS_IMG_E_FORMAT, "fused mean/std overflow float32");
            }
        }
        for (uint32_t v = 0u; v < 256u; v++) {
            /* Match the float resize path: Nemotron rescales before subtracting the mean. */
            float f = use_norm ? timg_norm_one_f32((float)v, ctx->do_rescale != 0u,
                                                   ctx->rescale_factor == 1.0 / 255.0, rf,
                                                   ctx->do_normalize != 0u, ctx->mean_f[c], ctx->std_f[c])
                    : (ctx->do_normalize != 0u) ? (((float)v - fm) / fs)
                    : (ctx->do_rescale != 0u)   ? ((float)v * rf) : (float)v;
            ctx->norm_f32[c][v] = f; ctx->norm_bf16[c][v] = timg_f32_to_bf16_rne(f);
        }
    }
    return 0;
}

static int64_t parse_pixel_budget(const jdoc *doc, uint32_t cfg, uint64_t def_min, uint64_t def_max,
                                  uint64_t *out_min, uint64_t *out_max, const char **why)
{
    uint32_t sz_idx = jobj_get(doc, cfg, "size");
    int sz_obj = (sz_idx != JSON_NO_IDX && doc->nodes[sz_idx].type == JT_OBJ);
    if (sz_idx != JSON_NO_IDX && !sz_obj && doc->nodes[sz_idx].type != JT_NULL) {
        return err_why(why, TOKS_IMG_E_FORMAT, "size must be a JSON object");
    }
    uint64_t bounds[2] = { def_min, def_max };
    static const char k_top[2][16] = { "min_pixels", "max_pixels" };
    static const char k_sz[2][16]  = { "shortest_edge", "longest_edge" };
    for (size_t i = 0u; i < 2u; i++) {
        uint32_t idx = jobj_get(doc, cfg, k_top[i]);
        if (idx != JSON_NO_IDX && doc->nodes[idx].type != JT_NULL) {
            if (!jnode_u64_range(doc, idx, 1ull, UINT64_MAX, &bounds[i])) {
                return err_why(why, TOKS_IMG_E_FORMAT, "min_pixels/max_pixels must be positive integers");
            }
        } else if (sz_obj) {
            uint32_t e_idx = jobj_get(doc, sz_idx, k_sz[i]);
            if (e_idx != JSON_NO_IDX && doc->nodes[e_idx].type != JT_NULL &&
                !jnode_u64_range(doc, e_idx, 1ull, UINT64_MAX, &bounds[i])) {
                return err_why(why, TOKS_IMG_E_FORMAT, "size.shortest_edge/longest_edge must be positive integers");
            }
        }
    }
    if (bounds[1] < bounds[0]) { return err_why(why, TOKS_IMG_E_FORMAT, "max_pixels must be >= min_pixels"); }
    *out_min = bounds[0]; *out_max = bounds[1];
    return 0;
}

static int64_t parse_smart_cfg(const jdoc *doc, uint32_t cfg, int is_pad, int is_glm4v,
                               toks_img_ctx *ctx, const char **why)
{
    ctx->family = is_pad ? TOKS_IMG_FAMILY_SMART_RESIZE_PAD : TOKS_IMG_FAMILY_SMART_RESIZE;
    ctx->layout = TOKS_IMG_LAYOUT_PATCH_MERGE2_TCHW;
    int64_t rc;
    if ((rc = parse_resample_and_grid(doc, cfg, is_pad ? 1 : 2, 14u, 2u, ctx, why)) != 0 ||
        (rc = jnode_opt_u32(doc, cfg, "temporal_patch_size", 1u, 65535u, 2u, &ctx->temporal_patch_size, why)) != 0) {
        return rc;
    }
    ctx->smart_temporal_mult = (is_pad || is_glm4v) ? ctx->temporal_patch_size : 1u;
    uint64_t def_min = is_pad ? 25088ull : ((ctx->smart_temporal_mult == 2u) ? 12544ull : 3136ull);
    return parse_pixel_budget(doc, cfg, def_min, is_pad ? 12544000ull : 12845056ull,
                              &ctx->min_pixels, &ctx->max_pixels, why);
}

static int64_t parse_target_patches_cfg(const jdoc *doc, uint32_t cfg, toks_img_ctx *ctx, const char **why)
{
    ctx->family = TOKS_IMG_FAMILY_TARGET_PATCHES; ctx->layout = TOKS_IMG_LAYOUT_CHW;
    ctx->resample = TOKS_IMG_RESAMPLE_TORCH_F32_BICUBIC_AA; ctx->bg_pattern = TOKS_IMG_BG_NONE;
    int64_t rc;
    if ((rc = parse_resample_and_grid(doc, cfg, 0, 16u, 2u, ctx, why)) != 0 ||
        (rc = jnode_opt_u32(doc, cfg, "min_num_patches", 1u, UINT32_MAX, 1024u, &ctx->min_num_patches, why)) != 0 ||
        (rc = jnode_opt_u32(doc, cfg, "max_num_patches", 1u, UINT32_MAX, 13312u, &ctx->max_num_patches, why)) != 0) {
        return rc;
    }
    if (ctx->max_num_patches < ctx->min_num_patches) {
        return err_why(why, TOKS_IMG_E_FORMAT, "max_num_patches must be >= min_num_patches");
    }
    ctx->max_patches = ctx->max_num_patches;
    return 0;
}

static int64_t parse_gemma4_cfg(const jdoc *doc, uint32_t cfg, toks_img_ctx *ctx, const char **why)
{
    ctx->family = TOKS_IMG_FAMILY_FIXED; ctx->layout = TOKS_IMG_LAYOUT_PATCH_HWC_PAD;
    ctx->gemma_aspect_budget = 1u;
    uint32_t max_soft_tokens = 280u;
    int64_t rc;
    if ((rc = parse_resample_and_grid(doc, cfg, 2, 16u, 0u, ctx, why)) != 0 ||
        (rc = jnode_opt_u32(doc, cfg, "pooling_kernel_size", 1u, 65535u, 3u, &ctx->merge_size, why)) != 0 ||
        (rc = jnode_opt_u32(doc, cfg, "max_soft_tokens", 1u, UINT32_MAX, 280u, &max_soft_tokens, why)) != 0) {
        return rc;
    }
    uint64_t m2 = (uint64_t)ctx->merge_size * (uint64_t)ctx->merge_size;
    uint64_t side_mult = (uint64_t)ctx->patch_size * (uint64_t)ctx->merge_size;
    if (m2 > UINT32_MAX || side_mult > UINT32_MAX || (uint64_t)max_soft_tokens > (uint64_t)UINT32_MAX / m2) {
        return err_why(why, TOKS_IMG_E_LIMIT, "max_soft_tokens * pooling_kernel_size^2 overflows limits");
    }
    ctx->max_patches = (uint32_t)((uint64_t)max_soft_tokens * m2);
    uint64_t p2 = (uint64_t)ctx->patch_size * (uint64_t)ctx->patch_size;
    if ((uint64_t)ctx->max_patches > (UINT64_MAX / 3ull) / p2) {
        return err_why(why, TOKS_IMG_E_LIMIT, "max_patches * patch_size^2 * 3 overflows limits");
    }
    return 0;
}

enum fixed_kind { FIXED_UNTYPED, FIXED_VIT, FIXED_CLIP, FIXED_SIGLIP, FIXED_GEMMA3, FIXED_UNKNOWN };

static enum fixed_kind fixed_processor(const jdoc *doc, uint32_t idx)
{
    if (idx == JSON_NO_IDX) { return FIXED_UNTYPED; }
    if (jnode_str_eq(doc, idx, "ViTImageProcessor") || jnode_str_eq(doc, idx, "ViTImageProcessorFast") ||
        jnode_str_eq(doc, idx, "ViTFeatureExtractor")) { return FIXED_VIT; }
    if (jnode_str_eq(doc, idx, "CLIPImageProcessor") || jnode_str_eq(doc, idx, "CLIPImageProcessorFast") ||
        jnode_str_eq(doc, idx, "CLIPFeatureExtractor")) { return FIXED_CLIP; }
    if (jnode_str_eq(doc, idx, "SiglipImageProcessor") || jnode_str_eq(doc, idx, "SiglipImageProcessorFast")) {
        return FIXED_SIGLIP;
    }
    if (jnode_str_eq(doc, idx, "Gemma3ImageProcessor") || jnode_str_eq(doc, idx, "Gemma3ImageProcessorFast")) {
        return FIXED_GEMMA3;
    }
    return FIXED_UNKNOWN;
}

static int64_t fixed_model_type(const char *dir, enum fixed_kind *kind, const char **why);

static int64_t parse_fixed_cfg(const jdoc *doc, uint32_t cfg, enum fixed_kind kind,
                               const char *dir, toks_img_ctx *ctx, const char **why)
{
    ctx->family = TOKS_IMG_FAMILY_FIXED; ctx->layout = TOKS_IMG_LAYOUT_CHW;
    int64_t rc = parse_resample_and_grid(doc, cfg, 2, 14u, 0u, ctx, why);
    if (rc != 0) { return rc; }

    /* A scalar size means square for ViT but shortest edge for CLIP.
     * Even with explicit dimensions their default filters differ. */
    uint32_t sz_idx = jobj_get(doc, cfg, "size");
    uint32_t filter = jobj_get(doc, cfg, "resample");
    int default_filter = filter == JSON_NO_IDX || doc->nodes[filter].type == JT_NULL;
    if (kind == FIXED_UNKNOWN) {
        return err_why(why, TOKS_IMG_E_UNSUPPORTED, "unknown fixed image processor type");
    }
    if (kind == FIXED_UNTYPED && (default_filter || (sz_idx != JSON_NO_IDX && doc->nodes[sz_idx].type == JT_INT))) {
        rc = fixed_model_type(dir, &kind, why);
        if (rc != 0) { return rc; }
    }
    int square = kind == FIXED_VIT || kind == FIXED_GEMMA3;
    if (square && default_filter) {
        ctx->resample = TOKS_IMG_RESAMPLE_TORCH_U8_BILINEAR_AA;
    }
    if (sz_idx != JSON_NO_IDX && doc->nodes[sz_idx].type != JT_NULL) {
        uint8_t st = doc->nodes[sz_idx].type;
        if (st == JT_INT) {
            uint32_t side;
            if (!jnode_u32_range(doc, sz_idx, 1u, (uint32_t)INT32_MAX, &side)) {
                return err_why(why, TOKS_IMG_E_FORMAT, "size must be a positive integer");
            }
            if (square) { ctx->fixed_h = ctx->fixed_w = side; }
            else { ctx->shortest_edge = side; }
        } else if (st == JT_OBJ) {
            uint32_t se_idx = jobj_get(doc, sz_idx, "shortest_edge");
            if (jobj_get(doc, sz_idx, "height") != JSON_NO_IDX || jobj_get(doc, sz_idx, "width") != JSON_NO_IDX) {
                if (!jnode_hw_obj(doc, sz_idx, &ctx->fixed_h, &ctx->fixed_w)) {
                    return err_why(why, TOKS_IMG_E_FORMAT, "size.height/width must be positive integers");
                }
            } else if (se_idx == JSON_NO_IDX) {
                return err_why(why, TOKS_IMG_E_UNSUPPORTED, "unsupported size object");
            } else if (!jnode_u32_range(doc, se_idx, 1u, (uint32_t)INT32_MAX, &ctx->shortest_edge)) {
                return err_why(why, TOKS_IMG_E_FORMAT, "size.shortest_edge must be a positive integer");
            }
        } else { return err_why(why, TOKS_IMG_E_FORMAT, "size must be an integer or JSON object"); }
    } else if (kind == FIXED_CLIP) {
        ctx->shortest_edge = 224u;
    } else if (kind != FIXED_UNTYPED) {
        ctx->fixed_h = ctx->fixed_w = kind == FIXED_GEMMA3 ? 896u : 224u;
    } else { return err_why(why, TOKS_IMG_E_UNSUPPORTED, "fixed image processor config missing size"); }

    uint32_t crop_default = kind == FIXED_CLIP ? 1u : 0u;
    if ((rc = jnode_opt_bool(doc, cfg, "do_center_crop", crop_default, &ctx->do_center_crop, why)) != 0) { return rc; }
    if (kind == FIXED_CLIP && ctx->do_center_crop) { ctx->crop_h = ctx->crop_w = 224u; }
    uint32_t crop_idx = jobj_get(doc, cfg, "crop_size");
    if (crop_idx != JSON_NO_IDX && doc->nodes[crop_idx].type != JT_NULL) {
        uint8_t ct = doc->nodes[crop_idx].type;
        if (ct == JT_INT && jnode_u32_range(doc, crop_idx, 1u, (uint32_t)INT32_MAX, &ctx->crop_h)) {
            ctx->crop_w = ctx->crop_h;
        } else if (ct == JT_OBJ && jnode_hw_obj(doc, crop_idx, &ctx->crop_h, &ctx->crop_w)) {
            /* parsed {height, width} */
        } else { return err_why(why, TOKS_IMG_E_FORMAT, "invalid crop_size"); }
    }
    return 0;
}

static int64_t dispatch_image_cfg(const jdoc *doc, uint32_t cfg, const char *dir, toks_img_ctx *ctx, const char **why)
{
    uint32_t ipt_idx = JSON_NO_IDX, fet_idx = JSON_NO_IDX;
    int64_t rc;
    if ((rc = jnode_opt_str(doc, cfg, "image_processor_type", &ipt_idx, why)) != 0) { return rc; }
    if (ipt_idx == JSON_NO_IDX &&
        (rc = jnode_opt_str(doc, cfg, "feature_extractor_type", &fet_idx, why)) != 0) { return rc; }
    int has_ipt = (ipt_idx != JSON_NO_IDX);
    uint32_t io = has_ipt ? doc->nodes[ipt_idx].str_off : 0u, il = has_ipt ? doc->nodes[ipt_idx].str_len : 0u;
    uint32_t type_idx = has_ipt ? ipt_idx : fet_idx;

    int is_pad = jnode_str_eq(doc, jobj_get(doc, cfg, "resize_mode"), "pad");
    int has_ps = (jobj_get(doc, cfg, "patch_size") != JSON_NO_IDX);
    int has_ms = (jobj_get(doc, cfg, "merge_size") != JSON_NO_IDX);
    uint32_t sz_idx = jobj_get(doc, cfg, "size");

    ctx->merge_size = ctx->temporal_patch_size = 1u;
    ctx->bg_pattern = TOKS_IMG_BG_WHITE; ctx->bg_stage = TOKS_IMG_BG_BEFORE_RESIZE;

    int is_smart = has_ipt && (
        jstr_eq(doc, io, il, "Qwen2VLImageProcessor") || jstr_eq(doc, io, il, "Qwen2VLImageProcessorFast") ||
        jstr_eq(doc, io, il, "Glm4vImageProcessor")   || jstr_eq(doc, io, il, "Glm4vImageProcessorFast"));
    int has_px = (jobj_get(doc, cfg, "min_pixels") != JSON_NO_IDX) ||
                 (jobj_get(doc, cfg, "max_pixels") != JSON_NO_IDX) ||
                 (sz_idx != JSON_NO_IDX && doc->nodes[sz_idx].type == JT_OBJ &&
                  (jobj_get(doc, sz_idx, "shortest_edge") != JSON_NO_IDX ||
                   jobj_get(doc, sz_idx, "longest_edge") != JSON_NO_IDX));
    enum fixed_kind kind = fixed_processor(doc, type_idx);

    if ((has_ipt && jstr_eq(doc, io, il, "Glm5NextImageProcessor")) || (is_pad && (has_ps || has_ms))) {
        rc = parse_smart_cfg(doc, cfg, 1, 0, ctx, why);
    } else if (is_smart || (has_ps && has_ms && has_px && !is_pad)) {
        rc = parse_smart_cfg(doc, cfg, 0, has_ipt && jstr_starts_with(doc, io, il, "Glm4v"), ctx, why);
    } else if ((has_ipt && jstr_contains(doc, io, il, "Nemotron")) ||
               (jobj_get(doc, cfg, "min_num_patches") != JSON_NO_IDX &&
                jobj_get(doc, cfg, "max_num_patches") != JSON_NO_IDX)) {
        rc = parse_target_patches_cfg(doc, cfg, ctx, why);
    } else if ((has_ipt && (jstr_eq(doc, io, il, "Gemma4ImageProcessor") ||
                            jstr_eq(doc, io, il, "Gemma4ImageProcessorFast"))) ||
               (jobj_get(doc, cfg, "max_soft_tokens") != JSON_NO_IDX &&
                jobj_get(doc, cfg, "pooling_kernel_size") != JSON_NO_IDX)) {
        rc = parse_gemma4_cfg(doc, cfg, ctx, why);
    } else if (kind != FIXED_UNTYPED || (sz_idx != JSON_NO_IDX && doc->nodes[sz_idx].type != JT_NULL)) {
        rc = parse_fixed_cfg(doc, cfg, kind, dir, ctx, why);
    } else {
        return err_why(why, TOKS_IMG_E_UNSUPPORTED, "unsupported image processor config");
    }
    if (rc != 0) { return rc; }
    return parse_torch_norm_and_lut(doc, cfg, ctx, ctx->gemma_aspect_budget ? 0u : 1u, why);
}

static void init_simd_norm(toks_img_ctx *ctx)
{
    _Static_assert(sizeof(float) == sizeof(uint32_t), "IEEE-754 binary32 required");
    ctx->simd_norm_mode = TIMG_SIMD_NORM_NONE;
    for (uint32_t c = 0u; c < 3u; c++) { ctx->simd_m[c] = ctx->simd_s[c] = 0.0f; }

    uint32_t cand = TIMG_SIMD_NORM_NONE;
    float m[3] = { 0.0f, 0.0f, 0.0f }, s[3] = { 0.0f, 0.0f, 0.0f };
    if (ctx->norm_mode == TIMG_NORM_TORCH && ctx->do_normalize != 0u) {
        cand = TIMG_SIMD_NORM_TORCH_DIV;
        float inv_rf = (ctx->do_rescale != 0u) ? (float)(1.0 / ctx->rescale_factor) : 1.0f;
        for (uint32_t c = 0u; c < 3u; c++) {
            m[c] = (ctx->do_rescale != 0u) ? ((float)ctx->mean_d[c] * inv_rf) : (float)ctx->mean_d[c];
            s[c] = (ctx->do_rescale != 0u) ? ((float)ctx->std_d[c] * inv_rf)  : (float)ctx->std_d[c];
        }
    } else if (ctx->norm_mode == TIMG_NORM_TORCH) {
        cand = TIMG_SIMD_NORM_MUL;
        s[0] = s[1] = s[2] = (ctx->do_rescale != 0u) ? (float)ctx->rescale_factor : 1.0f;
    } else if (ctx->norm_mode == TIMG_NORM_DIV255) {
        cand = TIMG_SIMD_NORM_DIV255_SUB_MUL;
        for (uint32_t c = 0u; c < 3u; c++) { m[c] = (float)ctx->mean_d[c]; s[c] = (float)(1.0 / ctx->std_d[c]); }
    } else { return; }

    /* Exhaustively verify all 3 * 256 IEEE-754 float32 bit patterns against norm_f32. */
    for (uint32_t c = 0u; c < 3u; c++) {
        if (!isfinite(m[c]) || !isfinite(s[c]) || (cand == TIMG_SIMD_NORM_TORCH_DIV && !(s[c] > 0.0f))) { return; }
        for (uint32_t v = 0u; v < 256u; v++) {
            float got = (cand == TIMG_SIMD_NORM_TORCH_DIV) ? (((float)v - m[c]) / s[c])
                      : (cand == TIMG_SIMD_NORM_MUL)       ? ((float)v * s[c])
                                                           : ((((float)v / 255.0f) - m[c]) * s[c]);
            uint32_t gb = 0u, rb = 0u;
            memcpy(&gb, &got, sizeof gb); memcpy(&rb, &ctx->norm_f32[c][v], sizeof rb);
            if (gb != rb) { return; }
        }
    }
    ctx->simd_norm_mode = cand;
    for (uint32_t c = 0u; c < 3u; c++) { ctx->simd_m[c] = m[c]; ctx->simd_s[c] = s[c]; }
#if defined(TIMG_ARCH_ARM64)
    /* TORCH_DIV -> TORCH_RCP: a vector divide costs several multiplies. Replace (v - m) / s by a reciprocal
     * multiply plus one fused correction step, but only if it reproduces the divide's bits for every one of
     * the 3 * 256 inputs (the same exhaustive proof as above; NEON's vfms / vfma are the correctly rounded fmaf
     * here). arm64 only: on x86-64 (Threadripper 9970X, Zen 5, AVX2) the divide is not the limit (the loop already
     * retires 5 instructions per cycle), and the 23% more instructions made normalize 8-17% slower. */
    for (uint32_t c = 0u; c < 3u; c++) { ctx->simd_r[c] = 0.0f; }
    ctx->simd_norm_rcp_mode = TIMG_SIMD_NORM_NONE;
    /* It pays only on some cores, and pix.c tells them apart by reading MIDR_EL1, which Linux lets user space
     * read (emulated) when it sets HWCAP_CPUID. Elsewhere (macOS, Windows, older kernels) keep the divide. */
#  if defined(__linux__)
#    ifndef HWCAP_CPUID
#      define HWCAP_CPUID (1ul << 11)
#    endif
    if ((getauxval(AT_HWCAP) & HWCAP_CPUID) == 0ul) { return; }
#  else
    return;
#  endif
    if (cand == TIMG_SIMD_NORM_TORCH_DIV) {
        float r[3];
        for (uint32_t c = 0u; c < 3u; c++) {
            r[c] = 1.0f / s[c];
            if (!isfinite(r[c])) { return; }
            for (uint32_t v = 0u; v < 256u; v++) {
                float x = (float)v - m[c];
                float q = x * r[c];
                float e = fmaf(-q, s[c], x);
                float got = fmaf(e, r[c], q);
                uint32_t gb = 0u, rb = 0u;
                memcpy(&gb, &got, sizeof gb); memcpy(&rb, &ctx->norm_f32[c][v], sizeof rb);
                if (gb != rb) { return; }
            }
        }
        ctx->simd_norm_rcp_mode = TIMG_SIMD_NORM_TORCH_RCP;
        for (uint32_t c = 0u; c < 3u; c++) { ctx->simd_r[c] = r[c]; }
    }
    /* DIV255_SUB_MUL -> DIV255_RCP_SUB_MUL: the same trick for the v / 255 step, same exhaustive proof. */
    if (cand == TIMG_SIMD_NORM_DIV255_SUB_MUL) {
        const float r255 = 1.0f / 255.0f;
        for (uint32_t c = 0u; c < 3u; c++) {
            for (uint32_t v = 0u; v < 256u; v++) {
                float q = (float)v * r255;
                float e = fmaf(-q, 255.0f, (float)v);
                float d = fmaf(e, r255, q);
                float got = (d - m[c]) * s[c];
                uint32_t gb = 0u, rb = 0u;
                memcpy(&gb, &got, sizeof gb); memcpy(&rb, &ctx->norm_f32[c][v], sizeof rb);
                if (gb != rb) { return; }
            }
        }
        ctx->simd_norm_rcp_mode = TIMG_SIMD_NORM_DIV255_RCP_SUB_MUL;
    }
#endif
}

static int64_t load_config(toks_img_ctx **out, const void *data, uint64_t len,
                           const toks_img_load_opts *opts, const char *dir)
{
    int64_t rc = check_load_opts(out, opts);
    if (rc != 0)                         { return rc; }
    if (data == NULL)                    { return fail_diag(opts, TOKS_IMG_E_ARG, "config data pointer is NULL"); }
    if (len == 0u)                       { return fail_diag(opts, TOKS_IMG_E_FORMAT, "empty config JSON"); }
    if (len > TOKS_IMG_MAX_CONFIG_BYTES) {
        return fail_diag(opts, TOKS_IMG_E_LIMIT, "config exceeds TOKS_IMG_MAX_CONFIG_BYTES");
    }

    jdoc doc;
    if ((rc = json_parse((const uint8_t *)data, len, &doc)) != 0) {
        jdoc_free(&doc);
        return fail_diag(opts, rc, (rc == TOKS_IMG_E_NOMEM) ? "out of memory parsing JSON" : "malformed config JSON");
    }
    if (doc.root == JSON_NO_IDX || doc.nodes[doc.root].type != JT_OBJ) {
        jdoc_free(&doc);
        return fail_diag(opts, TOKS_IMG_E_FORMAT, "config root must be a JSON object");
    }

    uint32_t ip = jobj_get(&doc, doc.root, "image_processor");
    uint32_t mcfg = jobj_get(&doc, doc.root, "media_proc_cfg");
    if (mcfg == JSON_NO_IDX && ip != JSON_NO_IDX && doc.nodes[ip].type == JT_OBJ) {
        mcfg = jobj_get(&doc, ip, "media_proc_cfg");
    }

    toks_img_ctx *ctx = (toks_img_ctx *)calloc(1u, sizeof(toks_img_ctx));
    if (ctx == NULL) { jdoc_free(&doc); return fail_diag(opts, TOKS_IMG_E_NOMEM, "failed to allocate toks_img_ctx"); }

    const char *why = "invalid config";
    uint32_t cfg_obj = (ip != JSON_NO_IDX && doc.nodes[ip].type == JT_OBJ) ? ip : doc.root;
    rc = (mcfg != JSON_NO_IDX) ? parse_navit_cfg(&doc, mcfg, ctx, &why)
                               : dispatch_image_cfg(&doc, cfg_obj, dir, ctx, &why);
    jdoc_free(&doc);
    if (rc != 0) { free(ctx); return fail_diag(opts, rc, why); }

    init_simd_norm(ctx);
    ctx->cpu_features = timg_cpu_features();
    rc = resolve_tier((opts != NULL) ? opts->tier : TOKS_IMG_TIER_AUTO, ctx->cpu_features, &why);
    if (rc < 0) { free(ctx); return fail_diag(opts, rc, why); }
    ctx->tier = (uint32_t)rc;
#if defined(TIMG_ARCH_X86_64)
    if (ctx->tier == TOKS_IMG_TIER_AVX2 && ctx->resample == TOKS_IMG_RESAMPLE_TORCH_F32_BICUBIC_AA) {
        uint32_t regs[4];
        cpuid2(1u, 0u, regs);
        ctx->use_avx2_fma = (regs[2] >> 12) & 1u;
    }
#endif

    ctx->codecs = TOKS_IMG_CODEC_PNG | TOKS_IMG_CODEC_GIF | TOKS_IMG_CODEC_JPEG;
    timg_webp_bind(&ctx->webp); if (ctx->webp.ready) { ctx->codecs |= TOKS_IMG_CODEC_WEBP; }

#if defined(TIMG_JPEG_NATIVE)
    ctx->jpeg_ops = timg_jpeg_select_ops(ctx);
#endif
    *out = ctx;
    if (opts != NULL) { timg_set_diag(opts->diag, 0, NULL); }
    return 0;
}

/* ---- filesystem loader & public metadata ------------------------------------------------------------- */

TOKS_IMG_API int64_t toks_img_load_mem(toks_img_ctx **out, const void *data, uint64_t len,
                                       const toks_img_load_opts *opts)
{
    return load_config(out, data, len, opts, NULL);
}

static char *join_path(const char *dir, const char *leaf, char sep)
{
    size_t dl = strlen(dir), ll = strlen(leaf);
    size_t add = (dl > 0u && dir[dl - 1u] != '/' && dir[dl - 1u] != '\\') ? 1u : 0u;
    if (dl > SIZE_MAX - ll - add - 1u) { return NULL; }
    char *p = (char *)malloc(dl + add + ll + 1u);
    if (p == NULL) { return NULL; }
    memcpy(p, dir, dl);
    if (add != 0u) { p[dl] = sep; }
    memcpy(p + dl + add, leaf, ll + 1u);
    return p;
}

/* Returns 0 on read, 1 if directory (when allow_dir != 0), or negative TOKS_IMG_E_*. */
static int64_t read_file_or_dir(const char *path, int allow_dir, uint8_t **out_buf, uint64_t *out_len)
{
#if defined(_WIN32)
    DWORD attr = GetFileAttributesA(path);
    if (attr == INVALID_FILE_ATTRIBUTES) { return TOKS_IMG_E_OPEN; }
    if ((attr & FILE_ATTRIBUTE_DIRECTORY) != 0u) { return allow_dir ? 1 : TOKS_IMG_E_OPEN; }
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) { return TOKS_IMG_E_OPEN; }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(h, &sz) || sz.QuadPart < 0) { CloseHandle(h); return TOKS_IMG_E_OPEN; }
    uint64_t n = (uint64_t)sz.QuadPart;
    if (n > TOKS_IMG_MAX_CONFIG_BYTES) { CloseHandle(h); return TOKS_IMG_E_LIMIT; }
    if (n == 0u) { CloseHandle(h); *out_buf = NULL; *out_len = 0u; return 0; }
    uint8_t *buf = (uint8_t *)malloc((size_t)n);
    if (buf == NULL) { CloseHandle(h); return TOKS_IMG_E_NOMEM; }
    for (uint64_t off = 0u; off < n; ) {
        DWORD want = (n - off > 0x40000000ull) ? 0x40000000u : (DWORD)(n - off), got = 0u;
        if (!ReadFile(h, buf + off, want, &got, NULL) || got == 0u) {
            free(buf); CloseHandle(h); return TOKS_IMG_E_OPEN;
        }
        off += (uint64_t)got;
    }
    CloseHandle(h);
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) { return TOKS_IMG_E_OPEN; }
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return TOKS_IMG_E_OPEN; }
    if (S_ISDIR(st.st_mode)) { close(fd); return allow_dir ? 1 : TOKS_IMG_E_OPEN; }
    if (!S_ISREG(st.st_mode) || st.st_size < 0) { close(fd); return TOKS_IMG_E_OPEN; }
    uint64_t n = (uint64_t)st.st_size;
    if (n > TOKS_IMG_MAX_CONFIG_BYTES) { close(fd); return TOKS_IMG_E_LIMIT; }
    if (n == 0u) { close(fd); *out_buf = NULL; *out_len = 0u; return 0; }
    uint8_t *buf = (uint8_t *)malloc((size_t)n);
    if (buf == NULL) { close(fd); return TOKS_IMG_E_NOMEM; }
    for (uint64_t off = 0u; off < n; ) {
        ssize_t r = read(fd, buf + off, (size_t)(n - off));
        if (r < 0)  { if (errno == EINTR) { continue; } free(buf); close(fd); return TOKS_IMG_E_OPEN; }
        if (r == 0) { free(buf); close(fd); return TOKS_IMG_E_OPEN; }
        off += (uint64_t)r;
    }
    close(fd);
#endif
    *out_buf = buf; *out_len = n;
    return 0;
}

/* Only a directory load may consult checkpoint metadata. Do not infer a
 * processor from the file name, crop flags, image size or normalization. */
static int64_t fixed_model_type(const char *dir, enum fixed_kind *kind, const char **why)
{
    if (dir == NULL) {
        return err_why(why, TOKS_IMG_E_UNSUPPORTED,
                       "ambiguous resize: supply image_processor_type or feature_extractor_type, or load a model directory");
    }
    char *path = join_path(dir, "config.json", TIMG_PATH_SEP);
    if (path == NULL) { return err_why(why, TOKS_IMG_E_NOMEM, "cannot allocate config.json path"); }
    uint8_t *buf = NULL; uint64_t len = 0u;
    int64_t rc = read_file_or_dir(path, 0, &buf, &len);
    free(path);
    if (rc != 0) {
        return err_why(why, rc == TOKS_IMG_E_OPEN ? TOKS_IMG_E_UNSUPPORTED : rc,
                       "ambiguous resize: cannot read model_type from config.json");
    }
    if (len == 0u) { return err_why(why, TOKS_IMG_E_FORMAT, "empty config.json"); }
    jdoc model;
    rc = json_parse(buf, len, &model);
    free(buf);
    if (rc != 0 || model.root == JSON_NO_IDX || model.nodes[model.root].type != JT_OBJ) {
        jdoc_free(&model);
        return err_why(why, rc != 0 ? rc : TOKS_IMG_E_FORMAT, "invalid config.json");
    }
    uint32_t idx = jobj_get(&model, model.root, "model_type");
    if (idx != JSON_NO_IDX && model.nodes[idx].type != JT_STR) {
        rc = err_why(why, TOKS_IMG_E_FORMAT, "invalid config.json model_type");
    } else if (jnode_str_eq(&model, idx, "vit")) {
        *kind = FIXED_VIT;
    } else if (jnode_str_eq(&model, idx, "clip")) {
        *kind = FIXED_CLIP;
    } else if (jnode_str_eq(&model, idx, "siglip")) {
        *kind = FIXED_SIGLIP;
    } else if (jnode_str_eq(&model, idx, "gemma3")) {
        *kind = FIXED_GEMMA3;
    } else {
        rc = err_why(why, TOKS_IMG_E_UNSUPPORTED, "ambiguous resize: missing or unsupported config.json model_type");
    }
    jdoc_free(&model);
    return rc;
}

TOKS_IMG_API int64_t toks_img_load(toks_img_ctx **out, const char *path, const toks_img_load_opts *opts)
{
    int64_t rc = check_load_opts(out, opts);
    if (rc != 0)      { return rc; }
    if (path == NULL) { return fail_diag(opts, TOKS_IMG_E_ARG, "config path is NULL"); }

    uint8_t *buf = NULL; uint64_t len = 0u;
    const char *why = "could not open or read config file";
    rc = read_file_or_dir(path, 1, &buf, &len);
    const char *dir = rc == 1 ? path : NULL;
    if (dir != NULL) {
        static const char names[2][32] = { "preprocessor_config.json", "processor_config.json" };
        rc = TOKS_IMG_E_OPEN;
        for (size_t i = 0u; i < 2u; i++) {
            char *p = join_path(path, names[i], TIMG_PATH_SEP);
            if (p == NULL) { return fail_diag(opts, TOKS_IMG_E_NOMEM, "out of memory joining config path"); }
            rc = read_file_or_dir(p, 0, &buf, &len);
            free(p);
            if (rc != TOKS_IMG_E_OPEN) { break; }
        }
        if (rc == TOKS_IMG_E_OPEN) { why = "directory missing preprocessor_config.json or processor_config.json"; }
    }
    if (rc != 0) {
        if (rc == TOKS_IMG_E_LIMIT)      { why = "config file exceeds TOKS_IMG_MAX_CONFIG_BYTES"; }
        else if (rc == TOKS_IMG_E_NOMEM) { why = "out of memory reading config file"; }
        return fail_diag(opts, rc, why);
    }

    rc = len == 0u ? fail_diag(opts, TOKS_IMG_E_FORMAT, "empty config JSON") : load_config(out, buf, len, opts, dir);
    free(buf);
    return rc;
}

TOKS_IMG_API void toks_img_unload(toks_img_ctx *ctx)
{
    if (ctx != NULL) {
        timg_webp_unbind(&ctx->webp);
        free(ctx);
    }
}

TOKS_IMG_API int64_t toks_img_get_info(const toks_img_ctx *ctx, toks_img_info *out)
{
    if (ctx == NULL || out == NULL || out->size != (uint32_t)sizeof(toks_img_info)) { return TOKS_IMG_E_ARG; }
    memset(out, 0, sizeof *out);
    out->size = (uint32_t)sizeof(toks_img_info);
    out->abi_major = TOKS_IMG_ABI_MAJOR; out->abi_minor = TOKS_IMG_ABI_MINOR;
    out->family = ctx->family; out->layout = ctx->layout; out->resample = ctx->resample;
    out->tier = ctx->tier; out->codecs = ctx->codecs;
    out->patch_size = ctx->patch_size; out->merge_size = ctx->merge_size;
    out->temporal_patch_size = ctx->temporal_patch_size;
    out->max_patches = ctx->max_patches; out->max_side = ctx->max_side; out->fixed_tokens = ctx->fixed_tokens;
    out->bg_pattern = ctx->bg_pattern; out->bg_stage = ctx->bg_stage;
    out->bg_square = ctx->bg_square; out->bg_top_left = ctx->bg_top_left;
    out->bg_white = ctx->bg_white; out->bg_gray = ctx->bg_gray;
    out->cpu_features = ctx->cpu_features;
    for (uint32_t c = 0u; c < 3u; c++) { out->image_mean[c] = ctx->mean_f[c]; out->image_std[c] = ctx->std_f[c]; }
    return 0;
}
