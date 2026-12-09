/* SPDX-License-Identifier: Apache-2.0 */
/* value.c: the arena, and python 3's semantics for the values a template sees: str() / repr() (float repr is the
 * shortest round-trip, python's format rules), json.dumps (transformers' tojson: ensure_ascii, indent, separators,
 * sort_keys), json.loads of the request, ==, ordering, truthiness, str.isspace / str.isprintable. */
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include "chat.h"
#include "utab.h"

/* ---- arena ---- */
void (*ar_oom)(void *ctx);
void *ar_oom_ctx;

#define AR_HDR ((sizeof(ar_blk) + 15u) & ~(size_t)15u)

/* the blocks of finished renders, kept per thread (up to AR_KEEP bytes) and handed to the next render: a steady
 * stream of requests mallocs nothing for its arena. Freed at thread exit. */
#define AR_KEEP (4u << 20)
#if !defined(_WIN32)
#include <pthread.h>
static _Thread_local ar_blk *ar_cache;
static _Thread_local size_t ar_cached;
static pthread_key_t ar_key;
static pthread_once_t ar_once = PTHREAD_ONCE_INIT;
static void ar_cache_drop(void *unused)
{
    (void)unused;
    for (ar_blk *b = ar_cache, *nx; b; b = nx) { nx = b->next; free(b); }
    ar_cache = NULL;
    ar_cached = 0;
}
static void ar_key_init(void) { (void)pthread_key_create(&ar_key, ar_cache_drop); }
static ar_blk *ar_take(size_t cap)               /* a cached block of at least cap bytes, else NULL */
{
    for (ar_blk **pp = &ar_cache; *pp; pp = &(*pp)->next) {
        ar_blk *b = *pp;
        if (b->cap < cap) continue;
        *pp = b->next;
        ar_cached -= b->cap;
        return b;
    }
    return NULL;
}
static int ar_give(ar_blk *b)                    /* 1 when the cache kept b */
{
    if (ar_cached + b->cap > AR_KEEP) return 0;
    if (!ar_cache) {
        (void)pthread_once(&ar_once, ar_key_init);
        (void)pthread_setspecific(ar_key, &ar_cache);  /* any non-NULL value: the destructor then runs */
    }
    b->next = ar_cache;
    ar_cache = b;
    ar_cached += b->cap;
    return 1;
}
#else
static ar_blk *ar_take(size_t cap) { (void)cap; return NULL; }
static int ar_give(ar_blk *b) { (void)b; return 0; }
#endif

void *ar_alloc(arena *a, size_t n)
{
    n = (n + 15u) & ~(size_t)15u;
    ar_blk *b = a->head;
    if (!b || b->cap - b->used < n) {
        size_t cap = n > 65536u ? n : 65536u;
        if (a->total > cap * 4) cap = a->total / 4 > n ? a->total / 4 : n;   /* grow geometrically */
        b = ar_take(cap);
        if (!b) {
            b = malloc(AR_HDR + cap);
            if (!b) { if (ar_oom) ar_oom(ar_oom_ctx); abort(); }
            b->cap = cap;
        }
        b->used = 0;
        b->next = a->head;
        a->head = b;
        a->total += b->cap;
    }
    void *p = (uint8_t *)b + AR_HDR + b->used;
    b->used += n;
    return p;
}
void *ar_zalloc(arena *a, size_t n) { void *p = ar_alloc(a, n); memset(p, 0, n); return p; }
void ar_free(arena *a)
{
    for (ar_blk *b = a->head, *nx; b; b = nx) { nx = b->next; if (!ar_give(b)) free(b); }
    a->head = NULL;
    a->total = 0;
}

/* ---- strings ---- */
val v_str(const uint8_t *s, uint64_t n)
{
    val v = v_undef();
    v.t = VT_STR;
    v.u.s = s;
    v.n = (uint32_t)n;
    uint8_t acc = 0;
    for (uint64_t i = 0; i < n; i++) acc |= s[i];
    v.ascii = acc < 0x80;
    return v;
}

uint32_t u8_dec(const uint8_t *p, size_t n, size_t *len)
{
    uint8_t c = p[0];
    if (c < 0x80 || n < 2) { *len = 1; return c; }
    if ((c & 0xE0) == 0xC0) { *len = 2; return ((uint32_t)(c & 0x1F) << 6) | (p[1] & 0x3Fu); }
    if ((c & 0xF0) == 0xE0 && n >= 3) { *len = 3; return ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(p[1] & 0x3F) << 6) | (p[2] & 0x3Fu); }
    if ((c & 0xF8) == 0xF0 && n >= 4) {
        *len = 4;
        return ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(p[1] & 0x3F) << 12) | ((uint32_t)(p[2] & 0x3F) << 6) | (p[3] & 0x3Fu);
    }
    *len = 1;
    return c;
}
size_t u8_enc(uint32_t c, uint8_t *o)
{
    if (c < 0x80) { o[0] = (uint8_t)c; return 1; }
    if (c < 0x800) { o[0] = (uint8_t)(0xC0 | (c >> 6)); o[1] = (uint8_t)(0x80 | (c & 0x3F)); return 2; }
    if (c < 0x10000) { o[0] = (uint8_t)(0xE0 | (c >> 12)); o[1] = (uint8_t)(0x80 | ((c >> 6) & 0x3F)); o[2] = (uint8_t)(0x80 | (c & 0x3F)); return 3; }
    o[0] = (uint8_t)(0xF0 | (c >> 18)); o[1] = (uint8_t)(0x80 | ((c >> 12) & 0x3F));
    o[2] = (uint8_t)(0x80 | ((c >> 6) & 0x3F)); o[3] = (uint8_t)(0x80 | (c & 0x3F));
    return 4;
}
uint64_t s_cplen(const val *s)
{
    if (s->ascii) return s->n;
    uint64_t k = 0;
    for (uint32_t i = 0; i < s->n; i++) k += (s->u.s[i] & 0xC0) != 0x80;
    return k;
}

/* python str.isspace(): unicode White_Space-ish per python (bidirectional WS/B/S or category Zs), 3.10 .. 3.14 */
int u_isspace(uint32_t c)
{
    if (c < 0x80) return c == ' ' || (c >= 9 && c <= 13) || (c >= 0x1C && c <= 0x1F);
    return (u_flags(c) & UF_SPACE) != 0;
}

int u_isprintable(uint32_t c)
{
    if (c < 0x80) return c >= 0x20 && c < 0x7F;
    return (u_flags(c) & UF_PRINTABLE) != 0;
}

/* ---- output ---- */
void ob_put(rstate *r, outbuf *o, const void *p, size_t n)
{
    if (o->n + n > o->cap) {
        size_t nc = o->cap ? o->cap : 256;
        while (nc < o->n + n) nc *= 2;
        uint8_t *np;
        if (o->ar == 1) {
            np = ar_alloc(&r->ar, nc);
            if (o->n) memcpy(np, o->p, o->n);
        } else if (o->ar == 2) {                                /* the caller's buffer, outgrown: to the heap */
            np = malloc(nc);
            if (!np) r_fail(r, TOKS_E_NOMEM, 0, "out of memory");
            if (o->n) memcpy(np, o->p, o->n);
            o->ar = 0;
        } else {
            np = realloc(o->p, nc);
            if (!np) r_fail(r, TOKS_E_NOMEM, 0, "out of memory");
        }
        o->p = np;
        o->cap = nc;
    }
    if (n) memcpy(o->p + o->n, p, n);
    o->n += n;
}
val ob_take(rstate *r, outbuf *o)
{
    if (o->ar == 1) {                                           /* already in the arena: hand it over */
        val v = o->p ? v_str(o->p, o->n) : v_str((const uint8_t *)"", 0);
        o->p = NULL;
        o->n = o->cap = 0;
        return v;
    }
    uint8_t *s = ar_alloc(&r->ar, o->n + 1);
    if (o->n) memcpy(s, o->p, o->n);
    return v_str(s, o->n);
}
static void ob_puts(rstate *r, outbuf *o, const char *s) { ob_put(r, o, s, strlen(s)); }

/* ---- containers ---- */
vlist *l_new(rstate *r, uint32_t cap)
{
    vlist *l = ar_alloc(&r->ar, sizeof *l);
    l->n = 0;
    l->cap = cap ? cap : 4;
    l->v = ar_alloc(&r->ar, l->cap * sizeof(val));
    return l;
}
void l_push(rstate *r, vlist *l, val v)
{
    if (l->n == l->cap) {
        uint32_t nc = l->cap * 2;
        val *nv = ar_alloc(&r->ar, nc * sizeof(val));
        memcpy(nv, l->v, l->n * sizeof(val));
        l->v = nv;
        l->cap = nc;
    }
    l->v[l->n++] = v;
}
vdict *d_new(rstate *r, uint32_t cap)
{
    vdict *d = ar_alloc(&r->ar, sizeof *d);
    d->n = 0;
    d->cap = cap ? cap : 4;
    d->k = ar_alloc(&r->ar, d->cap * sizeof(val));
    d->v = ar_alloc(&r->ar, d->cap * sizeof(val));
    return d;
}
val *d_gets(const vdict *d, const char *k, size_t n)
{
    for (uint32_t i = 0; i < d->n; i++)
        if (d->k[i].t == VT_STR && d->k[i].n == n && (n == 0 || (d->k[i].u.s[0] == (uint8_t)k[0]
            && memcmp(d->k[i].u.s + 1, k + 1, n - 1) == 0))) return &d->v[i];
    return NULL;
}
val *d_get(const vdict *d, const val *k)
{
    if (k->t == VT_STR) return d_gets(d, (const char *)k->u.s, k->n);
    for (uint32_t i = 0; i < d->n; i++) if (py_eq(&d->k[i], k)) return &d->v[i];
    return NULL;
}
void d_set(rstate *r, vdict *d, val k, val v)
{
    val *e = d_get(d, &k);
    if (e) { *e = v; return; }
    if (d->n == d->cap) {
        uint32_t nc = d->cap * 2;
        val *nk = ar_alloc(&r->ar, nc * sizeof(val)), *nv = ar_alloc(&r->ar, nc * sizeof(val));
        memcpy(nk, d->k, d->n * sizeof(val));
        memcpy(nv, d->v, d->n * sizeof(val));
        d->k = nk; d->v = nv; d->cap = nc;
    }
    d->k[d->n] = k;
    d->v[d->n++] = v;
}

/* ---- truth, equality, ordering ---- */
int py_truth(const val *v)
{
    switch (v->t) {
    case VT_UNDEF: case VT_NONE: return 0;
    case VT_BOOL: case VT_INT: return v->u.i != 0;
    case VT_FLOAT: return v->u.f != 0.0;
    case VT_STR: return v->n != 0;
    case VT_LIST: case VT_TUPLE: return v->u.l->n != 0;
    case VT_DICT: case VT_VIEW: return v->u.d->n != 0;
    case VT_RANGE: return range_len(v->u.rg) != 0;
    default: return 1;                                          /* iterators, big ints, functions, ... */
    }
}

int64_t range_len(const vrange *g)
{
    if (g->step > 0) return g->start < g->stop ? (g->stop - g->start - 1) / g->step + 1 : 0;
    return g->start > g->stop ? (g->start - g->stop - 1) / -g->step + 1 : 0;
}

static int is_num(const val *v) { return v->t == VT_BOOL || v->t == VT_INT || v->t == VT_FLOAT; }
static double as_f(const val *v) { return v->t == VT_FLOAT ? v->u.f : (double)v->u.i; }

static int big_vs_float(const val *big, double f);

int py_eq(const val *a, const val *b)
{
    if (is_num(a) && is_num(b)) {
        if (a->t != VT_FLOAT && b->t != VT_FLOAT) return a->u.i == b->u.i;
        return as_f(a) == as_f(b);
    }
    if ((a->t == VT_BIGINT && b->t == VT_FLOAT) || (a->t == VT_FLOAT && b->t == VT_BIGINT))
        return big_vs_float(a->t == VT_BIGINT ? a : b, a->t == VT_FLOAT ? a->u.f : b->u.f) == 0;
    if (a->t != b->t) return 0;
    switch (a->t) {
    case VT_UNDEF: case VT_NONE: return 1;
    case VT_STR: return a->n == b->n && memcmp(a->u.s, b->u.s, a->n) == 0;
    case VT_LIST: case VT_TUPLE:
        if (a->u.l->n != b->u.l->n) return 0;
        for (uint32_t i = 0; i < a->u.l->n; i++) if (!py_eq(&a->u.l->v[i], &b->u.l->v[i])) return 0;
        return 1;
    case VT_DICT:
        if (a->u.d->n != b->u.d->n) return 0;
        for (uint32_t i = 0; i < a->u.d->n; i++) {
            val *o = d_get(b->u.d, &a->u.d->k[i]);
            if (!o || !py_eq(&a->u.d->v[i], o)) return 0;
        }
        return 1;
    case VT_NS: return a->u.d == b->u.d;
    case VT_MACRO: return a->u.macro == b->u.macro;
    case VT_FUNC: return a->aux == b->aux;
    case VT_GEN: return a->u.g == b->u.g;
    case VT_BIGINT: return a->n == b->n && memcmp(a->u.s, b->u.s, a->n) == 0;
    case VT_RANGE: {
        int64_t n = range_len(a->u.rg);
        if (n != range_len(b->u.rg)) return 0;
        if (n == 0) return 1;
        if (a->u.rg->start != b->u.rg->start) return 0;
        return n == 1 || a->u.rg->step == b->u.rg->step;
    }
    case VT_VIEW:
        if (a->aux != b->aux || a->aux == 2) return a->aux == 2 ? a->u.d == b->u.d : 0;   /* values(): identity */
        if (a->u.d->n != b->u.d->n) return 0;                   /* keys() / items(): set equality */
        for (uint32_t i = 0; i < a->u.d->n; i++) {
            val *o = d_get(b->u.d, &a->u.d->k[i]);
            if (!o || (a->aux == 0 && !py_eq(&a->u.d->v[i], o))) return 0;
        }
        return 1;
    default: return 0;
    }
}

/* a big int against a float, exactly (python compares int and float by value): -1 0 1; nan is unordered: 2 */
static int big_vs_float(const val *big, double f)
{
    if (isnan(f)) return 2;
    int neg = big->u.s[0] == '-';
    if (isinf(f)) return f > 0 ? -1 : 1;
    double t = trunc(f);
    char b[400];
    int n = snprintf(b, sizeof b, "%.0f", fabs(t));             /* exact: a double's integer part */
    int fneg = t < 0 || (t == 0 && f < 0);
    if (neg != fneg && !(t == 0 && f != t)) return neg ? -1 : 1;
    const uint8_t *d = big->u.s + neg;
    uint32_t dn = big->n - (uint32_t)neg;
    int c = dn != (uint32_t)n ? (dn < (uint32_t)n ? -1 : 1) : memcmp(d, b, dn);
    c = c < 0 ? -1 : c > 0;
    if (neg) c = -c;
    if (c == 0 && f != t) c = f > t ? -1 : 1;                  /* the float's fraction decides */
    return c;
}

int py_cmp(rstate *r, const val *a, const val *b, uint32_t line)
{
    if (is_num(a) && is_num(b)) {
        if (a->t != VT_FLOAT && b->t != VT_FLOAT) return a->u.i < b->u.i ? -1 : a->u.i > b->u.i;
        double x = as_f(a), y = as_f(b);
        return x < y ? -1 : x > y;
    }
    if (a->t == VT_STR && b->t == VT_STR) {                     /* code point order = utf-8 byte order */
        uint32_t n = a->n < b->n ? a->n : b->n;
        int c = memcmp(a->u.s, b->u.s, n);
        if (c) return c < 0 ? -1 : 1;
        return a->n < b->n ? -1 : a->n > b->n;
    }
    if ((a->t == VT_LIST && b->t == VT_LIST) || (a->t == VT_TUPLE && b->t == VT_TUPLE)) {
        uint32_t n = a->u.l->n < b->u.l->n ? a->u.l->n : b->u.l->n;
        for (uint32_t i = 0; i < n; i++) {
            if (py_eq(&a->u.l->v[i], &b->u.l->v[i])) continue;
            return py_cmp(r, &a->u.l->v[i], &b->u.l->v[i], line);
        }
        return a->u.l->n < b->u.l->n ? -1 : a->u.l->n > b->u.l->n;
    }
    if ((a->t == VT_BIGINT || a->t == VT_INT || a->t == VT_BOOL) && (b->t == VT_BIGINT || b->t == VT_INT || b->t == VT_BOOL)) {
        /* a big int is beyond int64, so its sign alone orders it against an int64 */
        int sa = a->t == VT_BIGINT ? (a->u.s[0] == '-' ? -1 : 1) : 0, sb = b->t == VT_BIGINT ? (b->u.s[0] == '-' ? -1 : 1) : 0;
        if (!sa) return sb < 0 ? 1 : -1;
        if (!sb) return sa < 0 ? -1 : 1;
        if (sa != sb) return sa < sb ? -1 : 1;
        int c = a->n != b->n ? (a->n < b->n ? -1 : 1) : memcmp(a->u.s, b->u.s, a->n);
        c = c < 0 ? -1 : c > 0;
        return sa < 0 ? -c : c;
    }
    if ((a->t == VT_BIGINT && b->t == VT_FLOAT) || (a->t == VT_FLOAT && b->t == VT_BIGINT)) {
        int s = a->t == VT_FLOAT ? -1 : 1;
        return s * big_vs_float(a->t == VT_BIGINT ? a : b, a->t == VT_FLOAT ? a->u.f : b->u.f);
    }
    if (a->t == VT_UNDEF || b->t == VT_UNDEF) r_fail(r, TOKS_CHAT_E_TEMPLATE, line, "UndefinedError: comparing an undefined value");
    r_fail(r, TOKS_CHAT_E_TEMPLATE, line, "TypeError: '<' not supported between instances of '%s' and '%s'", py_type(a), py_type(b));
}

const char *py_type(const val *v)
{
    static const char *const n[] = {"Undefined", "NoneType", "bool", "int", "float", "str", "list", "tuple", "dict",
                                    "Namespace", "LoopContext", "Macro", "function", "method", "function",
                                    "generator", "dict_items", "range", "int"};
    static const char *const views[] = {"dict_items", "dict_keys", "dict_values"};
    if (v->t == VT_VIEW) return views[v->aux < 3 ? v->aux : 0];
    return v->t < sizeof n / sizeof n[0] ? n[v->t] : "object";
}

/* ---- float repr: the shortest digits that round-trip, python's float_repr_style 'short' ---- */
void py_float_repr(outbuf *o, rstate *r, double f)
{
    if (isnan(f)) { ob_puts(r, o, "nan"); return; }
    if (isinf(f)) { ob_puts(r, o, f < 0 ? "-inf" : "inf"); return; }
    if (f == 0.0) { ob_puts(r, o, signbit(f) ? "-0.0" : "0.0"); return; }
    char buf[40];
    int prec;
    for (prec = 1; prec <= 17; prec++) {
        snprintf(buf, sizeof buf, "%.*e", prec - 1, f);
        if (strtod(buf, NULL) == f) break;
    }
    /* buf: [-]d.ddde[+-]xx */
    const char *p = buf;
    int neg = 0;
    if (*p == '-') { neg = 1; p++; }
    char dig[24];
    int nd = 0;
    for (; *p && *p != 'e'; p++) if (*p != '.') dig[nd++] = *p;
    while (nd > 1 && dig[nd - 1] == '0') nd--;
    int e10 = atoi(p + 1);                                      /* the value is 0.d1d2.. * 10^(e10+1) */
    char out[64];
    int k = 0;
    if (neg) out[k++] = '-';
    int dp = e10 + 1;                                           /* decimal point position in the digits */
    if (e10 >= -5 + 1 && e10 < 16) {                            /* repr: fixed when -4 <= exp < 16 */
        if (dp <= 0) {
            out[k++] = '0'; out[k++] = '.';
            for (int i = 0; i < -dp; i++) out[k++] = '0';
            for (int i = 0; i < nd; i++) out[k++] = dig[i];
        } else {
            for (int i = 0; i < dp; i++) out[k++] = i < nd ? dig[i] : '0';
            out[k++] = '.';
            if (dp < nd) for (int i = dp; i < nd; i++) out[k++] = dig[i];
            else out[k++] = '0';
        }
    } else {
        out[k++] = dig[0];
        if (nd > 1) { out[k++] = '.'; for (int i = 1; i < nd; i++) out[k++] = dig[i]; }
        k += snprintf(out + k, sizeof out - (size_t)k, "e%c%02d", e10 < 0 ? '-' : '+', e10 < 0 ? -e10 : e10);
    }
    ob_put(r, o, out, (size_t)k);
}

/* ---- str / repr ---- */
static void repr_str(rstate *r, outbuf *o, const val *s)
{
    int has_sq = memchr(s->u.s, '\'', s->n) != NULL, has_dq = memchr(s->u.s, '"', s->n) != NULL;
    uint8_t q = has_sq && !has_dq ? '"' : '\'';
    ob_putc(r, o, q);
    for (uint32_t i = 0; i < s->n; ) {
        size_t l;
        uint32_t c = u8_dec(s->u.s + i, s->n - i, &l);
        char b[16];
        if (c == q || c == '\\') { ob_putc(r, o, '\\'); ob_putc(r, o, (uint8_t)c); }
        else if (c == '\t') ob_puts(r, o, "\\t");
        else if (c == '\n') ob_puts(r, o, "\\n");
        else if (c == '\r') ob_puts(r, o, "\\r");
        else if (u_isprintable(c)) ob_put(r, o, s->u.s + i, l);
        else {
            if (c < 0x100) snprintf(b, sizeof b, "\\x%02x", c);
            else if (c < 0x10000) snprintf(b, sizeof b, "\\u%04x", c);
            else snprintf(b, sizeof b, "\\U%08x", c);
            ob_puts(r, o, b);
        }
        i += (uint32_t)l;
    }
    ob_putc(r, o, q);
}

void py_repr(rstate *r, outbuf *o, const val *v)
{
    char b[32];
    switch (v->t) {
    case VT_STR:
        if (v->aux == 1) { ob_puts(r, o, "Markup("); repr_str(r, o, v); ob_putc(r, o, ')'); return; }
        repr_str(r, o, v);
        return;
    case VT_LIST: case VT_TUPLE: {
        ob_putc(r, o, v->t == VT_LIST ? '[' : '(');
        for (uint32_t i = 0; i < v->u.l->n; i++) {
            if (i) ob_puts(r, o, ", ");
            py_repr(r, o, &v->u.l->v[i]);
        }
        if (v->t == VT_TUPLE && v->u.l->n == 1) ob_putc(r, o, ',');
        ob_putc(r, o, v->t == VT_LIST ? ']' : ')');
        return;
    }
    case VT_DICT: {
        ob_putc(r, o, '{');
        for (uint32_t i = 0; i < v->u.d->n; i++) {
            if (i) ob_puts(r, o, ", ");
            py_repr(r, o, &v->u.d->k[i]);
            ob_puts(r, o, ": ");
            py_repr(r, o, &v->u.d->v[i]);
        }
        ob_putc(r, o, '}');
        return;
    }
    case VT_UNDEF: ob_puts(r, o, "Undefined"); return;
    case VT_NONE: ob_puts(r, o, "None"); return;
    case VT_BOOL: ob_puts(r, o, v->u.i ? "True" : "False"); return;
    case VT_INT: snprintf(b, sizeof b, "%lld", (long long)v->u.i); ob_puts(r, o, b); return;
    case VT_FLOAT: py_float_repr(o, r, v->u.f); return;
    case VT_BIGINT: ob_put(r, o, v->u.s, v->n); return;
    case VT_RANGE:
        if (v->u.rg->step == 1) snprintf(b, sizeof b, "range(%lld, %lld)", (long long)v->u.rg->start, (long long)v->u.rg->stop);
        else snprintf(b, sizeof b, "range(%lld, %lld, %lld)", (long long)v->u.rg->start, (long long)v->u.rg->stop, (long long)v->u.rg->step);
        ob_puts(r, o, b);
        return;
    case VT_VIEW: {
        ob_puts(r, o, py_type(v));
        ob_puts(r, o, "([");
        for (uint32_t i = 0; i < v->u.d->n; i++) {
            if (i) ob_puts(r, o, ", ");
            if (v->aux == 0) { ob_putc(r, o, '('); py_repr(r, o, &v->u.d->k[i]); ob_puts(r, o, ", "); py_repr(r, o, &v->u.d->v[i]); ob_putc(r, o, ')'); }
            else py_repr(r, o, v->aux == 1 ? &v->u.d->k[i] : &v->u.d->v[i]);
        }
        ob_puts(r, o, "])");
        return;
    }
    case VT_GEN: r_fail(r, TOKS_E_UNSUPPORTED, 0, "unsupported template feature: str() of an iterator (python prints "
                        "its memory address)");
    default: r_fail(r, TOKS_E_UNSUPPORTED, 0, "unsupported template feature: str() of a %s", py_type(v));
    }
}

void py_str(rstate *r, outbuf *o, const val *v)
{
    if (v->t == VT_STR) { ob_put(r, o, v->u.s, v->n); return; }
    if (v->t == VT_UNDEF) return;
    py_repr(r, o, v);
}

val py_to_str(rstate *r, const val *v)
{
    if (v->t == VT_STR) return *v;
    if (v->t == VT_UNDEF) return v_str((const uint8_t *)"", 0);
    outbuf o = OB_TEMP;
    py_str(r, &o, v);
    val s = ob_take(r, &o);
    ob_free(&o);
    return s;
}

/* ---- json.dumps ---- */
static void json_str(rstate *r, outbuf *o, const uint8_t *s, uint32_t n, int ensure_ascii)
{
    ob_putc(r, o, '"');
    for (uint32_t i = 0; i < n; ) {
        uint8_t ch = s[i];
        char b[16];
        if (ch == '"') { ob_puts(r, o, "\\\""); i++; continue; }
        if (ch == '\\') { ob_puts(r, o, "\\\\"); i++; continue; }
        if (ch < 0x20) {
            switch (ch) {
            case '\n': ob_puts(r, o, "\\n"); break;
            case '\r': ob_puts(r, o, "\\r"); break;
            case '\t': ob_puts(r, o, "\\t"); break;
            case '\b': ob_puts(r, o, "\\b"); break;
            case '\f': ob_puts(r, o, "\\f"); break;
            default: snprintf(b, sizeof b, "\\u%04x", ch); ob_puts(r, o, b);
            }
            i++;
            continue;
        }
        if (ch < 0x80 || !ensure_ascii) {
            /* runs of plain bytes */
            uint32_t j = i + 1;
            while (j < n && s[j] >= 0x20 && s[j] != '"' && s[j] != '\\' && (s[j] < 0x80 || !ensure_ascii)) j++;
            ob_put(r, o, s + i, j - i);
            i = j;
            continue;
        }
        size_t l;
        uint32_t c = u8_dec(s + i, n - i, &l);
        if (c >= 0x10000) {
            uint32_t v = c - 0x10000;
            snprintf(b, sizeof b, "\\u%04x\\u%04x", 0xD800 + (v >> 10), 0xDC00 + (v & 0x3FF));
        } else {
            snprintf(b, sizeof b, "\\u%04x", c);
        }
        ob_puts(r, o, b);
        i += (uint32_t)l;
    }
    ob_putc(r, o, '"');
}

static void json_nl(rstate *r, outbuf *o, const val *indent, uint32_t level)
{
    ob_putc(r, o, '\n');
    for (uint32_t i = 0; i < level; i++) {
        if (indent->t == VT_STR) ob_put(r, o, indent->u.s, indent->n);
        else for (int64_t k = 0; k < indent->u.i; k++) ob_putc(r, o, ' ');
    }
}

void py_json(rstate *r, outbuf *o, const val *v, int ensure_ascii, const val *indent, const char *item_sep,
             const char *key_sep, int sort_keys, uint32_t level, uint32_t line)
{
    char b[32];
    int ind = indent && indent->t != VT_NONE && indent->t != VT_UNDEF;
    switch (v->t) {
    case VT_NONE: ob_puts(r, o, "null"); return;
    case VT_BOOL: ob_puts(r, o, v->u.i ? "true" : "false"); return;
    case VT_INT: snprintf(b, sizeof b, "%lld", (long long)v->u.i); ob_puts(r, o, b); return;
    case VT_BIGINT: ob_put(r, o, v->u.s, v->n); return;
    case VT_FLOAT:
        if (isnan(v->u.f)) ob_puts(r, o, "NaN");
        else if (isinf(v->u.f)) ob_puts(r, o, v->u.f < 0 ? "-Infinity" : "Infinity");
        else py_float_repr(o, r, v->u.f);
        return;
    case VT_STR: json_str(r, o, v->u.s, v->n, ensure_ascii); return;
    case VT_LIST: case VT_TUPLE: {
        if (level > 200) r_fail(r, TOKS_CHAT_E_TEMPLATE, line, "RecursionError: tojson nesting");
        if (v->u.l->n == 0) { ob_puts(r, o, "[]"); return; }
        ob_putc(r, o, '[');
        for (uint32_t i = 0; i < v->u.l->n; i++) {
            if (i) ob_puts(r, o, item_sep);
            if (ind) json_nl(r, o, indent, level + 1);
            py_json(r, o, &v->u.l->v[i], ensure_ascii, indent, item_sep, key_sep, sort_keys, level + 1, line);
        }
        if (ind) json_nl(r, o, indent, level);
        ob_putc(r, o, ']');
        return;
    }
    case VT_DICT: {
        if (level > 200) r_fail(r, TOKS_CHAT_E_TEMPLATE, line, "RecursionError: tojson nesting");
        vdict *d = v->u.d;
        if (d->n == 0) { ob_puts(r, o, "{}"); return; }
        uint32_t *ord = ar_alloc(&r->ar, d->n * sizeof *ord);
        for (uint32_t i = 0; i < d->n; i++) ord[i] = i;
        if (sort_keys) {                                        /* insertion sort: stable, small dicts */
            for (uint32_t i = 1; i < d->n; i++) {
                uint32_t x = ord[i], j = i;
                while (j > 0 && py_cmp(r, &d->k[ord[j - 1]], &d->k[x], line) > 0) { ord[j] = ord[j - 1]; j--; }
                ord[j] = x;
            }
        }
        ob_putc(r, o, '{');
        for (uint32_t i = 0; i < d->n; i++) {
            const val *k = &d->k[ord[i]];
            if (i) ob_puts(r, o, item_sep);
            if (ind) json_nl(r, o, indent, level + 1);
            if (k->t == VT_STR) json_str(r, o, k->u.s, k->n, ensure_ascii);
            else if (k->t == VT_INT || k->t == VT_BIGINT || k->t == VT_FLOAT || k->t == VT_BOOL || k->t == VT_NONE) {
                outbuf t = OB_TEMP;
                py_json(r, &t, k, ensure_ascii, NULL, ", ", ": ", 0, 0, line);
                json_str(r, o, t.p, (uint32_t)t.n, ensure_ascii);
                ob_free(&t);
            } else r_fail(r, TOKS_CHAT_E_TEMPLATE, line, "TypeError: keys must be str, int, float, bool or None");
            ob_puts(r, o, key_sep);
            py_json(r, o, &d->v[ord[i]], ensure_ascii, indent, item_sep, key_sep, sort_keys, level + 1, line);
        }
        if (ind) json_nl(r, o, indent, level);
        ob_putc(r, o, '}');
        return;
    }
    default:
        r_fail(r, TOKS_CHAT_E_TEMPLATE, line, "TypeError: Object of type %s is not JSON serializable", py_type(v));
    }
}

/* ---- json.loads (the request) ---- */
typedef struct jr { rstate *r; const uint8_t *p, *e; int depth, lax, refuse; } jr;   /* refuse: python would accept */   /* lax: json strict=False */

static void jws(jr *j) { while (j->p < j->e && (*j->p == ' ' || *j->p == '\t' || *j->p == '\n' || *j->p == '\r')) j->p++; }
static int jval(jr *j, val *out);

static int jhex4(jr *j, uint32_t *v)
{
    if (j->e - j->p < 4) return 0;
    *v = 0;
    for (int i = 0; i < 4; i++) {
        uint8_t h = j->p[i];
        uint32_t d = h >= '0' && h <= '9' ? (uint32_t)(h - '0') : h >= 'a' && h <= 'f' ? (uint32_t)(h - 'a' + 10)
                   : h >= 'A' && h <= 'F' ? (uint32_t)(h - 'A' + 10) : 99;
        if (d == 99) return 0;
        *v = *v * 16 + d;
    }
    j->p += 4;
    return 1;
}

/* the first byte at or after p that is '"', '\\' or below 0x20 (e when none): eight bytes a step */
static const uint8_t *jscan(const uint8_t *p, const uint8_t *e)
{
    const uint64_t ones = 0x0101010101010101ull, highs = 0x8080808080808080ull;
    while (e - p >= 8) {
        uint64_t w, q, b;
        memcpy(&w, p, 8);
        q = w ^ (ones * '"');
        b = w ^ (ones * '\\');
        /* a byte is zero in q / b, or below 0x20 in w (a false alarm only past a true one: the byte loop decides) */
        if (((q - ones) & ~q & highs) | ((b - ones) & ~b & highs) | ((w - ones * 0x20) & ~w & highs)) break;
        p += 8;
    }
    while (p < e && *p != '"' && *p != '\\' && *p >= 0x20) p++;
    return p;
}

static int jstr(jr *j, val *out)
{
    j->p++;                                                     /* " */
    const uint8_t *s = j->p;
    int esc = 0;
    for (;;) {
        j->p = jscan(j->p, j->e);
        if (j->p >= j->e) return 0;
        if (*j->p == '"') break;
        if (*j->p == '\\') { esc = 1; j->p += 2; continue; }
        if (!j->lax) return 0;                                  /* a control character */
        j->p++;
    }
    size_t n = (size_t)(j->p - s);
    j->p++;
    if (!esc) { *out = v_str(s, n); return 1; }
    uint8_t *o = ar_alloc(&j->r->ar, n + 1), *q = o;
    jr t = *j;
    t.p = s;
    t.e = s + n;
    while (t.p < t.e) {
        if (*t.p != '\\') { *q++ = *t.p++; continue; }
        t.p++;
        uint8_t c = *t.p++;
        switch (c) {
        case '"': *q++ = '"'; break;
        case '\\': *q++ = '\\'; break;
        case '/': *q++ = '/'; break;
        case 'b': *q++ = 8; break;
        case 'f': *q++ = 12; break;
        case 'n': *q++ = 10; break;
        case 'r': *q++ = 13; break;
        case 't': *q++ = 9; break;
        case 'u': {
            uint32_t v;
            if (!jhex4(&t, &v)) return 0;
            if (v >= 0xD800 && v <= 0xDBFF && t.e - t.p >= 6 && t.p[0] == '\\' && t.p[1] == 'u') {
                jr u = t;
                u.p += 2;
                uint32_t w;
                if (jhex4(&u, &w) && w >= 0xDC00 && w <= 0xDFFF) { t = u; v = 0x10000 + ((v - 0xD800) << 10) + (w - 0xDC00); }
            }
            if (v >= 0xD800 && v <= 0xDFFF) { j->refuse = 1; return 0; }   /* a lone surrogate: not utf-8 */
            q += u8_enc(v, q);
            break;
        }
        default: return 0;
        }
    }
    *out = v_str(o, (size_t)(q - o));
    return 1;
}

static int jval(jr *j, val *out)
{
    jws(j);
    if (j->p >= j->e) return 0;
    uint8_t c = *j->p;
    if (c == '"') return jstr(j, out);
    if (c == '{' || c == '[') {
        if (++j->depth > 512) { j->refuse = 1; return 0; }
        j->p++;
        int obj = c == '{';
        vlist *l = obj ? NULL : l_new(j->r, 4);
        vdict *d = obj ? d_new(j->r, 4) : NULL;
        jws(j);
        if (j->p < j->e && *j->p == (obj ? '}' : ']')) { j->p++; goto done; }
        for (;;) {
            jws(j);
            if (obj) {
                val k, v;
                if (j->p >= j->e || *j->p != '"' || !jstr(j, &k)) return 0;
                jws(j);
                if (j->p >= j->e || *j->p != ':') return 0;
                j->p++;
                if (!jval(j, &v)) return 0;
                d_set(j->r, d, k, v);
            } else {
                val v;
                if (!jval(j, &v)) return 0;
                l_push(j->r, l, v);
            }
            jws(j);
            if (j->p < j->e && *j->p == ',') { j->p++; continue; }
            if (j->p < j->e && *j->p == (obj ? '}' : ']')) { j->p++; break; }
            return 0;
        }
done:
        j->depth--;
        *out = obj ? v_dict(d) : v_list(l);
        return 1;
    }
    if (j->e - j->p >= 4 && memcmp(j->p, "true", 4) == 0) { j->p += 4; *out = v_bool(1); return 1; }
    if (j->e - j->p >= 5 && memcmp(j->p, "false", 5) == 0) { j->p += 5; *out = v_bool(0); return 1; }
    if (j->e - j->p >= 4 && memcmp(j->p, "null", 4) == 0) { j->p += 4; *out = v_none(); return 1; }
    if (j->e - j->p >= 3 && memcmp(j->p, "NaN", 3) == 0) { j->p += 3; *out = v_float(NAN); return 1; }
    if (j->e - j->p >= 8 && memcmp(j->p, "Infinity", 8) == 0) { j->p += 8; *out = v_float(INFINITY); return 1; }
    if (j->e - j->p >= 9 && memcmp(j->p, "-Infinity", 9) == 0) { j->p += 9; *out = v_float(-INFINITY); return 1; }
    if (c == '-' || (c >= '0' && c <= '9')) {                   /* python's json: an int unless . e E */
        const uint8_t *s = j->p;
        if (*j->p == '-') j->p++;
        const uint8_t *d0 = j->p;
        while (j->p < j->e && *j->p >= '0' && *j->p <= '9') j->p++;
        if (j->p == d0 || (*d0 == '0' && j->p - d0 > 1)) return 0;
        int isf = 0;
        if (j->p < j->e && *j->p == '.') {
            isf = 1; j->p++;
            const uint8_t *f0 = j->p;
            while (j->p < j->e && *j->p >= '0' && *j->p <= '9') j->p++;
            if (j->p == f0) return 0;
        }
        if (j->p < j->e && (*j->p == 'e' || *j->p == 'E')) {
            isf = 1; j->p++;
            if (j->p < j->e && (*j->p == '+' || *j->p == '-')) j->p++;
            const uint8_t *e0 = j->p;
            while (j->p < j->e && *j->p >= '0' && *j->p <= '9') j->p++;
            if (j->p == e0) return 0;
        }
        size_t n = (size_t)(j->p - s);
        char sb[64], *b = n < sizeof sb ? sb : ar_alloc(&j->r->ar, n + 1);
        memcpy(b, s, n);
        b[n] = 0;
        if (isf) { *out = v_float(strtod(b, NULL)); return 1; }
        size_t nd = (size_t)(j->p - d0);
        if (nd < 19 || (nd == 19 && memcmp(d0, s[0] == '-' ? "9223372036854775808" : "9223372036854775807", 19) <= 0)) {
            *out = v_int(strtoll(b, NULL, 10));
            return 1;
        }
        uint8_t *big = ar_alloc(&j->r->ar, n + 1);               /* beyond int64: a big int, kept as its digits */
        memcpy(big, s, n);
        *out = v_str(big, n);
        out->t = VT_BIGINT;
        return 1;
    }
    return 0;
}

int json_to_val(rstate *r, const uint8_t *p, uint64_t n, val *out)
{
    jr j = {r, p, p + n, 0, 0, 0};
    if (!jval(&j, out)) return j.refuse ? TOKS_E_UNSUPPORTED : TOKS_E_FORMAT;
    jws(&j);
    return j.p == j.e ? 0 : TOKS_E_FORMAT;
}

int json_scan(rstate *r, const uint8_t *p, uint64_t n, int lax, val *out, uint64_t *used)
{
    jr j = {r, p, p + n, 0, lax, 0};
    if (n == 0 || *p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') return TOKS_E_FORMAT;
    if (!jval(&j, out)) return j.refuse ? TOKS_E_UNSUPPORTED : TOKS_E_FORMAT;
    *used = (uint64_t)(j.p - p);
    return 0;
}
