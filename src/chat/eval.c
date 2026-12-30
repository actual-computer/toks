/* SPDX-License-Identifier: Apache-2.0 */
/* eval.c: the renderer. A tree walker with jinja2 3.1's runtime semantics in transformers' sandbox:
 *  - scopes: the template's top level; a fresh frame per for-loop ITERATION (a set inside the body is gone at the
 *    next iteration and after the loop); a macro's frame sits on the top level (it sees top-level names as they
 *    are when it is called, never the caller's loop variables);
 *  - lookups: frames, then the request's variables, then the globals (range, namespace, dict, raise_exception,
 *    strftime_now);
 *  - Undefined (jinja's default): prints "", iterates empty, len 0, false; attribute / item / arithmetic / call on
 *    it raise. A missing dict key or list index is Undefined, never an error (environment.getitem / getattr);
 *    a slice is python's own subscript (no such fallback);
 *  - iterators: select / reject / selectattr / rejectattr / map / unique / items are python generators and
 *    reverse a reversed() iterator: lazy, one pass, always true, no len(), printed as a memory address (refused);
 *  - the sandbox: attributes starting with "_" and the mutating methods of list and dict are unsafe;
 *  - filters, tests and str / dict / list methods with python's semantics (eval.c's tables, pystr.c). */
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "chat.h"

_Noreturn void r_fail(rstate *r, int64_t code, uint32_t line, const char *fmt, ...)
{
    if (r->err) {
        va_list ap;
        va_start(ap, fmt);
        r->err->code = code;
        r->err->line = line;
        vsnprintf(r->err->msg, sizeof r->err->msg, fmt, ap);
        va_end(ap);
    }
    CH_LONGJMP(r->jb, (int)(code < 0 ? -code : 1));
}

_Noreturn void r_oom(void *r) { r_fail(r, TOKS_E_NOMEM, 0, "out of memory"); }

#define FAIL(line, ...) r_fail(r, TOKS_CHAT_E_TEMPLATE, (line), __VA_ARGS__)
#define UNSUP(line, ...) r_fail(r, TOKS_E_UNSUPPORTED, (line), "unsupported template feature: " __VA_ARGS__)

/* ---- builtins: names ---- */
enum { F_ABS, F_CAPITALIZE, F_COUNT, F_D, F_DEFAULT, F_DICTSORT, F_E, F_ESCAPE, F_FIRST, F_FLOAT, F_FORMAT,
       F_INDENT, F_INT, F_ITEMS, F_JOIN, F_LAST, F_LENGTH, F_LIST, F_LOWER, F_MAP, F_MAX, F_MIN, F_REJECT,
       F_REJECTATTR, F_REPLACE, F_REVERSE, F_ROUND, F_SAFE, F_SELECT, F_SELECTATTR, F_SORT, F_STRING, F_SUM,
       F_TITLE, F_TOJSON, F_TRIM, F_UNIQUE, F_UPPER, F_WORDCOUNT, F_N };
static const char *const filter_names[F_N] = {
    "abs", "capitalize", "count", "d", "default", "dictsort", "e", "escape", "first", "float", "format",
    "indent", "int", "items", "join", "last", "length", "list", "lower", "map", "max", "min", "reject",
    "rejectattr", "replace", "reverse", "round", "safe", "select", "selectattr", "sort", "string", "sum",
    "title", "tojson", "trim", "unique", "upper", "wordcount"};

enum { T_BOOLEAN, T_CALLABLE, T_DEFINED, T_DIVISIBLEBY, T_EQ, T_EQUALTO, T_EQEQ, T_EVEN, T_FALSE, T_FLOAT, T_GE,
       T_GEOP, T_GT, T_GTOP, T_GREATERTHAN, T_IN, T_INTEGER, T_ITERABLE, T_LE, T_LEOP, T_LOWER, T_LT, T_LTOP,
       T_LESSTHAN, T_MAPPING, T_NE, T_NEOP, T_NONE, T_NUMBER, T_ODD, T_SAMEAS, T_SEQUENCE, T_STRING, T_TRUE,
       T_UNDEFINED, T_UPPER, T_N };
static const char *const test_names[T_N] = {
    "boolean", "callable", "defined", "divisibleby", "eq", "equalto", "==", "even", "false", "float", "ge", ">=",
    "gt", ">", "greaterthan", "in", "integer", "iterable", "le", "<=", "lower", "lt", "<", "lessthan", "mapping",
    "ne", "!=", "none", "number", "odd", "sameas", "sequence", "string", "true", "undefined", "upper"};

static int find_name(const char *const *tab, int n, const uint8_t *s, uint32_t len)
{
    for (int i = 0; i < n; i++) if (strlen(tab[i]) == len && memcmp(tab[i], s, len) == 0) return i;
    return -1;
}
int builtin_filter(const uint8_t *s, uint32_t n) { return find_name(filter_names, F_N, s, n); }
int builtin_test(const uint8_t *s, uint32_t n) { return find_name(test_names, T_N, s, n); }

/* jinja2 3.1's builtin filters and tests that toks does not implement: reaching one is TOKS_E_UNSUPPORTED (the
 * template would render in transformers); reaching a name in neither list is jinja's TemplateRuntimeError */
static const char *const jinja_filters_missing[] = {"attr", "batch", "center", "filesizeformat", "forceescape",
    "groupby", "pprint", "random", "slice", "striptags", "truncate", "urlencode", "urlize", "wordwrap", "xmlattr"};
static const char *const jinja_tests_missing[] = {"escaped", "filter", "test"};

static _Noreturn void unknown_name(rstate *r, const uint8_t *s, uint32_t n, uint32_t line, int is_test)
{
    const char *const *tab = is_test ? jinja_tests_missing : jinja_filters_missing;
    size_t k = is_test ? sizeof jinja_tests_missing / sizeof *tab : sizeof jinja_filters_missing / sizeof *tab;
    for (size_t i = 0; i < k; i++)
        if (strlen(tab[i]) == n && memcmp(tab[i], s, n) == 0)
            r_fail(r, TOKS_E_UNSUPPORTED, line, "unsupported template feature: %s '%.*s'", is_test ? "test" : "filter",
                   (int)n, (const char *)s);
    r_fail(r, TOKS_CHAT_E_TEMPLATE, line, "TemplateRuntimeError: No %s named '%.*s'", is_test ? "test" : "filter",
           (int)n, (const char *)s);
}

enum { FN_RANGE = 1, FN_NAMESPACE, FN_DICT, FN_RAISE, FN_STRFTIME, FN_LIPSUM, FN_CYCLER, FN_JOINER };
static const char *const fn_names[] = {"", "range", "namespace", "dict", "raise_exception", "strftime_now",
                                       "lipsum", "cycler", "joiner"};

/* methods: str, dict, list, loop */
enum { M_STRIP = 1, M_LSTRIP, M_RSTRIP, M_SPLIT, M_RSPLIT, M_STARTSWITH, M_ENDSWITH, M_REPLACE, M_UPPER, M_LOWER,
       M_TITLE, M_CAPITALIZE, M_FIND, M_RFIND, M_INDEX, M_RINDEX, M_COUNT, M_JOIN, M_SPLITLINES, M_ISDIGIT,
       M_ISALPHA, M_ISALNUM, M_ISSPACE, M_ISUPPER, M_ISLOWER, M_ISDECIMAL, M_ISNUMERIC, M_ISTITLE, M_ISPRINTABLE,
       M_ISASCII, M_FORMAT, M_REMOVEPREFIX, M_REMOVESUFFIX, M_PARTITION, M_RPARTITION,
       M_ITEMS, M_KEYS, M_VALUES, M_GET, M_COPY,
       M_LINDEX, M_LCOUNT, M_LCOPY,
       M_CYCLE, M_CHANGED };
static const char *const str_methods[] = {"strip", "lstrip", "rstrip", "split", "rsplit", "startswith", "endswith",
    "replace", "upper", "lower", "title", "capitalize", "find", "rfind", "index", "rindex", "count", "join",
    "splitlines", "isdigit", "isalpha", "isalnum", "isspace", "isupper", "islower", "isdecimal", "isnumeric",
    "istitle", "isprintable", "isascii", "format", "removeprefix", "removesuffix", "partition", "rpartition"};
/* python str methods toks does not implement: reaching one is TOKS_E_UNSUPPORTED (never Undefined) */
static const char *const str_missing[] = {"casefold", "center", "encode", "expandtabs", "format_map",
    "isidentifier", "ljust", "maketrans", "rjust", "swapcase", "translate", "zfill"};
static const char *const dict_methods[] = {"items", "keys", "values", "get", "copy"};
static const char *const dict_unsafe[] = {"pop", "popitem", "setdefault", "update", "clear"};
static const char *const list_methods[] = {"index", "count", "copy"};
static const char *const list_unsafe[] = {"append", "extend", "insert", "pop", "remove", "reverse", "sort", "clear"};
static const char *const num_attrs[] = {"real", "imag", "conjugate", "bit_length", "bit_count", "as_integer_ratio",
    "numerator", "denominator", "to_bytes", "from_bytes", "is_integer", "hex", "fromhex"};

static int in_tab(const char *const *tab, size_t n, const uint8_t *a, uint32_t an)
{
    for (size_t i = 0; i < n; i++) if (strlen(tab[i]) == an && memcmp(tab[i], a, an) == 0) return (int)i + 1;
    return 0;
}
#define IN_TAB(tab, a, an) in_tab(tab, sizeof tab / sizeof *tab, a, an)

/* ---- frames ---- */
static frame *fr_new(rstate *r, frame *parent)
{
    frame *f = ar_alloc(&r->ar, sizeof *f);
    f->parent = parent;
    f->n = 0;
    f->cap = 0;
    f->nm = NULL;
    f->v = NULL;
    return f;
}
static void fr_set(rstate *r, frame *f, uint32_t nm, val v)
{
    for (uint32_t i = 0; i < f->n; i++) if (f->nm[i] == nm) { f->v[i] = v; return; }
    if (f->n == f->cap) {
        uint32_t nc = f->cap ? f->cap * 2 : 8;
        uint32_t *nn = ar_alloc(&r->ar, nc * sizeof *nn);
        val *nv = ar_alloc(&r->ar, nc * sizeof *nv);
        if (f->n) { memcpy(nn, f->nm, f->n * sizeof *nn); memcpy(nv, f->v, f->n * sizeof *nv); }
        f->nm = nn; f->v = nv; f->cap = nc;
    }
    f->nm[f->n] = nm;
    f->v[f->n++] = v;
}

typedef struct ex {      /* evaluation context: the current frame */
    rstate *r;
    frame  *f;
} ex;

static val lookup(ex *e, uint32_t nm)
{
    for (frame *f = e->f; f; f = f->parent)
        for (uint32_t i = 0; i < f->n; i++) if (f->nm[i] == nm) return f->v[i];
    return e->r->globals[nm];
}

/* ---- calls: argument lists ---- */
typedef struct args {
    val pos[16];
    uint32_t np;
    const uint8_t *kn[16];
    uint32_t kl[16];
    val kv[16];
    uint32_t nk;
} args;

/* the argument named `name` at position `pos` (python binding); NULL when absent */
static const val *arg(const args *a, uint32_t pos, const char *name)
{
    if (pos < a->np) return &a->pos[pos];
    size_t l = strlen(name);
    for (uint32_t i = 0; i < a->nk; i++) if (a->kl[i] == l && memcmp(a->kn[i], name, l) == 0) return &a->kv[i];
    return NULL;
}
static const val *kwarg(const args *a, const char *name)
{
    size_t l = strlen(name);
    for (uint32_t i = 0; i < a->nk; i++) if (a->kl[i] == l && memcmp(a->kn[i], name, l) == 0) return &a->kv[i];
    return NULL;
}

/* ---- helpers ---- */
static val v_strn(rstate *r, const uint8_t *s, size_t n)
{
    uint8_t *b = ar_alloc(&r->ar, n + 1);
    if (n) memcpy(b, s, n);
    return v_str(b, n);
}
static val v_meth(rstate *r, val self, uint32_t id)
{
    vmeth *m = ar_alloc(&r->ar, sizeof *m);
    m->self = self;
    m->id = id;
    val v = v_undef();
    v.t = VT_METHOD;
    v.u.m = m;
    return v;
}
static val v_unsafe(void) { val v = v_undef(); v.aux = 2; return v; }
static int is_undef(const val *v) { return v->t == VT_UNDEF; }
static int is_int(const val *v) { return v->t == VT_INT || v->t == VT_BOOL; }
static _Noreturn void undef_fail(rstate *r, const val *v, uint32_t line, const char *what)
{
    if (v->aux == 2) FAIL(line, "SecurityError: access to an unsafe attribute");
    FAIL(line, "UndefinedError: %s an undefined value", what);
}
static val take(rstate *r, outbuf *o)
{
    val v = ob_take(r, o);
    ob_free(o);
    return v;
}

/* a str's code point list */
static vlist *str_chars(rstate *r, const val *s)
{
    vlist *l = l_new(r, s->n ? s->n : 1);
    for (uint32_t i = 0; i < s->n; ) {
        size_t k = 1;
        if (!s->ascii) u8_dec(s->u.s + i, s->n - i, &k);
        l_push(r, l, v_str(s->u.s + i, k));
        i += (uint32_t)k;
    }
    return l;
}

/* byte offset of code point index i (0 <= i <= cplen) */
static uint32_t cp_off(const val *s, uint64_t i)
{
    if (s->ascii) return (uint32_t)i;
    uint32_t b = 0;
    for (uint64_t k = 0; k < i && b < s->n; k++) { b++; while (b < s->n && (s->u.s[b] & 0xC0) == 0x80) b++; }
    return b;
}

static int64_t as_int(rstate *r, const val *v, uint32_t line)
{
    if (is_int(v)) return v->u.i;
    if (v->t == VT_BIGINT) UNSUP(line, "an integer beyond 64 bits as an index or count");
    FAIL(line, "TypeError: '%s' object cannot be interpreted as an integer", py_type(v));
}

/* python sequence index with negatives; -1 when out of range */
static int64_t norm_index(int64_t i, uint64_t n)
{
    if (i < 0) i += (int64_t)n;
    return i < 0 || (uint64_t)i >= n ? -1 : i;
}

static int hashable(const val *v)
{
    switch (v->t) {
    case VT_LIST: case VT_DICT: case VT_NS: case VT_VIEW: return 0;
    case VT_TUPLE:
        for (uint32_t i = 0; i < v->u.l->n; i++) if (!hashable(&v->u.l->v[i])) return 0;
        return 1;
    default: return 1;
    }
}

/* ---- iteration: python's iter() / next() ---- */
typedef struct iter { const vlist *l; uint32_t i; struct vgen *g; } iter;

enum { G_LIST = 1, G_SELECT, G_MAP_FILTER, G_MAP_ATTR, G_UNIQUE, G_ITEMS };
typedef struct vgen {
    uint8_t  kind, started, done, want, attr_mode, case_s;
    int16_t  id;              /* G_SELECT: test id, -1 truthiness; G_MAP_FILTER: filter id; -2 a name unknown */
    uint32_t line;
    val      src;             /* the filtered value */
    iter     it;              /* src's iterator, once started */
    val      attr, dflt;      /* attribute getter, map's default (VT_UNDEF: none) */
    val      name;            /* the test / filter name (for its error when unknown) */
    args    *a;               /* the test's / filter's own arguments */
    vlist   *seen;            /* unique */
} vgen;

static const vlist k_empty = {0, 0, NULL};

static vlist *dict_part(rstate *r, const vdict *d, int kind)    /* 0 items 1 keys 2 values */
{
    vlist *l = l_new(r, d->n + 1);
    for (uint32_t i = 0; i < d->n; i++) {
        if (kind == 0) {
            vlist *t = l_new(r, 2);
            l_push(r, t, d->k[i]);
            l_push(r, t, d->v[i]);
            l_push(r, l, v_tuple(t));
        } else {
            l_push(r, l, kind == 1 ? d->k[i] : d->v[i]);
        }
    }
    return l;
}

static vlist *range_items(rstate *r, const vrange *g, uint32_t line)
{
    int64_t n = range_len(g);
    if (n > 1000000) UNSUP(line, "iterating a range of more than 1000000 items");
    vlist *l = l_new(r, (uint32_t)n + 1);
    for (int64_t i = 0; i < n; i++) l_push(r, l, v_int(g->start + i * g->step));
    return l;
}

static int gen_next(ex *e, vgen *g, val *out);

static void it_open(ex *e, iter *it, const val *v, uint32_t line)
{
    rstate *r = e->r;
    it->i = 0;
    it->g = NULL;
    it->l = &k_empty;
    switch (v->t) {
    case VT_LIST: case VT_TUPLE: it->l = v->u.l; return;
    case VT_DICT: it->l = dict_part(r, v->u.d, 1); return;
    case VT_VIEW: it->l = dict_part(r, v->u.d, v->aux == 0 ? 0 : v->aux == 1 ? 1 : 2); return;
    case VT_STR: it->l = str_chars(r, v); return;
    case VT_RANGE: it->l = range_items(r, v->u.rg, line); return;
    case VT_UNDEF: return;                                      /* Undefined iterates empty */
    case VT_GEN: it->g = v->u.g; return;
    default: FAIL(line, "TypeError: '%s' object is not iterable", py_type(v));
    }
}

static int it_next(ex *e, iter *it, val *out)
{
    if (it->g) return gen_next(e, it->g, out);
    if (it->i < it->l->n) { *out = it->l->v[it->i++]; return 1; }
    return 0;
}

/* list(v): the items (a list or tuple is returned as is: never mutate the result) */
static const vlist *drain(ex *e, const val *v, uint32_t line)
{
    if (v->t == VT_LIST || v->t == VT_TUPLE) return v->u.l;
    iter it;
    it_open(e, &it, v, line);
    if (!it.g) return it.l;
    vlist *l = l_new(e->r, 8);
    val x;
    while (it_next(e, &it, &x)) l_push(e->r, l, x);
    return l;
}

static val v_gen(rstate *r, int kind, const val *src, uint32_t line)
{
    vgen *g = ar_zalloc(&r->ar, sizeof *g);
    g->kind = (uint8_t)kind;
    g->line = line;
    g->src = *src;
    val v = v_undef();
    v.t = VT_GEN;
    v.u.g = g;
    return v;
}

/* reversed(v) / iter(list): a one-pass iterator over fixed items */
static val v_listiter(rstate *r, const vlist *items, uint32_t line)
{
    val none = v_none();
    val v = v_gen(r, G_LIST, &none, line);
    v.u.g->started = 1;
    v.u.g->it.l = items;
    return v;
}

/* ---- attribute and item access (sandboxed environment.getattr / getitem) ---- */
static val get_attr_str(ex *e, const val *obj, const uint8_t *a, uint32_t an, uint32_t line);
static val loop_attr(ex *e, const val *obj, const uint8_t *a, uint32_t an, uint32_t line);

static val get_item(ex *e, const val *obj, const val *key, uint32_t line)
{
    rstate *r = e->r;
    switch (obj->t) {
    case VT_UNDEF: undef_fail(r, obj, line, "subscripting");
    case VT_DICT: {
        val *v = d_get(obj->u.d, key);
        if (v) return *v;
        break;
    }
    case VT_LIST: case VT_TUPLE:
        if (is_int(key)) {
            int64_t i = norm_index(key->u.i, obj->u.l->n);
            if (i >= 0) return obj->u.l->v[i];
        }
        break;
    case VT_STR:
        if (is_int(key)) {
            uint64_t n = s_cplen(obj);
            int64_t i = norm_index(key->u.i, n);
            if (i >= 0) {
                uint32_t b = cp_off(obj, (uint64_t)i), b2 = cp_off(obj, (uint64_t)i + 1);
                val c = v_str(obj->u.s + b, b2 - b);
                c.aux = obj->aux;
                return c;
            }
        }
        break;
    case VT_RANGE:
        if (is_int(key)) {
            int64_t i = norm_index(key->u.i, (uint64_t)range_len(obj->u.rg));
            if (i >= 0) return v_int(obj->u.rg->start + i * obj->u.rg->step);
        }
        break;
    case VT_FUNC:
        if (obj->aux == FN_DICT) return *obj;                  /* dict[...]: a generic alias, callable as dict() */
        break;
    default:
        break;
    }
    if (key->t == VT_STR) return get_attr_str(e, obj, key->u.s, key->n, line);
    return v_undef();
}

static val get_attr_str(ex *e, const val *obj, const uint8_t *a, uint32_t an, uint32_t line)
{
    rstate *r = e->r;
    int k;
    if (obj->t == VT_UNDEF) undef_fail(r, obj, line, "attribute of");
    if (an > 0 && a[0] == '_') return v_unsafe();
    switch (obj->t) {
    case VT_DICT:
        if ((k = IN_TAB(dict_methods, a, an))) return v_meth(r, *obj, (uint32_t)(M_ITEMS + k - 1));
        if (IN_TAB(dict_unsafe, a, an)) return v_unsafe();
        if (an == 8 && memcmp(a, "fromkeys", 8) == 0) UNSUP(line, "dict.fromkeys");
        {
            val *v = d_gets(obj->u.d, (const char *)a, an);
            if (v) return *v;
        }
        return v_undef();
    case VT_STR:
        if ((k = IN_TAB(str_methods, a, an))) return v_meth(r, *obj, (uint32_t)k);
        if (IN_TAB(str_missing, a, an)) UNSUP(line, "str.%.*s", (int)an, (const char *)a);
        return v_undef();
    case VT_LIST: case VT_TUPLE:
        if ((k = IN_TAB(list_methods, a, an)) && (obj->t == VT_LIST || k != 3))
            return v_meth(r, *obj, (uint32_t)(M_LINDEX + k - 1));
        if (obj->t == VT_LIST && IN_TAB(list_unsafe, a, an)) return v_unsafe();
        return v_undef();
    case VT_NS: {
        val *v = d_gets(obj->u.d, (const char *)a, an);
        return v ? *v : v_undef();
    }
    case VT_INT: case VT_BOOL: case VT_FLOAT: case VT_BIGINT:
        if (IN_TAB(num_attrs, a, an)) UNSUP(line, "attribute '%.*s' of a number", (int)an, (const char *)a);
        return v_undef();
    case VT_RANGE:
        if (an == 5 && memcmp(a, "start", 5) == 0) return v_int(obj->u.rg->start);
        if (an == 4 && memcmp(a, "stop", 4) == 0) return v_int(obj->u.rg->stop);
        if (an == 4 && memcmp(a, "step", 4) == 0) return v_int(obj->u.rg->step);
        if ((an == 5 && memcmp(a, "index", 5) == 0) || (an == 5 && memcmp(a, "count", 5) == 0)) UNSUP(line, "range methods");
        return v_undef();
    case VT_GEN:
        if ((an == 4 && (memcmp(a, "send", 4) == 0)) || (an == 5 && (memcmp(a, "throw", 5) == 0 || memcmp(a, "close", 5) == 0))
            || (an > 3 && memcmp(a, "gi_", 3) == 0))
            UNSUP(line, "generator attribute '%.*s'", (int)an, (const char *)a);
        return v_undef();
    case VT_VIEW:
        if ((an == 7 && memcmp(a, "mapping", 7) == 0) || (an == 10 && memcmp(a, "isdisjoint", 10) == 0))
            UNSUP(line, "dict view attribute '%.*s'", (int)an, (const char *)a);
        return v_undef();
    case VT_MACRO:
        if ((an == 4 && memcmp(a, "name", 4) == 0) || (an == 9 && memcmp(a, "arguments", 9) == 0)
            || (an == 6 && memcmp(a, "caller", 6) == 0) || (an == 12 && memcmp(a, "catch_kwargs", 12) == 0)
            || (an == 13 && memcmp(a, "catch_varargs", 13) == 0))
            UNSUP(line, "macro attribute '%.*s'", (int)an, (const char *)a);
        return v_undef();
    case VT_FUNC:
        /* the global `dict` is python's dict type: dict.x for a name that is no attribute of dict falls back to
         * dict["x"] (environment.getattr), which is the generic alias dict['x'], and calling that calls dict() */
        if (obj->aux == FN_DICT) {
            if (IN_TAB(dict_methods, a, an) || IN_TAB(dict_unsafe, a, an) || (an == 8 && memcmp(a, "fromkeys", 8) == 0))
                UNSUP(line, "attribute '%.*s' of the dict type", (int)an, (const char *)a);
            return *obj;
        }
        return v_undef();
    case VT_LOOP: return loop_attr(e, obj, a, an, line);
    default:
        return v_undef();
    }
}

/* ---- arithmetic ---- */
static val repeat(rstate *r, const val *seq, int64_t k, uint32_t line)
{
    if (k < 0) k = 0;
    if (seq->t == VT_STR) {
        if (seq->n && (uint64_t)k > (1u << 28) / seq->n) FAIL(line, "MemoryError: string repetition too large");
        uint8_t *o = ar_alloc(&r->ar, (size_t)k * seq->n + 1);
        for (int64_t i = 0; i < k; i++) memcpy(o + (size_t)i * seq->n, seq->u.s, seq->n);
        val v = v_str(o, (size_t)k * seq->n);
        v.aux = seq->aux;
        return v;
    }
    if (seq->u.l->n && (uint64_t)k > (1u << 22) / seq->u.l->n) FAIL(line, "MemoryError: list repetition too large");
    if (!seq->u.l->n) k = 0;
    vlist *l = l_new(r, (uint32_t)((uint64_t)k * seq->u.l->n) + 1);
    for (int64_t i = 0; i < k; i++) for (uint32_t j = 0; j < seq->u.l->n; j++) l_push(r, l, seq->u.l->v[j]);
    val v = v_list(l);
    v.t = seq->t;
    return v;
}

static val markup_escape(rstate *r, const val *v);

static val binop(ex *e, uint8_t op, const val *a, const val *b, uint32_t line)
{
    rstate *r = e->r;
    if (op == OP_MOD && a->t == VT_STR) {                       /* str.__mod__ first: printf-style formatting */
        if (a->aux == 1) UNSUP(line, "%% on a Markup string");
        return py_percent(r, a, b, line);
    }
    if (is_undef(a)) undef_fail(r, a, line, "arithmetic on");
    if (is_undef(b)) undef_fail(r, b, line, "arithmetic on");
    if (a->t == VT_BIGINT || b->t == VT_BIGINT) UNSUP(line, "arithmetic on an integer beyond 64 bits");
    int an = is_int(a), bn = is_int(b);
    int af = a->t == VT_FLOAT, bf = b->t == VT_FLOAT;
    if (an && bn) {
        int64_t x = a->u.i, y = b->u.i, z;
        switch (op) {
        case OP_ADD: if (__builtin_add_overflow(x, y, &z)) goto big; return v_int(z);
        case OP_SUB: if (__builtin_sub_overflow(x, y, &z)) goto big; return v_int(z);
        case OP_MUL: if (__builtin_mul_overflow(x, y, &z)) goto big; return v_int(z);
        case OP_DIV: if (y == 0) FAIL(line, "ZeroDivisionError: division by zero"); return v_float((double)x / (double)y);
        case OP_FLOORDIV: case OP_MOD: {
            if (y == 0) FAIL(line, "ZeroDivisionError: integer division or modulo by zero");
            if (x == INT64_MIN && y == -1) goto big;
            int64_t q = x / y, m = x % y;
            if (m != 0 && ((m < 0) != (y < 0))) { q--; m += y; }
            return v_int(op == OP_FLOORDIV ? q : m);
        }
        case OP_POW: {
            if (y < 0) {
                if (x == 0) FAIL(line, "ZeroDivisionError: 0.0 cannot be raised to a negative power");
                return v_float(pow((double)x, (double)y));
            }
            int64_t res = 1;
            for (int64_t k = 0; k < y; k++) {
                if (__builtin_mul_overflow(res, x, &res)) goto big;
                if (res == 0 || res == 1) break;
            }
            if (res == 1 && x == -1 && (y & 1)) res = -1;
            return v_int(res);
        }
        default: break;
        }
    }
    if ((an || af) && (bn || bf)) {
        double x = af ? a->u.f : (double)a->u.i, y = bf ? b->u.f : (double)b->u.i;
        switch (op) {
        case OP_ADD: return v_float(x + y);
        case OP_SUB: return v_float(x - y);
        case OP_MUL: return v_float(x * y);
        case OP_DIV: if (y == 0) FAIL(line, "ZeroDivisionError: float division by zero"); return v_float(x / y);
        case OP_FLOORDIV: case OP_MOD: {                         /* cpython's float_divmod */
            if (y == 0) FAIL(line, "ZeroDivisionError: float modulo");
            double mod = fmod(x, y), div = (x - mod) / y, fd;
            if (mod != 0) { if ((y < 0) != (mod < 0)) { mod += y; div -= 1.0; } }
            else mod = copysign(0.0, y);
            if (div != 0) { fd = floor(div); if (div - fd > 0.5) fd += 1.0; }
            else fd = copysign(0.0, x / y);
            return v_float(op == OP_MOD ? mod : fd);
        }
        case OP_POW: {
            if (x == 0 && y < 0) FAIL(line, "ZeroDivisionError: 0.0 cannot be raised to a negative power");
            if (x < 0 && y != floor(y) && isfinite(y)) UNSUP(line, "a complex power");
            double p = pow(x, y);
            if (isinf(p) && isfinite(x) && isfinite(y)) FAIL(line, "OverflowError: (34, 'Result too large')");
            return v_float(p);
        }
        default: break;
        }
    }
    if (op == OP_ADD && a->t == VT_STR && b->t == VT_STR) {
        val x = *a, y = *b;
        if (a->aux == 1 || b->aux == 1) {                       /* Markup + str escapes the str */
            if (a->aux != 1) x = markup_escape(r, a);
            if (b->aux != 1) y = markup_escape(r, b);
        }
        uint8_t *s = ar_alloc(&r->ar, (size_t)x.n + y.n + 1);
        memcpy(s, x.u.s, x.n);
        memcpy(s + x.n, y.u.s, y.n);
        val v = v_str(s, (size_t)x.n + y.n);
        v.aux = (uint16_t)(a->aux == 1 || b->aux == 1);
        return v;
    }
    if (op == OP_ADD && a->t == b->t && (a->t == VT_LIST || a->t == VT_TUPLE)) {
        vlist *l = l_new(r, a->u.l->n + b->u.l->n + 1);
        for (uint32_t i = 0; i < a->u.l->n; i++) l_push(r, l, a->u.l->v[i]);
        for (uint32_t i = 0; i < b->u.l->n; i++) l_push(r, l, b->u.l->v[i]);
        val v = v_list(l);
        v.t = a->t;
        return v;
    }
    if (op == OP_MUL && (a->t == VT_STR || a->t == VT_LIST || a->t == VT_TUPLE) && bn) return repeat(r, a, b->u.i, line);
    if (op == OP_MUL && (b->t == VT_STR || b->t == VT_LIST || b->t == VT_TUPLE) && an) return repeat(r, b, a->u.i, line);
    FAIL(line, "TypeError: unsupported operand type(s) for an operator: '%s' and '%s'", py_type(a), py_type(b));
big:
    UNSUP(line, "integer beyond 64 bits");
}

/* ---- python str helpers ---- */
static int cp_in(uint32_t c, const val *chars)
{
    for (uint32_t i = 0; i < chars->n; ) {
        size_t l;
        uint32_t d = u8_dec(chars->u.s + i, chars->n - i, &l);
        if (d == c) return 1;
        i += (uint32_t)l;
    }
    return 0;
}
/* strip: which 1 left, 2 right, 3 both; chars NULL = whitespace */
static val str_strip(const val *s, int which, const val *chars)
{
    uint32_t a = 0, b = s->n;
    if (which & 1) {
        while (a < b) {
            size_t l;
            uint32_t c = u8_dec(s->u.s + a, b - a, &l);
            if (chars ? !cp_in(c, chars) : !u_isspace(c)) break;
            a += (uint32_t)l;
        }
    }
    if (which & 2) {
        while (b > a) {
            uint32_t k = b - 1;
            while (k > a && (s->u.s[k] & 0xC0) == 0x80) k--;
            size_t l;
            uint32_t c = u8_dec(s->u.s + k, b - k, &l);
            if (chars ? !cp_in(c, chars) : !u_isspace(c)) break;
            b = k;
        }
    }
    return v_str(s->u.s + a, b - a);
}

static int ws_at(const val *s, uint32_t i, size_t *l)
{
    uint32_t c = u8_dec(s->u.s + i, s->n - i, l);
    return u_isspace(c);
}
/* the start of the code point that ends at byte b (b > 0) */
static uint32_t cp_back(const val *s, uint32_t b)
{
    uint32_t k = b - 1;
    while (k > 0 && (s->u.s[k] & 0xC0) == 0x80) k--;
    return k;
}

/* the first nn-byte needle in h (memchr on its first byte, then a compare) */
static const uint8_t *mem_find(const uint8_t *h, uint32_t hn, const uint8_t *n, uint32_t nn)
{
    if (nn == 0) return h;
    const uint8_t *p = h, *e = h + hn;
    while ((size_t)(e - p) >= nn) {
        p = memchr(p, n[0], (size_t)(e - p) - nn + 1);
        if (!p) return NULL;
        if (memcmp(p + 1, n + 1, nn - 1) == 0) return p;
        p++;
    }
    return NULL;
}

static vlist *str_split(rstate *r, const val *s, const val *sep, int64_t maxsplit, uint32_t line)
{
    vlist *l = l_new(r, 8);
    if (!sep || sep->t == VT_NONE) {
        uint32_t i = 0;
        size_t k;
        int64_t splits = 0;
        for (;;) {
            while (i < s->n && ws_at(s, i, &k)) i += (uint32_t)k;
            if (i >= s->n) break;
            if (maxsplit >= 0 && splits >= maxsplit) { l_push(r, l, v_str(s->u.s + i, s->n - i)); break; }
            uint32_t j = i;
            while (j < s->n && !ws_at(s, j, &k)) j += (uint32_t)k;
            l_push(r, l, v_str(s->u.s + i, j - i));
            splits++;
            i = j;
        }
        return l;
    }
    if (sep->t != VT_STR) FAIL(line, "TypeError: must be str or None, not %s", py_type(sep));
    if (sep->n == 0) FAIL(line, "ValueError: empty separator");
    uint32_t i = 0;
    int64_t splits = 0;
    for (;;) {
        const uint8_t *hit = NULL;
        if (maxsplit < 0 || splits < maxsplit) hit = mem_find(s->u.s + i, s->n - i, sep->u.s, sep->n);
        if (!hit) { l_push(r, l, v_str(s->u.s + i, s->n - i)); break; }
        uint32_t j = (uint32_t)(hit - s->u.s);
        l_push(r, l, v_str(s->u.s + i, j - i));
        i = j + sep->n;
        splits++;
    }
    return l;
}

static vlist *str_rsplit(rstate *r, const val *s, const val *sep, int64_t maxsplit, uint32_t line)
{
    if (maxsplit < 0) return str_split(r, s, sep, -1, line);
    vlist *rev = l_new(r, 8);
    if (!sep || sep->t == VT_NONE) {
        uint32_t end = s->n;
        int64_t splits = 0;
        for (;;) {
            while (end > 0) { uint32_t k = cp_back(s, end); size_t l; if (!ws_at(s, k, &l)) break; end = k; }
            if (end == 0) break;
            if (splits >= maxsplit) { l_push(r, rev, v_str(s->u.s, end)); break; }
            uint32_t st = end;
            while (st > 0) { uint32_t k = cp_back(s, st); size_t l; if (ws_at(s, k, &l)) break; st = k; }
            l_push(r, rev, v_str(s->u.s + st, end - st));
            splits++;
            end = st;
        }
    } else {
        if (sep->t != VT_STR) FAIL(line, "TypeError: must be str or None, not %s", py_type(sep));
        if (sep->n == 0) FAIL(line, "ValueError: empty separator");
        uint32_t end = s->n;
        int64_t splits = 0;
        while (splits < maxsplit) {
            int64_t j = (int64_t)end - sep->n;
            while (j >= 0 && memcmp(s->u.s + j, sep->u.s, sep->n) != 0) j--;
            if (j < 0) break;
            l_push(r, rev, v_str(s->u.s + j + sep->n, end - (uint32_t)j - sep->n));
            end = (uint32_t)j;
            splits++;
        }
        l_push(r, rev, v_str(s->u.s, end));
    }
    vlist *l = l_new(r, rev->n + 1);
    for (uint32_t i = rev->n; i > 0; i--) l_push(r, l, rev->v[i - 1]);
    return l;
}


static val str_replace(rstate *r, const val *s, const val *a, const val *b, int64_t count, uint32_t line)
{
    if (a->t != VT_STR || b->t != VT_STR) FAIL(line, "TypeError: replace() arguments must be str");
    outbuf o = OB_TEMP;
    if (a->n == 0) {                                            /* python: new before every char and at the end */
        int64_t done = 0;
        for (uint32_t i = 0; i <= s->n; ) {
            if (count < 0 || done < count) { ob_put(r, &o, b->u.s, b->n); done++; }
            if (i == s->n) break;
            size_t l = 1;
            if (!s->ascii) u8_dec(s->u.s + i, s->n - i, &l);
            ob_put(r, &o, s->u.s + i, l);
            i += (uint32_t)l;
        }
        return take(r, &o);
    }
    uint32_t i = 0;
    int64_t done = 0;
    while (i < s->n) {
        const uint8_t *h = (count < 0 || done < count) ? mem_find(s->u.s + i, s->n - i, a->u.s, a->n) : NULL;
        if (!h) break;
        uint32_t j = (uint32_t)(h - s->u.s);
        ob_put(r, &o, s->u.s + i, j - i);
        ob_put(r, &o, b->u.s, b->n);
        i = j + a->n;
        done++;
    }
    ob_put(r, &o, s->u.s + i, s->n - i);
    return take(r, &o);
}

/* python's slice index adjustment for str methods' start / end (code points) */
static void adjust_range(rstate *r, const val *s, const val *st, const val *en, int64_t *a, int64_t *b, uint32_t line)
{
    int64_t n = (int64_t)s_cplen(s);
    *a = 0;
    *b = n;
    if (st && st->t != VT_NONE) { *a = as_int(r, st, line); if (*a < 0) { *a += n; if (*a < 0) *a = 0; } }
    if (en && en->t != VT_NONE) { *b = as_int(r, en, line); if (*b < 0) { *b += n; if (*b < 0) *b = 0; } else if (*b > n) *b = n; }
}

/* ---- sorting (stable, python key semantics) ---- */
typedef struct skey { val k; val v; } skey;
static void sort_keys(rstate *r, skey *a, uint32_t n, int reverse, uint32_t line)
{
    /* merge sort: stable; python's sort with reverse=True keeps equal items in their order too */
    if (n < 2) return;
    skey *tmp = ar_alloc(&r->ar, n * sizeof *tmp);
    for (uint32_t w = 1; w < n; w *= 2) {
        for (uint32_t lo = 0; lo < n; lo += 2 * w) {
            uint32_t mid = lo + w < n ? lo + w : n, hi = lo + 2 * w < n ? lo + 2 * w : n;
            uint32_t i = lo, j = mid, k = lo;
            while (i < mid && j < hi) {
                int c = py_cmp(r, &a[j].k, &a[i].k, line);         /* take j first only when strictly before i */
                int jfirst = reverse ? c > 0 : c < 0;
                tmp[k++] = jfirst ? a[j++] : a[i++];
            }
            while (i < mid) tmp[k++] = a[i++];
            while (j < hi) tmp[k++] = a[j++];
        }
        memcpy(a, tmp, n * sizeof *a);
    }
}

static val ignore_case(rstate *r, const val *v, int case_sensitive)
{
    if (!case_sensitive && v->t == VT_STR) return py_case(r, v, PYCASE_LOWER);
    return *v;
}

/* jinja's make_attrgetter: attribute "a.b.0" (digit parts are ints) or an int; dflt replaces an Undefined */
static val attr_get(ex *e, const val *item, const val *attr, const val *dflt, uint32_t line)
{
    if (!attr || attr->t == VT_NONE) return *item;
    if (attr->t != VT_STR) {
        val x = get_item(e, item, attr, line);
        return dflt && x.t == VT_UNDEF ? *dflt : x;
    }
    val cur = *item;
    uint32_t i = 0;
    while (i <= attr->n) {
        uint32_t j = i;
        while (j < attr->n && attr->u.s[j] != '.') j++;
        val k = v_str(attr->u.s + i, j - i);
        int isnum = j > i;
        for (uint32_t q = i; q < j; q++) if (attr->u.s[q] < '0' || attr->u.s[q] > '9') isnum = 0;
        if (isnum && j - i < 18) { int64_t x = 0; for (uint32_t q = i; q < j; q++) x = x * 10 + (attr->u.s[q] - '0'); k = v_int(x); }
        cur = get_item(e, &cur, &k, line);
        if (dflt && cur.t == VT_UNDEF) cur = *dflt;
        i = j + 1;
    }
    return cur;
}

/* ---- macros ---- */
typedef struct vmac { const node *m; frame *closure; } vmac;

static val eval(ex *e, const node *x);
static void exec_body(ex *e, const node *b);

static void eval_args(ex *e, const node *a, args *out, uint32_t line)
{
    rstate *r = e->r;
    out->np = 0;
    out->nk = 0;
    for (; a; a = a->next) {
        if (a->flags == 1) UNSUP(line, "*args in a call");
        val v = eval(e, a->a);
        if (a->flags == 2 || a->flags == 4) {
            if (a->flags == 2 && v.t != VT_DICT) FAIL(line, "TypeError: argument after ** must be a mapping");
            const vdict *d = a->flags == 2 ? v.u.d : NULL;
            for (uint32_t i = 0; i < (d ? d->n : 1u); i++) {
                val key = d ? d->k[i] : v_str(a->s, a->sn);
                if (key.t != VT_STR) FAIL(line, "TypeError: keywords must be strings");
                for (uint32_t j = 0; j < out->nk; j++)
                    if (out->kl[j] == key.n && !memcmp(out->kn[j], key.u.s, key.n))
                        FAIL(line, "TypeError: multiple values for keyword argument");
                if (out->nk == 16) UNSUP(line, "more than 16 keyword arguments");
                out->kn[out->nk] = key.u.s; out->kl[out->nk] = key.n;
                out->kv[out->nk++] = d ? d->v[i] : v;
            }
        } else {
            if (out->np == 16) UNSUP(line, "more than 16 arguments");
            out->pos[out->np++] = v;
        }
    }
}

static uint32_t name_id(rstate *r, const char *s)
{
    const struct toks_chat *c = r->chat;
    size_t n = strlen(s);
    for (uint32_t i = 0; i < c->n_names; i++) if (c->name_len[i] == n && memcmp(c->names[i], s, n) == 0) return i;
    return UINT32_MAX;
}

static val call_macro(ex *e, const vmac *mac, const args *a, uint32_t line)
{
    rstate *r = e->r;
    const node *m = mac->m;
    if (++r->depth > 64) FAIL(line, "RecursionError: macro recursion too deep");
    frame *f = fr_new(r, mac->closure);
    ex me = {r, f};
    uint32_t np = 0;
    for (const node *p = m->a; p; p = p->next) np++;
    const val *bound[64];
    if (np > 64) UNSUP(line, "a macro with more than 64 parameters");
    for (uint32_t i = 0; i < np; i++) bound[i] = i < a->np ? &a->pos[i] : NULL;
    vdict *kw = NULL;
    const val *caller = NULL;
    for (uint32_t k = 0; k < a->nk; k++) {
        uint32_t i = 0;
        const node *p = m->a;
        for (; p; p = p->next, i++) if (a->kl[k] == p->sn && memcmp(a->kn[k], p->s, p->sn) == 0) break;
        if (p) {
            if (bound[i]) FAIL(line, "TypeError: macro '%.*s' got multiple values for argument '%.*s'", (int)m->sn, (const char *)m->s, (int)p->sn, (const char *)p->s);
            bound[i] = &a->kv[k];
        } else if (a->kl[k] == 6 && memcmp(a->kn[k], "caller", 6) == 0 && (m->flags & 4)) {
            caller = &a->kv[k];
        } else if (m->flags & 2) {
            if (!kw) kw = d_new(r, 4);
            d_set(r, kw, v_str(a->kn[k], a->kl[k]), a->kv[k]);
        } else {
            FAIL(line, "TypeError: macro '%.*s' takes no keyword argument '%.*s'", (int)m->sn, (const char *)m->s, (int)a->kl[k], (const char *)a->kn[k]);
        }
    }
    if (a->np > np && !(m->flags & 1))
        FAIL(line, "TypeError: macro '%.*s' takes not more than %u argument(s)", (int)m->sn, (const char *)m->s, np);
    uint32_t i = 0;
    for (const node *p = m->a; p; p = p->next, i++)
        fr_set(r, f, p->nm, bound[i] ? *bound[i] : p->b ? eval(&me, p->b) : v_undef());
    if (m->flags & 1) {
        vlist *l = l_new(r, 4);
        for (uint32_t k = np; k < a->np; k++) l_push(r, l, a->pos[k]);
        uint32_t id = name_id(r, "varargs");
        if (id != UINT32_MAX) fr_set(r, f, id, v_tuple(l));
    }
    if (m->flags & 2) {
        uint32_t id = name_id(r, "kwargs");
        if (id != UINT32_MAX) fr_set(r, f, id, v_dict(kw ? kw : d_new(r, 1)));
    }
    if (m->flags & 4) {
        uint32_t id = name_id(r, "caller");
        if (id != UINT32_MAX) fr_set(r, f, id, caller ? *caller : v_undef());
    }
    outbuf o = OB_TEMP, *saved = r->out;
    r->out = &o;
    exec_body(&me, m->b);
    r->out = saved;
    val s = take(r, &o);
    r->depth--;
    return s;
}

/* ---- the loop object (jinja's LoopContext: lazy, peeks one item ahead only when asked) ---- */
typedef struct loopst {
    iter        it;
    const node *x;           /* the for statement */
    frame      *scope;       /* the frame it runs in (a recursive loop() call renders there too) */
    uint32_t    i;           /* index0 of the current item */
    uint32_t    depth;       /* 0 at the top */
    val         prev;
    uint8_t     has_prev, has_changed;
    vlist      *ahead;       /* items pulled past the current one */
    uint32_t    ahead_i;
    val         last_changed;
} loopst;

static int loop_raw(ex *e, loopst *L, val *out);
static void assign(ex *e, const node *target, val v, uint32_t line);

static int loop_pull(ex *e, loopst *L, val *out)
{
    if (L->ahead && L->ahead_i < L->ahead->n) { *out = L->ahead->v[L->ahead_i++]; return 1; }
    return loop_raw(e, L, out);
}
static int loop_peek(ex *e, loopst *L, val *out)
{
    if (L->ahead && L->ahead_i < L->ahead->n) { *out = L->ahead->v[L->ahead_i]; return 1; }
    if (!L->it.g && !L->x->e) {                                 /* a plain list: look, don't pull */
        if (L->it.i < L->it.l->n) { *out = L->it.l->v[L->it.i]; return 1; }
        return 0;
    }
    if (!loop_raw(e, L, out)) return 0;
    if (!L->ahead) L->ahead = l_new(e->r, 4);
    l_push(e->r, L->ahead, *out);
    return 1;
}
static int64_t loop_left(ex *e, loopst *L)                    /* items after the current one */
{
    if (!L->it.g && !L->x->e) return (int64_t)(L->it.l->n - L->it.i) + (L->ahead ? L->ahead->n - L->ahead_i : 0);
    val v;
    for (;;) {
        if (!loop_raw(e, L, &v)) break;
        if (!L->ahead) L->ahead = l_new(e->r, 4);
        l_push(e->r, L->ahead, v);
    }
    return L->ahead ? (int64_t)(L->ahead->n - L->ahead_i) : 0;
}

static val loop_attr(ex *e, const val *obj, const uint8_t *a, uint32_t an, uint32_t line)
{
    rstate *r = e->r;
    loopst *L = obj->u.loop;
    uint32_t i = L->i;
    val v;
    (void)line;
#define IS(s) (an == sizeof(s) - 1 && memcmp(a, s, an) == 0)
    if (IS("index")) return v_int(i + 1);
    if (IS("index0")) return v_int(i);
    if (IS("first")) return v_bool(i == 0);
    if (IS("depth")) return v_int(L->depth + 1);
    if (IS("depth0")) return v_int(L->depth);
    if (IS("previtem")) return L->has_prev ? L->prev : v_undef();
    if (IS("last")) return v_bool(!loop_peek(e, L, &v));
    if (IS("nextitem")) return loop_peek(e, L, &v) ? v : v_undef();
    if (IS("length")) return v_int(i + 1 + loop_left(e, L));
    if (IS("revindex")) return v_int(loop_left(e, L) + 1);
    if (IS("revindex0")) return v_int(loop_left(e, L));
    if (IS("cycle")) return v_meth(r, *obj, M_CYCLE);
    if (IS("changed")) return v_meth(r, *obj, M_CHANGED);
#undef IS
    return v_undef();
}

static void run_loop(ex *e, const node *x, const val *itv, uint32_t depth);

static val call_filter(ex *e, int id, const val *v, const args *a, uint32_t line);
static int run_test(ex *e, int id, const val *v, const args *a, uint32_t line);

/* ---- generators: next() ---- */
static int gen_next(ex *e, vgen *g, val *out)
{
    rstate *r = e->r;
    if (g->done) return 0;
    if (!g->started) {
        g->started = 1;
        if ((g->kind == G_SELECT || g->kind == G_MAP_FILTER || g->kind == G_MAP_ATTR) && !py_truth(&g->src)) {
            g->done = 1;                                         /* jinja: `if value:` before iterating */
            return 0;
        }
        if (g->id == -2) unknown_name(r, g->name.u.s, g->name.n, g->line, g->kind == G_SELECT);
        if (g->kind == G_ITEMS) {
            if (g->src.t == VT_UNDEF) { g->done = 1; return 0; }
            if (g->src.t != VT_DICT) FAIL(g->line, "TypeError: Can only get item pairs from a mapping.");
            g->it.l = dict_part(r, g->src.u.d, 0);
            g->it.i = 0;
        } else {
            it_open(e, &g->it, &g->src, g->line);
        }
        if (g->kind == G_UNIQUE) g->seen = l_new(r, 8);
    }
    val x;
    while (it_next(e, &g->it, &x)) {
        switch (g->kind) {
        case G_LIST: case G_ITEMS: *out = x; return 1;
        case G_SELECT: {
            val t = g->attr_mode ? attr_get(e, &x, &g->attr, NULL, g->line) : x;
            int ok = g->id < 0 ? py_truth(&t) : run_test(e, g->id, &t, g->a, g->line);
            if (ok == g->want) { *out = x; return 1; }
            break;
        }
        case G_MAP_FILTER: *out = call_filter(e, g->id, &x, g->a, g->line); return 1;
        case G_MAP_ATTR: *out = attr_get(e, &x, &g->attr, g->dflt.t == VT_UNDEF ? NULL : &g->dflt, g->line); return 1;
        case G_UNIQUE: {
            val k = attr_get(e, &x, &g->attr, NULL, g->line);
            k = ignore_case(r, &k, g->case_s);
            if (!hashable(&k)) FAIL(g->line, "TypeError: unhashable type: '%s'", py_type(&k));
            int dup = 0;
            for (uint32_t j = 0; j < g->seen->n && !dup; j++) dup = py_eq(&g->seen->v[j], &k);
            if (!dup) { l_push(r, g->seen, k); *out = x; return 1; }
            break;
        }
        default: break;
        }
    }
    g->done = 1;
    return 0;
}

/* ---- markup ---- */
static val markup_escape(rstate *r, const val *v)
{
    if (v->t == VT_STR && v->aux == 1) return *v;
    val s = py_to_str(r, v);
    outbuf o = OB_TEMP;
    for (uint32_t i = 0; i < s.n; i++) {
        uint8_t c = s.u.s[i];
        if (c == '&') ob_put(r, &o, "&amp;", 5);
        else if (c == '<') ob_put(r, &o, "&lt;", 4);
        else if (c == '>') ob_put(r, &o, "&gt;", 4);
        else if (c == '"') ob_put(r, &o, "&#34;", 5);
        else if (c == '\'') ob_put(r, &o, "&#39;", 5);
        else ob_putc(r, &o, c);
    }
    val res = take(r, &o);
    res.aux = 1;
    return res;
}

/* ---- calls ---- */
static val do_tojson(ex *e, const val *v, const args *a, uint32_t line)
{
    rstate *r = e->r;
    const val *ea = arg(a, 0, "ensure_ascii"), *ind = arg(a, 1, "indent"), *seps = arg(a, 2, "separators"),
              *sk = arg(a, 3, "sort_keys");
    int ensure_ascii = ea ? py_truth(ea) : 0;
    const char *item_sep = ind && ind->t != VT_NONE ? "," : ", ", *key_sep = ": ";
    char isb[64], ksb[64];
    if (seps && seps->t != VT_NONE) {
        if ((seps->t != VT_LIST && seps->t != VT_TUPLE) || seps->u.l->n != 2 || seps->u.l->v[0].t != VT_STR
            || seps->u.l->v[1].t != VT_STR || seps->u.l->v[0].n >= sizeof isb || seps->u.l->v[1].n >= sizeof ksb)
            FAIL(line, "ValueError: bad separators");
        memcpy(isb, seps->u.l->v[0].u.s, seps->u.l->v[0].n); isb[seps->u.l->v[0].n] = 0;
        memcpy(ksb, seps->u.l->v[1].u.s, seps->u.l->v[1].n); ksb[seps->u.l->v[1].n] = 0;
        item_sep = isb; key_sep = ksb;
    }
    if (ind && ind->t != VT_NONE && ind->t != VT_INT && ind->t != VT_STR) FAIL(line, "TypeError: bad indent");
    outbuf o = OB_TEMP;
    py_json(r, &o, v, ensure_ascii, ind, item_sep, key_sep, sk ? py_truth(sk) : 0, 0, line);
    return take(r, &o);
}

static int str_findx(rstate *r, const val *s, const val *sub, const args *a, int rev, int64_t *pos, uint32_t line)
{
    int64_t st, en;
    adjust_range(r, s, a->np > 1 ? &a->pos[1] : NULL, a->np > 2 ? &a->pos[2] : NULL, &st, &en, line);
    int64_t n = (int64_t)s_cplen(s);
    if (st > n) return 0;
    if (en - st < (int64_t)s_cplen(sub)) { if (sub->n == 0 && en >= st) { *pos = rev ? en : st; return 1; } return 0; }
    uint32_t bs = cp_off(s, (uint64_t)st), be = cp_off(s, (uint64_t)en);
    int64_t hit = -1;
    if (rev) {
        for (int64_t i = (int64_t)be - sub->n; i >= (int64_t)bs; i--)
            if (memcmp(s->u.s + i, sub->u.s, sub->n) == 0 && (s->ascii || (s->u.s[i] & 0xC0) != 0x80)) { hit = i; break; }
    } else {
        const uint8_t *h = mem_find(s->u.s + bs, be - bs, sub->u.s, sub->n);
        if (h) hit = h - s->u.s;
    }
    if (hit < 0) return 0;
    if (!s->ascii) { val pre = v_str(s->u.s, (uint64_t)hit); hit = (int64_t)s_cplen(&pre); }
    *pos = hit;
    return 1;
}

static val call_method_(ex *e, const vmeth *m, const args *a, uint32_t line);

/* Markup's str methods return Markup (a str, or the strs of a list / tuple) */
static val markup_mark(rstate *r, val v)
{
    if (v.t == VT_STR) { v.aux = 1; return v; }
    if (v.t == VT_LIST || v.t == VT_TUPLE) {
        vlist *l = l_new(r, v.u.l->n + 1);
        for (uint32_t i = 0; i < v.u.l->n; i++) l_push(r, l, markup_mark(r, v.u.l->v[i]));
        val o = v_list(l);
        o.t = v.t;
        return o;
    }
    return v;
}

static val call_method(ex *e, const vmeth *m, const args *a, uint32_t line)
{
    val v = call_method_(e, m, a, line);
    if (m->self.t == VT_STR && m->self.aux == 1 && m->id >= M_STRIP && m->id <= M_RPARTITION
        && (m->id < M_FIND || m->id > M_COUNT) && (m->id < M_ISDIGIT || m->id > M_ISASCII))
        v = markup_mark(e->r, v);
    return v;
}

static val call_method_(ex *e, const vmeth *m, const args *a, uint32_t line)
{
    rstate *r = e->r;
    const val *s = &m->self;
    const val *a0 = a->np > 0 ? &a->pos[0] : NULL, *a1 = a->np > 1 ? &a->pos[1] : NULL;
    if (s->t == VT_STR && s->aux == 1 && (m->id == M_FORMAT || m->id == M_JOIN || m->id == M_REPLACE || m->id == M_PARTITION
                                         || m->id == M_RPARTITION))
        UNSUP(line, "a method of a Markup string that escapes its arguments");
    switch (m->id) {
    case M_STRIP: case M_LSTRIP: case M_RSTRIP: {
        if (a0 && a0->t != VT_NONE && a0->t != VT_STR) FAIL(line, "TypeError: strip arg must be None or str");
        return str_strip(s, m->id == M_STRIP ? 3 : m->id == M_LSTRIP ? 1 : 2, a0 && a0->t == VT_STR ? a0 : NULL);
    }
    case M_SPLIT: case M_RSPLIT: {
        const val *sep = arg(a, 0, "sep"), *ms = arg(a, 1, "maxsplit");
        int64_t mx = ms ? as_int(r, ms, line) : -1;
        return v_list(m->id == M_SPLIT ? str_split(r, s, sep, mx, line) : str_rsplit(r, s, sep, mx, line));
    }
    case M_STARTSWITH: case M_ENDSWITH: {
        if (!a0) FAIL(line, "TypeError: startswith takes at least 1 argument");
        int64_t st, en;
        adjust_range(r, s, a1, a->np > 2 ? &a->pos[2] : NULL, &st, &en, line);
        if (st > (int64_t)s_cplen(s)) return v_bool(0);
        uint32_t bs = cp_off(s, (uint64_t)st), be = cp_off(s, (uint64_t)(en > st ? en : st));
        val sub = v_str(s->u.s + bs, be - bs);
        int end = m->id == M_ENDSWITH;
        const val *alts = a0;
        uint32_t n = 1;
        if (a0->t == VT_TUPLE) { alts = a0->u.l->v; n = a0->u.l->n; }
        else if (a0->t != VT_STR) FAIL(line, "TypeError: startswith first arg must be str or a tuple of str");
        for (uint32_t i = 0; i < n; i++) {
            const val *p = &alts[i];
            if (p->t != VT_STR) FAIL(line, "TypeError: tuple for startswith must only contain str");
            if (en < st) continue;
            if (p->n <= sub.n && memcmp(sub.u.s + (end ? sub.n - p->n : 0), p->u.s, p->n) == 0) return v_bool(1);
        }
        return v_bool(0);
    }
    case M_REPLACE: {
        if (!a0 || !a1) FAIL(line, "TypeError: replace expected at least 2 arguments");
        const val *c = arg(a, 2, "count");
        return str_replace(r, s, a0, a1, c ? as_int(r, c, line) : -1, line);
    }
    case M_UPPER: return py_case(r, s, PYCASE_UPPER);
    case M_LOWER: return py_case(r, s, PYCASE_LOWER);
    case M_TITLE: return py_case(r, s, PYCASE_TITLE);
    case M_CAPITALIZE: return py_case(r, s, PYCASE_CAPITALIZE);
    case M_FIND: case M_RFIND: case M_INDEX: case M_RINDEX: {
        if (!a0 || a0->t != VT_STR) FAIL(line, "TypeError: must be str, not %s", a0 ? py_type(a0) : "nothing");
        int64_t pos;
        int rev = m->id == M_RFIND || m->id == M_RINDEX;
        if (!str_findx(r, s, a0, a, rev, &pos, line)) {
            if (m->id == M_INDEX || m->id == M_RINDEX) FAIL(line, "ValueError: substring not found");
            return v_int(-1);
        }
        return v_int(pos);
    }
    case M_COUNT: {
        if (!a0 || a0->t != VT_STR) FAIL(line, "TypeError: must be str, not %s", a0 ? py_type(a0) : "nothing");
        int64_t st, en;
        adjust_range(r, s, a1, a->np > 2 ? &a->pos[2] : NULL, &st, &en, line);
        if (st > (int64_t)s_cplen(s)) return v_int(0);
        if (a0->n == 0) return v_int(en >= st ? en - st + 1 : 0);
        if (en <= st) return v_int(0);
        uint32_t bs = cp_off(s, (uint64_t)st), be = cp_off(s, (uint64_t)en);
        int64_t k = 0;
        for (const uint8_t *p = s->u.s + bs, *h; (h = mem_find(p, (uint32_t)(s->u.s + be - p), a0->u.s, a0->n)); ) { k++; p = h + a0->n; }
        return v_int(k);
    }
    case M_JOIN: {
        if (!a0) FAIL(line, "TypeError: join() takes exactly one argument");
        const vlist *it = drain(e, a0, line);
        outbuf o = OB_TEMP;
        for (uint32_t i = 0; i < it->n; i++) {
            if (it->v[i].t != VT_STR) { ob_free(&o); FAIL(line, "TypeError: sequence item %u: expected str instance, %s found", i, py_type(&it->v[i])); }
            if (i) ob_put(r, &o, s->u.s, s->n);
            ob_put(r, &o, it->v[i].u.s, it->v[i].n);
        }
        return take(r, &o);
    }
    case M_SPLITLINES: {
        int keep = a0 ? py_truth(a0) : 0;
        const val *ke = kwarg(a, "keepends");
        if (ke) keep = py_truth(ke);
        vlist *l = l_new(r, 8);
        uint32_t i = 0, st = 0;
        while (i < s->n) {
            size_t k;
            uint32_t c = u8_dec(s->u.s + i, s->n - i, &k);
            int br = c == '\n' || c == '\r' || c == 0x0B || c == 0x0C || c == 0x1C || c == 0x1D || c == 0x1E || c == 0x85
                  || c == 0x2028 || c == 0x2029;
            if (br) {
                uint32_t eol = i;
                i += (uint32_t)k;
                if (c == '\r' && i < s->n && s->u.s[i] == '\n') i++;
                l_push(r, l, v_str(s->u.s + st, (keep ? i : eol) - st));
                st = i;
            } else {
                i += (uint32_t)k;
            }
        }
        if (st < s->n) l_push(r, l, v_str(s->u.s + st, s->n - st));
        return v_list(l);
    }
    case M_ISDIGIT: return v_bool(py_is(s, PYIS_DIGIT));
    case M_ISALPHA: return v_bool(py_is(s, PYIS_ALPHA));
    case M_ISALNUM: return v_bool(py_is(s, PYIS_ALNUM));
    case M_ISSPACE: return v_bool(py_is(s, PYIS_SPACE));
    case M_ISUPPER: return v_bool(py_is(s, PYIS_UPPER));
    case M_ISLOWER: return v_bool(py_is(s, PYIS_LOWER));
    case M_ISDECIMAL: return v_bool(py_is(s, PYIS_DECIMAL));
    case M_ISNUMERIC: return v_bool(py_is(s, PYIS_NUMERIC));
    case M_ISTITLE: return v_bool(py_is(s, PYIS_TITLE));
    case M_ISPRINTABLE: return v_bool(py_is(s, PYIS_PRINTABLE));
    case M_ISASCII: return v_bool(py_is(s, PYIS_ASCII));
    case M_REMOVEPREFIX: case M_REMOVESUFFIX: {
        if (!a0 || a0->t != VT_STR) FAIL(line, "TypeError: removeprefix arg must be str");
        if (a0->n > s->n) return *s;
        if (m->id == M_REMOVEPREFIX) return memcmp(s->u.s, a0->u.s, a0->n) == 0 ? v_str(s->u.s + a0->n, s->n - a0->n) : *s;
        return memcmp(s->u.s + s->n - a0->n, a0->u.s, a0->n) == 0 ? v_str(s->u.s, s->n - a0->n) : *s;
    }
    case M_PARTITION: case M_RPARTITION: {
        if (!a0 || a0->t != VT_STR) FAIL(line, "TypeError: must be str");
        if (a0->n == 0) FAIL(line, "ValueError: empty separator");
        int64_t hit = -1;
        if (m->id == M_PARTITION) { const uint8_t *h = mem_find(s->u.s, s->n, a0->u.s, a0->n); if (h) hit = h - s->u.s; }
        else for (int64_t i = (int64_t)s->n - a0->n; i >= 0; i--) if (memcmp(s->u.s + i, a0->u.s, a0->n) == 0) { hit = i; break; }
        vlist *t = l_new(r, 3);
        val empty = v_str(s->u.s, 0);
        if (hit < 0) {
            if (m->id == M_PARTITION) { l_push(r, t, *s); l_push(r, t, empty); l_push(r, t, empty); }
            else { l_push(r, t, empty); l_push(r, t, empty); l_push(r, t, *s); }
        } else {
            l_push(r, t, v_str(s->u.s, (uint64_t)hit));
            l_push(r, t, *a0);
            l_push(r, t, v_str(s->u.s + hit + a0->n, s->n - (uint64_t)hit - a0->n));
        }
        return v_tuple(t);
    }
    case M_FORMAT: {
        outbuf o = OB_TEMP;
        uint32_t auto_i = 0;
        for (uint32_t i = 0; i < s->n; i++) {
            uint8_t c = s->u.s[i];
            if (c == '{' && i + 1 < s->n && s->u.s[i + 1] == '{') { ob_putc(r, &o, '{'); i++; continue; }
            if (c == '}' && i + 1 < s->n && s->u.s[i + 1] == '}') { ob_putc(r, &o, '}'); i++; continue; }
            if (c == '}') { ob_free(&o); FAIL(line, "ValueError: Single '}' encountered in format string"); }
            if (c != '{') { ob_putc(r, &o, c); continue; }
            uint32_t j = i + 1;
            while (j < s->n && s->u.s[j] != '}') j++;
            if (j >= s->n) { ob_free(&o); FAIL(line, "ValueError: Single '{' encountered in format string"); }
            const uint8_t *f = s->u.s + i + 1;
            uint32_t fn = j - i - 1;
            for (uint32_t k = 0; k < fn; k++)
                if (f[k] == ':' || f[k] == '!' || f[k] == '.' || f[k] == '[' || f[k] == '{') { ob_free(&o); UNSUP(line, "str.format field '%.*s'", (int)fn, (const char *)f); }
            const val *v = NULL;
            if (fn == 0) { if (auto_i >= a->np) { ob_free(&o); FAIL(line, "IndexError: Replacement index %u out of range", auto_i); } v = &a->pos[auto_i++]; }
            else if (f[0] >= '0' && f[0] <= '9') {
                uint32_t k = 0;
                for (uint32_t q = 0; q < fn; q++) {
                    if (f[q] < '0' || f[q] > '9') { ob_free(&o); UNSUP(line, "str.format field '%.*s'", (int)fn, (const char *)f); }
                    k = k * 10 + (uint32_t)(f[q] - '0');
                }
                if (k >= a->np) { ob_free(&o); FAIL(line, "IndexError: Replacement index %u out of range", k); }
                v = &a->pos[k];
            } else {
                for (uint32_t q = 0; q < a->nk && !v; q++) if (a->kl[q] == fn && memcmp(a->kn[q], f, fn) == 0) v = &a->kv[q];
                if (!v) { ob_free(&o); FAIL(line, "KeyError: '%.*s'", (int)fn, (const char *)f); }
            }
            py_str(r, &o, v);
            i = j;
        }
        return take(r, &o);
    }
    case M_ITEMS: case M_KEYS: case M_VALUES: {
        val v = v_undef();
        v.t = VT_VIEW;
        v.aux = (uint16_t)(m->id - M_ITEMS);
        v.u.d = s->u.d;
        return v;
    }
    case M_GET: {
        if (!a0) FAIL(line, "TypeError: get expected at least 1 argument");
        if (!hashable(a0)) FAIL(line, "TypeError: unhashable type: '%s'", py_type(a0));
        val *v = d_get(s->u.d, a0);
        return v ? *v : a1 ? *a1 : v_none();
    }
    case M_COPY: {
        vdict *d = d_new(r, s->u.d->n + 1);
        for (uint32_t i = 0; i < s->u.d->n; i++) d_set(r, d, s->u.d->k[i], s->u.d->v[i]);
        return v_dict(d);
    }
    case M_LINDEX: case M_LCOUNT: {
        if (!a0) FAIL(line, "TypeError: missing argument");
        int64_t k = 0;
        for (uint32_t i = 0; i < s->u.l->n; i++) {
            if (py_eq(&s->u.l->v[i], a0)) { if (m->id == M_LINDEX) return v_int(i); k++; }
        }
        if (m->id == M_LINDEX) FAIL(line, "ValueError: value is not in list");
        return v_int(k);
    }
    case M_LCOPY: {
        vlist *l = l_new(r, s->u.l->n + 1);
        for (uint32_t i = 0; i < s->u.l->n; i++) l_push(r, l, s->u.l->v[i]);
        return v_list(l);
    }
    case M_CYCLE:
        if (a->np == 0) FAIL(line, "TypeError: no items for cycling given");
        return a->pos[s->u.loop->i % a->np];
    case M_CHANGED: {
        loopst *L = s->u.loop;
        vlist *t = l_new(r, a->np + 1);
        for (uint32_t i = 0; i < a->np; i++) l_push(r, t, a->pos[i]);
        val now = v_list(t);
        if (L->has_changed && py_eq(&L->last_changed, &now)) return v_bool(0);
        L->last_changed = now;
        L->has_changed = 1;
        return v_bool(1);
    }
    default: UNSUP(line, "method");
    }
}

static val new_range(rstate *r, int64_t a, int64_t b, int64_t step)
{
    vrange *g = ar_alloc(&r->ar, sizeof *g);
    g->start = a; g->stop = b; g->step = step;
    val v = v_undef();
    v.t = VT_RANGE;
    v.u.rg = g;
    return v;
}

static val call_value(ex *e, const val *fn, const args *a, uint32_t line)
{
    rstate *r = e->r;
    switch (fn->t) {
    case VT_MACRO: return call_macro(e, fn->u.macro, a, line);
    case VT_METHOD: return call_method(e, fn->u.m, a, line);
    case VT_LOOP: {
        loopst *L = fn->u.loop;
        if (!(L->x->flags & 1)) FAIL(line, "TypeError: The loop must be marked as 'recursive' to call it.");
        if (a->np != 1 || a->nk) FAIL(line, "TypeError: loop() takes one iterable");
        if (++r->depth > 64) FAIL(line, "RecursionError: recursive loop too deep");
        outbuf o = OB_TEMP, *saved = r->out;
        r->out = &o;
        ex se = {r, L->scope};
        run_loop(&se, L->x, &a->pos[0], L->depth + 1);
        r->out = saved;
        r->depth--;
        return take(r, &o);
    }
    case VT_FUNC:
        switch (fn->aux) {
        case FN_RAISE: {
            val m = a->np ? py_to_str(r, &a->pos[0]) : v_cstr("");
            r_fail(r, TOKS_CHAT_E_RAISE, line, "%.*s", (int)m.n, (const char *)m.u.s);
        }
        case FN_STRFTIME: {
            if (a->np != 1 || a->pos[0].t != VT_STR) FAIL(line, "TypeError: strftime_now(format)");
            struct tm tmv;
            if (!c_tm(r->now ? r->now : (int64_t)time(NULL), r->now != 0, &tmv)) UNSUP(line, "strftime_now: time out of range");
            char fmt[256], buf[8192];                           /* 127 directives of at most ~30 bytes each */
            if (a->pos[0].n >= sizeof fmt) UNSUP(line, "strftime format longer than 255 bytes");
            memcpy(fmt, a->pos[0].u.s, a->pos[0].n);
            fmt[a->pos[0].n] = 0;
            for (uint32_t i = 0; i + 1 < a->pos[0].n; i++) {       /* python formats %f %z %Z itself; C differs */
                if (fmt[i] != '%') continue;
                char c = fmt[++i];
                if (!strchr("aAbBcdHIjmMpSUwWxXyY%", c)) UNSUP(line, "strftime directive %%%c", c);
            }
            size_t n = c_strftime(buf, sizeof buf, fmt, &tmv);
            if (n == 0 && a->pos[0].n) UNSUP(line, "strftime_now result longer than %zu bytes", sizeof buf - 1);
            return v_strn(r, (const uint8_t *)buf, n);
        }
        case FN_RANGE: {
            int64_t st = 0, sp, step = 1;
            if (a->nk) FAIL(line, "TypeError: range() takes no keyword arguments");
            if (a->np == 1) sp = as_int(r, &a->pos[0], line);
            else if (a->np == 2 || a->np == 3) { st = as_int(r, &a->pos[0], line); sp = as_int(r, &a->pos[1], line); if (a->np == 3) step = as_int(r, &a->pos[2], line); }
            else FAIL(line, "TypeError: range expected 1 to 3 arguments");
            if (step == 0) FAIL(line, "ValueError: range() arg 3 must not be zero");
            return new_range(r, st, sp, step);
        }
        case FN_NAMESPACE: case FN_DICT: {
            vdict *d = d_new(r, a->nk + 4);
            if (a->np > 1) FAIL(line, "TypeError: dict expected at most 1 argument, got %u", a->np);
            if (a->np == 1 && a->pos[0].t == VT_DICT)
                for (uint32_t i = 0; i < a->pos[0].u.d->n; i++) d_set(r, d, a->pos[0].u.d->k[i], a->pos[0].u.d->v[i]);
            else if (a->np == 1) {
                const vlist *it = drain(e, &a->pos[0], line);
                for (uint32_t i = 0; i < it->n; i++) {
                    val p = it->v[i];
                    if (p.t != VT_LIST && p.t != VT_TUPLE) {
                        if (p.t == VT_STR || p.t == VT_DICT || p.t == VT_GEN || p.t == VT_VIEW || p.t == VT_RANGE) p = v_list((vlist *)drain(e, &p, line));
                        else FAIL(line, "TypeError: cannot convert dictionary update sequence element #%u to a sequence", i);
                    }
                    if (p.u.l->n != 2) FAIL(line, "ValueError: dictionary update sequence element #%u has length %u; 2 is required", i, p.u.l->n);
                    if (!hashable(&p.u.l->v[0])) FAIL(line, "TypeError: unhashable type: '%s'", py_type(&p.u.l->v[0]));
                    d_set(r, d, p.u.l->v[0], p.u.l->v[1]);
                }
            }
            for (uint32_t i = 0; i < a->nk; i++) d_set(r, d, v_str(a->kn[i], a->kl[i]), a->kv[i]);
            val v = v_dict(d);
            if (fn->aux == FN_NAMESPACE) v.t = VT_NS;
            return v;
        }
        case FN_LIPSUM: case FN_CYCLER: case FN_JOINER: UNSUP(line, "global '%s'", fn_names[fn->aux]);
        default: break;
        }
        UNSUP(line, "global function");
    case VT_UNDEF: undef_fail(r, fn, line, "calling");
    default: FAIL(line, "TypeError: '%s' object is not callable", py_type(fn));
    }
}

/* ---- filters ---- */
static val do_int(ex *e, const val *v, const args *a, uint32_t line)
{
    rstate *r = e->r;
    const val *dv = arg(a, 0, "default"), *bv = arg(a, 1, "base");
    val dflt = dv ? *dv : v_int(0);
    int64_t base = bv ? as_int(r, bv, line) : 10;
    val out;
    switch (v->t) {
    case VT_UNDEF: undef_fail(r, v, line, "int() of");
    case VT_INT: case VT_BIGINT: return *v;
    case VT_BOOL: return v_int(v->u.i);
    case VT_FLOAT: {
        double f = v->u.f;
        if (isnan(f)) return dflt;                              /* int(nan): ValueError -> int(float(nan)) -> default */
        if (isinf(f)) FAIL(line, "OverflowError: cannot convert float infinity to integer");
        double t = trunc(f);
        if (t >= -9.2e18 && t <= 9.2e18) return v_int((int64_t)t);
        char b[400];
        int n = c_snprintf(b, sizeof b, "%.0f", t);
        val s = v_strn(r, (const uint8_t *)b, (size_t)n);
        s.t = VT_BIGINT;
        return s;
    }
    case VT_STR: {
        int rc = py_parse_int(r, v, base, &out);
        if (rc == 0) return out;
        if (rc == -3) UNSUP(line, "int() of a big number in base %lld", (long long)base);
        if (rc == -2) FAIL(line, "ValueError: int() base must be >= 2 and <= 36, or 0");
        double f;
        if (py_parse_float(r, v, &f) == 0 && isfinite(f)) {    /* int(float(value)); its OverflowError: default */
            val fv = v_float(f);
            return do_int(e, &fv, a, line);
        }
        return dflt;
    }
    default: return dflt;
    }
}

static val do_float(ex *e, const val *v, const args *a, uint32_t line)
{
    rstate *r = e->r;
    const val *dv = arg(a, 0, "default");
    val dflt = dv ? *dv : v_float(0.0);
    switch (v->t) {
    case VT_UNDEF: undef_fail(r, v, line, "float() of");
    case VT_FLOAT: return *v;
    case VT_INT: case VT_BOOL: return v_float((double)v->u.i);
    case VT_BIGINT: return v_float(c_strtod((const char *)v_strn(r, v->u.s, v->n).u.s, NULL));
    case VT_STR: { double f; return py_parse_float(r, v, &f) == 0 ? v_float(f) : dflt; }
    default: return dflt;
    }
}

static val do_round(ex *e, const val *v, const args *a, uint32_t line)
{
    rstate *r = e->r;
    const val *pr = arg(a, 0, "precision"), *me = arg(a, 1, "method");
    int64_t p = pr ? as_int(r, pr, line) : 0;
    int method = 0;                                             /* 0 common 1 ceil 2 floor */
    if (me) {
        if (me->t == VT_STR && me->n == 4 && memcmp(me->u.s, "ceil", 4) == 0) method = 1;
        else if (me->t == VT_STR && me->n == 5 && memcmp(me->u.s, "floor", 5) == 0) method = 2;
        else if (!(me->t == VT_STR && me->n == 6 && memcmp(me->u.s, "common", 6) == 0))
            FAIL(line, "FilterArgumentError: method must be common, ceil or floor");
    }
    if (v->t == VT_UNDEF) undef_fail(r, v, line, "round() of");
    if (v->t != VT_INT && v->t != VT_BOOL && v->t != VT_FLOAT) {
        if (v->t == VT_BIGINT) UNSUP(line, "round() of an integer beyond 64 bits");
        FAIL(line, "TypeError: type %s doesn't define __round__ method", py_type(v));
    }
    if (method) {                                               /* math.ceil/floor(value * 10**p) / 10**p */
        double x = v->t == VT_FLOAT ? v->u.f : (double)v->u.i, scale;
        if (p >= 0) {
            if (p > 22) UNSUP(line, "round(precision > 22, method)");
            int64_t s10 = 1;
            for (int64_t i = 0; i < p; i++) s10 *= 10;
            scale = (double)s10;
            if (v->t != VT_FLOAT) {                             /* int * int stays exact */
                int64_t prod;
                if (__builtin_mul_overflow(v->u.i, s10, &prod)) UNSUP(line, "integer beyond 64 bits");
                return v_float((double)prod / scale);
            }
        } else {
            scale = pow(10.0, (double)p);
        }
        double y = x * scale;
        if (!isfinite(y)) FAIL(line, "OverflowError: cannot convert float infinity to integer");
        double c = method == 1 ? ceil(y) : floor(y);
        if (fabs(c) >= 9.007199254740992e15) UNSUP(line, "round(method) of a large value");
        return v_float(c / scale);
    }
    if (v->t != VT_FLOAT) {                                     /* round(int, p): an int */
        if (p >= 0) return v_int(v->u.i);
        if (p < -18) return v_int(0);
        int64_t s10 = 1;
        for (int64_t i = 0; i < -p; i++) s10 *= 10;
        int64_t x = v->u.i, q = x / s10, m = x % s10;
        if (m < 0) { q--; m += s10; }
        if (2 * m > s10 || (2 * m == s10 && (q & 1))) q++;
        int64_t res;
        if (__builtin_mul_overflow(q, s10, &res)) UNSUP(line, "integer beyond 64 bits");
        return v_int(res);
    }
    double x = v->u.f;
    if (!isfinite(x) || p > 323) return v_float(x);
    if (p < 0) UNSUP(line, "round(float, negative precision)");
    char b[400];
    c_snprintf(b, sizeof b, "%.*f", (int)p, x);                 /* correctly rounded, ties to even, as python */
    double y = c_strtod(b, NULL);
    if (y == 0) y = copysign(0.0, x);
    return v_float(y);
}

static val do_indent(ex *e, const val *v, const args *a, uint32_t line)
{
    rstate *r = e->r;
    const val *w = arg(a, 0, "width"), *fi = arg(a, 1, "first"), *bl = arg(a, 2, "blank");
    if (v->t == VT_UNDEF) undef_fail(r, v, line, "indent of");
    if (v->t != VT_STR) FAIL(line, "TypeError: unsupported operand type(s) for +=: '%s' and 'str'", py_type(v));
    val pad;
    if (w && w->t == VT_STR) pad = *w;
    else {
        int64_t k = w ? as_int(r, w, line) : 4;
        if (k > 10000) UNSUP(line, "indent wider than 10000");
        uint8_t *sp = ar_alloc(&r->ar, (size_t)(k > 0 ? k : 0) + 1);
        for (int64_t i = 0; i < k; i++) sp[i] = ' ';
        pad = v_str(sp, (size_t)(k > 0 ? k : 0));
    }
    int first = fi && py_truth(fi), blank = bl && py_truth(bl);
    if (v->aux == 1) {                                          /* Markup: the indention is escaped */
        for (uint32_t i = 0; i < pad.n; i++)
            if (strchr("&<>\"'", pad.u.s[i])) UNSUP(line, "indent of a Markup string with markup characters in the indention");
    }
    /* s += "\n"; lines = s.splitlines(); blank: ("\n" + pad).join(lines); else the first line, then "\n" + each
     * later line with pad unless it is empty; first: pad before all */
    uint8_t *sn = ar_alloc(&r->ar, (size_t)v->n + 2);
    memcpy(sn, v->u.s, v->n);
    sn[v->n] = '\n';
    vmeth m = {v_str(sn, (size_t)v->n + 1), M_SPLITLINES};
    args none = {0};
    val lv = call_method(e, &m, &none, line);
    const vlist *lines = lv.u.l;
    outbuf o = OB_TEMP;
    if (first) ob_put(r, &o, pad.u.s, pad.n);
    for (uint32_t i = 0; i < lines->n; i++) {
        const val *ln = &lines->v[i];
        if (i) {
            ob_putc(r, &o, '\n');
            if (blank || ln->n) ob_put(r, &o, pad.u.s, pad.n);
        }
        ob_put(r, &o, ln->u.s, ln->n);
    }
    val res = take(r, &o);
    res.aux = v->aux;
    return res;
}

static val sort_like(ex *e, int id, const val *v, const args *a, uint32_t line)
{
    rstate *r = e->r;
    if (id == F_DICTSORT) {
        const val *cs = arg(a, 0, "case_sensitive"), *by = arg(a, 1, "by"), *rv = arg(a, 2, "reverse");
        int case_s = cs ? py_truth(cs) : 0, byv = 0;
        if (by) {
            if (by->t == VT_STR && by->n == 5 && memcmp(by->u.s, "value", 5) == 0) byv = 1;
            else if (!(by->t == VT_STR && by->n == 3 && memcmp(by->u.s, "key", 3) == 0))
                FAIL(line, "FilterArgumentError: You can only sort by either \"key\" or \"value\"");
        }
        if (v->t == VT_UNDEF) undef_fail(r, v, line, "items of");
        if (v->t != VT_DICT) FAIL(line, "AttributeError: '%s' object has no attribute 'items'", py_type(v));
        uint32_t n = v->u.d->n;
        skey *k = ar_alloc(&r->ar, (n + 1) * sizeof *k);
        for (uint32_t i = 0; i < n; i++) {
            vlist *t = l_new(r, 2);
            l_push(r, t, v->u.d->k[i]); l_push(r, t, v->u.d->v[i]);
            k[i].v = v_tuple(t);
            k[i].k = ignore_case(r, byv ? &v->u.d->v[i] : &v->u.d->k[i], case_s);
        }
        sort_keys(r, k, n, rv && py_truth(rv), line);
        vlist *l = l_new(r, n + 1);
        for (uint32_t i = 0; i < n; i++) l_push(r, l, k[i].v);
        return v_list(l);
    }
    if (id == F_SORT) {
        const val *rv = arg(a, 0, "reverse"), *cs = arg(a, 1, "case_sensitive"), *at = arg(a, 2, "attribute");
        int case_s = cs ? py_truth(cs) : 0;
        const vlist *it = drain(e, v, line);
        uint32_t n = it->n;
        skey *k = ar_alloc(&r->ar, (n + 1) * sizeof *k);
        /* make_multi_attrgetter: "a,b" sorts by [item.a, item.b] */
        uint32_t nparts = 1;
        if (at && at->t == VT_STR) for (uint32_t i = 0; i < at->n; i++) nparts += at->u.s[i] == ',';
        for (uint32_t i = 0; i < n; i++) {
            k[i].v = it->v[i];
            if (nparts == 1) {
                val key = attr_get(e, &it->v[i], at, NULL, line);
                k[i].k = ignore_case(r, &key, case_s);
            } else {
                vlist *kl = l_new(r, nparts);
                uint32_t st = 0;
                for (uint32_t j = 0; j <= at->n; j++) {
                    if (j < at->n && at->u.s[j] != ',') continue;
                    val part = v_str(at->u.s + st, j - st);
                    val key = attr_get(e, &it->v[i], &part, NULL, line);
                    l_push(r, kl, ignore_case(r, &key, case_s));
                    st = j + 1;
                }
                k[i].k = v_list(kl);
            }
        }
        sort_keys(r, k, n, rv && py_truth(rv), line);
        vlist *l = l_new(r, n + 1);
        for (uint32_t i = 0; i < n; i++) l_push(r, l, k[i].v);
        return v_list(l);
    }
    /* max / min */
    const val *cs = arg(a, 0, "case_sensitive"), *at = arg(a, 1, "attribute");
    int case_s = cs ? py_truth(cs) : 0;
    const vlist *it = drain(e, v, line);
    if (!it->n) return v_undef();
    val best = it->v[0];
    val bk = attr_get(e, &best, at, NULL, line);
    bk = ignore_case(r, &bk, case_s);
    for (uint32_t i = 1; i < it->n; i++) {
        val k = attr_get(e, &it->v[i], at, NULL, line);
        k = ignore_case(r, &k, case_s);
        int c = py_cmp(r, &k, &bk, line);
        if (id == F_MAX ? c > 0 : c < 0) { best = it->v[i]; bk = k; }
    }
    return best;
}

static val select_gen(ex *e, int id, const val *v, const args *a, uint32_t line)
{
    rstate *r = e->r;
    int attr = id == F_SELECTATTR || id == F_REJECTATTR;
    val g = v_gen(r, G_SELECT, v, line);
    vgen *G = g.u.g;
    G->want = id == F_SELECT || id == F_SELECTATTR;
    G->attr_mode = (uint8_t)attr;
    G->id = -1;
    uint32_t ti = attr ? 1 : 0;
    if (attr) {
        if (a->np < 1) FAIL(line, "FilterArgumentError: Missing parameter for attribute name");
        G->attr = a->pos[0];
    }
    args *rest = ar_zalloc(&r->ar, sizeof *rest);
    if (a->np > ti) {
        if (a->pos[ti].t != VT_STR) UNSUP(line, "a test name that is not a str");
        int tid = builtin_test(a->pos[ti].u.s, a->pos[ti].n);
        G->id = (int16_t)(tid < 0 ? -2 : tid);
        G->name = a->pos[ti];
        for (uint32_t i = ti + 1; i < a->np; i++) rest->pos[rest->np++] = a->pos[i];
    }
    for (uint32_t i = 0; i < a->nk; i++) { rest->kn[rest->nk] = a->kn[i]; rest->kl[rest->nk] = a->kl[i]; rest->kv[rest->nk++] = a->kv[i]; }
    G->a = rest;
    return g;
}

static val map_gen(ex *e, const val *v, const args *a, uint32_t line)
{
    rstate *r = e->r;
    val g = v_gen(r, G_MAP_ATTR, v, line);
    vgen *G = g.u.g;
    const val *at = kwarg(a, "attribute");
    if (a->np == 0 && at) {
        G->attr = *at;
        const val *d = kwarg(a, "default");
        G->dflt = d && d->t != VT_NONE ? *d : v_undef();
        for (uint32_t i = 0; i < a->nk; i++)
            if (!(a->kl[i] == 9 && memcmp(a->kn[i], "attribute", 9) == 0) && !(a->kl[i] == 7 && memcmp(a->kn[i], "default", 7) == 0))
                FAIL(line, "FilterArgumentError: Unexpected keyword argument '%.*s'", (int)a->kl[i], (const char *)a->kn[i]);
        return g;
    }
    if (a->np == 0) FAIL(line, "FilterArgumentError: map requires a filter argument");
    G->kind = G_MAP_FILTER;
    if (a->pos[0].t != VT_STR) UNSUP(line, "a filter name that is not a str");
    int fid = builtin_filter(a->pos[0].u.s, a->pos[0].n);
    G->id = (int16_t)(fid < 0 ? -2 : fid);
    G->name = a->pos[0];
    args *rest = ar_zalloc(&r->ar, sizeof *rest);
    *rest = *a;
    rest->np = a->np - 1;
    memmove(rest->pos, a->pos + 1, rest->np * sizeof(val));
    G->a = rest;
    return g;
}

static val call_filter(ex *e, int id, const val *v, const args *a, uint32_t line)
{
    rstate *r = e->r;
    switch (id) {
    case F_TOJSON: return do_tojson(e, v, a, line);
    case F_SAFE: { val s = py_to_str(r, v); s.aux = 1; return s; }
    case F_STRING: return py_to_str(r, v);                     /* soft_str: a Markup stays Markup */
    case F_E: case F_ESCAPE: return markup_escape(r, v);
    case F_TRIM: {
        val s = py_to_str(r, v);
        const val *ch = arg(a, 0, "chars");
        if (ch && ch->t != VT_NONE && ch->t != VT_STR) FAIL(line, "TypeError: strip arg must be None or str");
        val o = str_strip(&s, 3, ch && ch->t == VT_STR ? ch : NULL);
        o.aux = v->t == VT_STR ? v->aux : 0;
        return o;
    }
    case F_LENGTH: case F_COUNT:
        switch (v->t) {
        case VT_STR: return v_int((int64_t)s_cplen(v));
        case VT_LIST: case VT_TUPLE: return v_int(v->u.l->n);
        case VT_DICT: case VT_VIEW: return v_int(v->u.d->n);
        case VT_RANGE: return v_int(range_len(v->u.rg));
        case VT_UNDEF: return v_int(0);
        default: FAIL(line, "TypeError: object of type '%s' has no len()", py_type(v));
        }
    case F_D: case F_DEFAULT: {
        const val *dv = arg(a, 0, "default_value"), *bo = arg(a, 1, "boolean");
        int b = bo ? py_truth(bo) : 0;
        if (v->t == VT_UNDEF || (b && !py_truth(v))) return dv ? *dv : v_cstr("");
        return *v;
    }
    case F_ITEMS: return v_gen(r, G_ITEMS, v, line);
    case F_JOIN: {
        const val *d = arg(a, 0, "d"), *at = arg(a, 1, "attribute");
        val ds = d ? py_to_str(r, d) : v_str((const uint8_t *)"", 0);
        iter it;
        it_open(e, &it, v, line);
        outbuf o = OB_TEMP;
        val x;
        for (uint32_t i = 0; it_next(e, &it, &x); i++) {
            if (i) ob_put(r, &o, ds.u.s, ds.n);
            val y = at ? attr_get(e, &x, at, NULL, line) : x;
            py_str(r, &o, &y);
        }
        return take(r, &o);
    }
    case F_FIRST: {
        iter it;
        it_open(e, &it, v, line);
        val x;
        return it_next(e, &it, &x) ? x : v_undef();
    }
    case F_LAST:
        switch (v->t) {
        case VT_LIST: case VT_TUPLE: return v->u.l->n ? v->u.l->v[v->u.l->n - 1] : v_undef();
        case VT_STR: case VT_DICT: case VT_VIEW: case VT_RANGE: {
            const vlist *l = drain(e, v, line);
            return l->n ? l->v[l->n - 1] : v_undef();
        }
        case VT_UNDEF: return v_undef();
        default: FAIL(line, "TypeError: '%s' object is not reversible", py_type(v));
        }
    case F_LIST: {
        const vlist *it = drain(e, v, line);
        vlist *l = l_new(r, it->n + 1);
        for (uint32_t i = 0; i < it->n; i++) l_push(r, l, it->v[i]);
        return v_list(l);
    }
    case F_REVERSE: {
        if (v->t == VT_STR) {
            vlist *c = str_chars(r, v);
            outbuf o = OB_TEMP;
            for (uint32_t i = c->n; i > 0; i--) ob_put(r, &o, c->v[i - 1].u.s, c->v[i - 1].n);
            return take(r, &o);
        }
        if (v->t == VT_GEN) {                                  /* reversed() fails: list(value) reversed */
            const vlist *it = drain(e, v, line);
            vlist *l = l_new(r, it->n + 1);
            for (uint32_t i = it->n; i > 0; i--) l_push(r, l, it->v[i - 1]);
            return v_list(l);
        }
        if (v->t != VT_LIST && v->t != VT_TUPLE && v->t != VT_DICT && v->t != VT_VIEW && v->t != VT_RANGE && v->t != VT_UNDEF)
            FAIL(line, "FilterArgumentError: argument must be iterable");
        const vlist *it = drain(e, v, line);
        vlist *l = l_new(r, it->n + 1);
        for (uint32_t i = it->n; i > 0; i--) l_push(r, l, it->v[i - 1]);
        return v_listiter(r, l, line);                          /* reversed(): an iterator */
    }
    case F_UPPER: case F_LOWER: case F_TITLE: case F_CAPITALIZE: {     /* soft_str: a Markup stays Markup */
        val s = py_to_str(r, v);
        val o = py_case(r, &s, id == F_UPPER ? PYCASE_UPPER : id == F_LOWER ? PYCASE_LOWER : id == F_TITLE ? PYCASE_JTITLE : PYCASE_CAPITALIZE);
        o.aux = s.t == VT_STR && v->t == VT_STR ? v->aux : 0;
        return o;
    }
    case F_REPLACE: {
        val s = py_to_str(r, v);
        const val *old = arg(a, 0, "old"), *nw = arg(a, 1, "new"), *c = arg(a, 2, "count");
        if (!old || !nw) FAIL(line, "TypeError: replace needs old and new");
        val o2 = py_to_str(r, old), n2 = py_to_str(r, nw);
        return str_replace(r, &s, &o2, &n2, c && c->t != VT_NONE ? as_int(r, c, line) : -1, line);
    }
    case F_INT: return do_int(e, v, a, line);
    case F_FLOAT: return do_float(e, v, a, line);
    case F_ABS:
        if (v->t == VT_INT || v->t == VT_BOOL) { if (v->u.i == INT64_MIN) UNSUP(line, "integer beyond 64 bits"); return v_int(v->u.i < 0 ? -v->u.i : v->u.i); }
        if (v->t == VT_FLOAT) return v_float(fabs(v->u.f));
        if (v->t == VT_BIGINT) return v->u.s[0] == '-' ? (val){.t = VT_BIGINT, .n = v->n - 1, .u.s = v->u.s + 1} : *v;
        FAIL(line, "TypeError: bad operand type for abs(): '%s'", py_type(v));
    case F_ROUND: return do_round(e, v, a, line);
    case F_WORDCOUNT: { val s = py_to_str(r, v); return v_int(py_wordcount(&s)); }
    case F_INDENT: return do_indent(e, v, a, line);
    case F_SORT: case F_MAX: case F_MIN: case F_DICTSORT: return sort_like(e, id, v, a, line);
    case F_UNIQUE: {
        const val *cs = arg(a, 0, "case_sensitive"), *at = arg(a, 1, "attribute");
        val g = v_gen(r, G_UNIQUE, v, line);
        g.u.g->case_s = (uint8_t)(cs ? py_truth(cs) : 0);
        g.u.g->attr = at ? *at : v_none();
        return g;
    }
    case F_SUM: {
        const val *at = arg(a, 0, "attribute"), *st = arg(a, 1, "start");
        if (st && st->t == VT_STR) FAIL(line, "TypeError: sum() can't sum strings [use ''.join(seq) instead]");
        iter it;
        it_open(e, &it, v, line);
        val acc = st ? *st : v_int(0), x;
        while (it_next(e, &it, &x)) {
            val y = at && at->t != VT_NONE ? attr_get(e, &x, at, NULL, line) : x;
            acc = binop(e, OP_ADD, &acc, &y, line);
        }
        return acc;
    }
    case F_MAP: return map_gen(e, v, a, line);
    case F_SELECT: case F_REJECT: case F_SELECTATTR: case F_REJECTATTR: return select_gen(e, id, v, a, line);
    case F_FORMAT: {
        if (a->np && a->nk) FAIL(line, "FilterArgumentError: can't handle positional and keyword arguments at the same time");
        val s = py_to_str(r, v);
        if (s.aux == 1) UNSUP(line, "format of a Markup string");
        val fa;
        if (a->nk) {
            vdict *d = d_new(r, a->nk + 1);
            for (uint32_t i = 0; i < a->nk; i++) d_set(r, d, v_str(a->kn[i], a->kl[i]), a->kv[i]);
            fa = v_dict(d);
        } else {
            vlist *l = l_new(r, a->np + 1);
            for (uint32_t i = 0; i < a->np; i++) l_push(r, l, a->pos[i]);
            fa = v_tuple(l);
        }
        return py_percent(r, &s, &fa, line);
    }
    default: UNSUP(line, "filter");
    }
}

/* ---- tests ---- */
static int contains(ex *e, const val *container, const val *item, uint32_t line);

static int run_test(ex *e, int id, const val *v, const args *a, uint32_t line)
{
    rstate *r = e->r;
    const val *a0 = a->np ? &a->pos[0] : NULL;
    switch (id) {
    case T_DEFINED: return v->t != VT_UNDEF;
    case T_UNDEFINED: return v->t == VT_UNDEF;
    case T_NONE: return v->t == VT_NONE;
    case T_BOOLEAN: return v->t == VT_BOOL;
    case T_TRUE: return v->t == VT_BOOL && v->u.i;
    case T_FALSE: return v->t == VT_BOOL && !v->u.i;
    case T_STRING: return v->t == VT_STR;
    case T_MAPPING: return v->t == VT_DICT;
    case T_NUMBER: return v->t == VT_INT || v->t == VT_FLOAT || v->t == VT_BOOL || v->t == VT_BIGINT;
    case T_INTEGER: return v->t == VT_INT || v->t == VT_BIGINT;
    case T_FLOAT: return v->t == VT_FLOAT;
    case T_ITERABLE:
        return v->t == VT_STR || v->t == VT_LIST || v->t == VT_TUPLE || v->t == VT_DICT || v->t == VT_UNDEF
            || v->t == VT_GEN || v->t == VT_VIEW || v->t == VT_RANGE;
    case T_SEQUENCE:                                            /* len(value) and value.__getitem__ */
        return v->t == VT_STR || v->t == VT_LIST || v->t == VT_TUPLE || v->t == VT_DICT || v->t == VT_UNDEF || v->t == VT_RANGE;
    case T_CALLABLE:
        return v->t == VT_MACRO || v->t == VT_FUNC || v->t == VT_METHOD || v->t == VT_LOOP || v->t == VT_UNDEF;
    case T_EQ: case T_EQUALTO: case T_EQEQ: if (!a0) FAIL(line, "TypeError: test needs an argument"); return py_eq(v, a0);
    case T_NE: case T_NEOP: if (!a0) FAIL(line, "TypeError: test needs an argument"); return !py_eq(v, a0);
    case T_LT: case T_LTOP: case T_LESSTHAN: if (!a0) FAIL(line, "TypeError: test needs an argument"); return py_cmp(r, v, a0, line) < 0;
    case T_LE: case T_LEOP: if (!a0) FAIL(line, "TypeError: test needs an argument"); return py_cmp(r, v, a0, line) <= 0;
    case T_GT: case T_GTOP: case T_GREATERTHAN: if (!a0) FAIL(line, "TypeError: test needs an argument"); return py_cmp(r, v, a0, line) > 0;
    case T_GE: case T_GEOP: if (!a0) FAIL(line, "TypeError: test needs an argument"); return py_cmp(r, v, a0, line) >= 0;
    case T_SAMEAS:
        if (!a0) FAIL(line, "TypeError: test needs an argument");
        if (v->t != a0->t) return 0;
        if (v->t == VT_NONE || v->t == VT_UNDEF) return v->t == VT_NONE;
        if (v->t == VT_BOOL) return v->u.i == a0->u.i;
        if (v->t == VT_GEN) return v->u.g == a0->u.g;
        UNSUP(line, "sameas on a %s", py_type(v));
    case T_ODD: case T_EVEN: case T_DIVISIBLEBY: {
        val two = v_int(2);
        const val *d = id == T_DIVISIBLEBY ? a0 : &two;
        if (!d) FAIL(line, "TypeError: test needs an argument");
        val m = binop(e, OP_MOD, v, d, line);
        val want = v_int(id == T_ODD ? 1 : 0);
        return py_eq(&m, &want);
    }
    case T_IN: if (!a0) FAIL(line, "TypeError: test needs an argument"); return contains(e, a0, v, line);
    case T_LOWER: case T_UPPER: { val s = py_to_str(r, v); return py_is(&s, id == T_LOWER ? PYIS_LOWER : PYIS_UPPER); }
    default: UNSUP(line, "test");
    }
}

/* ---- expressions ---- */
static int contains(ex *e, const val *container, const val *item, uint32_t line)
{
    rstate *r = e->r;
    switch (container->t) {
    case VT_STR:
        if (item->t != VT_STR) FAIL(line, "TypeError: 'in <string>' requires string as left operand, not %s", py_type(item));
        return mem_find(container->u.s, container->n, item->u.s, item->n) != NULL;
    case VT_DICT:
        if (!hashable(item)) FAIL(line, "TypeError: unhashable type: '%s'", py_type(item));
        return d_get(container->u.d, item) != NULL;
    case VT_VIEW:
        if (container->aux == 1) {
            if (!hashable(item)) FAIL(line, "TypeError: unhashable type: '%s'", py_type(item));
            return d_get(container->u.d, item) != NULL;
        }
        if (container->aux == 0) {
            if (item->t != VT_TUPLE || item->u.l->n != 2) return 0;
            if (!hashable(&item->u.l->v[0])) FAIL(line, "TypeError: unhashable type");
            val *x = d_get(container->u.d, &item->u.l->v[0]);
            return x && py_eq(x, &item->u.l->v[1]);
        }
        for (uint32_t i = 0; i < container->u.d->n; i++) if (py_eq(&container->u.d->v[i], item)) return 1;
        return 0;
    case VT_LIST: case VT_TUPLE:
        for (uint32_t i = 0; i < container->u.l->n; i++) if (py_eq(&container->u.l->v[i], item)) return 1;
        return 0;
    case VT_RANGE: {
        if (is_int(item)) {
            const vrange *g = container->u.rg;
            int64_t x = item->u.i;
            if (g->step > 0 ? (x < g->start || x >= g->stop) : (x > g->start || x <= g->stop)) return 0;
            return (x - g->start) % g->step == 0;
        }
        const vlist *l = drain(e, container, line);
        for (uint32_t i = 0; i < l->n; i++) if (py_eq(&l->v[i], item)) return 1;
        return 0;
    }
    case VT_GEN: {                                              /* consumes until found */
        val x;
        while (gen_next(e, container->u.g, &x)) if (py_eq(&x, item)) return 1;
        return 0;
    }
    case VT_UNDEF: return 0;
    default: FAIL(line, "TypeError: argument of type '%s' is not iterable", py_type(container));
    }
}

/* how many indices st, st+step, ... lie before en (after en for a negative step): counted, never stepped past,
 * since st + step can leave int64 for a step near INT64_MAX */
static int64_t slice_count(int64_t st, int64_t en, int64_t step)
{
    if (step > 0) return st < en ? (int64_t)(((uint64_t)en - (uint64_t)st - 1) / (uint64_t)step) + 1 : 0;
    return st > en ? (int64_t)(((uint64_t)st - (uint64_t)en - 1) / (0 - (uint64_t)step)) + 1 : 0;
}

/* python's own obj[a:b:c] (jinja compiles a slice to it, bypassing environment.getitem) */
static val slice(ex *e, const val *obj, const node *x)
{
    rstate *r = e->r;
    val vs = x->b ? eval(e, x->b) : v_none(), ve = x->c ? eval(e, x->c) : v_none(), vt = x->d ? eval(e, x->d) : v_none();
    switch (obj->t) {
    case VT_UNDEF: undef_fail(r, obj, x->line, "slicing");
    case VT_STR: case VT_LIST: case VT_TUPLE: case VT_RANGE: break;
    default:
        /* folded at compile time, a slice goes through environment.getitem: its TypeError is Undefined */
        if (r->const_mode) return v_undef();
        if (obj->t == VT_DICT) FAIL(x->line, "KeyError: slice");
        FAIL(x->line, "TypeError: '%s' object is not subscriptable", py_type(obj));
    }
    for (int k = 0; k < 3; k++) {
        const val *p = k == 0 ? &vs : k == 1 ? &ve : &vt;
        if (p->t != VT_NONE && !is_int(p))
            FAIL(x->line, "TypeError: slice indices must be integers or None or have an __index__ method");
    }
    uint64_t n;
    vlist *items = NULL;
    if (obj->t == VT_STR) { items = obj->ascii ? NULL : str_chars(r, obj); n = obj->ascii ? obj->n : items->n; }
    else if (obj->t == VT_RANGE) n = (uint64_t)range_len(obj->u.rg);
    else { items = obj->u.l; n = items->n; }
    int64_t step = vt.t == VT_NONE ? 1 : vt.u.i;
    if (step == 0) FAIL(x->line, "ValueError: slice step cannot be zero");
    int64_t N = (int64_t)n, st, en;
    if (vs.t == VT_NONE) st = step > 0 ? 0 : N - 1;
    else { st = vs.u.i; if (st < 0) { st += N; if (st < 0) st = step > 0 ? 0 : -1; } else if (st >= N) st = step > 0 ? N : N - 1; }
    if (ve.t == VT_NONE) en = step > 0 ? N : -1;
    else { en = ve.u.i; if (en < 0) { en += N; if (en < 0) en = step > 0 ? 0 : -1; } else if (en >= N) en = step > 0 ? N : N - 1; }
    if (obj->t == VT_RANGE) {
        const vrange *g = obj->u.rg;
        int64_t a, b, c;
        if (__builtin_mul_overflow(st, g->step, &a) || __builtin_add_overflow(g->start, a, &a) ||
            __builtin_mul_overflow(en, g->step, &b) || __builtin_add_overflow(g->start, b, &b) ||
            __builtin_mul_overflow(g->step, step, &c))
            UNSUP(x->line, "range slice beyond 64-bit integers");
        return new_range(r, a, b, c);
    }
    if (obj->t == VT_STR) {
        val res;
        if (obj->ascii && step == 1) res = st < en ? v_str(obj->u.s + st, (size_t)(en - st)) : v_str(obj->u.s, 0);
        else {
            outbuf o = OB_TEMP;
            int64_t cnt = slice_count(st, en, step), i = st;
            for (int64_t c = 0; c < cnt; c++, i = c < cnt ? i + step : i) {
                if (obj->ascii) ob_putc(r, &o, obj->u.s[i]);
                else ob_put(r, &o, items->v[i].u.s, items->v[i].n);
            }
            res = take(r, &o);
        }
        res.aux = obj->aux;
        return res;
    }
    vlist *l = l_new(r, 8);
    int64_t cnt = slice_count(st, en, step), i = st;
    for (int64_t c = 0; c < cnt; c++, i = c < cnt ? i + step : i) l_push(r, l, items->v[i]);
    val res = v_list(l);
    res.t = obj->t;
    return res;
}

/* ---- jinja's optimizer (nodes' as_const): a constant expression is evaluated at compile time, through
 * environment.getitem even for a slice; it keeps the value when it has a safe repr (or is a whole {{ }}), else the
 * expression runs at render. Only a constant holding a slice can tell the two apart: those are marked NF_FOLD. */
static int may_fold(const node *x, int *has_slice)
{
    if (!x) return 1;
    switch (x->k) {
    case NK_CONST: return 1;
    case NK_LIST: case NK_TUPLE: case NK_DICT: case NK_CONCAT: {
        int ok = 1;
        for (const node *i = x->a; i; i = i->next) ok &= may_fold(i, has_slice);
        return ok;
    }
    case NK_PAIR: return may_fold(x->a, has_slice) & may_fold(x->b, has_slice);
    case NK_NEG: case NK_POS: case NK_NOT: case NK_GETATTR: return may_fold(x->a, has_slice);
    case NK_BIN: case NK_GETITEM: return may_fold(x->a, has_slice) & may_fold(x->b, has_slice);
    case NK_AND: case NK_OR: { int a = may_fold(x->a, has_slice); may_fold(x->b, has_slice); return a; }
    case NK_COND: {
        int t = may_fold(x->a, has_slice), b = may_fold(x->b, has_slice), c = x->c ? may_fold(x->c, has_slice) : 0;
        return t && (b || c);
    }
    case NK_SLICE: {
        *has_slice = 1;
        return may_fold(x->a, has_slice) & may_fold(x->b, has_slice) & may_fold(x->c, has_slice) & may_fold(x->d, has_slice);
    }
    case NK_CMP: {
        int ok = may_fold(x->a, has_slice);
        for (const node *o = x->b; o; o = o->next) ok &= may_fold(o->a, has_slice);
        return ok;
    }
    case NK_FILTER: case NK_TEST: {
        if ((int)x->nm < 0) return 0;
        if (x->k == NK_FILTER && (x->nm == F_SELECT || x->nm == F_REJECT || x->nm == F_SELECTATTR
                                  || x->nm == F_REJECTATTR || x->nm == F_MAP)) return 0;    /* pass_context */
        int ok = may_fold(x->a, has_slice);
        for (const node *i = x->b; i; i = i->next) ok &= !(i->flags & 3) && may_fold(i->a, has_slice);
        return ok;
    }
    default: return 0;
    }
}

/* jinja folds bottom-up: every foldable expression is tried, the innermost first (a parent that cannot fold
 * still gets its folded children). Here: a marked node tries itself; failing, its children try theirs. */
static void mark_folds(node *x)
{
    for (; x; x = x->next) {
        int expr = x->k >= NK_CONST && x->k != NK_ARG && x->k != NK_PARAM && x->k != NK_PAIR && x->k != NK_CMPOP;
        int hs = 0;
        if (expr && may_fold(x, &hs) && hs) x->flags |= NF_FOLD;
        mark_folds(x->a);
        mark_folds(x->b);
        mark_folds(x->c);
        mark_folds(x->d);
        mark_folds(x->e);
    }
}

void chat_mark_folds(struct toks_chat *c) { mark_folds(c->body); }

static int safe_repr(const val *v)
{
    switch (v->t) {
    case VT_NONE: case VT_BOOL: case VT_INT: case VT_FLOAT: case VT_STR: case VT_RANGE: case VT_BIGINT: return 1;
    case VT_LIST: case VT_TUPLE:
        for (uint32_t i = 0; i < v->u.l->n; i++) if (!safe_repr(&v->u.l->v[i])) return 0;
        return 1;
    case VT_DICT:
        for (uint32_t i = 0; i < v->u.d->n; i++) if (!safe_repr(&v->u.d->k[i]) || !safe_repr(&v->u.d->v[i])) return 0;
        return 1;
    default: return 0;
    }
}

static val eval_(ex *e, const node *x);

/* evaluate x as as_const would; 1 when it folds (any value for a whole {{ }}, else a safe repr) */
static int try_fold(ex *e, const node *x, int whole_output, val *out)
{
    rstate *r = e->r;
    jmp_buf saved;
    memcpy(&saved, &r->jb, sizeof saved);
    toks_chat_err keep;
    if (r->err) keep = *r->err;
    uint8_t brk = r->brk;
    int ok = 0;
    r->const_mode = 1;
    if (CH_SETJMP(r->jb) == 0) {
        *out = eval_(e, x);
        ok = whole_output || safe_repr(out);
    }
    r->const_mode = 0;
    r->brk = brk;
    memcpy(&r->jb, &saved, sizeof saved);
    if (!ok && r->err) *r->err = keep;                         /* Impossible: the render evaluates it */
    return ok;
}

static val eval(ex *e, const node *x)
{
    if ((x->flags & NF_FOLD) && !e->r->const_mode) {
        val v;
        if (try_fold(e, x, 0, &v)) return v;
    }
    return eval_(e, x);
}

static val eval_(ex *e, const node *x)
{
    rstate *r = e->r;
    if (r->const_mode && (x->k == NK_NAME || x->k == NK_CALL
                          || (x->k == NK_FILTER && ((int)x->nm < 0 || x->nm == F_SELECT || x->nm == F_REJECT
                                                    || x->nm == F_SELECTATTR || x->nm == F_REJECTATTR || x->nm == F_MAP))
                          || (x->k == NK_TEST && (int)x->nm < 0)))
        r_fail(r, TOKS_E_UNSUPPORTED, x->line, "not constant");     /* as_const's Impossible */
    switch (x->k) {
    case NK_CONST: return x->cv;
    case NK_NAME: return lookup(e, x->nm);
    case NK_GETATTR: { val o = eval(e, x->a); return get_attr_str(e, &o, x->s, x->sn, x->line); }
    case NK_GETITEM: { val o = eval(e, x->a), k = eval(e, x->b); return get_item(e, &o, &k, x->line); }
    case NK_SLICE: { val o = eval(e, x->a); return slice(e, &o, x); }
    case NK_CALL: {
        val fn = eval(e, x->a);
        if (fn.t == VT_UNDEF && fn.aux != 2 && (x->a->k == NK_NAME || x->a->k == NK_GETATTR))
            FAIL(x->line, "UndefinedError: '%.*s' is undefined (called)", (int)x->a->sn, (const char *)x->a->s);
        args a;
        eval_args(e, x->b, &a, x->line);
        return call_value(e, &fn, &a, x->line);
    }
    case NK_FILTER: {
        if ((int)x->nm < 0) unknown_name(r, x->s, x->sn, x->line, 0);
        val v = x->a ? eval(e, x->a) : v_undef();
        args a;
        eval_args(e, x->b, &a, x->line);
        return call_filter(e, (int)x->nm, &v, &a, x->line);
    }
    case NK_TEST: {
        if ((int)x->nm < 0) unknown_name(r, x->s, x->sn, x->line, 1);
        val v = eval(e, x->a);
        args a;
        eval_args(e, x->b, &a, x->line);
        return v_bool(run_test(e, (int)x->nm, &v, &a, x->line));
    }
    case NK_BIN: { val a = eval(e, x->a), b = eval(e, x->b); return binop(e, x->op, &a, &b, x->line); }
    case NK_NEG: case NK_POS: {
        val a = eval(e, x->a);
        if (a.t == VT_INT || a.t == VT_BOOL) {
            if (x->k == NK_NEG && a.u.i == INT64_MIN) UNSUP(x->line, "integer beyond 64 bits");
            return v_int(x->k == NK_NEG ? -a.u.i : a.u.i);
        }
        if (a.t == VT_FLOAT) return v_float(x->k == NK_NEG ? -a.u.f : a.u.f);
        if (a.t == VT_BIGINT) UNSUP(x->line, "arithmetic on an integer beyond 64 bits");
        if (a.t == VT_UNDEF) undef_fail(r, &a, x->line, "negating");
        FAIL(x->line, "TypeError: bad operand type for unary -: '%s'", py_type(&a));
    }
    case NK_NOT: { val a = eval(e, x->a); return v_bool(!py_truth(&a)); }
    case NK_AND: { val a = eval(e, x->a); return py_truth(&a) ? eval(e, x->b) : a; }
    case NK_OR: { val a = eval(e, x->a); return py_truth(&a) ? a : eval(e, x->b); }
    case NK_COND: {
        val c = eval(e, x->a);
        if (py_truth(&c)) return eval(e, x->b);
        return x->c ? eval(e, x->c) : v_undef();
    }
    case NK_LIST: case NK_TUPLE: {
        vlist *l = l_new(r, 4);
        for (const node *i = x->a; i; i = i->next) l_push(r, l, eval(e, i));
        return x->k == NK_LIST ? v_list(l) : v_tuple(l);
    }
    case NK_DICT: {
        vdict *d = d_new(r, 4);
        for (const node *p = x->a; p; p = p->next) {
            val k = eval(e, p->a), v = eval(e, p->b);
            if (!hashable(&k)) FAIL(x->line, "TypeError: unhashable type: '%s'", py_type(&k));
            d_set(r, d, k, v);
        }
        return v_dict(d);
    }
    case NK_CMP: {
        val left = eval(e, x->a);
        for (const node *o = x->b; o; o = o->next) {
            val right = eval(e, o->a);
            int ok;
            switch (o->op) {
            case OP_EQ: ok = py_eq(&left, &right); break;
            case OP_NE: ok = !py_eq(&left, &right); break;
            case OP_LT: ok = py_cmp(r, &left, &right, x->line) < 0; break;
            case OP_LE: ok = py_cmp(r, &left, &right, x->line) <= 0; break;
            case OP_GT: ok = py_cmp(r, &left, &right, x->line) > 0; break;
            case OP_GE: ok = py_cmp(r, &left, &right, x->line) >= 0; break;
            case OP_IN: ok = contains(e, &right, &left, x->line); break;
            case OP_NOTIN: ok = !contains(e, &right, &left, x->line); break;
            default: ok = 0;
            }
            if (!ok) return v_bool(0);
            left = right;
        }
        return v_bool(1);
    }
    case NK_CONCAT: {
        outbuf o = OB_TEMP;
        for (const node *i = x->a; i; i = i->next) { val v = eval(e, i); py_str(r, &o, &v); }
        return take(r, &o);
    }
    default:
        UNSUP(x->line, "expression kind %u", x->k);
    }
}

/* ---- statements ---- */
static void assign(ex *e, const node *target, val v, uint32_t line)
{
    rstate *r = e->r;
    if (target->k == NK_NAME) { fr_set(r, e->f, target->nm, v); return; }
    if (target->k == NK_TUPLE) {
        uint32_t n = 0;
        for (const node *t = target->a; t; t = t->next) n++;
        if (v.t != VT_LIST && v.t != VT_TUPLE) {
            if (v.t == VT_STR || v.t == VT_DICT || v.t == VT_GEN || v.t == VT_VIEW || v.t == VT_RANGE) v = v_list((vlist *)drain(e, &v, line));
            else FAIL(line, "TypeError: cannot unpack non-iterable %s object", py_type(&v));
        }
        if (v.u.l->n != n) FAIL(line, "ValueError: wrong number of values to unpack (expected %u, got %u)", n, v.u.l->n);
        uint32_t i = 0;
        for (const node *t = target->a; t; t = t->next, i++) fr_set(r, e->f, t->nm, v.u.l->v[i]);
        return;
    }
    if (target->k == NK_NSATTR) {
        val ns = lookup(e, target->nm);
        if (ns.t != VT_NS) FAIL(line, "TemplateRuntimeError: cannot assign attribute on non-namespace object");
        d_set(r, ns.u.d, v_str(target->s, target->sn), v);
        return;
    }
    FAIL(line, "TemplateSyntaxError: bad assignment target");
}

/* the next item that passes the loop's `if` filter */
static int loop_raw(ex *e, loopst *L, val *out)
{
    rstate *r = e->r;
    const node *x = L->x;
    for (;;) {
        if (!it_next(e, &L->it, out)) return 0;
        if (!x->e) return 1;
        frame *f = fr_new(r, L->scope);
        ex fe = {r, f};
        assign(&fe, x->a, *out, x->line);
        val c = eval(&fe, x->e);
        if (py_truth(&c)) return 1;
    }
}

static void run_loop(ex *e, const node *x, const val *itv, uint32_t depth)
{
    rstate *r = e->r;
    loopst *L = ar_zalloc(&r->ar, sizeof *L);
    it_open(e, &L->it, itv, x->line);
    L->x = x;
    L->scope = e->f;
    L->depth = depth;
    val lv = v_undef();
    lv.t = VT_LOOP;
    lv.u.loop = L;
    uint32_t loop_nm = r->chat->loop_nm;
    int any = 0;
    val item;
    while (loop_pull(e, L, &item)) {
        any = 1;
        frame *f = fr_new(r, e->f);
        ex fe = {r, f};
        if (loop_nm != UINT32_MAX) fr_set(r, f, loop_nm, lv);
        assign(&fe, x->a, item, x->line);
        exec_body(&fe, x->c);
        L->prev = item;
        L->has_prev = 1;
        L->i++;
        if (r->brk == 1) { r->brk = 0; break; }
        if (r->brk == 2) r->brk = 0;
    }
    if (!any && x->d) exec_body(e, x->d);
}

static void exec_body(ex *e, const node *b)
{
    rstate *r = e->r;
    for (const node *x = b; x; x = x->next) {
        switch (x->k) {
        case NK_DATA: ob_put(r, r->out, x->s, x->sn); break;
        case NK_OUT: {
            val v;
            if (!((x->a->flags & NF_FOLD) && try_fold(e, x->a, 1, &v))) v = eval_(e, x->a);
            py_str(r, r->out, &v);
            break;
        }
        case NK_IF: {
            const node *c = x;
            for (;;) {
                val cv = eval(e, c->a);
                if (py_truth(&cv)) { exec_body(e, c->b); break; }
                if (!c->c) break;
                if (c->flags == 1) { exec_body(e, c->c); break; }
                c = c->c;
            }
            break;
        }
        case NK_FOR: { val it = eval(e, x->b); run_loop(e, x, &it, 0); break; }
        case NK_SET: assign(e, x->a, eval(e, x->b), x->line); break;
        case NK_SETBLOCK: case NK_FILTERBLOCK: {
            outbuf o = OB_TEMP, *saved = r->out;
            r->out = &o;
            exec_body(e, x->b);
            r->out = saved;
            val s = take(r, &o);
            const node *fl = x->k == NK_SETBLOCK ? x->c : x->a;
            /* apply the filter chain innermost first: the chain was parsed with a NULL base */
            const node *chain[16];
            int nc = 0;
            for (const node *f = fl; f && nc < 16; f = f->a) chain[nc++] = f;
            for (int i = nc - 1; i >= 0; i--) {
                if ((int)chain[i]->nm < 0) unknown_name(r, chain[i]->s, chain[i]->sn, chain[i]->line, 0);
                args a;
                eval_args(e, chain[i]->b, &a, chain[i]->line);
                s = call_filter(e, (int)chain[i]->nm, &s, &a, chain[i]->line);
            }
            if (x->k == NK_SETBLOCK) assign(e, x->a, s, x->line);
            else py_str(r, r->out, &s);
            break;
        }
        case NK_MACRO: {
            vmac *mc = ar_alloc(&r->ar, sizeof *mc);
            mc->m = x;
            mc->closure = e->f;                                 /* a macro sees the names where it is defined */
            val m = v_undef();
            m.t = VT_MACRO;
            m.u.macro = mc;
            fr_set(r, e->f, x->nm, m);
            break;
        }
        case NK_BREAK: r->brk = 1; return;
        case NK_CONTINUE: r->brk = 2; return;
        case NK_GEN: exec_body(e, x->a); break;
        default: UNSUP(x->line, "statement kind %u", x->k);
        }
        if (r->brk) return;
    }
}

int64_t chat_render(const struct toks_chat *c, const uint8_t *req, uint64_t len, const toks_chat_opts *opts,
                    outbuf *out, toks_chat_err *err)
{
    rstate *r = calloc(1, sizeof *r);
    if (!r) return TOKS_E_NOMEM;
    r->err = err;
    r->ar.oom = r_oom;
    r->ar.oom_ctx = r;
    r->chat = c;
    r->out = out;
    r->now = opts ? opts->now : 0;
    volatile int64_t rc = 0;                                    /* volatile: set again after a longjmp (gcc -Wclobbered) */
    int jr = CH_SETJMP(r->jb);
    if (jr) {
        rc = -(int64_t)jr;
        goto done;
    }
    val reqv;
    int64_t jrc = json_to_val(r, req, len, &reqv);
    if (jrc == 0 && reqv.t != VT_DICT) jrc = TOKS_E_FORMAT;
    if (jrc != 0) {                                             /* UNSUPPORTED: valid json toks refuses */
        if (err) {
            err->code = jrc;
            snprintf(err->msg, sizeof err->msg, jrc == TOKS_E_UNSUPPORTED ?
                     "unsupported request: json nested deeper than 512 or a lone surrogate escape" :
                     "request is not a json object");
        }
        rc = jrc;
        goto done;
    }
    r->globals = ar_alloc(&r->ar, (c->n_names + 1) * sizeof(val));
    for (uint32_t i = 0; i < c->n_names; i++) {
        val *v = d_gets(reqv.u.d, (const char *)c->names[i], c->name_len[i]);
        if (v) { r->globals[i] = *v; continue; }
        if (c->defaults && c->defaults[i].t != VT_UNDEF) {
            r->globals[i] = c->defaults[i]; /* sandbox refuses mutating list methods */
            continue;
        }
        r->globals[i] = v_undef();
        for (uint32_t f = 1; f < sizeof fn_names / sizeof *fn_names; f++)
            if (strlen(fn_names[f]) == c->name_len[i] && memcmp(fn_names[f], c->names[i], c->name_len[i]) == 0) {
                r->globals[i].t = VT_FUNC;
                r->globals[i].aux = (uint16_t)f;
            }
    }
    r->root = fr_new(r, NULL);
    ex e = {r, r->root};
    exec_body(&e, c->body);
    if (opts && opts->images) chat_expand_images(r, opts->images);
done:
    ar_free(&r->ar);
    free(r);
    return rc;
}
