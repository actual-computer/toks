/* SPDX-License-Identifier: Apache-2.0 */
/* chat.h: libtoks_chat internals. A jinja2 subset, lexed and parsed once at compile into an ast, rendered by a tree
 * walker over python-semantics values. Every value of a render lives in that render's arena. */
#ifndef TOKS_CHAT_INT_H
#define TOKS_CHAT_INT_H

#include <setjmp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "toks_chat.h"

/* errors unwind with longjmp. Darwin's setjmp saves the signal mask, a system call per render: _setjmp does not
 * (glibc's and the c standard's setjmp never touch it). */
#if defined(__APPLE__)
#  define CH_SETJMP(b)     _setjmp(b)
#  define CH_LONGJMP(b, v) _longjmp(b, v)
#else
#  define CH_SETJMP(b)     setjmp(b)
#  define CH_LONGJMP(b, v) longjmp(b, v)
#endif

/* ---- arena ----------------------------------------------------------------------------------------------- */
typedef struct ar_blk { struct ar_blk *next; size_t cap, used; } ar_blk;   /* data follows, 16-aligned */
/* oom: called when a block cannot be allocated and must not return (it longjmps out with TOKS_E_NOMEM); every
 * arena allocated from while a request or compile runs has one */
typedef struct arena { ar_blk *head; size_t total; void (*oom)(void *ctx); void *oom_ctx; } arena;
void *ar_alloc(arena *a, size_t n);           /* 16-aligned, uninitialized; NULL never (a->oom longjmps) */
void *ar_zalloc(arena *a, size_t n);
void  ar_free(arena *a);

/* ---- values ---------------------------------------------------------------------------------------------- */
enum {
    VT_UNDEF = 0, VT_NONE, VT_BOOL, VT_INT, VT_FLOAT, VT_STR, VT_LIST, VT_TUPLE, VT_DICT,
    VT_NS,       /* namespace(): a mutable dict of attributes */
    VT_LOOP,     /* the for loop's `loop` */
    VT_MACRO,
    VT_FUNC,     /* a global function: aux = FN_* */
    VT_METHOD,   /* a bound method of a str / dict / list / loop: u.m */
    VT_UNSAFE,   /* unused: an unsafe attribute is a VT_UNDEF with aux 2 */
    VT_GEN,      /* an iterator: a generator (select, map, unique, items, ...) or reversed(): one pass, lazy */
    VT_VIEW,     /* dict.items() / keys() / values(): aux 0 / 1 / 2, u.d the dict */
    VT_RANGE,    /* range(): u.rg */
    VT_BIGINT    /* an int beyond int64 (json or int()): u.s its decimal digits (sign first), n their length;
                    printed and compared, never computed with */
};

struct vlist; struct vdict; struct loopst; struct node; struct vmeth; struct vgen; struct vrange; struct vmac;
typedef struct val {
    uint8_t  t;
    uint8_t  ascii;     /* VT_STR: every byte < 0x80 (code point index = byte index) */
    uint16_t aux;       /* VT_FUNC: FN_*; VT_UNDEF: 1 when it came from a missing attribute/item */
    uint32_t n;         /* VT_STR: byte length */
    union {
        int64_t i;      /* VT_BOOL, VT_INT */
        double  f;
        const uint8_t *s;
        struct vlist *l;
        struct vdict *d;
        struct loopst *loop;
        struct vmac *macro;
        struct vmeth *m;
        struct vgen *g;
        struct vrange *rg;
    } u;
} val;

typedef struct vlist { uint32_t n, cap; val *v; } vlist;
typedef struct vdict { uint32_t n, cap; val *k; val *v; } vdict;
typedef struct vmeth { val self; uint32_t id; } vmeth;
typedef struct vrange { int64_t start, stop, step; } vrange;
int64_t range_len(const vrange *g);

static inline val v_undef(void)        { val v; memset(&v, 0, sizeof v); return v; }
static inline val v_none(void)         { val v = v_undef(); v.t = VT_NONE; return v; }
static inline val v_bool(int b)        { val v = v_undef(); v.t = VT_BOOL; v.u.i = b != 0; return v; }
static inline val v_int(int64_t i)     { val v = v_undef(); v.t = VT_INT; v.u.i = i; return v; }
static inline val v_float(double f)    { val v = v_undef(); v.t = VT_FLOAT; v.u.f = f; return v; }
val v_str(const uint8_t *s, uint64_t n);                 /* computes the ascii flag */
static inline val v_cstr(const char *s) { return v_str((const uint8_t *)s, strlen(s)); }

/* ---- the render state (one per toks_chat_render call) --------------------------------------------------------- */
typedef struct outbuf { uint8_t *p; size_t n, cap; uint8_t ar; } outbuf;
/* ar 1: the buffer grows inside the render's arena: ob_take hands it over without a copy, ob_free is a no-op and
 * an error that unwinds leaks nothing. ar 0 ({0}): malloc'd, the render's main output (the caller frees it).
 * ar 2: the api caller's own buffer, written in place until it is outgrown (then copied to the heap: ar 0). */
#define OB_TEMP {NULL, 0, 0, 1}

typedef struct frame {
    struct frame *parent;
    uint32_t n, cap;
    uint32_t *nm;
    val *v;
} frame;

typedef struct rstate {
    arena        ar;
    jmp_buf      jb;
    toks_chat_err *err;
    const struct toks_chat *chat;
    outbuf      *out;          /* the current output (set blocks and macros capture into their own) */
    val         *globals;      /* by name id: the request's top-level members (VT_UNDEF when absent) */
    frame       *root;         /* the template's top-level scope */
    int64_t      now;
    uint32_t     depth;        /* macro recursion */
    uint8_t      brk;          /* 1 break, 2 continue pending */
    uint8_t      const_mode;   /* evaluating as jinja's optimizer does at compile time (nodes' as_const) */
} rstate;

_Noreturn void r_fail(rstate *r, int64_t code, uint32_t line, const char *fmt, ...);
_Noreturn void r_oom(void *r);                /* an rstate arena's oom: r_fail with TOKS_E_NOMEM */

/* cloc.c: libc's number and date conversions in the C locale, whatever the host set with setlocale */
struct tm;
double c_strtod(const char *s, char **end);
#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 3, 4)))
#endif
int    c_snprintf(char *b, size_t n, const char *fmt, ...);
size_t c_strftime(char *b, size_t n, const char *fmt, const struct tm *tm);
int    c_tm(int64_t t, int utc, struct tm *out);             /* 1 on success */

/* ---- python semantics (value.c) ------------------------------------------------------------------------------ */
void   ob_put(rstate *r, outbuf *o, const void *p, size_t n);
static inline void ob_putc(rstate *r, outbuf *o, uint8_t c) { ob_put(r, o, &c, 1); }
val    ob_take(rstate *r, outbuf *o);                    /* the buffer as a VT_STR in the arena; o is emptied */
static inline void ob_free(outbuf *o) { if (o->ar == 0) free(o->p); o->p = NULL; o->n = o->cap = 0; }

int    py_truth(const val *v);
int    py_eq(const val *a, const val *b);
int    py_cmp(rstate *r, const val *a, const val *b, uint32_t line);   /* -1 0 1; TypeError when unordered */
void   py_str(rstate *r, outbuf *o, const val *v);       /* str(v); Undefined -> "" */
void   py_repr(rstate *r, outbuf *o, const val *v);
val    py_to_str(rstate *r, const val *v);
void   py_float_repr(outbuf *o, rstate *r, double f);
void   py_json(rstate *r, outbuf *o, const val *v, int ensure_ascii, const val *indent, const char *item_sep,
               const char *key_sep, int sort_keys, uint32_t level, uint32_t line);
int    json_to_val(rstate *r, const uint8_t *p, uint64_t n, val *out);   /* 0 or TOKS_E_FORMAT */
/* one json value at p (python's JSONDecoder.raw_decode: no leading whitespace); lax: strict=False (control
 * characters inside strings). 0 and *used, or TOKS_E_FORMAT */
int    json_scan(rstate *r, const uint8_t *p, uint64_t n, int lax, val *out, uint64_t *used);
const char *py_type(const val *v);

/* utf-8 / unicode helpers */
uint32_t u8_dec(const uint8_t *p, size_t n, size_t *len);  /* one code point; invalid bytes decode as themselves */
size_t   u8_enc(uint32_t c, uint8_t *o);
uint64_t s_cplen(const val *s);                            /* code points */
int      u_isspace(uint32_t c);                            /* python str.isspace() */
int      u_isprintable(uint32_t c);                        /* python str.isprintable() */

/* python str semantics (pystr.c) */
enum { PYCASE_UPPER = 1, PYCASE_LOWER, PYCASE_TITLE, PYCASE_CAPITALIZE, PYCASE_JTITLE /* jinja's title filter */ };
enum { PYIS_DIGIT = 1, PYIS_DECIMAL, PYIS_NUMERIC, PYIS_ALPHA, PYIS_ALNUM, PYIS_SPACE, PYIS_PRINTABLE, PYIS_ASCII,
       PYIS_UPPER, PYIS_LOWER, PYIS_TITLE };
val     py_case(rstate *r, const val *s, int mode);
int     py_is(const val *s, int which);
int     u_isword(uint32_t c);                                  /* re's \w */
int64_t py_wordcount(const val *s);
int     py_parse_int(rstate *r, const val *s, int64_t base, val *out);    /* int(s, base): 0, -1 ValueError, -2 bad
                                                                             base, -3 unsupported (a big int) */
int     py_parse_float(rstate *r, const val *s, double *out);             /* float(s): 0, -1 ValueError */
val     py_percent(rstate *r, const val *fmt, const val *args, uint32_t line);   /* fmt % args */

/* containers */
vlist *l_new(rstate *r, uint32_t cap);
void   l_push(rstate *r, vlist *l, val v);
vdict *d_new(rstate *r, uint32_t cap);
val   *d_get(const vdict *d, const val *k);                /* NULL when absent */
val   *d_gets(const vdict *d, const char *k, size_t n);
void   d_set(rstate *r, vdict *d, val k, val v);           /* python d[k] = v: an existing key keeps its place */
static inline val v_list(vlist *l)  { val v = v_undef(); v.t = VT_LIST; v.u.l = l; return v; }
static inline val v_tuple(vlist *l) { val v = v_undef(); v.t = VT_TUPLE; v.u.l = l; return v; }
static inline val v_dict(vdict *d)  { val v = v_undef(); v.t = VT_DICT; v.u.d = d; return v; }

/* ---- the template (lex.c, parse.c) --------------------------------------------------------------------------- */
enum {  /* node kinds */
    /* statements */
    NK_BODY = 1, NK_DATA, NK_OUT, NK_IF, NK_FOR, NK_SET, NK_SETBLOCK, NK_MACRO, NK_BREAK, NK_CONTINUE, NK_GEN,
    NK_FILTERBLOCK, NK_CALLBLOCK,
    /* expressions */
    NK_CONST, NK_NAME, NK_GETATTR, NK_GETITEM, NK_SLICE, NK_CALL, NK_ARG, NK_FILTER, NK_TEST, NK_BIN, NK_NEG,
    NK_POS, NK_NOT, NK_AND, NK_OR, NK_COND, NK_LIST, NK_TUPLE, NK_DICT, NK_PAIR, NK_CMP, NK_CMPOP, NK_CONCAT,
    NK_PARAM, NK_NSATTR
};
enum { OP_ADD = 1, OP_SUB, OP_MUL, OP_DIV, OP_FLOORDIV, OP_MOD, OP_POW,
       OP_EQ, OP_NE, OP_LT, OP_LE, OP_GT, OP_GE, OP_IN, OP_NOTIN };

#define NF_FOLD 0x8000          /* an expression jinja's optimizer may fold whose folding changes its meaning: a
                                   constant subtree holding a slice (as_const slices through environment.getitem) */
typedef struct node {
    uint8_t  k, op;
    uint16_t flags;             /* NK_ARG: 1 *args, 2 **kwargs, 4 keyword; NK_FOR: 1 recursive; NK_MACRO: 1 varargs,
                                   2 kwargs, 4 caller; any expression: NF_FOLD */
    uint32_t line;
    uint32_t nm;                /* NK_NAME / NK_PARAM / NK_ARG keyword: name id; NK_FILTER/NK_TEST: builtin id */
    struct node *a, *b, *c, *d, *e;
    struct node *next;          /* siblings: a body's statements, an argument list, list items */
    const uint8_t *s;           /* NK_DATA text, NK_GETATTR attribute, names for messages */
    uint32_t sn;
    val      cv;                /* NK_CONST */
} node;

int64_t chat_markers(toks_chat_images *out, val config, val tokenizer, val processor, toks_chat_err *err);
struct toks_chat {
    val *defaults;              /* immutable checkpoint values indexed by name id */
    toks_chat_images images;
    toks_chat_err image_error;  /* only reported if automatic expansion is requested */
    arena    ar;                /* the ast and the name table live here */
    node    *body;
    uint32_t n_names;
    const uint8_t **names;      /* by id */
    uint32_t *name_len;
    uint8_t  has_generation;
    uint32_t loop_nm;           /* the name id of `loop`, UINT32_MAX when the template never names it */
    uint32_t native;            /* TOKS_CHAT_DSV32 ...: a native format (native.c), no template; 0 a template */
};

/* lexer tokens */
enum { TK_EOF = 0, TK_DATA, TK_VAR_BEGIN, TK_VAR_END, TK_BLOCK_BEGIN, TK_BLOCK_END, TK_NAME, TK_STRING,
       TK_INT, TK_FLOAT, TK_OP };
typedef struct token {
    uint8_t  t;
    uint8_t  op;      /* TK_OP: the operator's first char, or a two-char code (see lex.c) */
    uint32_t line;
    const uint8_t *s; /* TK_DATA / TK_NAME / TK_STRING (decoded) */
    uint32_t n;
    int64_t  i;
    double   f;
} token;

typedef struct ctoks { token *t; uint32_t n, cap; int64_t code; } ctoks;   /* code: a NOMEM from push */
int64_t chat_lex(struct toks_chat *c, const uint8_t *src, size_t len, ctoks *out, toks_chat_err *err);
int64_t chat_parse(struct toks_chat *c, const ctoks *tk, toks_chat_err *err);
uint32_t chat_intern(struct toks_chat *c, const uint8_t *s, uint32_t n);
void chat_mark_folds(struct toks_chat *c);

/* builtin ids (filters, tests, functions, methods): eval.c's tables; -1 unknown */
int builtin_filter(const uint8_t *s, uint32_t n);
int builtin_test(const uint8_t *s, uint32_t n);

/* images.c: expansion in the current render arena */
void chat_expand_images(rstate *r, const toks_chat_images *im);
vlist *chat_image_prompts(rstate *r, const toks_chat_images *im);

/* render (eval.c) */
int64_t chat_render(const struct toks_chat *c, const uint8_t *req, uint64_t len, const toks_chat_opts *opts,
                    outbuf *out, toks_chat_err *err);

/* native.c: segs gets (start << 1 | special) per segment, uint64 each (kimi-k3; else nothing) */
int64_t chat_native_render(const struct toks_chat *c, const uint8_t *req, uint64_t len, outbuf *out, outbuf *segs,
                           const toks_chat_images *images, toks_chat_err *err);

#endif
