/* SPDX-License-Identifier: Apache-2.0 */
/* parse.c: jinja2 3.1's parser (jinja2/parser.py), the statements and expressions chat templates use. Precedence and
 * associativity follow parser.py function for function (parse_condexpr .. parse_primary, parse_postfix,
 * parse_filter_expr). Statements outside the subset (include, import, extends, block, with, autoescape, call
 * blocks) are refused with TOKS_E_UNSUPPORTED naming them. */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include "chat.h"

typedef struct ps {
    struct toks_chat *c;
    const token *t;
    uint32_t n, i;
    toks_chat_err *err;
    jmp_buf jb;
} ps;

static _Noreturn void p_fail(ps *p, int64_t code, const char *fmt, ...)
{
    if (p->err) {
        va_list ap;
        va_start(ap, fmt);
        char m[200];
        vsnprintf(m, sizeof m, fmt, ap);
        va_end(ap);
        p->err->code = code;
        p->err->line = p->t[p->i].line;
        snprintf(p->err->msg, sizeof p->err->msg, "%s%s (line %u)",
                 code == TOKS_E_UNSUPPORTED ? "unsupported template feature: " : "template syntax: ", m, p->t[p->i].line);
    }
    CH_LONGJMP(p->jb, (int)(code == TOKS_E_UNSUPPORTED ? 2 : 1));
}

static const token *cur(ps *p) { return &p->t[p->i]; }
static const token *look(ps *p) { return &p->t[p->i + 1 < p->n ? p->i + 1 : p->i]; }
static void adv(ps *p) { if (p->i + 1 < p->n) p->i++; }

static int tname(const token *t, const char *s)
{
    size_t l = strlen(s);
    return t->t == TK_NAME && t->n == l && memcmp(t->s, s, l) == 0;
}
static int is_op(const token *t, uint8_t op) { return t->t == TK_OP && t->op == op; }
static void expect_op(ps *p, uint8_t op)
{
    if (!is_op(cur(p), op)) p_fail(p, TOKS_E_FORMAT, "expected '%c'", op);
    adv(p);
}
static void expect_name(ps *p, const char *s)
{
    if (!tname(cur(p), s)) p_fail(p, TOKS_E_FORMAT, "expected '%s'", s);
    adv(p);
}
static void expect_block_end(ps *p)
{
    if (cur(p)->t != TK_BLOCK_END) p_fail(p, TOKS_E_FORMAT, "expected end of statement block");
    adv(p);
}

static node *nn(ps *p, uint8_t k)
{
    node *x = ar_zalloc(&p->c->ar, sizeof *x);
    x->k = k;
    x->line = cur(p)->line;
    return x;
}

uint32_t chat_intern(struct toks_chat *c, const uint8_t *s, uint32_t n)
{
    for (uint32_t i = 0; i < c->n_names; i++)
        if (c->name_len[i] == n && memcmp(c->names[i], s, n) == 0) return i;
    if ((c->n_names & (c->n_names - 1)) == 0) {                  /* grow at powers of two */
        uint32_t cap = c->n_names ? c->n_names * 2 : 16;
        const uint8_t **nm = ar_alloc(&c->ar, cap * sizeof *nm);
        uint32_t *nl = ar_alloc(&c->ar, cap * sizeof *nl);
        if (c->n_names) { memcpy(nm, c->names, c->n_names * sizeof *nm); memcpy(nl, c->name_len, c->n_names * sizeof *nl); }
        c->names = nm;
        c->name_len = nl;
    }
    c->names[c->n_names] = s;
    c->name_len[c->n_names] = n;
    return c->n_names++;
}

/* ---- expressions ---- */
static node *parse_expression(ps *p, int with_condexpr);
static node *parse_tuple(ps *p, int simplified, int with_condexpr, const char *extra_end, int explicit_paren);
static node *parse_unary(ps *p, int with_filter);
static node *parse_primary(ps *p);
static node *parse_postfix(ps *p, node *x);
static node *parse_filter_expr(ps *p, node *x);

static node *parse_or(ps *p);
static node *parse_condexpr(ps *p)
{
    node *e1 = parse_or(p);
    while (tname(cur(p), "if")) {
        adv(p);
        node *e2 = parse_or(p);
        node *e3 = NULL;
        if (tname(cur(p), "else")) { adv(p); e3 = parse_condexpr(p); }
        node *x = nn(p, NK_COND);
        x->a = e2; x->b = e1; x->c = e3;
        e1 = x;
    }
    return e1;
}
static node *parse_and(ps *p);
static node *parse_or(ps *p)
{
    node *l = parse_and(p);
    while (tname(cur(p), "or")) {
        adv(p);
        node *x = nn(p, NK_OR);
        x->a = l; x->b = parse_and(p);
        l = x;
    }
    return l;
}
static node *parse_not(ps *p);
static node *parse_and(ps *p)
{
    node *l = parse_not(p);
    while (tname(cur(p), "and")) {
        adv(p);
        node *x = nn(p, NK_AND);
        x->a = l; x->b = parse_not(p);
        l = x;
    }
    return l;
}
static node *parse_compare(ps *p);
static node *parse_not(ps *p)
{
    if (tname(cur(p), "not")) {
        adv(p);
        node *x = nn(p, NK_NOT);
        x->a = parse_not(p);
        return x;
    }
    return parse_compare(p);
}
static node *parse_math1(ps *p);
static node *parse_compare(ps *p)
{
    node *e = parse_math1(p);
    node *ops = NULL, **tail = &ops;
    for (;;) {
        const token *t = cur(p);
        uint8_t op = 0;
        if (t->t == TK_OP) {
            switch (t->op) {
            case 'E': op = OP_EQ; break;
            case 'N': op = OP_NE; break;
            case '<': op = OP_LT; break;
            case 'L': op = OP_LE; break;
            case '>': op = OP_GT; break;
            case 'G': op = OP_GE; break;
            default: break;
            }
            if (op) adv(p);
        } else if (tname(t, "in")) {
            op = OP_IN;
            adv(p);
        } else if (tname(t, "not") && tname(look(p), "in")) {
            op = OP_NOTIN;
            adv(p); adv(p);
        }
        if (!op) break;
        node *o = nn(p, NK_CMPOP);
        o->op = op;
        o->a = parse_math1(p);
        *tail = o; tail = &o->next;
    }
    if (!ops) return e;
    node *x = nn(p, NK_CMP);
    x->a = e; x->b = ops;
    return x;
}
static node *parse_concat(ps *p);
static node *parse_math1(ps *p)
{
    node *l = parse_concat(p);
    while (is_op(cur(p), '+') || is_op(cur(p), '-')) {
        uint8_t op = cur(p)->op == '+' ? OP_ADD : OP_SUB;
        adv(p);
        node *x = nn(p, NK_BIN);
        x->op = op; x->a = l; x->b = parse_concat(p);
        l = x;
    }
    return l;
}
static node *parse_math2(ps *p);
static node *parse_concat(ps *p)
{
    node *first = parse_math2(p);
    if (!is_op(cur(p), '~')) return first;
    node *x = nn(p, NK_CONCAT);
    x->a = first;
    node **tail = &first->next;
    while (is_op(cur(p), '~')) {
        adv(p);
        node *y = parse_math2(p);
        *tail = y; tail = &y->next;
    }
    return x;
}
static node *parse_pow(ps *p);
static node *parse_math2(ps *p)
{
    node *l = parse_pow(p);
    for (;;) {
        const token *t = cur(p);
        uint8_t op = !t->t ? 0 : is_op(t, '*') ? OP_MUL : is_op(t, '/') ? OP_DIV : is_op(t, 'F') ? OP_FLOORDIV
                   : is_op(t, '%') ? OP_MOD : 0;
        if (!op) break;
        adv(p);
        node *x = nn(p, NK_BIN);
        x->op = op; x->a = l; x->b = parse_pow(p);
        l = x;
    }
    return l;
}
static node *parse_pow(ps *p)
{
    node *l = parse_unary(p, 1);
    while (is_op(cur(p), 'P')) {
        adv(p);
        node *x = nn(p, NK_BIN);
        x->op = OP_POW; x->a = l; x->b = parse_unary(p, 1);
        l = x;
    }
    return l;
}
static node *parse_unary(ps *p, int with_filter)
{
    node *x;
    if (is_op(cur(p), '-')) {
        adv(p);
        x = nn(p, NK_NEG);
        x->a = parse_unary(p, 0);
    } else if (is_op(cur(p), '+')) {
        adv(p);
        x = nn(p, NK_POS);
        x->a = parse_unary(p, 0);
    } else {
        x = parse_primary(p);
    }
    x = parse_postfix(p, x);
    if (with_filter) x = parse_filter_expr(p, x);
    return x;
}

static node *parse_primary(ps *p)
{
    const token *t = cur(p);
    node *x;
    if (t->t == TK_NAME) {
        x = nn(p, NK_CONST);
        if (tname(t, "true") || tname(t, "True")) x->cv = v_bool(1);
        else if (tname(t, "false") || tname(t, "False")) x->cv = v_bool(0);
        else if (tname(t, "none") || tname(t, "None")) x->cv = v_none();
        else { x->k = NK_NAME; x->nm = chat_intern(p->c, t->s, t->n); x->s = t->s; x->sn = t->n; }
        adv(p);
        return x;
    }
    if (t->t == TK_STRING) {
        /* adjacent string literals concatenate */
        size_t total = 0;
        uint32_t j = p->i;
        while (p->t[j].t == TK_STRING) total += p->t[j++].n;
        uint8_t *b = ar_alloc(&p->c->ar, total + 1);
        size_t o = 0;
        while (cur(p)->t == TK_STRING) { memcpy(b + o, cur(p)->s, cur(p)->n); o += cur(p)->n; adv(p); }
        x = nn(p, NK_CONST);
        x->cv = v_str(b, o);
        return x;
    }
    if (t->t == TK_INT) { x = nn(p, NK_CONST); x->cv = v_int(t->i); adv(p); return x; }
    if (t->t == TK_FLOAT) { x = nn(p, NK_CONST); x->cv = v_float(t->f); adv(p); return x; }
    if (is_op(t, '(')) {
        adv(p);
        x = parse_tuple(p, 0, 1, NULL, 1);
        expect_op(p, ')');
        return x;
    }
    if (is_op(t, '[')) {
        x = nn(p, NK_LIST);
        adv(p);
        node **tail = &x->a;
        int first = 1;
        while (!is_op(cur(p), ']')) {
            if (!first) expect_op(p, ',');
            first = 0;
            if (is_op(cur(p), ']')) break;
            node *it = parse_expression(p, 1);
            *tail = it; tail = &it->next;
        }
        expect_op(p, ']');
        return x;
    }
    if (is_op(t, '{')) {
        x = nn(p, NK_DICT);
        adv(p);
        node **tail = &x->a;
        int first = 1;
        while (!is_op(cur(p), '}')) {
            if (!first) expect_op(p, ',');
            first = 0;
            if (is_op(cur(p), '}')) break;
            node *pr = nn(p, NK_PAIR);
            pr->a = parse_expression(p, 1);
            expect_op(p, ':');
            pr->b = parse_expression(p, 1);
            *tail = pr; tail = &pr->next;
        }
        expect_op(p, '}');
        return x;
    }
    p_fail(p, TOKS_E_FORMAT, "unexpected token in expression");
}

static int tuple_end(ps *p, const char *extra_end)
{
    const token *t = cur(p);
    if (t->t == TK_VAR_END || t->t == TK_BLOCK_END || is_op(t, ')') || t->t == TK_EOF) return 1;
    if (extra_end && tname(t, extra_end)) return 1;
    return 0;
}

static node *parse_tuple(ps *p, int simplified, int with_condexpr, const char *extra_end, int explicit_paren)
{
    node *items = NULL, **tail = &items;
    int n = 0, is_tuple = 0;
    for (;;) {
        if (n) expect_op(p, ',');
        if (tuple_end(p, extra_end)) break;
        node *e = simplified ? parse_primary(p) : parse_expression(p, with_condexpr);
        *tail = e; tail = &e->next; n++;
        if (is_op(cur(p), ',')) is_tuple = 1; else break;
    }
    if (!is_tuple) {
        if (n) return items;
        if (!explicit_paren) p_fail(p, TOKS_E_FORMAT, "expected an expression");
    }
    node *x = nn(p, NK_TUPLE);
    x->a = items;
    return x;
}

static node *parse_expression(ps *p, int with_condexpr)
{
    return with_condexpr ? parse_condexpr(p) : parse_or(p);
}

/* (args, k=v, *a, **kw) into x->b as NK_ARG nodes */
static void parse_call_args(ps *p, node *x)
{
    expect_op(p, '(');
    node **tail = &x->b;
    int first = 1;
    while (!is_op(cur(p), ')')) {
        if (!first) { expect_op(p, ','); if (is_op(cur(p), ')')) break; }
        first = 0;
        node *a = nn(p, NK_ARG);
        if (is_op(cur(p), '*')) { adv(p); a->flags = 1; }
        else if (is_op(cur(p), 'P')) { adv(p); a->flags = 2; }
        else if (cur(p)->t == TK_NAME && is_op(look(p), '=')) {
            a->nm = chat_intern(p->c, cur(p)->s, cur(p)->n);
            a->s = cur(p)->s; a->sn = cur(p)->n;
            a->flags = 4;                                        /* keyword */
            adv(p); adv(p);
        }
        a->a = parse_expression(p, 1);
        *tail = a; tail = &a->next;
    }
    expect_op(p, ')');
}

static node *parse_subscribed(ps *p)
{
    node *args[3] = {NULL, NULL, NULL};
    if (is_op(cur(p), ':')) {
        adv(p);
    } else {
        node *e = parse_expression(p, 1);
        if (!is_op(cur(p), ':')) return e;
        adv(p);
        args[0] = e;
    }
    if (!is_op(cur(p), ']') && !is_op(cur(p), ',') && !is_op(cur(p), ':')) args[1] = parse_expression(p, 1);
    if (is_op(cur(p), ':')) {
        adv(p);
        if (!is_op(cur(p), ']') && !is_op(cur(p), ',')) args[2] = parse_expression(p, 1);
    }
    node *s = nn(p, NK_SLICE);
    s->b = args[0]; s->c = args[1]; s->d = args[2];
    return s;
}

static node *parse_postfix(ps *p, node *x)
{
    for (;;) {
        if (is_op(cur(p), '.')) {
            adv(p);
            const token *t = cur(p);
            if (t->t == TK_NAME) {
                node *g = nn(p, NK_GETATTR);
                g->a = x; g->s = t->s; g->sn = t->n;
                adv(p);
                x = g;
            } else if (t->t == TK_INT) {
                node *g = nn(p, NK_GETITEM);
                node *k = nn(p, NK_CONST);
                k->cv = v_int(t->i);
                g->a = x; g->b = k;
                adv(p);
                x = g;
            } else {
                p_fail(p, TOKS_E_FORMAT, "expected name or number after '.'");
            }
        } else if (is_op(cur(p), '[')) {
            adv(p);
            node *items = NULL, **tail = &items;
            int n = 0;
            while (!is_op(cur(p), ']')) {
                if (n) expect_op(p, ',');
                node *s = parse_subscribed(p);
                *tail = s; tail = &s->next; n++;
            }
            expect_op(p, ']');
            if (n == 0) p_fail(p, TOKS_E_FORMAT, "empty subscript");
            node *idx = items;
            if (n > 1) { idx = nn(p, NK_TUPLE); idx->a = items; }
            if (idx->k == NK_SLICE) { idx->a = x; x = idx; }
            else { node *g = nn(p, NK_GETITEM); g->a = x; g->b = idx; x = g; }
        } else if (is_op(cur(p), '(')) {
            node *c = nn(p, NK_CALL);
            c->a = x;
            parse_call_args(p, c);
            x = c;
        } else {
            return x;
        }
    }
}

/* a dotted name for filters and tests */
static void dotted(ps *p, const uint8_t **s, uint32_t *n)
{
    if (cur(p)->t != TK_NAME) p_fail(p, TOKS_E_FORMAT, "expected a name");
    *s = cur(p)->s; *n = cur(p)->n;
    adv(p);
    if (is_op(cur(p), '.')) p_fail(p, TOKS_E_UNSUPPORTED, "dotted filter or test name");
}

static node *parse_filter(ps *p, node *x, int start_inline)
{
    while (is_op(cur(p), '|') || start_inline) {
        if (!start_inline) adv(p);
        start_inline = 0;
        node *f = nn(p, NK_FILTER);
        dotted(p, &f->s, &f->sn);
        int id = builtin_filter(f->s, f->sn);                   /* < 0: fails when reached (jinja 3 does too) */
        f->nm = (uint32_t)id;
        f->a = x;
        if (is_op(cur(p), '(')) parse_call_args(p, f);
        x = f;
    }
    return x;
}

static node *parse_test(ps *p, node *x)
{
    adv(p);                                                     /* is */
    int neg = 0;
    if (tname(cur(p), "not")) { adv(p); neg = 1; }
    node *t = nn(p, NK_TEST);
    dotted(p, &t->s, &t->sn);
    int id = builtin_test(t->s, t->sn);
    t->nm = (uint32_t)id;
    t->a = x;
    const token *c = cur(p);
    if (is_op(c, '(')) {
        parse_call_args(p, t);
    } else if ((c->t == TK_NAME || c->t == TK_STRING || c->t == TK_INT || c->t == TK_FLOAT || is_op(c, '(')
                || is_op(c, '[') || is_op(c, '{'))
               && !tname(c, "else") && !tname(c, "or") && !tname(c, "and")) {
        if (tname(c, "is")) p_fail(p, TOKS_E_FORMAT, "you cannot chain multiple tests with is");
        node *arg = parse_postfix(p, parse_primary(p));
        node *a = nn(p, NK_ARG);
        a->a = arg;
        t->b = a;
    }
    if (neg) { node *n = nn(p, NK_NOT); n->a = t; return n; }
    return t;
}

static node *parse_filter_expr(ps *p, node *x)
{
    for (;;) {
        if (is_op(cur(p), '|')) x = parse_filter(p, x, 0);
        else if (tname(cur(p), "is")) x = parse_test(p, x);
        else if (is_op(cur(p), '(')) { node *c = nn(p, NK_CALL); c->a = x; parse_call_args(p, c); x = c; }
        else return x;
    }
}

/* ---- statements ---- */
static node *subparse(ps *p, const char *const *end, const char **ended);

static node *parse_assign_target(ps *p, int with_tuple, int with_namespace, const char *extra_end)
{
    if (with_namespace && cur(p)->t == TK_NAME && is_op(look(p), '.')) {
        node *x = nn(p, NK_NSATTR);
        x->nm = chat_intern(p->c, cur(p)->s, cur(p)->n);
        adv(p); adv(p);
        if (cur(p)->t != TK_NAME) p_fail(p, TOKS_E_FORMAT, "expected attribute name");
        x->s = cur(p)->s; x->sn = cur(p)->n;
        adv(p);
        return x;
    }
    node *t;
    if (with_tuple) t = parse_tuple(p, 1, 1, extra_end, 0);
    else t = parse_primary(p);
    /* every target must be a name */
    node *items = t->k == NK_TUPLE ? t->a : t;
    for (node *i = items; i; i = t->k == NK_TUPLE ? i->next : NULL) {
        if (i->k != NK_NAME) p_fail(p, TOKS_E_FORMAT, "can't assign to this target");
        if (t->k != NK_TUPLE) break;
    }
    return t;
}

static node *parse_for(ps *p)
{
    node *x = nn(p, NK_FOR);
    adv(p);                                                     /* for */
    x->a = parse_assign_target(p, 1, 0, "in");
    expect_name(p, "in");
    x->b = parse_tuple(p, 0, 0, "recursive", 0);
    if (tname(cur(p), "if")) { adv(p); x->e = parse_expression(p, 1); }
    if (tname(cur(p), "recursive")) { adv(p); x->flags |= 1; }
    expect_block_end(p);
    static const char *const e1[] = {"endfor", "else", NULL};
    static const char *const e2[] = {"endfor", NULL};
    const char *ended;
    x->c = subparse(p, e1, &ended);
    if (strcmp(ended, "else") == 0) { adv(p); expect_block_end(p); x->d = subparse(p, e2, &ended); }
    adv(p);                                                     /* endfor */
    expect_block_end(p);
    return x;
}

static node *parse_if(ps *p)
{
    node *x = nn(p, NK_IF), *res = x;
    adv(p);                                                     /* if */
    static const char *const ends[] = {"elif", "else", "endif", NULL};
    static const char *const e2[] = {"endif", NULL};
    for (;;) {
        x->a = parse_tuple(p, 0, 0, NULL, 0);
        expect_block_end(p);
        const char *ended;
        x->b = subparse(p, ends, &ended);
        if (strcmp(ended, "elif") == 0) {
            adv(p);
            node *y = nn(p, NK_IF);
            x->c = y;
            x = y;
            continue;
        }
        if (strcmp(ended, "else") == 0) {
            adv(p);
            expect_block_end(p);
            x->c = subparse(p, e2, &ended);
            x->flags = 1;                                       /* c is an else body */
        }
        break;
    }
    adv(p);                                                     /* endif */
    expect_block_end(p);
    return res;
}

static node *parse_set(ps *p)
{
    adv(p);                                                     /* set */
    node *target = parse_assign_target(p, 1, 1, NULL);
    if (is_op(cur(p), '=')) {
        adv(p);
        node *x = nn(p, NK_SET);
        x->a = target;
        x->b = parse_tuple(p, 0, 1, NULL, 0);
        expect_block_end(p);
        return x;
    }
    node *x = nn(p, NK_SETBLOCK);
    x->a = target;
    if (is_op(cur(p), '|')) x->c = parse_filter(p, NULL, 0);
    expect_block_end(p);
    static const char *const e[] = {"endset", NULL};
    const char *ended;
    x->b = subparse(p, e, &ended);
    adv(p);
    expect_block_end(p);
    return x;
}

/* which of varargs (1), kwargs (2), caller (4) a macro body names: jinja gives the macro those parameters */
static int names_used(const struct toks_chat *c, const node *x)
{
    int f = 0;
    for (; x; x = x->next) {
        if (x->k == NK_NAME) {
            const uint8_t *s = c->names[x->nm];
            uint32_t n = c->name_len[x->nm];
            if (n == 7 && memcmp(s, "varargs", 7) == 0) f |= 1;
            if (n == 6 && memcmp(s, "kwargs", 6) == 0) f |= 2;
            if (n == 6 && memcmp(s, "caller", 6) == 0) f |= 4;
        }
        f |= names_used(c, x->a) | names_used(c, x->b) | names_used(c, x->c) | names_used(c, x->d) | names_used(c, x->e);
    }
    return f;
}

static node *parse_macro(ps *p)
{
    adv(p);                                                     /* macro */
    node *x = nn(p, NK_MACRO);
    if (cur(p)->t != TK_NAME) p_fail(p, TOKS_E_FORMAT, "expected macro name");
    x->nm = chat_intern(p->c, cur(p)->s, cur(p)->n);
    x->s = cur(p)->s; x->sn = cur(p)->n;
    adv(p);
    expect_op(p, '(');
    node **tail = &x->a;
    int first = 1;
    while (!is_op(cur(p), ')')) {
        if (!first) expect_op(p, ',');
        first = 0;
        if (cur(p)->t != TK_NAME) p_fail(p, TOKS_E_FORMAT, "expected parameter name");
        node *pa = nn(p, NK_PARAM);
        pa->nm = chat_intern(p->c, cur(p)->s, cur(p)->n);
        pa->s = cur(p)->s; pa->sn = cur(p)->n;
        adv(p);
        if (is_op(cur(p), '=')) { adv(p); pa->b = parse_expression(p, 1); }
        *tail = pa; tail = &pa->next;
    }
    expect_op(p, ')');
    expect_block_end(p);
    static const char *const e[] = {"endmacro", NULL};
    const char *ended;
    x->b = subparse(p, e, &ended);
    adv(p);
    expect_block_end(p);
    x->flags = (uint16_t)names_used(p->c, x->b);
    return x;
}

static node *parse_statement(ps *p)
{
    const token *t = cur(p);
    if (t->t != TK_NAME) p_fail(p, TOKS_E_FORMAT, "tag name expected");
    if (tname(t, "for")) return parse_for(p);
    if (tname(t, "if")) return parse_if(p);
    if (tname(t, "set")) return parse_set(p);
    if (tname(t, "macro")) return parse_macro(p);
    if (tname(t, "break") || tname(t, "continue")) {
        node *x = nn(p, tname(t, "break") ? NK_BREAK : NK_CONTINUE);
        adv(p);
        expect_block_end(p);
        return x;
    }
    if (tname(t, "generation")) {
        node *x = nn(p, NK_GEN);
        adv(p);
        expect_block_end(p);
        static const char *const e[] = {"endgeneration", NULL};
        const char *ended;
        x->a = subparse(p, e, &ended);
        adv(p);
        expect_block_end(p);
        p->c->has_generation = 1;
        return x;
    }
    if (tname(t, "filter")) {
        node *x = nn(p, NK_FILTERBLOCK);
        adv(p);
        x->a = parse_filter(p, NULL, 1);
        expect_block_end(p);
        static const char *const e[] = {"endfilter", NULL};
        const char *ended;
        x->b = subparse(p, e, &ended);
        adv(p);
        expect_block_end(p);
        return x;
    }
    p_fail(p, tname(t, "include") || tname(t, "import") || tname(t, "from") || tname(t, "extends")
              || tname(t, "block") || tname(t, "with") || tname(t, "autoescape") || tname(t, "call")
              || tname(t, "do") ? TOKS_E_UNSUPPORTED : TOKS_E_FORMAT,
           "statement '%.*s'", (int)t->n, (const char *)t->s);
}

static node *subparse(ps *p, const char *const *end, const char **ended)
{
    node *body = NULL, **tail = &body;
    for (;;) {
        const token *t = cur(p);
        node *x = NULL;
        if (t->t == TK_EOF) {
            if (end) p_fail(p, TOKS_E_FORMAT, "unexpected end of template, expected '%s'", end[0]);
            *ended = "";
            break;
        }
        if (t->t == TK_DATA) {
            x = nn(p, NK_DATA);
            x->s = t->s; x->sn = t->n;
            adv(p);
        } else if (t->t == TK_VAR_BEGIN) {
            adv(p);
            x = nn(p, NK_OUT);
            x->a = parse_tuple(p, 0, 1, NULL, 0);
            if (cur(p)->t != TK_VAR_END) p_fail(p, TOKS_E_FORMAT, "expected end of print statement");
            adv(p);
        } else if (t->t == TK_BLOCK_BEGIN) {
            adv(p);
            if (end) {
                for (const char *const *e = end; *e; e++)
                    if (tname(cur(p), *e)) { *ended = *e; return body; }
            }
            x = parse_statement(p);
        } else {
            p_fail(p, TOKS_E_FORMAT, "unexpected token");
        }
        *tail = x; tail = &x->next;
    }
    return body;
}

int64_t chat_parse(struct toks_chat *c, const ctoks *tk, toks_chat_err *err)
{
    ps p;
    memset(&p, 0, sizeof p);
    p.c = c; p.t = tk->t; p.n = tk->n; p.err = err;
    int rc = CH_SETJMP(p.jb);
    if (rc) return rc == 2 ? TOKS_E_UNSUPPORTED : TOKS_E_FORMAT;
    const char *ended;
    c->body = subparse(&p, NULL, &ended);
    return 0;
}
