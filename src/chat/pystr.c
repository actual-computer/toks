/* SPDX-License-Identifier: Apache-2.0 */
/* pystr.c: python's str semantics over utf-8, from cpython's unicodeobject.c with the tables of utab.c (the
 * reference python's unicode version): full case mappings with the final-sigma rule, str.is*(), re's \w, int() and
 * float() of a string, printf-style % formatting. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "chat.h"
#include "utab.h"

/* a str as code points (in the arena) */
static uint32_t *cps(rstate *r, const val *s, uint32_t *n)
{
    uint32_t *c = ar_alloc(&r->ar, ((size_t)s->n + 1) * sizeof *c);
    uint32_t k = 0;
    for (uint32_t i = 0; i < s->n; ) {
        size_t l;
        c[k++] = u8_dec(s->u.s + i, s->n - i, &l);
        i += (uint32_t)l;
    }
    *n = k;
    return c;
}

static void put_cp(rstate *r, outbuf *o, uint32_t c)
{
    uint8_t b[4];
    ob_put(r, o, b, u8_enc(c, b));
}

static void put_map(rstate *r, outbuf *o, const ucase_map *m, uint32_t c)
{
    const uint32_t *p;
    uint32_t n = u_casemap(m, c, &p);
    if (!n) { put_cp(r, o, c); return; }
    for (uint32_t i = 0; i < n; i++) put_cp(r, o, p[i]);
}

/* cpython's handle_capital_sigma: U+03A3 lowers to final U+03C2 after a cased letter (case-ignorables skipped)
 * and not before one */
static uint32_t lower_sigma(const uint32_t *c, uint32_t n, uint32_t i)
{
    int64_t j = (int64_t)i - 1;
    while (j >= 0 && (u_flags(c[j]) & UF_CASE_IGNORABLE)) j--;
    int fin = j >= 0 && (u_flags(c[j]) & UF_CASED);
    if (fin && i + 1 < n) {
        uint32_t k = i + 1;
        while (k < n && (u_flags(c[k]) & UF_CASE_IGNORABLE)) k++;
        fin = k == n || !(u_flags(c[k]) & UF_CASED);
    }
    return fin ? 0x3C2 : 0x3C3;
}

static void put_lower(rstate *r, outbuf *o, const uint32_t *c, uint32_t n, uint32_t i)
{
    if (c[i] == 0x3A3) put_cp(r, o, lower_sigma(c, n, i));
    else put_map(r, o, &utab_lower, c[i]);
}

/* the case mapping of c[0..n) appended to o */
static void case_run(rstate *r, outbuf *o, const uint32_t *c, uint32_t n, int mode)
{
    int prev_cased = 0;
    for (uint32_t i = 0; i < n; i++) {
        switch (mode) {
        case PYCASE_UPPER: put_map(r, o, &utab_upper, c[i]); break;
        case PYCASE_LOWER: put_lower(r, o, c, n, i); break;
        case PYCASE_TITLE:                                      /* str.title() */
            if (prev_cased) put_lower(r, o, c, n, i); else put_map(r, o, &utab_title, c[i]);
            prev_cased = (u_flags(c[i]) & UF_CASED) != 0;
            break;
        case PYCASE_CAPITALIZE:                                 /* str.capitalize(): title case first (3.8+) */
            if (i == 0) put_map(r, o, &utab_title, c[i]); else put_lower(r, o, c, n, i);
            break;
        default: break;
        }
    }
}

static int jtitle_sep(uint32_t c)                               /* jinja's _word_beginning_split_re: [-\s({\[<] */
{
    return c == '-' || c == '(' || c == '{' || c == '[' || c == '<' || u_isspace(c);
}

val py_case(rstate *r, const val *s, int mode)
{
    if (s->ascii) {                                             /* ascii maps to ascii */
        uint8_t *o = ar_alloc(&r->ar, (size_t)s->n + 1);
        int prev_cased = 0, prev_sep = 1;
        for (uint32_t i = 0; i < s->n; i++) {
            uint8_t c = s->u.s[i], d = c;
            int up = c >= 'A' && c <= 'Z', lo = c >= 'a' && c <= 'z';
            switch (mode) {
            case PYCASE_UPPER: if (lo) d = (uint8_t)(c - 32); break;
            case PYCASE_LOWER: if (up) d = (uint8_t)(c + 32); break;
            case PYCASE_TITLE: if (prev_cased ? up : lo) d = (uint8_t)(prev_cased ? c + 32 : c - 32); prev_cased = up || lo; break;
            case PYCASE_CAPITALIZE: if (i == 0 ? lo : up) d = (uint8_t)(i == 0 ? c - 32 : c + 32); break;
            case PYCASE_JTITLE: {
                int sep = jtitle_sep(c);
                /* a run starts where sep-ness changes: its first char upper, the rest lower */
                int start = i == 0 || sep != prev_sep;
                if (start ? lo : up) d = (uint8_t)(start ? c - 32 : c + 32);
                prev_sep = sep;
                break;
            }
            default: break;
            }
            o[i] = d;
        }
        return v_str(o, s->n);
    }
    uint32_t n;
    uint32_t *c = cps(r, s, &n);
    outbuf o = OB_TEMP;
    if (mode == PYCASE_JTITLE) {
        /* "".join(item[0].upper() + item[1:].lower() for item in re.split(r"([-\s({\[<]+)", s) if item) */
        uint32_t i = 0;
        while (i < n) {
            int sep = jtitle_sep(c[i]);
            uint32_t j = i + 1;
            while (j < n && jtitle_sep(c[j]) == sep) j++;
            put_map(r, &o, &utab_upper, c[i]);
            case_run(r, &o, c + i + 1, j - i - 1, PYCASE_LOWER);
            i = j;
        }
    } else {
        case_run(r, &o, c, n, mode);
    }
    val v = ob_take(r, &o);
    ob_free(&o);
    return v;
}

int py_is(const val *s, int which)
{
    if (s->n == 0) return which == PYIS_PRINTABLE || which == PYIS_ASCII;
    int cased = 0, prev_cased = 0;
    for (uint32_t i = 0; i < s->n; ) {
        size_t l;
        uint32_t c = u8_dec(s->u.s + i, s->n - i, &l);
        i += (uint32_t)l;
        uint32_t f = u_flags(c);
        switch (which) {
        case PYIS_DIGIT: if (!(f & UF_DIGIT)) return 0; break;
        case PYIS_DECIMAL: if (!(f & UF_DECIMAL)) return 0; break;
        case PYIS_NUMERIC: if (!(f & UF_NUMERIC)) return 0; break;
        case PYIS_ALPHA: if (!(f & UF_ALPHA)) return 0; break;
        case PYIS_ALNUM: if (!(f & (UF_ALPHA | UF_DECIMAL | UF_DIGIT | UF_NUMERIC))) return 0; break;
        case PYIS_SPACE: if (!(f & UF_SPACE)) return 0; break;
        case PYIS_PRINTABLE: if (!(f & UF_PRINTABLE)) return 0; break;
        case PYIS_ASCII: if (c >= 0x80) return 0; break;
        case PYIS_UPPER: if (f & (UF_LOWER | UF_TITLE)) return 0; if (f & UF_UPPER) cased = 1; break;
        case PYIS_LOWER: if (f & (UF_UPPER | UF_TITLE)) return 0; if (f & UF_LOWER) cased = 1; break;
        case PYIS_TITLE:
            if (f & (UF_UPPER | UF_TITLE)) { if (prev_cased) return 0; prev_cased = cased = 1; }
            else if (f & UF_LOWER) { if (!prev_cased) return 0; prev_cased = cased = 1; }
            else prev_cased = 0;
            break;
        default: return 0;
        }
    }
    return which == PYIS_UPPER || which == PYIS_LOWER || which == PYIS_TITLE ? cased : 1;
}

int u_isword(uint32_t c)                                        /* re's \w on str: isalnum() or '_' */
{
    if (c < 0x80) return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    return (u_flags(c) & (UF_ALPHA | UF_DECIMAL | UF_DIGIT | UF_NUMERIC)) != 0;
}

int64_t py_wordcount(const val *s)                              /* len(re.findall(r"\w+", s)) */
{
    int64_t k = 0;
    int in = 0;
    for (uint32_t i = 0; i < s->n; ) {
        size_t l;
        uint32_t c = u8_dec(s->u.s + i, s->n - i, &l);
        i += (uint32_t)l;
        int w = u_isword(c);
        if (w && !in) k++;
        in = w;
    }
    return k;
}

/* a unicode decimal digit's value (Nd runs are whole 0..9 blocks); -1 when c is none */
static int dec_value(uint32_t c)
{
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c < 0x80 || !(u_flags(c) & UF_DECIMAL)) return -1;
    uint32_t s = c;
    while (s > 0 && (u_flags(s - 1) & UF_DECIMAL)) s--;
    return (int)((c - s) % 10);
}

/* a str stripped of python whitespace, as code points */
static uint32_t *stripped(rstate *r, const val *s, uint32_t *n)
{
    uint32_t k;
    uint32_t *c = cps(r, s, &k);
    uint32_t a = 0;
    while (a < k && u_isspace(c[a])) a++;
    while (k > a && u_isspace(c[k - 1])) k--;
    *n = k - a;
    return c + a;
}

int py_parse_int(rstate *r, const val *s, int64_t base, val *out)
{
    if (base != 0 && (base < 2 || base > 36)) return -2;
    uint32_t n;
    const uint32_t *c = stripped(r, s, &n);
    uint32_t i = 0;
    int neg = 0;
    if (i < n && (c[i] == '+' || c[i] == '-')) neg = c[i++] == '-';
    int prefixed = 0;
    if (i + 1 < n && c[i] == '0') {
        uint32_t p = c[i + 1] | 0x20;
        int pb = p == 'x' ? 16 : p == 'o' ? 8 : p == 'b' ? 2 : 0;
        if (pb && (base == 0 || base == pb)) { base = pb; i += 2; prefixed = 1; }
    }
    if (base == 0) {
        base = 10;
        /* base 0: a decimal with a leading zero must be all zeros */
        if (i < n && c[i] == '0') {
            for (uint32_t k = i; k < n; k++) if (c[k] != '0' && c[k] != '_') return -1;
        }
    }
    char dig[512];
    uint32_t nd = 0;
    int last_us = prefixed;                                     /* "0x_1" is fine, "_1" is not */
    if (i >= n) return -1;
    for (; i < n; i++) {
        if (c[i] == '_') { if (last_us == 1 || (nd == 0 && !prefixed)) return -1; last_us = 1; continue; }
        int d = dec_value(c[i]);
        if (d < 0) {
            uint32_t l = c[i] | 0x20;
            if (c[i] < 0x80 && l >= 'a' && l <= 'z') d = (int)(l - 'a') + 10;
            else return -1;
        }
        if (d >= base) return -1;
        if (nd + 1 >= sizeof dig) return -3;
        dig[nd++] = (char)(d < 10 ? '0' + d : 'a' + d - 10);
        last_us = 0;
    }
    if (nd == 0 || last_us == 1) return -1;
    /* value: fits int64? */
    uint64_t v = 0;
    int big = 0;
    for (uint32_t k = 0; k < nd; k++) {
        uint64_t d = (uint64_t)(dig[k] <= '9' ? dig[k] - '0' : dig[k] - 'a' + 10);
        if (v > (UINT64_MAX - d) / (uint64_t)base) { big = 1; break; }
        v = v * (uint64_t)base + d;
    }
    if (!big && (neg ? v <= (uint64_t)INT64_MAX + 1 : v <= (uint64_t)INT64_MAX)) {
        *out = v_int(neg ? (int64_t)(0 - v) : (int64_t)v);
        return 0;
    }
    if (base != 10) return -3;                                  /* a big int in another base: unsupported */
    uint32_t z = 0;
    while (z + 1 < nd && dig[z] == '0') z++;
    uint8_t *b = ar_alloc(&r->ar, nd - z + 2);
    uint32_t k = 0;
    if (neg) b[k++] = '-';
    memcpy(b + k, dig + z, nd - z);
    *out = v_str(b, k + nd - z);
    out->t = VT_BIGINT;
    return 0;
}

int py_parse_float(rstate *r, const val *s, double *out)
{
    uint32_t n;
    const uint32_t *c = stripped(r, s, &n);
    char b[512];
    uint32_t k = 0, i = 0;
    if (n == 0 || n >= sizeof b) return -1;
    if (c[i] == '+' || c[i] == '-') b[k++] = (char)c[i++];
    /* inf / infinity / nan, any case */
    static const char *const words[] = {"infinity", "inf", "nan"};
    for (int w = 0; w < 3; w++) {
        size_t l = strlen(words[w]);
        if (n - i != l) continue;
        uint32_t q = 0;
        while (q < l && c[i + q] < 0x80 && (char)(c[i + q] | 0x20) == words[w][q]) q++;
        if (q == l) { *out = w == 2 ? NAN : (b[0] == '-' ? -INFINITY : INFINITY); return 0; }
    }
    int digits = 0, last = 0;                                   /* last: 1 digit, 2 '_', 0 other */
    int seen_dot = 0, seen_e = 0, edigits = 0;
    for (; i < n; i++) {
        uint32_t ch = c[i];
        int d = dec_value(ch);
        if (d >= 0) { b[k++] = (char)('0' + d); if (seen_e) edigits++; else digits++; last = 1; continue; }
        if (ch == '_') { if (last != 1 || i + 1 >= n || dec_value(c[i + 1]) < 0) return -1; last = 2; continue; }
        if (ch == '.' && !seen_dot && !seen_e) { seen_dot = 1; b[k++] = '.'; last = 0; continue; }
        if ((ch == 'e' || ch == 'E') && !seen_e && digits) {
            seen_e = 1; b[k++] = 'e'; last = 0;
            if (i + 1 < n && (c[i + 1] == '+' || c[i + 1] == '-')) b[k++] = (char)c[++i];
            continue;
        }
        return -1;
    }
    if (!digits || (seen_e && !edigits)) return -1;
    b[k] = 0;
    *out = c_strtod(b, NULL);
    return 0;
}

/* ---- printf-style formatting: fmt % args ---- */
val py_percent(rstate *r, const val *fmt, const val *args, uint32_t line)
{
    const val *pos = NULL;
    uint32_t npos = 1, ai = 0;
    if (args->t == VT_TUPLE) { pos = args->u.l->v; npos = args->u.l->n; }
    else pos = args;
    int mapping = args->t == VT_DICT;
    /* python treats any subscriptable non-tuple, non-str argument as a mapping: no "not all converted" */
    int mapping_like = mapping || args->t == VT_LIST || args->t == VT_UNDEF || args->t == VT_RANGE;
    outbuf o = OB_TEMP;
    const uint8_t *s = fmt->u.s;
    uint32_t n = fmt->n;
    for (uint32_t i = 0; i < n; i++) {
        if (s[i] != '%') { ob_putc(r, &o, s[i]); continue; }
        if (++i >= n) goto incomplete;
        const val *v = NULL;
        if (s[i] == '(') {
            if (!mapping) { ob_free(&o); r_fail(r, TOKS_CHAT_E_TEMPLATE, line, "TypeError: format requires a mapping"); }
            uint32_t j = i + 1;
            while (j < n && s[j] != ')') j++;
            if (j >= n) goto incomplete;
            v = d_gets(args->u.d, (const char *)s + i + 1, j - i - 1);
            if (!v) { ob_free(&o); r_fail(r, TOKS_CHAT_E_TEMPLATE, line, "KeyError: '%.*s'", (int)(j - i - 1), (const char *)s + i + 1); }
            i = j + 1;
            if (i >= n) goto incomplete;
        }
        char spec[48];
        uint32_t sk = 0;
        spec[sk++] = '%';
        int left = 0, zero = 0, alt = 0;
        while (i < n && (s[i] == '-' || s[i] == '+' || s[i] == ' ' || s[i] == '#' || s[i] == '0')) {
            if (s[i] == '-') left = 1;
            if (s[i] == '0') zero = 1;
            if (s[i] == '#') alt = 1;
            if (sk < 8) spec[sk++] = (char)s[i];
            i++;
        }
        int width = -1, prec = -1;
        if (i < n && s[i] == '*') { ob_free(&o); r_fail(r, TOKS_E_UNSUPPORTED, line, "unsupported template feature: %% with *"); }
        while (i < n && s[i] >= '0' && s[i] <= '9') { width = (width < 0 ? 0 : width) * 10 + (s[i] - '0'); if (width > 1000) goto unsup; i++; }
        if (i < n && s[i] == '.') {
            i++;
            prec = 0;
            while (i < n && s[i] >= '0' && s[i] <= '9') { prec = prec * 10 + (s[i] - '0'); if (prec > 1000) goto unsup; i++; }
        }
        while (i < n && (s[i] == 'h' || s[i] == 'l' || s[i] == 'L')) i++;     /* length modifiers: ignored */
        if (i >= n) goto incomplete;
        uint8_t ty = s[i];
        if (ty == '%') { ob_putc(r, &o, '%'); continue; }
        if (!v) {
            if (mapping_like && args->t != VT_TUPLE) v = args;
            else {
                if (ai >= npos) { ob_free(&o); r_fail(r, TOKS_CHAT_E_TEMPLATE, line, "TypeError: not enough arguments for format string"); }
                v = &pos[ai++];
            }
        }
        char nb[1100];
        int k;
        switch (ty) {
        case 's': case 'r': case 'a': {
            if (ty == 'a') goto unsup;
            outbuf t = OB_TEMP;
            if (ty == 's') py_str(r, &t, v); else py_repr(r, &t, v);
            val tv = ob_take(r, &t);
            ob_free(&t);
            uint64_t cl = s_cplen(&tv);
            uint32_t bytes = tv.n;
            if (prec >= 0 && cl > (uint64_t)prec) {                 /* truncate to prec code points */
                uint32_t b = 0;
                for (int q = 0; q < prec; q++) { b++; while (b < tv.n && (tv.u.s[b] & 0xC0) == 0x80) b++; }
                bytes = b;
                cl = (uint64_t)prec;
            }
            int64_t pad = width > 0 && (uint64_t)width > cl ? (int64_t)((uint64_t)width - cl) : 0;
            if (!left) for (int64_t q = 0; q < pad; q++) ob_putc(r, &o, ' ');
            ob_put(r, &o, tv.u.s, bytes);
            if (left) for (int64_t q = 0; q < pad; q++) ob_putc(r, &o, ' ');
            continue;
        }
        case 'd': case 'i': case 'u': case 'x': case 'X': case 'o': case 'c': {
            int64_t x;
            if (v->t == VT_INT || v->t == VT_BOOL) x = v->u.i;
            else if (v->t == VT_FLOAT && ty != 'x' && ty != 'X' && ty != 'o' && ty != 'c') {
                if (!isfinite(v->u.f) || fabs(v->u.f) >= 9.2e18) goto unsup;
                x = (int64_t)v->u.f;
            } else if (ty == 'c' && v->t == VT_STR && s_cplen(v) == 1) {
                ob_put(r, &o, v->u.s, v->n);
                continue;
            } else {
                ob_free(&o);
                r_fail(r, TOKS_CHAT_E_TEMPLATE, line, "TypeError: %%%c format: a real number is required, not %s", ty, py_type(v));
            }
            if (ty == 'c') {
                if (x < 0 || x > 0x10FFFF) { ob_free(&o); r_fail(r, TOKS_CHAT_E_TEMPLATE, line, "OverflowError: %%c arg not in range(0x110000)"); }
                if (width > 1 || left) goto unsup;
                put_cp(r, &o, (uint32_t)x);
                continue;
            }
            if (alt && ty == 'o') goto unsup;                    /* python writes 0o, C writes 0 */
            if (ty == 'i' || ty == 'u') ty = 'd';
            if (width >= 0) sk += (uint32_t)snprintf(spec + sk, sizeof spec - sk, "%d", width);
            if (prec >= 0) sk += (uint32_t)snprintf(spec + sk, sizeof spec - sk, ".%d", prec);
            spec[sk++] = 'l'; spec[sk++] = 'l'; spec[sk++] = (char)ty; spec[sk] = 0;
            if ((ty == 'x' || ty == 'X' || ty == 'o') && x < 0) {
                /* python: a sign and the magnitude; C: two's complement */
                if (zero || width >= 0 || prec >= 0) goto unsup;
                spec[1] = 0;
                k = snprintf(nb, sizeof nb, ty == 'o' ? "-%llo" : ty == 'x' ? "-%llx" : "-%llX", (unsigned long long)(0 - (uint64_t)x));
            } else {
                k = snprintf(nb, sizeof nb, spec, (long long)x);
            }
            (void)zero;
            if (k < 0 || (size_t)k >= sizeof nb) { ob_free(&o); goto unsup; }   /* cannot happen: width <= 1000 */
            ob_put(r, &o, nb, (size_t)k);
            continue;
        }
        case 'f': case 'F': case 'e': case 'E': case 'g': case 'G': {
            double x;
            if (v->t == VT_FLOAT) x = v->u.f;
            else if (v->t == VT_INT || v->t == VT_BOOL) x = (double)v->u.i;
            else { ob_free(&o); r_fail(r, TOKS_CHAT_E_TEMPLATE, line, "TypeError: must be real number, not %s", py_type(v)); }
            if (!isfinite(x)) goto unsup;                       /* python writes inf / nan its own way */
            if (alt) goto unsup;
            if (width >= 0) sk += (uint32_t)snprintf(spec + sk, sizeof spec - sk, "%d", width);
            if (prec >= 0) sk += (uint32_t)snprintf(spec + sk, sizeof spec - sk, ".%d", prec);
            spec[sk++] = (char)ty; spec[sk] = 0;
            k = c_snprintf(nb, sizeof nb, spec, x);
            if (k < 0) { ob_free(&o); goto unsup; }
            if ((size_t)k >= sizeof nb) {                       /* '%.900f' % 1e300: over 1100 digits */
                char *big = ar_alloc(&r->ar, (size_t)k + 1);
                (void)c_snprintf(big, (size_t)k + 1, spec, x);
                ob_put(r, &o, big, (size_t)k);
            } else ob_put(r, &o, nb, (size_t)k);
            continue;
        }
        default:
            ob_free(&o);
            r_fail(r, TOKS_CHAT_E_TEMPLATE, line, "ValueError: unsupported format character '%c'", ty);
        }
    }
    /* a non-tuple argument that is subscriptable (list, dict) is never "not all converted" */
    if (!mapping_like && ai < npos) { ob_free(&o); r_fail(r, TOKS_CHAT_E_TEMPLATE, line, "TypeError: not all arguments converted during string formatting"); }
    {
        val res = ob_take(r, &o);
        ob_free(&o);
        return res;
    }
incomplete:
    ob_free(&o);
    r_fail(r, TOKS_CHAT_E_TEMPLATE, line, "ValueError: incomplete format");
unsup:
    ob_free(&o);
    r_fail(r, TOKS_E_UNSUPPORTED, line, "unsupported template feature: this %% format");
}
