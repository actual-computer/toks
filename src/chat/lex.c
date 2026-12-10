/* SPDX-License-Identifier: Apache-2.0 */
/* lex.c: jinja2 3.1's lexer (jinja2/lexer.py) with transformers' environment: trim_blocks, lstrip_blocks, default
 * delimiters, keep_trailing_newline off, newline_sequence "\n". Ported rule for rule:
 *  - the source's newlines (\r\n, \r, \n) become "\n" and one trailing empty line is dropped (tokeniter);
 *  - data before a tag: "-" in the tag start rstrips it (str.rstrip: python whitespace); otherwise, for a block or
 *    comment tag not marked "+", lstrip_blocks removes the whitespace between the last newline (or the start of
 *    a line: line_starting) and the tag when that is all whitespace;
 *  - block / comment end: "+%}" keeps what follows, "-%}" eats \s*, "%}" eats one "\n" (trim_blocks);
 *    variable end: "-}}" eats \s*, "}}" nothing;
 *  - inside a tag: whitespace skipped; end markers recognized only with brackets balanced; float before integer
 *    before name before string before operator (the longest operator first). */
#include <stdio.h>
#include <stdlib.h>
#include "chat.h"

static int lx_fail(toks_chat_err *err, uint32_t line, const char *msg)
{
    if (err) {
        err->code = TOKS_E_FORMAT;
        err->line = line;
        snprintf(err->msg, sizeof err->msg, "template syntax: %s (line %u)", msg, line);
    }
    return 0;
}

static int push(struct toks_chat *c, ctoks *o, token t)
{
    if (o->n == o->cap) {
        uint32_t nc = o->cap ? o->cap * 2 : 256;
        token *nt = realloc(o->t, (size_t)nc * sizeof *nt);
        if (!nt) { o->code = TOKS_E_NOMEM; return 0; }
        o->t = nt;
        o->cap = nc;
    }
    (void)c;
    o->t[o->n++] = t;
    return 1;
}

/* python str.isspace at p (any code point); *len its byte length */
static int sp_at(const uint8_t *p, size_t n, size_t *len)
{
    if (n == 0) return 0;
    if (p[0] < 0x80) { *len = 1; return u_isspace(p[0]); }
    uint32_t c = u8_dec(p, n, len);
    return u_isspace(c);
}

/* rstrip python whitespace: returns the new length */
static size_t rstrip_len(const uint8_t *s, size_t n)
{
    while (n > 0) {
        size_t k = n - 1;
        while (k > 0 && (s[k] & 0xC0) == 0x80) k--;             /* back to the lead byte */
        size_t l;
        if (!sp_at(s + k, n - k, &l)) break;
        n = k;
    }
    return n;
}

static size_t skip_ws(const uint8_t *s, size_t n, size_t i)
{
    size_t l;
    while (i < n && sp_at(s + i, n - i, &l)) i += l;
    return i;
}

/* the text s[a, b) as data, after the tag's strip sign and lstrip_blocks */
static int emit_data(struct toks_chat *c, ctoks *o, const uint8_t *src, size_t a, size_t b, int sign, int is_var,
                     uint32_t line)
{
    size_t e = b;
    if (sign == '-') {
        e = a + rstrip_len(src + a, b - a);
    } else if (sign != '+' && !is_var) {
        size_t l_pos = a;                                       /* the start of the text after its last newline */
        for (size_t k = b; k > a; k--) if (src[k - 1] == '\n') { l_pos = k; break; }
        int line_starting = a == 0 || src[a - 1] == '\n';
        if ((l_pos > a || line_starting) && l_pos < b && skip_ws(src, b, l_pos) == b) e = l_pos;
    }
    if (e > a) {
        token t = {0};
        t.t = TK_DATA; t.s = src + a; t.n = (uint32_t)(e - a); t.line = line;
        return push(c, o, t);
    }
    return 1;
}

/* decode a jinja string literal body (python unicode-escape over backslashreplace); into the compile arena */
static int decode_string(struct toks_chat *c, const uint8_t *s, size_t n, token *t, toks_chat_err *err)
{
    uint8_t *o = ar_alloc(&c->ar, n + 1), *q = o;
    for (size_t i = 0; i < n; ) {
        if (s[i] != '\\' || i + 1 >= n) { *q++ = s[i++]; continue; }
        uint8_t e = s[i + 1];
        i += 2;
        switch (e) {
        case '\n': break;
        case '\\': *q++ = '\\'; break;
        case '\'': *q++ = '\''; break;
        case '"': *q++ = '"'; break;
        case 'a': *q++ = 7; break;
        case 'b': *q++ = 8; break;
        case 'f': *q++ = 12; break;
        case 'n': *q++ = 10; break;
        case 'r': *q++ = 13; break;
        case 't': *q++ = 9; break;
        case 'v': *q++ = 11; break;
        case 'x': case 'u': case 'U': {
            size_t k = e == 'x' ? 2 : e == 'u' ? 4 : 8;
            uint32_t v = 0;
            if (i + k > n) return lx_fail(err, t->line, "truncated \\x/\\u escape");
            for (size_t j = 0; j < k; j++) {
                uint8_t h = s[i + j];
                uint32_t d = h >= '0' && h <= '9' ? (uint32_t)(h - '0') : h >= 'a' && h <= 'f' ? (uint32_t)(h - 'a' + 10)
                           : h >= 'A' && h <= 'F' ? (uint32_t)(h - 'A' + 10) : 99;
                if (d == 99) return lx_fail(err, t->line, "bad \\x/\\u escape");
                v = v * 16 + d;
            }
            if (v > 0x10FFFF || (v >= 0xD800 && v <= 0xDFFF)) return lx_fail(err, t->line, "escape outside unicode scalar values");
            i += k;
            q += u8_enc(v, q);
            break;
        }
        case 'N':
            if (err) { err->code = TOKS_E_UNSUPPORTED; err->line = t->line; snprintf(err->msg, sizeof err->msg, "unsupported template feature: \\N{...} escape (line %u)", t->line); }
            return 0;
        default:
            if (e >= '0' && e <= '7') {
                uint32_t v = (uint32_t)(e - '0');
                for (int j = 0; j < 2 && i < n && s[i] >= '0' && s[i] <= '7'; j++) v = v * 8 + (uint32_t)(s[i++] - '0');
                q += u8_enc(v, q);
            } else if (e >= 0x80) {
                if (err) { err->code = TOKS_E_UNSUPPORTED; err->line = t->line; snprintf(err->msg, sizeof err->msg, "unsupported template feature: backslash before a non-ascii char (line %u)", t->line); }
                return 0;
            } else {
                *q++ = '\\';
                *q++ = e;
            }
        }
    }
    t->s = o;
    t->n = (uint32_t)(q - o);
    return 1;
}

/* two-char operator codes */
#define OPC(a, b) ((a) == '/' && (b) == '/' ? 'F' : (a) == '*' && (b) == '*' ? 'P' : (a) == '=' && (b) == '=' ? 'E' \
                 : (a) == '!' && (b) == '=' ? 'N' : (a) == '<' && (b) == '=' ? 'L' : (a) == '>' && (b) == '=' ? 'G' : 0)

/* lex inside {{ }} / {% %} from s[i]; returns the position after the end marker (0 on error) */
static size_t lex_tag(struct toks_chat *c, ctoks *o, const uint8_t *s, size_t n, size_t i, int is_block,
                      uint32_t *line, toks_chat_err *err, int *ok)
{
    char bal[64];
    int nb = 0;
    *ok = 0;
    for (;;) {
        /* whitespace */
        size_t l;
        while (i < n && sp_at(s + i, n - i, &l)) { if (s[i] == '\n') (*line)++; i += l; }
        if (i >= n) { lx_fail(err, *line, is_block ? "missing %}" : "missing }}"); return 0; }
        /* end markers (balanced only) */
        if (nb == 0) {
            if (is_block) {
                if (i + 2 < n + 0 && s[i] == '+' && i + 2 < n && s[i + 1] == '%' && s[i + 2] == '}') {
                    token t = {0}; t.t = TK_BLOCK_END; t.line = *line;
                    if (!push(c, o, t)) return 0;
                    *ok = 1; return i + 3;
                }
                if (s[i] == '-' && i + 2 < n && s[i + 1] == '%' && s[i + 2] == '}') {
                    token t = {0}; t.t = TK_BLOCK_END; t.line = *line;
                    if (!push(c, o, t)) return 0;
                    size_t j = i + 3;
                    while (j < n && sp_at(s + j, n - j, &l)) { if (s[j] == '\n') (*line)++; j += l; }
                    *ok = 1; return j;
                }
                if (s[i] == '%' && i + 1 < n && s[i + 1] == '}') {
                    token t = {0}; t.t = TK_BLOCK_END; t.line = *line;
                    if (!push(c, o, t)) return 0;
                    size_t j = i + 2;
                    if (j < n && s[j] == '\n') { j++; (*line)++; }      /* trim_blocks */
                    *ok = 1; return j;
                }
            } else {
                if (s[i] == '-' && i + 2 < n && s[i + 1] == '}' && s[i + 2] == '}') {
                    token t = {0}; t.t = TK_VAR_END; t.line = *line;
                    if (!push(c, o, t)) return 0;
                    size_t j = i + 3;
                    while (j < n && sp_at(s + j, n - j, &l)) { if (s[j] == '\n') (*line)++; j += l; }
                    *ok = 1; return j;
                }
                if (s[i] == '}' && i + 1 < n && s[i + 1] == '}') {
                    token t = {0}; t.t = TK_VAR_END; t.line = *line;
                    if (!push(c, o, t)) return 0;
                    *ok = 1; return i + 2;
                }
            }
        }
        token t = {0};
        t.line = *line;
        uint8_t ch = s[i];
        /* float: digits ( (. digits)? e[+-]?digits | . digits ), not after a '.' */
        if (ch >= '0' && ch <= '9') {
            size_t j = i;
            while (j < n && ((s[j] >= '0' && s[j] <= '9') || s[j] == '_')) j++;
            size_t k = j;
            int isf = 0;
            int after_dot = i > 0 && s[i - 1] == '.';
            if (!after_dot) {
                if (k < n && s[k] == '.' && k + 1 < n && s[k + 1] >= '0' && s[k + 1] <= '9') {
                    k++;
                    while (k < n && ((s[k] >= '0' && s[k] <= '9') || s[k] == '_')) k++;
                    isf = 1;
                }
                if (k < n && (s[k] == 'e' || s[k] == 'E')) {
                    size_t m = k + 1;
                    if (m < n && (s[m] == '+' || s[m] == '-')) m++;
                    if (m < n && s[m] >= '0' && s[m] <= '9') {
                        while (m < n && ((s[m] >= '0' && s[m] <= '9') || s[m] == '_')) m++;
                        k = m;
                        isf = 1;
                    }
                }
            }
            char buf[128];
            size_t bn = 0;
            if (isf) {
                for (size_t q = i; q < k && bn < sizeof buf - 1; q++) if (s[q] != '_') buf[bn++] = (char)s[q];
                buf[bn] = 0;
                t.t = TK_FLOAT; t.f = c_strtod(buf, NULL);
                i = k;
            } else {
                if (ch == '0' && j > i + 1) {
                    for (size_t q = i; q < j; q++) if (s[q] != '0' && s[q] != '_') { lx_fail(err, *line, "leading zeros in integer"); return 0; }
                }
                if (ch == '0' && i + 1 < n && (s[i + 1] == 'x' || s[i + 1] == 'o' || s[i + 1] == 'b' || s[i + 1] == 'X' || s[i + 1] == 'O' || s[i + 1] == 'B')) {
                    if (err) { err->code = TOKS_E_UNSUPPORTED; err->line = *line; snprintf(err->msg, sizeof err->msg, "unsupported template feature: hex/octal/binary integer literal (line %u)", *line); }
                    return 0;
                }
                int64_t v = 0;
                for (size_t q = i; q < j; q++) {
                    if (s[q] == '_') continue;
                    if (v > (INT64_MAX - 9) / 10) { lx_fail(err, *line, "integer literal too large"); return 0; }
                    v = v * 10 + (s[q] - '0');
                }
                t.t = TK_INT; t.i = v;
                i = j;
            }
            if (!push(c, o, t)) return 0;
            continue;
        }
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch == '_') {
            size_t j = i + 1;
            while (j < n && ((s[j] >= 'a' && s[j] <= 'z') || (s[j] >= 'A' && s[j] <= 'Z') || (s[j] >= '0' && s[j] <= '9') || s[j] == '_')) j++;
            if (j < n && s[j] >= 0x80) {
                if (err) { err->code = TOKS_E_UNSUPPORTED; err->line = *line; snprintf(err->msg, sizeof err->msg, "unsupported template feature: non-ascii identifier (line %u)", *line); }
                return 0;
            }
            t.t = TK_NAME; t.s = s + i; t.n = (uint32_t)(j - i);
            i = j;
            if (!push(c, o, t)) return 0;
            continue;
        }
        if (ch == '\'' || ch == '"') {
            size_t j = i + 1;
            while (j < n && s[j] != ch) {
                if (s[j] == '\\' && j + 1 < n) j++;
                if (s[j] == '\n') (*line)++;
                j++;
            }
            if (j >= n) { lx_fail(err, *line, "unterminated string"); return 0; }
            t.t = TK_STRING;
            if (!decode_string(c, s + i + 1, j - i - 1, &t, err)) return 0;
            i = j + 1;
            if (!push(c, o, t)) return 0;
            continue;
        }
        /* operators */
        if (i + 1 < n && OPC(ch, s[i + 1])) {
            t.t = TK_OP; t.op = (uint8_t)OPC(ch, s[i + 1]);
            i += 2;
            if (!push(c, o, t)) return 0;
            continue;
        }
        if (strchr("+-/*%~[](){}=.:|,;<>", ch) && ch != 0) {
            if (ch == '(' || ch == '[' || ch == '{') {
                if (nb == (int)sizeof bal) { lx_fail(err, *line, "brackets nested too deep"); return 0; }
                bal[nb++] = ch == '(' ? ')' : ch == '[' ? ']' : '}';
            } else if (ch == ')' || ch == ']' || ch == '}') {
                if (nb == 0 || bal[nb - 1] != (char)ch) { lx_fail(err, *line, "unbalanced bracket"); return 0; }
                nb--;
            }
            t.t = TK_OP; t.op = ch;
            i++;
            if (!push(c, o, t)) return 0;
            continue;
        }
        if (ch >= 0x80) {                                       /* jinja2 names are unicode identifiers (é, 名前) */
            if (err) { err->code = TOKS_E_UNSUPPORTED; err->line = *line; snprintf(err->msg, sizeof err->msg, "unsupported template feature: non-ascii identifier (line %u)", *line); }
            return 0;
        }
        lx_fail(err, *line, "unexpected character");
        return 0;
    }
}

int64_t chat_lex(struct toks_chat *c, const uint8_t *src0, size_t len0, ctoks *o, toks_chat_err *err)
{
    /* newline normalization and the trailing empty line */
    uint8_t *src = ar_alloc(&c->ar, len0 + 1);
    size_t n = 0;
    for (size_t i = 0; i < len0; i++) {
        if (src0[i] == '\r') { src[n++] = '\n'; if (i + 1 < len0 && src0[i + 1] == '\n') i++; }
        else src[n++] = src0[i];
    }
    if (n > 0 && src[n - 1] == '\n') n--;
    src[n] = 0;

    size_t i = 0;
    uint32_t line = 1;
    while (i < n) {
        /* the next tag start: {{ {% {# */
        size_t p = i;
        while (p + 1 < n && !(src[p] == '{' && (src[p + 1] == '{' || src[p + 1] == '%' || src[p + 1] == '#'))) p++;
        if (p + 1 >= n) {                                          /* the rest is data */
            if (!emit_data(c, o, src, i, n, '+', 1, line)) return TOKS_E_NOMEM;
            break;
        }
        uint8_t kind = src[p + 1];
        size_t q = p + 2;
        int sign = 0;
        if (q < n && (src[q] == '-' || src[q] == '+')) sign = src[q++];
        uint32_t dline = line;
        for (size_t k = i; k < p; k++) if (src[k] == '\n') line++;

        /* raw block: {% raw %} ... {% endraw %} */
        if (kind == '%') {
            size_t r = skip_ws(src, n, q);
            if (r + 3 <= n && memcmp(src + r, "raw", 3) == 0) {
                size_t r2 = skip_ws(src, n, r + 3);
                int endok = 0;
                size_t after = 0;
                if (r2 + 2 < n + 1 && src[r2] == '-' && r2 + 2 < n && src[r2 + 1] == '%' && src[r2 + 2] == '}') { endok = 1; after = skip_ws(src, n, r2 + 3); }
                else if (r2 + 1 < n && src[r2] == '%' && src[r2 + 1] == '}') { endok = 1; after = r2 + 2; }
                if (endok) {
                    if (!emit_data(c, o, src, i, p, sign, 0, dline)) return TOKS_E_NOMEM;
                    /* find {%(-|+)? \s* endraw \s* (+%}|-%}\s*|%}\n?) */
                    size_t s2 = after;
                    for (;;) {
                        while (s2 + 1 < n && !(src[s2] == '{' && src[s2 + 1] == '%')) s2++;
                        if (s2 + 1 >= n) { lx_fail(err, line, "missing endraw"); return TOKS_E_FORMAT; }
                        size_t a = s2 + 2;
                        int esign = 0;
                        if (a < n && (src[a] == '-' || src[a] == '+')) esign = src[a++];
                        a = skip_ws(src, n, a);
                        if (a + 6 <= n && memcmp(src + a, "endraw", 6) == 0) {
                            size_t b = skip_ws(src, n, a + 6);
                            size_t endp = 0;
                            if (b + 2 < n + 1 && b + 2 <= n - 0 && src[b] == '+' && b + 2 < n && src[b + 1] == '%' && src[b + 2] == '}') endp = b + 3;
                            else if (src[b] == '-' && b + 2 < n && src[b + 1] == '%' && src[b + 2] == '}') endp = skip_ws(src, n, b + 3);
                            else if (src[b] == '%' && b + 1 < n && src[b + 1] == '}') { endp = b + 2; if (endp < n && src[endp] == '\n') endp++; }
                            if (endp) {
                                if (!emit_data(c, o, src, after, s2, esign, 0, line)) return TOKS_E_NOMEM;
                                for (size_t k = p; k < endp; k++) if (src[k] == '\n') line++;
                                i = endp;
                                break;
                            }
                        }
                        s2 += 2;
                    }
                    continue;
                }
            }
        }

        if (!emit_data(c, o, src, i, p, sign, kind == '{', dline)) return TOKS_E_NOMEM;
        if (kind == '#') {
            /* (.*?)((?:\+#}|\-#}\s*|#}\n?)) */
            size_t e = q;
            while (e + 1 < n && !(src[e] == '#' && src[e + 1] == '}')) e++;
            if (e + 1 >= n) { lx_fail(err, line, "missing end of comment tag"); return TOKS_E_FORMAT; }
            for (size_t k = q; k < e; k++) if (src[k] == '\n') line++;
            size_t j = e + 2;
            if (e > q && src[e - 1] == '-') j = skip_ws(src, n, j);
            else if (e > q && src[e - 1] == '+') { /* keep */ }
            else if (j < n && src[j] == '\n') j++;
            for (size_t k = e; k < j; k++) if (src[k] == '\n') line++;
            i = j;
            continue;
        }
        token t = {0};
        t.t = kind == '{' ? TK_VAR_BEGIN : TK_BLOCK_BEGIN;
        t.line = line;
        if (!push(c, o, t)) return TOKS_E_NOMEM;
        int ok;
        size_t j = lex_tag(c, o, src, n, q, kind == '%', &line, err, &ok);
        if (!ok) return o->code ? o->code : err && err->code ? err->code : TOKS_E_FORMAT;
        i = j;
    }
    token t = {0};
    t.t = TK_EOF;
    t.line = line;
    if (!push(c, o, t)) return TOKS_E_NOMEM;
    return 0;
}
