/* k3_o200k_c.c: K3's c twin, template o200k (docs/templates/o200k.md §2-3), docs/notes/c-core.md §k3_o200k_c.c.1 */
#include "kernels.h"
#include "../gen/ucd_flags.h"

static uint64_t toks_o2_nd_run(const uint8_t *text, uint64_t len, uint64_t pos, uint64_t *run_end)
{
    uint64_t e = pos, cnt = 0u;
    uint32_t cp = 0u, k;
    while (e < len) {                                   /* bound: len - e */
        k = toks_utf8_len(text + e, len - e);
        if (k == 0u) { cp = 0xFFFFFFFFu; break; }
        cp = k == 1u ? text[e] : toks_cp_decode(text + e, k);
        if ((toks_ucd_flags(cp) & TOKS_UCD_ND) == 0u) { break; }
        e += k; cnt++;
    }
    if (cnt == 0u || (e < len && cp < 0x110000u && (toks_ucd_flags(cp) & TOKS_UCD_WORD) != 0u)) { return 0u; }
    *run_end = e;
    return cnt;
}

/* TOKS_TP_FLINT: non-ascii X carries TOKS_C_P|TOKS_C_FOLD_S; ascii X is 00-08, 0E-1F, 7F */
static inline int toks_o2_is_x(uint32_t cp, uint8_t bc)
{
    return (bc & (TOKS_C_BASE_MASK | TOKS_C_FOLD_S)) == (TOKS_C_P | TOKS_C_FOLD_S) ||
           (cp < 0x80u && (cp < 9u || cp - 14u < 18u || cp == 127u));
}

/* end of the maximal run of atoms whose class has the flag bit f (TOKS_C_LOWER, TOKS_C_HAN) from `from`. */
static uint64_t toks_o2_flag_run(const toks_tables *t, const uint8_t *text, uint64_t len,
                                 uint64_t from, uint8_t f, uint8_t strip)
{
    uint64_t e = from;
    while (e < len) {                                   /* bound: len - e (>= 1 byte per atom) */
        uint32_t cp, k;
        if ((toks_k3_atom(t, text + e, len - e, &cp, &k, strip) & f) == 0u) { break; }
        e += k;
    }
    return e;
}

/* K(e): the end of the contraction suffix at e, or e itself when there is none (o200k.md §3:
 * (?i:'s|'t|'re|'ve|'m|'ll|'d) -- the ascii cases plus U+017F, whose class carries TOKS_C_FOLD_S). */
static uint64_t toks_o2_contr(const toks_tables *t, const uint8_t *text, uint64_t len, uint64_t e,
                              uint32_t contr)
{
    if (contr == TOKS_TP_CONTR_NONE || e + 1u >= len || text[e] != 0x27u) { return e; }
    uint64_t p1 = e + 1u;                               /* ' is one byte */
    uint32_t cp1, l1;
    uint8_t c1 = toks_k3_atom(t, text + p1, len - p1, &cp1, &l1, 0u);
    if (cp1 == 0x73u || cp1 == 0x53u || cp1 == 0x74u || cp1 == 0x54u ||
        cp1 == 0x6Du || cp1 == 0x4Du || cp1 == 0x64u || cp1 == 0x44u ||
        (c1 & (TOKS_C_BASE_MASK | TOKS_C_FOLD_S)) == (TOKS_C_L | TOKS_C_FOLD_S)) {
        return p1 + l1;                                 /* 's 'S 't 'T 'm 'M 'd 'D 'ſ */
    }
    uint64_t p2 = p1 + l1;
    if (p2 < len) {
        uint32_t cp2, l2;
        toks_k3_atom(t, text + p2, len - p2, &cp2, &l2, 0u);
        if (((cp1 == 0x72u || cp1 == 0x52u) && (cp2 == 0x65u || cp2 == 0x45u)) ||
            ((cp1 == 0x76u || cp1 == 0x56u) && (cp2 == 0x65u || cp2 == 0x45u)) ||
            ((cp1 == 0x6Cu || cp1 == 0x4Cu) && (cp2 == 0x6Cu || cp2 == 0x4Cu))) {
            return p2 + l2;                             /* 're 'RE ... 'll 'LL */
        }
    }
    return e;
}

/* rationale: docs/notes/c-core.md §k3_o200k_c.c.2 */
static uint64_t toks_o2_case(const toks_tables *t, const uint8_t *text, uint64_t len, uint64_t s, uint8_t cu,
                             uint32_t k, uint32_t contr, uint8_t strip, uint64_t *l2)
{
    uint64_t u = s, lastlo = 0;
    *l2 = 0;
    while ((cu & TOKS_C_UPPER) != 0u) {                 /* bound: len - u (>= 1 byte per atom) */
        uint32_t cp;
        if ((cu & TOKS_C_LOWER) != 0u) { lastlo = u + k; }
        u += k;
        cu = 0u;                                        /* the atom at u (0: none) */
        if (u < len) { cu = toks_k3_atom(t, text + u, len - u, &cp, &k, strip); }
    }
    if ((cu & TOKS_C_LOWER) != 0u) {                    /* L1: [UP]* then the LO run from u (the atom at u is LO) */
        return toks_o2_contr(t, text, len, toks_o2_flag_run(t, text, len, u + k, TOKS_C_LOWER, strip), contr);
    }
    if (lastlo != 0u) {                                 /* L1: [UP]* gives back to the last LO atom */
        return toks_o2_contr(t, text, len, lastlo, contr);
    }
    if (u > s) {                                        /* L2: [UP]+, the LO run from u is empty here */
        *l2 = toks_o2_contr(t, text, len, u, contr);
    }
    return 0;
}

/* TOKS_TP_PUNC_CUT (docs/templates/o200k.md §7): maximal is_punc run, or U+111C9's O1 piece inside it */
static uint64_t toks_o2_punc_end(const toks_tables *t, const uint8_t *text, uint64_t len, uint64_t e,
                                 uint8_t bc, uint8_t strip)
{
    const uint8_t hm = TOKS_C_HAN | TOKS_C_MARK;
    int mk = (bc & TOKS_C_MARK) != 0u;
    uint32_t cp, k;
    if (!mk && e < len) {
        uint8_t c = toks_k3_atom(t, text + e, len - e, &cp, &k, strip);
        if ((c & hm) == hm) { mk = 1; } else if (!toks_k3_punc(cp, c)) { return e; }
        e += k;
    }
    while (e < len) {                                   /* bound: len - e (>= 1 byte per atom) */
        uint8_t c = toks_k3_atom(t, text + e, len - e, &cp, &k, strip);
        if (mk ? (c & hm) != hm : !toks_k3_punc(cp, c)) { break; }
        e += k;
    }
    return e;
}

uint64_t toks_k3_scan_o200k_c(const toks_tables *t, toks_k3_args *a)
{
    const uint8_t *text = a->text;
    uint64_t len = a->len, pos = a->pos, cap = a->cap;
    uint32_t *ends = a->ends;
    uint32_t contr = t->tmpl_params & TOKS_TP_CONTR_MASK;
    int digits1 = (t->tmpl_params & TOKS_TP_DIGITS_MASK) == TOKS_TP_DIGITS_1;
    int han = (t->tmpl_params & TOKS_TP_HAN) != 0u;
    int punc = (t->tmpl_params & TOKS_TP_PUNC_CUT) != 0u;
    int r2l = (t->tmpl_params & TOKS_TP_R2L_DIGITS) != 0u;
    int flint = (t->tmpl_params & TOKS_TP_FLINT) != 0u;
    uint8_t strip = (han || punc) ? (uint8_t)(TOKS_C_UPPER | TOKS_C_LOWER) : 0u;
    uint8_t slash = (t->tmpl_params & TOKS_TP_NO_SLASH) != 0u ? 0x0Du : 0x2Fu;   /* '/' or a repeat of CR */
    uint64_t n = 0;

    while (pos < len && n < cap) {                      /* bound: min(pieces, cap) */
        uint32_t cp, k1;
        uint8_t bc = toks_k3_atom(t, text + pos, len - pos, &cp, &k1, strip);
        uint8_t bb = (uint8_t)(bc & TOKS_C_BASE_MASK);
        uint64_t p1 = pos + k1;                         /* start of the second atom */
        uint64_t end = pos;
        /* O0 Han (TOKS_TP_HAN) or PUNC region (TOKS_TP_PUNC_CUT) */
        if (punc && toks_k3_punc(cp, bc)) { end = toks_o2_punc_end(t, text, len, p1, bc, strip); goto piece; }
        /* the second atom, decoded when c may be a prefix (P or WS): O1 and O3 consult it */
        uint32_t cp1 = 0, l1 = 0;
        uint8_t bc1 = 0, bb1 = 0xFFu;                   /* no second atom: matches no class */
        if (p1 < len && (bb == TOKS_C_P || bb == TOKS_C_WS)) {
            bc1 = toks_k3_atom(t, text + p1, len - p1, &cp1, &l1, strip);
            bb1 = (uint8_t)(bc1 & TOKS_C_BASE_MASK);
        }

        /* O0 Han (TOKS_TP_HAN): maximal Han run; under flint, the 7 non-L CJK code points split inside CJK */
        if (han && (bc & TOKS_C_HAN) != 0u) {
            if (!flint) { end = toks_o2_flag_run(t, text, len, p1, TOKS_C_HAN, strip); goto piece; }
            uint8_t want = bc;
            end = p1;
            if (bb != TOKS_C_L && p1 < len && (bc1 & (TOKS_C_BASE_MASK | TOKS_C_HAN)) == (TOKS_C_L | TOKS_C_HAN)) {
                end = p1 + l1; want = (uint8_t)(TOKS_C_L | TOKS_C_HAN);
            }
            uint64_t last = pos;
            while (end < len) {                         /* bound: len - end */
                uint32_t cpx, kx;
                uint8_t bx = toks_k3_atom(t, text + end, len - end, &cpx, &kx, strip);
                if (bx != want) {
                    if (want == (TOKS_C_P | TOKS_C_FOLD_S | TOKS_C_HAN) &&
                        bx == (TOKS_C_L | TOKS_C_HAN) && last > pos) { end = last; }
                    break;
                }
                last = end; end += kx;
            }
            goto piece;
        }

        /* O1 letters. c a prefix: L1(i+1), L1(i), L2(i+1) in that order; c a letter: L1(i), L2(i). */
        if (bb == TOKS_C_P || bb == TOKS_C_WS) {
            uint64_t l2 = 0;
            if ((bc1 & (TOKS_C_UPPER | TOKS_C_LOWER)) != 0u) {     /* else L1(i+1), L2(i+1) fail */
                end = toks_o2_case(t, text, len, p1, bc1, l1, contr, strip, &l2);
                if (end != 0u) { goto piece; }
            }
            if ((bc & (TOKS_C_UPPER | TOKS_C_LOWER)) != 0u) {      /* c is a mark: L1(i) */
                uint64_t unused;
                end = toks_o2_case(t, text, len, pos, bc, k1, contr, strip, &unused);
                if (end != 0u) { goto piece; }
            }
            if (l2 != 0u) {
                end = l2;
                goto piece;
            }
            /* L2(i) never decides: a P/WS atom in UP is a mark, and L1(i) applied to it above */
        } else if (bb == TOKS_C_L) {
            uint64_t l2 = 0;
            end = toks_o2_case(t, text, len, pos, bc, k1, contr, strip, &l2);
            if (end == 0u) { end = l2; }                /* an L atom is UP or LO: one applies */
            goto piece;
        }

        /* O2 digits: \p{N}{1,3}, \p{N} with DIGITS_1, or r2l \d{1,3}(?=(?:\d{3})*\b) with R2L_DIGITS. */
        if (bb == TOKS_C_N) {
            uint64_t re = 0u, cnt = r2l ? toks_o2_nd_run(text, len, pos, &re) : 0u;
            if (cnt != 0u) {
                for (uint64_t grp = (cnt - 1u) % 3u + 1u; pos < re && n < cap; grp = 3u) {
                    uint64_t g = pos;
                    for (uint64_t j = 0u; j < grp && g < re; j++) { g += toks_utf8_len(text + g, re - g); }
                    ends[n++] = (uint32_t)g; pos = g;
                }
                continue;
            }
            end = digits1 ? p1 : toks_k3_n13(t, text, len, p1, strip);
            for (uint64_t d = p1; r2l && d < end;) {    /* stop before any isolated \d+ run (e.g. '³4') */
                if (toks_o2_nd_run(text, len, d, &re) != 0u) { end = d; break; }
                uint32_t dcp, dk; (void)toks_k3_atom(t, text + d, len - d, &dcp, &dk, strip); d += dk;
            }
            goto piece;
        }

        /* O3 punctuation (or flint's X gap): maximal P (non-PUNC under punc, non-X/mark/CJK under flint) run */
        if (flint && bb == TOKS_C_P && toks_o2_is_x(cp, bc)) {
            uint64_t last = pos;
            end = p1;
            while (end < len) {                         /* bound: len - end; maximal X gap */
                uint32_t xcp, xk;
                uint8_t xc = toks_k3_atom(t, text + end, len - end, &xcp, &xk, strip);
                if (!toks_o2_is_x(xcp, xc)) {
                    if ((xc & (TOKS_C_UPPER | TOKS_C_LOWER)) != 0u && last > pos) { end = last; }
                    break;
                }
                last = end;
                end += xk;
            }
            goto piece;
        }
        if (bb == TOKS_C_P) {
            end = p1;
        } else if (cp == 0x20u && bb1 == TOKS_C_P && !(punc && toks_k3_punc(cp1, bc1)) &&
                   !(flint && (toks_o2_is_x(cp1, bc1) || (bc1 & (TOKS_C_MARK | TOKS_C_HAN)) != 0u))) {
            end = p1 + l1;
        } else {
            goto ws;                                    /* c is WS or NL: O4/O5/O6 */
        }
        while (end < len) {                             /* bound: len - end */
            uint32_t cpx, kx;
            uint8_t bx = toks_k3_atom(t, text + end, len - end, &cpx, &kx, strip);
            if ((bx & TOKS_C_BASE_MASK) != TOKS_C_P || (punc && toks_k3_punc(cpx, bx)) ||
                (flint && (toks_o2_is_x(cpx, bx) || (bx & (TOKS_C_MARK | TOKS_C_HAN)) != 0u))) { break; }
            end += kx;
        }
        while (end < len && (text[end] == 0x0Du || text[end] == 0x0Au || text[end] == slash)) {
            end++;                                      /* bound: len - end */
        }
        goto piece;

ws:
        end = toks_k3_ws(t, text, len, pos, 1, strip,
                         punc ? TOKS_TP_PUNC_CUT : flint ? (TOKS_TP_DIGIT_CUT | TOKS_C_HAN) : 0u);   /* O4/O5/O6 */
        if (r2l && end < len && end > pos && text[end - 1u] != 0x0Au && text[end - 1u] != 0x0Du) {
            uint32_t wcp, wk;
            uint64_t re = 0u;
            uint8_t wc = toks_k3_atom(t, text + end, len - end, &wcp, &wk, strip);
            if (((wc & TOKS_C_BASE_MASK) == TOKS_C_WS || (wc & TOKS_C_BASE_MASK) == TOKS_C_NL) &&
                end + wk < len && toks_o2_nd_run(text, len, end + wk, &re) != 0u) {
                end += wk;                              /* Step 1 isolated \d+ after WS: no O5 give-back */
            }
        }

piece:
        /* unreachable while §3's rules hold (each ends past pos). It keeps the loop bound independent of them:
         * a rule bug shows up as one-atom pieces, which the hf / tiktoken differentials report, not a stall. */
        if (end <= pos) { end = p1; }
        ends[n] = (uint32_t)end;
        n++;
        pos = end;
    }
    a->n = n;
    if (n != 0u) { a->pos = ends[n - 1u]; }
    return n;
}
