/* k3_dsc_c.c: K3's c twin, template dsc (DeepSeek-Coder / DeepSeek-LLM P19 and P29) */
#include "kernels.h"

/* class byte and byte length of the atom at text[pos] (ill-formed byte: class 0, len 1) */
static uint8_t dsc_atom(const toks_tables *t, const uint8_t *text, uint64_t len, uint64_t pos, uint32_t *k)
{
    uint32_t n = toks_utf8_len(text + pos, len - pos);
    *k = n != 0u ? n : 1u;
    if (n == 0u) { return 0u; }
    if (n == 1u) { return t->cls_ascii[text[pos]]; }
    return toks_cls_cp(t, toks_cp_decode(text + pos, n));
}

/* 1 when atom at p starts a step-3 (\s?P+) match within [pos, lim) */
static int dsc_s3(const toks_tables *t, const uint8_t *text, uint64_t lim, uint64_t p)
{
    uint32_t k, k2;
    uint8_t f = dsc_atom(t, text, lim, p, &k);
    if ((f & TOKS_DC_P) != 0u) { return 1; }
    return (f & TOKS_DC_WS) != 0u && p + k < lim && (dsc_atom(t, text, lim, p + k, &k2) & TOKS_DC_P) != 0u;
}

/* 1 when atom at p lies inside a step-2 gap (not NL, not L, not WS before L) */
static int dsc_in_g2(const toks_tables *t, const uint8_t *text, uint64_t len, uint64_t p)
{
    if (p >= len) { return 0; }
    uint32_t k, k2;
    uint8_t f = dsc_atom(t, text, len, p, &k);
    if ((f & (TOKS_DC_NL | TOKS_DC_L)) != 0u) { return 0; }
    if ((f & TOKS_DC_WS) != 0u && p + k < len && (dsc_atom(t, text, len, p + k, &k2) & TOKS_DC_L) != 0u) { return 0; }
    return 1;
}

/* 1 when atom at p lies inside a step-3 gap (in_g2 and not P and not WS before g2 P) */
static int dsc_in_g3(const toks_tables *t, const uint8_t *text, uint64_t len, uint64_t p)
{
    if (!dsc_in_g2(t, text, len, p)) { return 0; }
    uint32_t k, k2;
    uint8_t f = dsc_atom(t, text, len, p, &k);
    if ((f & TOKS_DC_P) != 0u) { return 0; }
    if ((f & TOKS_DC_WS) != 0u && dsc_in_g2(t, text, len, p + k) &&
        (dsc_atom(t, text, len, p + k, &k2) & TOKS_DC_P) != 0u) {
        return 0;
    }
    return 1;
}

/* steps 4 (\s+$ for P19), 5 (J+), 6 (Digits individual) on [pos, lim): returns first sub-piece end */
static uint64_t dsc_sub456(const toks_tables *t, const uint8_t *text, uint64_t pos, uint64_t lim, int p19)
{
    uint64_t e4 = lim;
    if (p19 != 0) {
        uint64_t ws_s = lim;
        for (uint64_t q = pos; q < lim;) {              /* bound: lim - pos */
            uint32_t k;
            uint8_t f = dsc_atom(t, text, lim, q, &k);
            if ((f & TOKS_DC_WS) != 0u) { if (ws_s == lim) { ws_s = q; } }
            else { ws_s = lim; }
            q += k;
        }
        if (ws_s > pos && ws_s < lim) { e4 = ws_s; }
    }
    uint32_t k0;
    uint8_t f0 = dsc_atom(t, text, e4, pos, &k0);
    if ((f0 & TOKS_DC_D) != 0u) { return pos + k0; }
    uint8_t j0 = (uint8_t)(f0 & TOKS_DC_J);
    uint64_t e = pos + k0;
    while (e < e4) {                                    /* bound: e4 - pos */
        uint32_t k;
        uint8_t f = dsc_atom(t, text, e4, e, &k);
        if ((uint8_t)(f & TOKS_DC_J) != j0 || (f & TOKS_DC_D) != 0u) { break; }
        e += k;
    }
    return e;
}

static uint64_t dsc_step(const toks_tables *t, const uint8_t *text, uint64_t len, uint64_t pos, int p19)
{
    uint32_t k0, k1 = 0u;
    uint8_t f0 = dsc_atom(t, text, len, pos, &k0);
    uint64_t p1 = pos + k0;
    if ((f0 & TOKS_DC_NL) != 0u) { return p1; }
    uint8_t f1 = p1 < len ? dsc_atom(t, text, len, p1, &k1) : 0u;

    /* step 2: \s?L+ match */
    if ((f0 & TOKS_DC_L) != 0u || ((f0 & TOKS_DC_WS) != 0u && p1 < len && (f1 & TOKS_DC_L) != 0u)) {
        uint64_t e2 = (f0 & TOKS_DC_L) != 0u ? p1 : p1 + k1;
        while (e2 < len) {                              /* bound: len - e2 */
            uint32_t k;
            if ((dsc_atom(t, text, len, e2, &k) & TOKS_DC_L) == 0u) { break; }
            e2 += k;
        }
        uint64_t e3;
        if (dsc_s3(t, text, e2, pos)) {
            e3 = (f0 & TOKS_DC_P) != 0u ? p1 : p1 + k1;
            while (e3 < e2) {                           /* bound: e2 - e3 */
                uint32_t k;
                if ((dsc_atom(t, text, e2, e3, &k) & TOKS_DC_P) == 0u) { break; }
                e3 += k;
            }
        } else {
            e3 = p1;
            while (e3 < e2 && !dsc_s3(t, text, e2, e3)) {   /* bound: e2 - e3 */
                uint32_t k;
                (void)dsc_atom(t, text, e2, e3, &k);
                e3 += k;
            }
        }
        return dsc_sub456(t, text, pos, e3, p19);
    }

    /* step 3: \s?P+ match inside step-2 gap */
    if ((f0 & TOKS_DC_P) != 0u || ((f0 & TOKS_DC_WS) != 0u && dsc_in_g2(t, text, len, p1) && (f1 & TOKS_DC_P) != 0u)) {
        uint64_t e3 = (f0 & TOKS_DC_P) != 0u ? p1 : p1 + k1;
        while (dsc_in_g2(t, text, len, e3)) {           /* bound: len - e3 */
            uint32_t k;
            if ((dsc_atom(t, text, len, e3, &k) & TOKS_DC_P) == 0u) { break; }
            e3 += k;
        }
        return dsc_sub456(t, text, pos, e3, p19);
    }

    /* step 3 gap: apply steps 4 (\s+$ for P19), 5 (J+), 6 (Digits individual) */
    if ((f0 & TOKS_DC_D) != 0u) { return p1; }
    uint8_t j0 = (uint8_t)(f0 & TOKS_DC_J);
    uint64_t e = pos, ws_s = len;
    while (dsc_in_g3(t, text, len, e)) {                /* bound: len - pos */
        uint32_t k;
        uint8_t f = dsc_atom(t, text, len, e, &k);
        if ((uint8_t)(f & TOKS_DC_J) != j0 || (f & TOKS_DC_D) != 0u) { break; }
        if ((f & TOKS_DC_WS) != 0u) { if (ws_s == len) { ws_s = e; } }
        else { ws_s = len; }
        e += k;
    }
    if (p19 != 0 && ws_s > pos && ws_s < e) {
        uint64_t q = e;
        while (dsc_in_g3(t, text, len, q)) {            /* bound: len - e */
            uint32_t k;
            if ((dsc_atom(t, text, len, q, &k) & TOKS_DC_WS) == 0u) { break; }
            q += k;
        }
        if (!dsc_in_g3(t, text, len, q)) { return ws_s; }
    }
    return e;
}

uint64_t toks_k3_scan_dsc_c(const toks_tables *t, toks_k3_args *a)
{
    const uint8_t *text = a->text;
    uint64_t len = a->len, pos = a->pos, cap = a->cap, n = 0u;
    uint32_t *ends = a->ends;
    int p19 = (t->tmpl_params & TOKS_TP_DSC_P19) != 0u;
    while (pos < len && n < cap) {                      /* bound: min(pieces, cap) */
        uint64_t end = dsc_step(t, text, len, pos, p19);
        ends[n++] = (uint32_t)end;
        pos = end;
    }
    a->n = n;
    if (n != 0u) { a->pos = ends[n - 1u]; }
    return n;
}
