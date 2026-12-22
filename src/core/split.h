/* split.h: what the core gives toks_par and the incremental layer beyond the public abi (docs/notes/c-core.md
 * §split.h.1) */
#ifndef TOKS_SPLIT_H
#define TOKS_SPLIT_H

#include "core.h"

/* rationale: docs/notes/c-core.md §split.h.2 */
void toks_pp_ids(const toks_ctx *ctx, uint32_t flags, const uint32_t **pre, uint32_t *n_pre,
                 const uint32_t **suf, uint32_t *n_suf);

/* the certified-cut rule families (docs/split.md) */
#define TOKS_CUT_NONE    0u
#define TOKS_CUT_CL100K  1u    /* byte-level bpe, the cl100k template: kernels.md R1-R5 */
#define TOKS_CUT_O200K   2u    /* byte-level bpe, the o200k template: docs/split.md §3 */
#define TOKS_CUT_DSV3    3u    /* byte-level bpe, deepseek's three Splits: docs/split.md §4 */
#define TOKS_CUT_SPM     4u    /* sentencepiece-style bpe: K7's certified word cuts (spm_bpe.md §5.5) */
#define TOKS_CUT_WP      5u    /* wordpiece: after ascii whitespace */
#define TOKS_CUT_UNI     6u    /* unigram: at a lone U+0020 between simple ascii chars */

/* a call's rules: the family certifying cuts for (ctx, flags' mode) and how far a rule reads */
typedef struct toks_cuts {
    uint32_t family;       /* TOKS_CUT_*; NONE: no cut is ever certified (truncation, padding, kimi's cuts, ...) */
    uint32_t rsv;
    uint64_t maxlen;       /* the longest added token the mode recognizes (0: none) */
    uint64_t win;          /* toks_cut_ok(c) reads only x[c - win, c + win) */
} toks_cuts;

/* 1 and *k filled when ctx has certified cuts under flags, else 0 (k->family NONE) */
int toks_cuts_of(const toks_ctx *ctx, uint32_t flags, toks_cuts *k);

/* 1 when 0 < c < len is a certified cut of x[0, len) (SPEC §5.2): encoding x[0, c) and x[c, len) (the second with
 * TOKS_CONTINUATION, no post-processing) gives x's ids. Depends only on x[c - k->win, c + k->win) and on len when the
 * window reaches it: a cut with c + win <= len stays certified for every text that extends x. */
int toks_cut_ok(const toks_ctx *ctx, const toks_cuts *k, const uint8_t *x, uint64_t len, uint64_t c);

/* about how many bytes of a document an encode under flags reads at most: WordPiece and Unigram stop at the file's
 * truncation (its ids at 8 bytes each), everything else reads it all (UINT64_MAX) */
uint64_t toks_reach(const toks_ctx *ctx, uint32_t flags);

/* ---- a pool and its caller's memo (api.c; SPEC §6). The caller encodes alone, through the memo of its scratch, until
 * it meets text the memo does not hold with enough of it ahead to share. The workers read that memo and write no memo:
 * they log the text gaps they compute, and the pool records them in the caller's as toks_encode on its scratch would
 * have, so what goes wide once is replayed like everything else. */

/* the bytes of a text looked at, and those of them in no gap the memo holds */
typedef struct toks_news { uint64_t seen, fresh; } toks_news;

/* adds text to *c, until the text is done or *c is enough of `all` (its bytes, or those of a longer run of texts) to
 * share: at least `least` fresh bytes that are half of what was seen or an eighth of all; 1 when it is. Never changes scr */
int toks_memo_news(const toks_ctx *ctx, const void *text, uint64_t len, uint32_t flags, void *scr, uint64_t least,
                   uint64_t all, toks_news *c);

/* a call that may stop. In: few fresh bytes at most are computed without a look ahead; it stops at a gap with `least`
 * fresh bytes or more from it on (toks_memo_news), counting `more` bytes of other texts as fresh. `least` turns
 * UINT64_MAX once it is known not to stop. Out, of a call that returned TOKS_STOPPED: text[0, at) is encoded, its ids are
 * out[0, n) (the template's first ones included), big of its bytes lie in gaps a memo records. The same call with the
 * same ask then goes on from there, with the walk over the added tokens where it was: `it` had just given the gap u, which
 * starts at `at` (both set when at != 0) */
#define TOKS_STOPPED INT64_MIN
typedef struct toks_ask {
    uint64_t few, least, more;
    uint64_t at, n, big;
    const uint8_t *lo, *hi;                               /* the call's own */
    toks_seg_out  u;
    toks_seg_iter it;
} toks_ask;
int64_t toks_encode_ask(const toks_ctx *ctx, const void *text, uint64_t len, uint32_t flags,
                        uint32_t *out, uint64_t cap, void *scr, toks_ask *ask);

/* the ids of text[ask->at, c), the start of the gap a call stopped at (at != 0; c a certified cut inside it), written after
 * its other ids: how many. toks_encode of text[c, len) with TOKS_CONTINUATION and no template gives the rest of text's */
int64_t toks_encode_head(const toks_ctx *ctx, const void *text, uint64_t len, uint32_t flags,
                         uint32_t *out, uint64_t cap, void *scr, const toks_ask *ask, uint64_t c);

/* a text gap a call went through: its bytes g[0, n), its ids[0, k) where the call wrote them, memo_hash's of it (0: not
 * asked for) */
typedef struct toks_gap { const uint8_t *g; const uint32_t *ids; uint64_t n, k, hash; } toks_gap;

/* the gaps of one call, in text order: every one a memo records, and the ones that touch an end of the call's text (a
 * cut there may have split a longer gap); held: the bytes the memo answered; lost: a gap did not fit v, its ids did not fit
 * out, or the call cut or padded them */
typedef struct toks_gaps {
    toks_gap      *v;
    uint64_t       n, cap, held;
    const uint8_t *lo, *hi;
    toks_scratch  *from;                                  /* the scratch (its header) whose memo answers the call, only read, */
    uint32_t       flags;                                 /* under this call's flags; NULL: none does */
    uint32_t       lost;
} toks_gaps;

/* a record whose bytes are still to be copied: the gap's to at, its ids to at + n rounded up to 8. pos: where it stands in
 * all the memo ever wrote; it is alive, and no other live one shares a byte with it, while toks_memo_mark() - pos <=
 * toks_memo_room() (the records of one long job can lap each other) */
typedef struct toks_rec { uint8_t *at; toks_gap gap; uint64_t pos; } toks_rec;

/* toks_encode with log->from's memo instead of scr's, its gaps logged (log's v, cap, from and flags set by the caller:
 * len / 256 + 2 gaps hold them all) */
int64_t toks_encode_log(const toks_ctx *ctx, const void *text, uint64_t len, uint32_t flags,
                        uint32_t *out, uint64_t cap, void *scr, toks_gaps *log);

/* the bytes of records scr's memo holds at most (0: no memo): text + 4 bytes an id + at most 96 a record */
uint64_t toks_memo_room(const toks_ctx *ctx, void *scr);

/* scr's memo takes the gaps v[0, nv) of text (whole ones, in order; big bytes of others went through it before; ids[0, k):
 * all of the text's, no template) by the rules of toks_encode's own; the records it admits go to later[0, returned)
 * (room for nv + 1). toks_memo_seal publishes those since mark = toks_memo_mark(...); the live ones' bytes must be in
 * place before the next toks_encode on scr */
uint64_t toks_memo_learn(const toks_ctx *ctx, void *scr, const void *text, uint64_t len, uint32_t flags, const toks_gap *v,
                         uint64_t nv, uint64_t big, const uint32_t *ids, uint64_t k, toks_rec *later);
uint64_t toks_memo_mark(const toks_ctx *ctx, void *scr);
void     toks_memo_seal(const toks_ctx *ctx, void *scr, uint64_t mark);

#endif /* TOKS_SPLIT_H */
