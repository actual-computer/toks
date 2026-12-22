/* par.h: what toks_par gives a language binding beyond the public abi (python/toks/_toks.c). A binding's call has a
 * scratch of its own, whose memo already answers for the texts the binding encoded before, a result to build from the
 * ids (a list of ints, an array of the host language), and callers who never asked for a pool: it must cost nothing
 * until it pays. */
#ifndef TOKS_PAR_H
#define TOKS_PAR_H

#include "toks.h"

#ifdef __cplusplus
extern "C" {
#endif

/* toks_par_create without its calibration (about 4 ms): starts the threads and returns. Each worker makes its scratch
 * first and joins calls from then on; the model starts from defaults and learns this host from the calls. Its calls go
 * wide for TOKS_PAR_SOON bytes of new text or more: with less, two cores finish no sooner than one */
#define TOKS_PAR_SOON (24u << 10)
int64_t toks_par_start(toks_par **out, const toks_ctx *ctx, uint32_t n_threads, uint32_t scratch_flags);

/* toks_par_encode_batch on the caller's scratch: participant 0 works on scr (toks_scratch_init'd for the pool's
 * context, for texts as long as the longest item), and scr's memo is the call's. The caller replays what that holds,
 * alone, as toks_encode does; once most of what is left is new the rest goes as wide as the model says, and what it
 * computed is recorded in that memo as toks_encode would have recorded it. Same results either way. */
int64_t toks_par_encode_on(toks_par *par, void *scr, toks_par_item *items, uint64_t n_items, uint32_t flags);

/* the participants of the pool's last encode: 1, the caller worked alone (what it does next is quicker alone too) */
uint32_t toks_par_last(const toks_par *par);

/* the bytes at the start of the last call's one text that its caller had done when the rest of it was shared (0: none) */
uint64_t toks_par_skipped(const toks_par *par);

/* what a binding asks before it brings a pool a call: whether one text can be shared at all under flags (it has certified
 * cuts), and about how many bytes of a text an encode reads at most (toks_reach: a file that truncates) */
int      toks_par_splits(const toks_ctx *ctx, uint32_t flags);
uint64_t toks_par_reach(const toks_ctx *ctx, uint32_t flags);

/* ids as the host language's objects: to[i] = objects[ids[i]] for i < n (ids NULL: objects[id], n times). An id without
 * an object (NULL there, or not under n_objects) leaves NULL in to and 1 in missing, for the binding to make it. */
typedef struct toks_par_objs {
    void          **to;
    const uint32_t *ids;
    uint64_t        n;
    uint32_t        id;
    uint32_t        missing;               /* out */
    uint64_t        at;                    /* the pool's own */
} toks_par_objs;

/* to[a, b) of v: 1 when one of them is missing */
static inline uint32_t toks_objs_fill(const toks_par_objs *v, uint64_t a, uint64_t b, void *const *objects, uint32_t n_objects)
{
    void **to = v->to;
    const uint32_t *ids = v->ids;
    uint32_t none = 0u;
    if (ids == NULL) {
        void *o = v->id < n_objects ? objects[v->id] : NULL;
        for (uint64_t i = a; i < b; i++) { to[i] = o; }                         /* bound: b - a */
        return (uint32_t)(o == NULL && a < b);
    }
    for (uint64_t i = a; i < b; i++) {                                          /* bound: b - a */
        void *o = ids[i] < n_objects ? objects[ids[i]] : NULL;
        to[i] = o;
        none |= (uint32_t)(o == NULL);
    }
    return none;
}

/* every v[0, n) filled, on the participants of the pool's last encode when there is enough to share (a sleeping one is
 * woken only for a lot of it). The objects are only pointed at: a host that counts references must not need these
 * counted. 0 or TOKS_E_ARG. */
int64_t toks_par_objects(toks_par *par, toks_par_objs *v, uint64_t n, void *const *objects, uint32_t n_objects);

#ifdef __cplusplus
}
#endif

#endif /* TOKS_PAR_H */
