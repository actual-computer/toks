/* SPDX-License-Identifier: Apache-2.0 */
/* pinf.c: fast zlib inflate for PNG IDAT streams (see pinf.h for the contract).
 *
 * Design:
 *  - 64-bit bit buffer, branchless refill to 56..63 bits (fast loop), byte-checked refill with bounded
 *    zero overread (slow path near the end of input).
 *  - Packed table entries: low byte = bits to consume, so consuming a code is one shift.
 *  - 11-bit litlen root table; root entries pairing two literals whose codes fit together in 11 bits.
 *  - Up to three literal entries per refill, then a length/distance pair.
 *  - The output buffer is the window: matches copy with 16/8-byte overlapping stores (output margin),
 *    distance 1 as a splat, distances 2..7 as a repeated 16-byte pattern.
 *  - arm64: match-heavy Huffman blocks decode as four speculative chains in lockstep (mc_block below).
 *
 * Lineage (ideas, no code): the branchless refill, the packed entries and the literal-pair root entries follow
 * techniques published for libdeflate and zlib-ng; the subtable sizing is zlib's "enough" bound. The multi-chain
 * decode relies on Huffman codes resynchronizing, as in published speculative-parallel inflate work.
 */
#include "img.h"
#include "pinf.h"

#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__)
#  include <arm_neon.h>
#elif defined(__x86_64__)
#  include <immintrin.h>
#endif

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#  error "pinf.c assumes a little-endian target"
#endif

/* ---- table entries ------------------------------------------------------------------------------------ */
#define E_LIT     0x80000000u   /* literal(s): lit1 in bits 16..23 */
#define E_LIT2    0x40000000u   /* with E_LIT: second literal in bits 8..15 */
#define E_SUB     0x00008000u   /* subtable pointer: start in 16..31, subtable bits in 8..11, root bits in 0..7 */
#define E_EOB     0x00004000u
#define E_BAD     0x00002000u
#define E_EXC     (E_SUB | E_EOB | E_BAD)

#define LIT_ROOT  11u
#define DIST_ROOT 8u
#define PRE_ROOT  7u
#define LIT_CAP   2342u          /* zlib "enough" for 288 symbols, root 11, max length 15 */
#define DIST_CAP  402u           /* 30 symbols (32 for fixed), root 8 */
#define PRE_CAP   128u

typedef struct {
    uint32_t lit[LIT_CAP];
    uint32_t dist[DIST_CAP];
    uint32_t pre[PRE_CAP];
    uint8_t  lens[320];
} pinf_tables;

static const uint16_t k_len_base[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59,
                                        67, 83, 99, 115, 131, 163, 195, 227, 258};
static const uint8_t k_len_extra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
static const uint16_t k_dist_base[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769,
                                         1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
static const uint8_t k_dist_extra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11,
                                         12, 12, 13, 13};
static const uint8_t k_pre_order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

enum { T_LIT, T_DIST, T_PRE };

/* Decode result for symbol s (without lengths): flags/value bits, and extra-bit count. */
static inline uint32_t sym_res(int kind, unsigned s, unsigned *extra)
{
    *extra = 0u;
    if (kind == T_LIT) {
        if (s < 256u) { return E_LIT | (s << 16); }
        if (s == 256u) { return E_EOB; }
        if (s < 286u) { *extra = k_len_extra[s - 257u]; return (uint32_t)k_len_base[s - 257u] << 16; }
        return E_BAD;
    }
    if (kind == T_DIST) {
        if (s < 30u) { *extra = k_dist_extra[s]; return (uint32_t)k_dist_base[s] << 16; }
        return E_BAD;
    }
    return (uint32_t)s << 16;
}

static inline uint32_t make_entry(uint32_t res, unsigned len, unsigned extra)
{
    if (res & E_LIT) { return res | len; }
    if (res & E_BAD) { return E_BAD; }
    return res | ((uint32_t)len << 8) | (len + extra);
}

static inline unsigned rev_bits(unsigned c, unsigned n)
{
    unsigned r = 0u;
    for (unsigned i = 0u; i < n; i++) { r = (r << 1) | (c & 1u); c >>= 1; }
    return r;
}

/* Canonical Huffman -> LSB-first lookup table with one level of subtables. 0 ok, -1 invalid. */
static int build_table(uint32_t *tbl, unsigned cap, unsigned root, int kind, const uint8_t *lens, unsigned n)
{
    unsigned count[16] = {0}, offs[17], next[16];
    uint16_t sorted[320];
    unsigned rcode[320];
    for (unsigned s = 0; s < n; s++) { count[lens[s]]++; }
    count[0] = 0;
    int left = 1;
    unsigned maxlen = 0;
    for (unsigned l = 1; l <= 15; l++) {
        left = (left << 1) - (int)count[l];
        if (left < 0) { return -1; }                         /* over-subscribed */
        if (count[l]) { maxlen = l; }
    }
    /* zlib: incomplete sets only allowed for a single length-1 code (and empty distance trees) */
    if (left > 0 && (kind == T_PRE || maxlen > 1)) {
        if (!(kind == T_DIST && maxlen == 0)) { return -1; }
    }
    offs[1] = 0;
    for (unsigned l = 1; l <= 15; l++) { offs[l + 1] = offs[l] + count[l]; }
    for (unsigned s = 0; s < n; s++) { if (lens[s]) { sorted[offs[lens[s]]++] = (uint16_t)s; } }
    unsigned total = offs[16];
    unsigned code = 0;
    count[0] = 0;
    for (unsigned l = 1; l <= 15; l++) { code = (code + count[l - 1]) << 1; next[l] = code; }

    unsigned rsize = 1u << root;
    for (unsigned i = 0; i < rsize; i++) { tbl[i] = E_BAD; }
    unsigned k = 0;
    for (; k < total; k++) {
        unsigned s = sorted[k], l = lens[s];
        rcode[k] = rev_bits(next[l]++, l);
        if (l > root) { break; }
        unsigned ex;
        uint32_t e = make_entry(sym_res(kind, s, &ex), l, ex);
        for (unsigned j = rcode[k]; j < rsize; j += 1u << l) { tbl[j] = e; }
    }
    for (unsigned m = k + 1; m < total; m++) { unsigned l = lens[sorted[m]]; rcode[m] = rev_bits(next[l]++, l); }
    unsigned sub_next = rsize;
    while (k < total) {
        unsigned prefix = rcode[k] & (rsize - 1u);
        unsigned g = k;
        while (g + 1 < total && (rcode[g + 1] & (rsize - 1u)) == prefix) { g++; }
        unsigned sbits = lens[sorted[g]] - root;
        unsigned ssize = 1u << sbits;
        if (sub_next + ssize > cap) { return -1; }
        tbl[prefix] = E_SUB | ((uint32_t)sub_next << 16) | (sbits << 8) | root;
        for (unsigned j = 0; j < ssize; j++) { tbl[sub_next + j] = E_BAD; }
        for (; k <= g; k++) {
            unsigned s = sorted[k], l = lens[s] - root;
            unsigned ex;
            uint32_t e = make_entry(sym_res(kind, s, &ex), l, ex);
            for (unsigned j = rcode[k] >> root; j < ssize; j += 1u << l) { tbl[sub_next + j] = e; }
        }
        sub_next += ssize;
    }
    return 0;
}

/* ---- Adler-32 ----------------------------------------------------------------------------------------- */
#define ADLER_MOD 65521u
#define ADLER_NMAX 5552u   /* largest n with 255n(n+1)/2 + (n+1)(MOD-1) < 2^32 */

#if defined(__x86_64__)
__attribute__((target("avx2"))) static uint32_t adler32_avx2(uint32_t adler, const uint8_t *p, size_t n)
{
    uint32_t s1 = adler & 0xffffu, s2 = adler >> 16;
    const __m256i zero = _mm256_setzero_si256(), ones = _mm256_set1_epi16(1);
    const __m256i w = _mm256_setr_epi8(64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49,
                                       48, 47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33);
    const __m256i w2 = _mm256_setr_epi8(32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
                                        16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1);
    while (n >= 64) {
        size_t chunk = n < ADLER_NMAX ? n : ADLER_NMAX;
        chunk &= ~(size_t)63;
        n -= chunk;
        __m256i v_s1 = zero, v_ps = zero, v_w = zero;
        s2 += s1 * (uint32_t)chunk;
        for (size_t blocks = chunk / 64; blocks > 0; blocks--) {
            __m256i a = _mm256_loadu_si256((const __m256i *)p), b = _mm256_loadu_si256((const __m256i *)(p + 32));
            p += 64;
            v_ps = _mm256_add_epi32(v_ps, v_s1);
            v_s1 = _mm256_add_epi32(v_s1, _mm256_add_epi64(_mm256_sad_epu8(a, zero), _mm256_sad_epu8(b, zero)));
            /* maddubs pairs: <= 255 * (64 + 63) = 32385, fits int16; widen each before adding */
            v_w = _mm256_add_epi32(v_w, _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(a, w), ones),
                                                         _mm256_madd_epi16(_mm256_maddubs_epi16(b, w2), ones)));
        }
        uint32_t t[8];
        uint64_t a1 = 0, ps = 0, ww = 0;
        _mm256_storeu_si256((__m256i *)t, v_s1); for (int i = 0; i < 8; i++) { a1 += t[i]; }
        _mm256_storeu_si256((__m256i *)t, v_ps); for (int i = 0; i < 8; i++) { ps += t[i]; }
        _mm256_storeu_si256((__m256i *)t, v_w);  for (int i = 0; i < 8; i++) { ww += t[i]; }
        s1 = (uint32_t)((s1 + a1) % ADLER_MOD);
        s2 = (uint32_t)(((uint64_t)s2 + 64ull * ps + ww) % ADLER_MOD);
    }
    while (n > 0) { s1 += *p++; s2 += s1; n--; }   /* n < 64: no overflow from reduced s1, s2 */
    return ((s2 % ADLER_MOD) << 16) | (s1 % ADLER_MOD);
}
#endif

static uint32_t adler32_base(uint32_t adler, const uint8_t *p, size_t n)
{
    uint32_t s1 = adler & 0xffffu, s2 = adler >> 16;
#if defined(__aarch64__)
    static const uint8_t w_lo[8] = {32, 31, 30, 29, 28, 27, 26, 25}, w_hi[8] = {24, 23, 22, 21, 20, 19, 18, 17};
    static const uint8_t w_lo2[8] = {16, 15, 14, 13, 12, 11, 10, 9}, w_hi2[8] = {8, 7, 6, 5, 4, 3, 2, 1};
    const uint8x8_t wa = vld1_u8(w_lo), wb = vld1_u8(w_hi), wc = vld1_u8(w_lo2), wd = vld1_u8(w_hi2);
    while (n >= 32) {
        size_t chunk = n < ADLER_NMAX ? n : ADLER_NMAX;
        chunk &= ~(size_t)31;
        n -= chunk;
        uint32x4_t v_s1 = vdupq_n_u32(0), v_ps = vdupq_n_u32(0), v_w = vdupq_n_u32(0);
        s2 += s1 * (uint32_t)chunk;
        for (size_t blocks = chunk / 32; blocks > 0; blocks--) {
            uint8x16_t a = vld1q_u8(p), b = vld1q_u8(p + 16);
            p += 32;
            v_ps = vaddq_u32(v_ps, v_s1);
            uint16x8_t bs = vpaddlq_u8(a);
            bs = vpadalq_u8(bs, b);
            v_s1 = vpadalq_u16(v_s1, bs);
            uint16x8_t w = vmull_u8(vget_low_u8(a), wa);
            w = vmlal_u8(w, vget_high_u8(a), wb);
            w = vmlal_u8(w, vget_low_u8(b), wc);
            w = vmlal_u8(w, vget_high_u8(b), wd);
            v_w = vpadalq_u16(v_w, w);
        }
        s1 += vaddvq_u32(v_s1);
        uint64_t t2 = (uint64_t)s2 + 32ull * vaddvq_u32(v_ps) + vaddvq_u32(v_w);
        s1 %= ADLER_MOD;
        s2 = (uint32_t)(t2 % ADLER_MOD);
    }
#elif defined(__x86_64__)
    const __m128i zero = _mm_setzero_si128();
    const __m128i w_lo = _mm_setr_epi16(16, 15, 14, 13, 12, 11, 10, 9), w_hi = _mm_setr_epi16(8, 7, 6, 5, 4, 3, 2, 1);
    while (n >= 16) {
        size_t chunk = n < ADLER_NMAX ? n : ADLER_NMAX;
        chunk &= ~(size_t)15;
        n -= chunk;
        __m128i v_s1 = zero, v_ps = zero, v_w = zero;
        s2 += s1 * (uint32_t)chunk;
        for (size_t blocks = chunk / 16; blocks > 0; blocks--) {
            __m128i a = _mm_loadu_si128((const __m128i *)p);
            p += 16;
            v_ps = _mm_add_epi32(v_ps, v_s1);
            v_s1 = _mm_add_epi32(v_s1, _mm_sad_epu8(a, zero));
            __m128i lo = _mm_unpacklo_epi8(a, zero), hi = _mm_unpackhi_epi8(a, zero);
            v_w = _mm_add_epi32(v_w, _mm_add_epi32(_mm_madd_epi16(lo, w_lo), _mm_madd_epi16(hi, w_hi)));
        }
        uint32_t t[4];
        _mm_storeu_si128((__m128i *)t, v_s1); uint64_t a1 = (uint64_t)t[0] + t[2];
        _mm_storeu_si128((__m128i *)t, v_ps); uint64_t ps = (uint64_t)t[0] + t[1] + t[2] + t[3];
        _mm_storeu_si128((__m128i *)t, v_w);  uint64_t ww = (uint64_t)t[0] + t[1] + t[2] + t[3];
        s1 = (uint32_t)((s1 + a1) % ADLER_MOD);
        s2 = (uint32_t)(((uint64_t)s2 + 16ull * ps + ww) % ADLER_MOD);
    }
#endif
    while (n > 0) {
        size_t chunk = n < ADLER_NMAX ? n : ADLER_NMAX;
        n -= chunk;
        while (chunk--) { s1 += *p++; s2 += s1; }
        s1 %= ADLER_MOD;
        s2 %= ADLER_MOD;
    }
    return (s2 << 16) | s1;
}

/* ---- match copy (fast path: may write up to 31 bytes past out + len; caller keeps 300 bytes of room) -------- */
static inline void copy_match_fast(uint8_t *out, uint32_t dist, uint32_t len)
{
    const uint8_t *src = out - dist;
    uint8_t *end = out + len;
    /* long copies end with an exact (backward-overlapping) tail store: running past the end and then
     * rewriting those bytes with the next copy costs 2-3x store bandwidth on long runs */
    if (dist >= 32u) {
        memcpy(out, src, 32);
        if (len > 32u) {
            out += 32; src += 32;
            while (end - out > 32) { memcpy(out, src, 32); out += 32; src += 32; }
            memcpy(end - 32, end - 32 - dist, 32);
        }
    } else if (dist >= 16u) {
        memcpy(out, src, 16); memcpy(out + 16, src + 16, 16);
        if (len > 32u) {
            out += 32; src += 32;
            while (end - out > 16) { memcpy(out, src, 16); out += 16; src += 16; }
            memcpy(end - 16, end - 16 - dist, 16);
        }
    } else if (dist >= 8u) {
        memcpy(out, src, 8); memcpy(out + 8, src + 8, 8); memcpy(out + 16, src + 16, 8); memcpy(out + 24, src + 24, 8);
        if (len > 32u) {
            out += 32; src += 32;
            do { memcpy(out, src, 8); out += 8; src += 8; } while (out < end);
        }
    } else if (dist == 1u) {
        uint8_t pat[16];
        memset(pat, src[0], 16);
        memcpy(out, pat, 16); memcpy(out + 16, pat, 16);
        if (len > 32u) {
            out += 32;
            while (end - out > 32) { memcpy(out, pat, 16); memcpy(out + 16, pat, 16); out += 32; }
            memcpy(end - 32, pat, 16); memcpy(end - 16, pat, 16);
        }
    } else {
        uint8_t pat[16];
#if defined(__aarch64__)
        static const uint8_t idx[8][16] = {
            {0}, {0},
            {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1},
            {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0},
            {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3},
            {0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0},
            {0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3},
            {0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1}};
        uint64_t s8 = 0;
        memcpy(&s8, src, 8);  /* bytes past src + dist are don't-care: the index table only reads 0..dist-1 */
        vst1q_u8(pat, vqtbl1q_u8(vreinterpretq_u8_u64(vdupq_n_u64(s8)), vld1q_u8(idx[dist])));
#else
        for (unsigned k = 0; k < dist; k++) { pat[k] = src[k]; }
        for (unsigned k = dist; k < 16; k++) { pat[k] = pat[k - dist]; }
#endif
        unsigned step = 16u - 16u % dist;
        do { memcpy(out, pat, 16); out += step; } while (out < end);
    }
}

/* ---- bit reader --------------------------------------------------------------------------------------- */
static inline uint64_t load64le(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static inline uint64_t bitmask64(unsigned n) { return (1ull << n) - 1ull; }

/* fast loop: bitsleft's low byte is the bit count (<= 63), bits 8+ are garbage from subtracting whole entries */
#define REFILL_FAST()                                              \
    do {                                                           \
        bitbuf |= load64le(in) << (bitsleft & 63u);                \
        in += 7u - ((bitsleft >> 3) & 7u);                         \
        bitsleft |= 56u;                                           \
    } while (0)
#define CONSUME_E(ent) do { bitbuf >>= ((ent) & 63u); bitsleft -= (ent); } while (0)

/* byte-at-a-time refill to 56..63 bits; past the end feeds zero bytes, at most 8 of them */
#define REFILL_SLOW()                                              \
    do {                                                           \
        while (bitsleft <= 55u) {                                  \
            if (in < in_end) { bitbuf |= (uint64_t)*in++ << bitsleft; } \
            else if (++overread > 8u) { return -1; }               \
            bitsleft += 8u;                                        \
        }                                                          \
    } while (0)

#define CONSUME(nb) do { bitbuf >>= (nb); bitsleft -= (nb); } while (0)

/* ---- multi-chain speculative decode ------------------------------------------------------------------
 * MC_K chains decode the same block from bit offsets S apart, in lockstep, into 32-bit tokens with the bit
 * position of every symbol. Huffman codes self-synchronize: chain j, extended past chain j+1's start, soon
 * lands on a position chain j+1 also decoded from; from there the two decode identical symbols, so chain j's
 * tokens up to that point and chain j+1's tokens from it are the true stream. Then the tokens are executed
 * into the output in order. No sync found, or a chain hitting EOB/an invalid code: the true chain's tokens are
 * still valid, the round just ends there. */
#define MC_K   4
#define MC_T   2048u                     /* symbols per chain per round */
#define MC_CAP (MC_T + 256u)
#define MC_MIN_INPUT 65536u              /* smaller streams decode sequentially */
#define MC_NOSTOP 0xffffffffu
#define MC_TOK_LIT 0x80000000u
#define MC_TOK_EOB 0x40000000u
#define MC_TOK_BAD 0x20000000u
#define MC_STRIDE (MC_CAP + 1u + 40u)   /* u64 records; +40 so chains don't share L1 sets (16 KiB set stride) */
typedef struct {
    uint64_t rec[MC_K * MC_STRIDE];      /* per symbol: token | (bit position << 32) */
    uint64_t mlt[2048];                  /* MC litlen: bits consumed in 0..7, token in 32..63 (lengths resolved) */
    uint64_t mdt[1024];                  /* MC dist: total bits 0..7, code bits 8..11, base 16..31, extra mask 32..47 */
    double bits_per_sym;
    uint32_t blk_syms;                   /* symbols (with EOB) in the last block MC finished; 0 = unknown */
} pinf_mc;
#define MC_PLIT_MAX  0.75                /* expected share of literals above which a block decodes sequentially */
#define MC_BYTES_MAX 6.0                 /* expected output bytes per symbol above which, the same */
#define MC_MIN_ROOM  8192u               /* output room a round needs */
#define MC_OVL       0.97                /* chain spacing, as a share of the bits T symbols are expected to take */
#define MCX (1ull << 61)                 /* litlen: not resolved here; take the regular tables */
#define MCXD (1ull << 63)                /* dist: same */

static void mc_build(pinf_mc *mc, const uint8_t *ll, unsigned nl, const uint8_t *dl, unsigned nd)
{
    unsigned cnt[16], next[16];
    for (unsigned i = 0; i < 2048u; i++) { mc->mlt[i] = MCX; }
    for (unsigned i = 0; i < 1024u; i++) { mc->mdt[i] = MCXD; }
    for (int pass = 0; pass < 2; pass++) {
        const uint8_t *L = pass ? dl : ll;
        unsigned n = pass ? nd : nl;
        memset(cnt, 0, sizeof cnt);
        for (unsigned s = 0; s < n; s++) { cnt[L[s]]++; }
        cnt[0] = 0;
        unsigned code = 0;
        for (unsigned l = 1; l < 16u; l++) { code = (code + cnt[l - 1]) << 1; next[l] = code; }
        for (unsigned s = 0; s < n; s++) {
            unsigned l = L[s];
            if (!l) { continue; }
            unsigned c = rev_bits(next[l]++, l);
            if (!pass) {
                if (l > 11u) { continue; }
                if (s < 256u) {
                    uint64_t v = l | ((uint64_t)(MC_TOK_LIT | s) << 32);
                    for (unsigned i = c; i < 2048u; i += 1u << l) { mc->mlt[i] = v; }
                } else if (s >= 257u && s < 286u) {
                    unsigned E = k_len_extra[s - 257u], b = k_len_base[s - 257u];
                    if (s == 285u) { b = 258u; }
                    if (l + E > 11u) { continue; }
                    for (unsigned x = 0; x < (1u << E); x++) {
                        uint64_t v = (l + E) | ((uint64_t)((b + x) << 16) << 32);
                        for (unsigned i = c | (x << l); i < 2048u; i += 1u << (l + E)) { mc->mlt[i] = v; }
                    }
                }
            } else {
                if (l > 10u || s >= 30u) { continue; }
                unsigned E = k_dist_extra[s], b = k_dist_base[s];
                uint64_t v = (l + E) | (l << 8) | ((uint64_t)b << 16) | ((uint64_t)((1u << E) - 1u) << 32);
                for (unsigned i = c; i < 1024u; i += 1u << l) { mc->mdt[i] = v; }
            }
        }
    }
}

static inline __attribute__((always_inline)) uint32_t mc_dist_slow(uint64_t *pbb, uint32_t *pbl, const uint32_t *dt)
{
    uint64_t bb = *pbb;
    uint32_t bl = *pbl;
    uint32_t d = dt[bb & 255u];
    if (d & E_SUB) {
        bb >>= DIST_ROOT; bl -= DIST_ROOT;
        d = dt[(d >> 16) + (bb & bitmask64((d >> 8) & 15u))];
    }
    if (d & E_EXC) { return 0u; }
    uint64_t saved = bb;
    bb >>= (d & 63u); bl -= d;
    *pbb = bb; *pbl = bl;
    return (d >> 16) + (uint32_t)((saved & bitmask64(d & 0xffu)) >> ((d >> 8) & 15u));
}
#define MC_REC(mc, j) ((mc)->rec + (size_t)(j) * MC_STRIDE)
#define REC_TOK(r) ((uint32_t)(r))
#define REC_POS(r) ((uint32_t)((r) >> 32))

static inline __attribute__((always_inline)) uint32_t mc_other(uint64_t *pbb, uint32_t *pbl, uint32_t e,
                                                               const uint32_t *lt, const uint32_t *dt)
{
    uint64_t bb = *pbb;
    uint32_t bl = *pbl, tok;
    if (e & E_SUB) {
        bb >>= LIT_ROOT; bl -= LIT_ROOT;
        e = lt[(e >> 16) + (bb & bitmask64((e >> 8) & 15u))];
        if (e & E_LIT) { bb >>= (e & 63u); bl -= e; tok = MC_TOK_LIT | ((e >> 16) & 0xffu); goto done; }
    }
    if (e & E_EXC) {
        if (e & E_EOB) { bb >>= (e & 63u); bl -= e; tok = MC_TOK_EOB; } else { tok = MC_TOK_BAD; }
        goto done;
    }
    {
        uint64_t saved = bb;
        bb >>= (e & 63u); bl -= e;
        uint32_t len = (e >> 16) + (uint32_t)((saved & bitmask64(e & 0xffu)) >> ((e >> 8) & 15u));
        uint32_t d = dt[bb & 255u];
        if (d & E_SUB) {
            bb >>= DIST_ROOT; bl -= DIST_ROOT;
            d = dt[(d >> 16) + (bb & bitmask64((d >> 8) & 15u))];
        }
        if (d & E_EXC) { tok = MC_TOK_BAD; goto done; }
        saved = bb;
        bb >>= (d & 63u); bl -= d;
        uint32_t dist = (d >> 16) + (uint32_t)((saved & bitmask64(d & 0xffu)) >> ((d >> 8) & 15u));
        tok = (len << 16) | dist;
    }
done:
    *pbb = bb; *pbl = bl;
    return tok;
}

/* one symbol of a chain, branch-free for literals and resolved lengths with root distance codes (MC tables);
 * a literal masks the distance entry to zero, so it consumes nothing and adds nothing to the token. Others take
 * the regular tables; EOB/invalid write marker tokens (found afterwards by scanning). State: bb, bl (clean, 0..63),
 * io (input byte offset). */
#define MC_STEP(bb, bl, io, REC, J)                                                                      \
    do {                                                                                                \
        uint32_t p_ = (uint32_t)(io * 8u) - bl, t_;                                                     \
        uint64_t e_ = mlt[bb & 2047u];                                                                  \
        if (__builtin_expect((e_ & MCX) != 0, 0)) {                                                     \
            uint32_t bx_ = bl;                                                                          \
            t_ = mc_other(&bb, &bx_, lt[bb & 2047u], lt, dt); bl = bx_ & 0xffu;                         \
            if (t_ & (MC_TOK_EOB | MC_TOK_BAD)) { exc_seen |= 1u << (J); }                              \
        } else {                                                                                        \
            bb >>= (e_ & 63u); bl -= (uint32_t)e_;                                                      \
            uint64_t m_ = (uint64_t)((int64_t)e_ >> 63);                                                \
            uint64_t d_ = mdt[bb & 1023u] & ~m_;                                                        \
            if (__builtin_expect((d_ & MCXD) != 0, 0)) {                                                \
                uint32_t bx_ = bl;                                                                      \
                uint32_t ds_ = mc_dist_slow(&bb, &bx_, dt); bl = bx_ & 0xffu;                           \
                if (ds_ == 0u) { t_ = MC_TOK_BAD; exc_seen |= 1u << (J); }                              \
                else { t_ = (uint32_t)(e_ >> 32) + ds_; }                                               \
            } else {                                                                                    \
                uint64_t x_ = (bb >> ((d_ >> 8) & 63u)) & (d_ >> 32);                                   \
                bb >>= (d_ & 63u); bl -= (uint32_t)(d_ & 0xffu);                                        \
                t_ = (uint32_t)x_ + ((uint32_t)d_ >> 16) + (uint32_t)(e_ >> 32);                        \
            }                                                                                           \
        }                                                                                               \
        REC[i] = ((uint64_t)p_ << 32) | t_;                                                             \
        bb |= load64le(base + io) << (bl & 63u); io += (63u - bl) >> 3; bl |= 56u;                      \
    } while (0)

#define MC_INIT(bb, bl, io, P) \
    do { io = (P) >> 3; bb = load64le(base + io) >> ((P) & 7u); bl = 56u - (uint32_t)((P) & 7u); io += 7; } while (0)
#define MC_POS(bl, io) ((uint32_t)(io * 8u) - bl)

/* Execute tokens [a, b) until out reaches stop; *done = index of the first token not executed. Every literal is a
 * 1-byte copy from the token itself, so the common case is one unconditional 16-byte copy (needs 16 bytes of room
 * past each write; checked path near the end). */
static int mc_exec(const uint64_t *rec, uint32_t a, uint32_t b, uint8_t *out_start, uint8_t **outp, uint8_t *out_end,
                   const uint8_t *stop, uint32_t *done)
{
    uint8_t *out = *outp;
    uint32_t i = a;
    for (; i < b && out < stop && out_end - out >= 300; i++) {
        uint32_t t = REC_TOK(rec[i]);
        uint32_t m = (uint32_t)((int32_t)t >> 31);                 /* all ones: literal */
        uint32_t dist = t & 0xffffu & ~m;
        uint32_t len = ((t >> 16) & ~m) | (1u & m);
        uintptr_t sm = (uintptr_t)(intptr_t)(int32_t)m;
        const uint8_t *src = (const uint8_t *)(((uintptr_t)&rec[i] & sm) | ((uintptr_t)(out - dist) & ~sm));
        if (__builtin_expect(((dist - 1u) < 15u) | (len > 16u) | (dist > (size_t)(out - out_start)), 0)) {
            /* distance 1..15, a long match, or out of range */
            if (m) { goto lit; }
            if (dist == 0u || dist > (size_t)(out - out_start)) { return -1; }
            copy_match_fast(out, dist, len);
            out += len;
            continue;
        }
    lit:
        memcpy(out, src, 16);
        out += len;
    }
    for (; i < b && out < stop; i++) {
        uint32_t t = REC_TOK(rec[i]);
        if (t & MC_TOK_LIT) { if (out >= out_end) { return -1; } *out++ = (uint8_t)t; continue; }
        uint32_t len = t >> 16, dist = t & 0xffffu;
        if (dist == 0u || dist > (size_t)(out - out_start) || len > (size_t)(out_end - out)) { return -1; }
        const uint8_t *src = out - dist;
        for (uint32_t k = 0; k < len; k++) { out[k] = src[k]; }
        out += len;
    }
    *outp = out;
    *done = i;
    return 0;
}

/* Decode the current block from bit position *P with multi-chain rounds while there is input room.
 * Returns 1 if the block's EOB was consumed (*P after it), 0 to continue sequentially at *P, -1 on error. */
static int mc_block(pinf_mc *mc, const uint32_t *lt, const uint32_t *dt, const uint8_t *base, size_t in_len,
                    size_t *Pp, uint8_t *out_start, uint8_t **outp, uint8_t *out_end,
                    const uint8_t *ll, unsigned nl, const uint8_t *dl, unsigned nd,
                    const uint8_t *out_stop, int mid_block)
{
    {   /* literal-heavy blocks (e.g. level 6 photos) decode faster sequentially: estimate P(literal) from code lengths */
        double plit = 0.0, bytes = 0.0;
        for (unsigned k = 0; k < 256u; k++) { if (ll[k]) { plit += 1.0 / (double)(1u << ll[k]); } }
        bytes = plit;
        for (unsigned k = 257u; k < nl && k < 286u; k++) {
            if (ll[k]) { bytes += (k_len_base[k - 257u] + ((1u << k_len_extra[k - 257u]) - 1u) * 0.5) / (double)(1u << ll[k]); }
        }
        if (plit > MC_PLIT_MAX || bytes > MC_BYTES_MAX) { return 0; }
    }
    mc_build(mc, ll, nl, dl, nd);
    size_t P = *Pp;
    uint32_t blk_done = 0;
    const uint64_t *mlt = mc->mlt, *mdt = mc->mdt;
    for (;;) {
        if ((size_t)(out_stop - *outp) < MC_MIN_ROOM) { *Pp = P; return 0; }
        uint32_t T = MC_T;
        if (!mid_block && mc->blk_syms > blk_done) {          /* zlib blocks hold a fixed symbol count: size the last round to fit */
            uint32_t rem = mc->blk_syms - blk_done;
            if (rem + 16u * MC_K <= MC_K * MC_T) { T = (rem + MC_K - 1u) / MC_K + 16u; }
        }
        uint32_t S = (uint32_t)(mc->bits_per_sym * T * MC_OVL);
        if (S < 64u) { S = 64u; }
        if ((P + (size_t)(MC_K - 1) * S) / 8u + 7u * MC_CAP + 64u > in_len) { *Pp = P; return 0; }
        size_t starts[MC_K];
        for (int j = 0; j < MC_K; j++) { starts[j] = P + (size_t)j * S; }
        uint32_t nv[MC_K], stopv[MC_K], exc_seen = 0;
        uint64_t xbb[MC_K]; uint32_t xbl[MC_K]; size_t xio[MC_K];
        {
            uint64_t bb0, bb1, bb2, bb3;
            uint32_t bl0, bl1, bl2, bl3;
            size_t ip0, ip1, ip2, ip3;
            MC_INIT(bb0, bl0, ip0, starts[0]); MC_INIT(bb1, bl1, ip1, starts[1]);
            MC_INIT(bb2, bl2, ip2, starts[2]); MC_INIT(bb3, bl3, ip3, starts[3]);
            uint64_t *R0 = MC_REC(mc, 0), *R1 = MC_REC(mc, 1), *R2 = MC_REC(mc, 2), *R3 = MC_REC(mc, 3);
            for (uint32_t i = 0; i < T; i++) {
                MC_STEP(bb0, bl0, ip0, R0, 0); MC_STEP(bb1, bl1, ip1, R1, 1);
                MC_STEP(bb2, bl2, ip2, R2, 2); MC_STEP(bb3, bl3, ip3, R3, 3);
            }
            R0[T] = (uint64_t)MC_POS(bl0, ip0) << 32; R1[T] = (uint64_t)MC_POS(bl1, ip1) << 32;
            R2[T] = (uint64_t)MC_POS(bl2, ip2) << 32; R3[T] = (uint64_t)MC_POS(bl3, ip3) << 32;
            xbb[0] = bb0; xbb[1] = bb1; xbb[2] = bb2; xbb[3] = bb3;
            xbl[0] = bl0; xbl[1] = bl1; xbl[2] = bl2; xbl[3] = bl3;
            xio[0] = ip0; xio[1] = ip1; xio[2] = ip2; xio[3] = ip3;
        }
        for (int j = 0; j < MC_K; j++) {
            nv[j] = T;
            stopv[j] = MC_NOSTOP;
            if (!(exc_seen & (1u << j))) { continue; }
            const uint64_t *rk = MC_REC(mc, j);
            for (uint32_t i = 0; i < T; i++) {
                uint32_t t = REC_TOK(rk[i]);
                if ((t & (MC_TOK_LIT | MC_TOK_EOB | MC_TOK_BAD)) == MC_TOK_EOB || (t & (MC_TOK_LIT | MC_TOK_BAD)) == MC_TOK_BAD) {
                    stopv[j] = i; break;
                }
            }
        }
        uint32_t from[MC_K], end[MC_K];
        int last = 0;
        from[0] = 0;
        for (int j = 0;; j++) {
            uint32_t stop = stopv[j];
            if (j == MC_K - 1) { end[j] = stop < nv[j] ? stop : nv[j]; last = j; break; }
            /* chain j continues (alone) wherever it needs more symbols: only chain 0 can be extended here,
             * because only it keeps live state; other chains end at what they decoded. */
            uint32_t a = from[j], b = 0, tgt = (uint32_t)starts[j + 1];
            const uint64_t *ra = MC_REC(mc, j), *rb = MC_REC(mc, j + 1);
            uint32_t nb = nv[j + 1] < 256u ? nv[j + 1] : 256u;
            if (stopv[j + 1] < nb) { nb = stopv[j + 1] + 1u; }
            {   /* first a >= from[j] with pos >= tgt (positions are non-decreasing) */
                uint32_t lo = a, hi = nv[j];
                while (lo < hi) { uint32_t mid = lo + (hi - lo) / 2u; if (REC_POS(ra[mid]) < tgt) { lo = mid + 1u; } else { hi = mid; } }
                a = lo;
            }
            int synced = 0;
            for (;;) {
                while (a < nv[j] && a <= stop && b < nb) {
                    uint32_t qa = REC_POS(ra[a]), qb = REC_POS(rb[b]);
                    if (qa == qb) { synced = 1; break; }
                    if (qa < qb) { a++; } else { b++; }
                }
                if (synced || a < nv[j] || stop != MC_NOSTOP || b >= nb || nv[j] >= MC_CAP) { break; }
                /* chain j ran out before meeting chain j+1: extend it by one symbol from its live state */
                uint64_t *rw = MC_REC(mc, j);
                uint32_t i = nv[j];
                MC_STEP(xbb[j], xbl[j], xio[j], rw, j);
                nv[j] = i + 1u;
                rw[i + 1u] = (uint64_t)MC_POS(xbl[j], xio[j]) << 32;
                uint32_t t = REC_TOK(rw[i]);
                if ((t & (MC_TOK_LIT | MC_TOK_EOB | MC_TOK_BAD)) == MC_TOK_EOB || (t & (MC_TOK_LIT | MC_TOK_BAD)) == MC_TOK_BAD) {
                    stopv[j] = stop = i;
                }
            }
            if (!synced) {
                /* no splice: chain j's own tokens are all true up to its stop or its end */
                end[j] = stop < nv[j] ? stop : nv[j];
                last = j;
                break;
            }
            end[j] = a;
            from[j + 1] = b;
        }
        uint8_t *out = *outp;
        uint32_t ntok = 0;
        for (int j = 0; j <= last; j++) {
            if (end[j] > from[j]) {
                uint32_t dn;
                if (mc_exec(MC_REC(mc, j), from[j], end[j], out_start, &out, out_end, out_stop, &dn)) { return -1; }
                ntok += dn - from[j];
                if (dn < end[j]) {          /* paused at out_stop: continue sequentially from that token */
                    *outp = out;
                    *Pp = REC_POS(MC_REC(mc, j)[dn]);
                    return 0;
                }
            }
        }
        *outp = out;
        uint32_t e_last = end[last];
        if (stopv[last] == e_last) {
            if (REC_TOK(MC_REC(mc, last)[e_last]) & MC_TOK_BAD) { return -1; }
            *Pp = REC_POS(MC_REC(mc, last)[e_last + 1]);      /* EOB consumed */
            blk_done += ntok + 1u;
            mc->blk_syms = blk_done;
            return 1;
        }
        size_t np = REC_POS(MC_REC(mc, last)[e_last]);
        blk_done += ntok;
        if (ntok > 0 && np > P) { mc->bits_per_sym = 0.75 * mc->bits_per_sym + 0.25 * (double)(np - P) / ntok; }
        if (np == P) { *Pp = P; return 0; }
        P = np;
    }
}

/* ---- resumable core ---------------------------------------------------------------------------------
 * Decodes into [win, out_end) until the stream ends (returns 1) or out reaches out_stop (returns 0, resumable
 * at a symbol boundary), -1 on any error. Valid match history is [win, out): a caller that slides the window
 * keeps at least the last 32 KiB. Writes may run up to 32 bytes past out_end (the buffer needs that slack). */
enum { PH_HEADER, PH_BLOCK, PH_HUFF, PH_STORED, PH_DONE };
struct timg_pinf_state {
    const uint8_t *in_start, *in_end, *in;
    uint64_t bitbuf;
    unsigned bitsleft, overread, phase, final_block, stored_rem, mc_nl, mc_nd;
    uint8_t *win, *out, *out_end;
    int end_is_final;            /* out_end is the true end of the output (not just the window's end) */
    uint32_t adler_want;
    pinf_mc *mc;
    uint64_t cpu;
    pinf_tables t;
};

static inline __attribute__((always_inline)) int pinf_run_body(timg_pinf_state *st, uint8_t *out_stop)
{
    const uint8_t *in_start = st->in_start, *in_end = st->in_end, *in = st->in;
    const size_t in_len = (size_t)(in_end - in_start);
    uint8_t *out_start = st->win, *out = st->out, *out_end = st->out_end;
    const uint8_t *in_fast_end = in_len >= 32 ? in_end - 32 : in_start;
    uint8_t *out_fast_end = out_end - out_start >= 300 ? out_end - 300 : out_start;
    if (out_stop > out_end) { out_stop = out_end; }
    if (out_fast_end > out_stop) { out_fast_end = out_stop; }
    uint64_t bitbuf = st->bitbuf;
    unsigned bitsleft = st->bitsleft, overread = st->overread;
    unsigned final_block = st->final_block;
    pinf_mc *mc = st->mc;
    pinf_tables *const tp = &st->t;
#define t (*tp)
#define SAVE(ph) do { st->in = in; st->bitbuf = bitbuf; st->bitsleft = bitsleft; st->overread = overread; \
                      st->out = out; st->final_block = final_block; st->phase = (ph); } while (0)
    int mid_block = 1;

    switch (st->phase) {
    case PH_HEADER: break;
    case PH_BLOCK: goto next_block;
    case PH_HUFF: goto huff_resume;
    case PH_STORED: goto stored_resume;
    default: return 1;
    }
    if (in_len < 6) { return -1; }
    {
        unsigned cmf = in[0], flg = in[1];
        if ((cmf & 15u) != 8u || (cmf >> 4) > 7u || ((cmf << 8) | flg) % 31u != 0u || (flg & 0x20u)) { return -1; }
        in += 2;
    }

    for (;;) {
    next_block:
        if (out >= out_stop && out_stop != out_end) { SAVE(PH_BLOCK); return 0; }
        REFILL_SLOW();
        final_block = (unsigned)(bitbuf & 1u);
        unsigned btype = (unsigned)((bitbuf >> 1) & 3u);
        CONSUME(3u);
        if (btype == 0u) {
            /* stored: align, rewind the bit buffer to a byte position */
            CONSUME(bitsleft & 7u);
            if ((bitsleft >> 3) < overread) { return -1; }
            in -= (bitsleft >> 3) - overread;
            bitbuf = 0; bitsleft = 0; overread = 0;
            if (in_end - in < 4) { return -1; }
            unsigned len = (unsigned)in[0] | ((unsigned)in[1] << 8), nlen = (unsigned)in[2] | ((unsigned)in[3] << 8);
            if ((len ^ nlen) != 0xffffu) { return -1; }
            in += 4;
            st->stored_rem = len;
        stored_resume:;
            {
                size_t n = st->stored_rem;
                if (n > (size_t)(out_end - out)) { n = (size_t)(out_end - out); }
                if (out + n > out_stop && !(out_stop == out_end)) { n = (size_t)(out_stop - out); }
                if ((size_t)(in_end - in) < n) { return -1; }
                memcpy(out, in, n);
                in += n; out += n; st->stored_rem -= (unsigned)n;
                if (st->stored_rem) {
                    if (out >= out_end && out_stop == out_end) { return -1; }   /* more data than output room */
                    SAVE(PH_STORED); return 0;
                }
            }
            goto block_done;
        }
        if (btype == 3u) { return -1; }
        mid_block = 0;
        st->mc_nl = 288u; st->mc_nd = 32u;
        if (btype == 1u) {
            for (unsigned s = 0; s < 144; s++) { t.lens[s] = 8; }
            for (unsigned s = 144; s < 256; s++) { t.lens[s] = 9; }
            for (unsigned s = 256; s < 280; s++) { t.lens[s] = 7; }
            for (unsigned s = 280; s < 288; s++) { t.lens[s] = 8; }
            for (unsigned s = 0; s < 32; s++) { t.lens[288 + s] = 5; }
            if (build_table(t.lit, LIT_CAP, LIT_ROOT, T_LIT, t.lens, 288) ||
                build_table(t.dist, DIST_CAP, DIST_ROOT, T_DIST, t.lens + 288, 32)) { return -1; }
        } else {
            REFILL_SLOW();
            unsigned nlit = (unsigned)(bitbuf & 31u) + 257u, ndist = (unsigned)((bitbuf >> 5) & 31u) + 1u;
            unsigned npre = (unsigned)((bitbuf >> 10) & 15u) + 4u;
            CONSUME(14u);
            if (nlit > 286u || ndist > 30u) { return -1; }
            uint8_t plens[19] = {0};
            for (unsigned i = 0; i < npre; i++) {
                if (bitsleft < 3u) { REFILL_SLOW(); }
                plens[k_pre_order[i]] = (uint8_t)(bitbuf & 7u);
                CONSUME(3u);
            }
            if (build_table(t.pre, PRE_CAP, PRE_ROOT, T_PRE, plens, 19)) { return -1; }
            unsigned total = nlit + ndist, i = 0;
            while (i < total) {
                if (bitsleft < 14u) { REFILL_SLOW(); }
                uint32_t e = t.pre[bitbuf & 127u];
                if (e & E_BAD) { return -1; }
                CONSUME(e & 0xffu);
                unsigned sym = e >> 16;
                if (sym < 16u) { t.lens[i++] = (uint8_t)sym; continue; }
                unsigned rep;
                uint8_t v = 0;
                if (sym == 16u) {
                    if (i == 0) { return -1; }
                    v = t.lens[i - 1]; rep = 3u + (unsigned)(bitbuf & 3u); CONSUME(2u);
                } else if (sym == 17u) {
                    rep = 3u + (unsigned)(bitbuf & 7u); CONSUME(3u);
                } else {
                    rep = 11u + (unsigned)(bitbuf & 127u); CONSUME(7u);
                }
                if (i + rep > total) { return -1; }
                while (rep--) { t.lens[i++] = v; }
            }
            if (t.lens[256] == 0) { return -1; }
            st->mc_nl = nlit; st->mc_nd = ndist;
            if (build_table(t.lit, LIT_CAP, LIT_ROOT, T_LIT, t.lens, nlit) ||
                build_table(t.dist, DIST_CAP, DIST_ROOT, T_DIST, t.lens + nlit, ndist)) { return -1; }
        }
    huff_resume:;
        const uint32_t *lt = t.lit, *dt = t.dist;
        if (mc && overread == 0 && (size_t)(out_stop - out) >= MC_MIN_ROOM) {
            size_t P = (size_t)(in - in_start) * 8u - (bitsleft & 0xffu);
            int r = mc_block(mc, lt, dt, in_start, in_len, &P, out_start, &out, out_end,
                             t.lens, st->mc_nl, t.lens + st->mc_nl, st->mc_nd, out_stop, mid_block);
            if (r < 0) { return -1; }
            in = in_start + (P >> 3); bitbuf = 0; bitsleft = 0;
            REFILL_SLOW();
            CONSUME((unsigned)(P & 7u));
            if (r == 1) { goto block_done; }
        }
        for (;;) {
            if (out >= out_stop && out_stop != out_end) { SAVE(PH_HUFF); return 0; }
            /* ---- fast loop: >= 32 input bytes and >= 300 output bytes of room ----
             * Bit budget: every pass starts right after a refill (>= 56 bits counted, all 64 bits valid) and
             * consumes at most 3 root entries + a 9-bit subtable entry (42) before the next refill. */
            if (in < in_fast_end && out < out_fast_end) {
                REFILL_FAST();
                uint32_t e = lt[bitbuf & 2047u];
                do {
                    uint64_t saved = bitbuf;
                    CONSUME_E(e);
                    if (e & E_LIT) {
                        uint16_t two = (uint16_t)(((e >> 16) & 0xffu) | (e & 0xff00u));
                        unsigned n = 1u + ((e >> 30) & 1u);
                        e = lt[bitbuf & 2047u];
                        saved = bitbuf;
                        CONSUME_E(e);
                        memcpy(out, &two, 2); out += n;
                        if (e & E_LIT) {
                            two = (uint16_t)(((e >> 16) & 0xffu) | (e & 0xff00u));
                            n = 1u + ((e >> 30) & 1u);
                            e = lt[bitbuf & 2047u];
                            saved = bitbuf;
                            CONSUME_E(e);
                            memcpy(out, &two, 2); out += n;
                            if (e & E_LIT) {
                                two = (uint16_t)(((e >> 16) & 0xffu) | (e & 0xff00u));
                                n = 1u + ((e >> 30) & 1u);
                                e = lt[bitbuf & 2047u];
                                REFILL_FAST();
                                memcpy(out, &two, 2); out += n;
                                continue;
                            }
                        }
                    }
                    if (e & E_EXC) {
                        if (e & E_SUB) {
                            e = lt[(e >> 16) + (bitbuf & bitmask64((e >> 8) & 15u))];
                            saved = bitbuf;
                            CONSUME_E(e);
                            if (e & E_LIT) {
                                *out++ = (uint8_t)(e >> 16);
                                e = lt[bitbuf & 2047u];
                                REFILL_FAST();
                                continue;
                            }
                            if (e & E_EXC) {
                                if (e & E_EOB) { bitsleft &= 0xffu; goto block_done; }
                                return -1;
                            }
                        } else if (e & E_EOB) {
                            bitsleft &= 0xffu;
                            goto block_done;
                        } else {
                            return -1;
                        }
                    }
                    uint32_t len = (e >> 16) + (uint32_t)((saved & bitmask64(e & 0xffu)) >> ((e >> 8) & 15u));
                    uint32_t d = dt[bitbuf & 255u];
                    REFILL_FAST();
                    if (d & E_EXC) {
                        if (!(d & E_SUB)) { return -1; }
                        CONSUME_E(DIST_ROOT);
                        d = dt[(d >> 16) + (bitbuf & bitmask64((d >> 8) & 15u))];
                        if (d & E_EXC) { return -1; }
                    }
                    saved = bitbuf;
                    CONSUME_E(d);
                    uint32_t dist = (d >> 16) + (uint32_t)((saved & bitmask64(d & 0xffu)) >> ((d >> 8) & 15u));
                    if (dist > (size_t)(out - out_start)) { return -1; }
                    e = lt[bitbuf & 2047u];
                    REFILL_FAST();
                    copy_match_fast(out, dist, len);
                    out += len;
                } while (in < in_fast_end && out < out_fast_end);
                bitsleft &= 0xffu;
                continue;
            }

            /* ---- slow path: one symbol, every read and write checked ---- */
            REFILL_SLOW();
            uint32_t e = lt[bitbuf & 2047u];
            if (!(e & E_LIT) && (e & E_SUB)) {
                CONSUME(LIT_ROOT);
                e = lt[(e >> 16) + (bitbuf & bitmask64((e >> 8) & 15u))];
            }
            if (e & E_LIT) {
                CONSUME(e & 0xffu);
                unsigned nl = 1u + ((e >> 30) & 1u);
                if ((size_t)(out_end - out) < nl) { return -1; }
                out[0] = (uint8_t)(e >> 16);
                if (nl == 2u) { out[1] = (uint8_t)(e >> 8); }
                out += nl;
                continue;
            }
            if (e & E_EXC) {
                if (e & E_EOB) { CONSUME(e & 0xffu); break; }
                return -1;
            }
            uint64_t saved = bitbuf;
            unsigned tb = e & 0xffu;
            CONSUME(tb);
            uint32_t len = (e >> 16) + (uint32_t)((saved & bitmask64(tb)) >> ((e >> 8) & 15u));
            REFILL_SLOW();
            uint32_t d = dt[bitbuf & 255u];
            if (d & E_SUB) {
                CONSUME(DIST_ROOT);
                d = dt[(d >> 16) + (bitbuf & bitmask64((d >> 8) & 15u))];
            }
            if (d & E_EXC) { return -1; }
            saved = bitbuf;
            tb = d & 0xffu;
            CONSUME(tb);
            uint32_t dist = (d >> 16) + (uint32_t)((saved & bitmask64(tb)) >> ((d >> 8) & 15u));
            if (dist > (size_t)(out - out_start) || (size_t)(out_end - out) < len) { return -1; }
            const uint8_t *src = out - dist;
            for (uint32_t i = 0; i < len; i++) { out[i] = src[i]; }
            out += len;
        }
    block_done:;
        if (final_block) { break; }
    }

    /* align, rewind to the real byte position, then the big-endian Adler-32 trailer */
    CONSUME(bitsleft & 7u);
    if ((bitsleft >> 3) < overread) { return -1; }
    in -= (bitsleft >> 3) - overread;
    if (in_end - in < 4 || out != out_end || !st->end_is_final) { return -1; }
    st->adler_want = ((uint32_t)in[0] << 24) | ((uint32_t)in[1] << 16) | ((uint32_t)in[2] << 8) | in[3];
    in += 4;
    bitbuf = 0; bitsleft = 0; overread = 0;
    SAVE(PH_DONE);
    return 1;
#undef t
#undef SAVE
}

#if defined(TIMG_ARCH_X86_64)
__attribute__((target("bmi,bmi2"))) static int pinf_run_bmi2(timg_pinf_state *st, uint8_t *stop) { return pinf_run_body(st, stop); }
#endif
static int pinf_run_base(timg_pinf_state *st, uint8_t *stop) { return pinf_run_body(st, stop); }

timg_pinf_state *timg_pinf_open(const uint8_t *in, size_t in_len, uint64_t cpu)
{
    timg_pinf_state *st = (timg_pinf_state *)calloc(1u, sizeof *st);
    if (st == NULL) { return NULL; }
    st->in_start = st->in = in; st->in_end = in + in_len;
    st->phase = PH_HEADER;
    st->cpu = cpu;
#if defined(TIMG_ARCH_ARM64)
    /* multi-chain decoding: 4 chains of state fit arm64's 31 registers (x86-64 spills them, so it stays off there) */
    if (in_len >= MC_MIN_INPUT) {
        st->mc = (pinf_mc *)malloc(sizeof *st->mc);
        if (st->mc != NULL) { st->mc->bits_per_sym = 10.0; st->mc->blk_syms = 0u; }
    }
#endif
    return st;
}

void timg_pinf_close(timg_pinf_state *st)
{
    if (st != NULL) { free(st->mc); free(st); }
}

void timg_pinf_set_window(timg_pinf_state *st, uint8_t *win, uint8_t *out, uint8_t *out_end, int end_is_final)
{
    st->win = win; st->out = out; st->out_end = out_end; st->end_is_final = end_is_final;
}

uint8_t *timg_pinf_out(const timg_pinf_state *st) { return st->out; }
uint32_t timg_pinf_adler_want(const timg_pinf_state *st) { return st->adler_want; }

int timg_pinf_run(timg_pinf_state *st, uint8_t *out_stop)
{
#if defined(TIMG_ARCH_X86_64)
    if ((st->cpu & TIMG_X86_BMI2) != 0u) { return pinf_run_bmi2(st, out_stop); }
#endif
    return pinf_run_base(st, out_stop);
}

uint32_t timg_pinf_adler32(uint32_t adler, const uint8_t *p, size_t n, uint64_t cpu)
{
#if defined(TIMG_ARCH_X86_64)
    if ((cpu & TIMG_X86_AVX2) != 0u) { return adler32_avx2(adler, p, n); }
#else
    (void)cpu;
#endif
    return adler32_base(adler, p, n);
}
