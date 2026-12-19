/* toks: the script properties a generic pre-tokenizer regex may name (\p{Hangul}, \p{Han}, ...), as hf
 * tokenizers 0.23.2's regex engine (oniguruma) resolves them -- NOT tiktoken's \p{Han} (han_ranges.h).
 *
 * GENERATED FILE -- DO NOT EDIT.  Regenerate with:
 *     uv run tools/gen/scripts.py
 * (probes hf's own engine over every scalar value, \p{Name} and its complement \P{Name}; deps pinned in that
 * script's PEP 723 header)
 *
 *   Han          99030 code points in  22 ranges
 *   Hangul       11739 code points in  14 ranges
 *   Hiragana       381 code points in   6 ranges
 *   Katakana       321 code points in  14 ranges
 *   Latin         1487 code points in  39 ranges
 *   Cyrillic       508 code points in  10 ranges
 *   Greek          518 code points in  36 ranges
 *   Arabic        1373 code points in  59 ranges
 *   Hebrew         134 code points in   9 ranges
 *   Thai            86 code points in   2 ranges
 *   Devanagari     164 code points in   5 ranges
 * data (per script: name, 0, range count u32 LE, then lo u32 LE || hi u32 LE per range) sha256:
 * 387b6cc89fea2f59af5b28190948f494511f885c6071a6d745844e539e5b6855
 */
#ifndef TOKS_RX_SCRIPTS_H
#define TOKS_RX_SCRIPTS_H

#include <stdint.h>

#define TOKS_RX_SCRIPTS_N 11u
#define TOKS_RX_SCRIPT_RANGES_N 216u
#define TOKS_RX_SCRIPTS_SHA256 "387b6cc89fea2f59af5b28190948f494511f885c6071a6d745844e539e5b6855"

/* a script: its name as a pattern spells it, its ranges toks_rx_script_ranges[r0, r0 + n) */
typedef struct toks_rx_script { char name[12]; uint32_t r0, n; } toks_rx_script;

extern const toks_rx_script toks_rx_scripts[TOKS_RX_SCRIPTS_N];
/* per script: sorted, disjoint, non-adjacent [lo, hi] ranges */
extern const uint32_t toks_rx_script_ranges[TOKS_RX_SCRIPT_RANGES_N][2];

#endif /* TOKS_RX_SCRIPTS_H */
