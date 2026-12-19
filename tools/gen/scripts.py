# /// script
# requires-python = ">=3.9"
# dependencies = ["tokenizers==0.23.2"]
# ///
"""toks: the script properties of the generic pre-tokenizer (\\p{Hangul}, \\p{Han}, ...), from hf's own regex engine.

A Split regex may name a script (tencent/Youtu-LLM-2B's first split starts with \\p{Hangul}+). hf tokenizers 0.23.2
runs oniguruma, whose script tables are its own unicode data, so this script asks hf itself, as tools/gen/unicode.py
does for the general categories: `pre_tokenizers.Split(Regex("\\p{Name}"), "removed")` over every scalar value
U+0000..U+10FFFF; a code point the regex matches is removed from the split's output. Each script's members become
ascending, disjoint, non-adjacent ranges, written as

    src/gen/rx_scripts.h   TOKS_RX_SCRIPTS_N, TOKS_RX_SCRIPT_RANGES_N, TOKS_RX_SCRIPTS_SHA256, the externs
    src/gen/rx_scripts.c   the names (as a pattern spells them) and the ranges

with the sha256 of the data (per script: its name, a 0 byte, its range count as u32 LE, then lo u32 LE || hi u32 LE
per range) in both. gen.c adds a named script's ranges to the class it compiles; a name outside the list stays a
named miss at load. \\P{Name} is probed too and must be the exact complement.

These are oniguruma's scripts, not tiktoken's: src/gen/han_ranges.c (tools/gen/han.py) is \\p{Han} as the rust regex
crate resolves it for the kimi template, a different engine with its own unicode version.

Usage:
    uv run tools/gen/scripts.py
"""

import hashlib
import struct
from pathlib import Path

import tokenizers
from tokenizers import Regex, pre_tokenizers

REPO = Path(__file__).resolve().parents[2]
# the scripts the generic engine reads, as a pattern spells them (oniguruma also takes other spellings of a name:
# case, spaces, '_' and '-' ignored; gen.c takes these spellings only)
SCRIPTS = ["Han", "Hangul", "Hiragana", "Katakana", "Latin", "Cyrillic", "Greek", "Arabic", "Hebrew", "Thai",
           "Devanagari"]
BATCH = 0x8000


def scalars():
    return [cp for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF]


def probe(pat, cps):
    """the set of code points the one-char regex pat matches (a match is removed from the split's output)"""
    sp = pre_tokenizers.Split(Regex(pat), "removed")
    hit = set()
    for i in range(0, len(cps), BATCH):
        part = cps[i:i + BATCH]
        keep = bytearray(len(part))
        for _, (a, b) in sp.pre_tokenize_str("".join(map(chr, part))):
            keep[a:b] = b"\1" * (b - a)
        hit.update(cp for k, cp in enumerate(part) if not keep[k])
    return hit


def ranges_of(cps):
    out = []
    for c in sorted(cps):
        if out and c == out[-1][1] + 1:
            out[-1][1] = c
        else:
            out.append([c, c])
    return [tuple(r) for r in out]


H_SRC = """/* toks: the script properties a generic pre-tokenizer regex may name (\\p{Hangul}, \\p{Han}, ...), as hf
 * tokenizers %(ver)s's regex engine (oniguruma) resolves them -- NOT tiktoken's \\p{Han} (han_ranges.h).
 *
 * GENERATED FILE -- DO NOT EDIT.  Regenerate with:
 *     uv run tools/gen/scripts.py
 * (probes hf's own engine over every scalar value, \\p{Name} and its complement \\P{Name}; deps pinned in that
 * script's PEP 723 header)
 *
%(table)s
 * data (per script: name, 0, range count u32 LE, then lo u32 LE || hi u32 LE per range) sha256:
 * %(sha)s
 */
#ifndef TOKS_RX_SCRIPTS_H
#define TOKS_RX_SCRIPTS_H

#include <stdint.h>

#define TOKS_RX_SCRIPTS_N %(n)du
#define TOKS_RX_SCRIPT_RANGES_N %(nr)du
#define TOKS_RX_SCRIPTS_SHA256 "%(sha)s"

/* a script: its name as a pattern spells it, its ranges toks_rx_script_ranges[r0, r0 + n) */
typedef struct toks_rx_script { char name[12]; uint32_t r0, n; } toks_rx_script;

extern const toks_rx_script toks_rx_scripts[TOKS_RX_SCRIPTS_N];
/* per script: sorted, disjoint, non-adjacent [lo, hi] ranges */
extern const uint32_t toks_rx_script_ranges[TOKS_RX_SCRIPT_RANGES_N][2];

#endif /* TOKS_RX_SCRIPTS_H */
"""

C_SRC = """/* toks: oniguruma's script properties as hf tokenizers %(ver)s runs them.  GENERATED FILE -- DO NOT EDIT.
 * Regenerate with: uv run tools/gen/scripts.py
 * data sha256: %(sha)s  (%(n)d scripts, %(nr)d ranges)
 */

#include "rx_scripts.h"

const toks_rx_script toks_rx_scripts[TOKS_RX_SCRIPTS_N] = {
%(names)s
};

const uint32_t toks_rx_script_ranges[TOKS_RX_SCRIPT_RANGES_N][2] = {
%(rows)s
};
"""


def main():
    cps = scalars()
    every = set(cps)
    data, names, rows, table, r0 = b"", [], [], [], 0
    for name in SCRIPTS:
        assert len(name) < 12
        members = probe("\\p{%s}" % name, cps)
        if probe("\\P{%s}" % name, cps) != every - members:
            raise SystemExit("scripts.py: \\P{%s} is not the complement of \\p{%s}" % (name, name))
        rs = ranges_of(members)
        if not rs:
            raise SystemExit("scripts.py: \\p{%s} matches nothing" % name)
        data += name.encode() + b"\0" + struct.pack("<I", len(rs)) + b"".join(struct.pack("<II", lo, hi) for lo, hi in rs)
        names.append('    { "%s", %du, %du },' % (name, r0, len(rs)))
        rows.append("    /* %s */" % name)
        for i in range(0, len(rs), 4):
            rows.append("    " + " ".join("{ 0x%05Xu, 0x%05Xu }," % r for r in rs[i:i + 4]))
        table.append(" *   %-11s %6d code points in %3d ranges" % (name, len(members), len(rs)))
        print("\\p{%s}: %d code points in %d ranges" % (name, len(members), len(rs)))
        r0 += len(rs)
    sha = hashlib.sha256(data).hexdigest()
    args = dict(ver=tokenizers.__version__, n=len(SCRIPTS), nr=r0, sha=sha, names="\n".join(names),
                rows="\n".join(rows), table="\n".join(table))
    for path, text in ((REPO / "src/gen/rx_scripts.h", H_SRC % args), (REPO / "src/gen/rx_scripts.c", C_SRC % args)):
        path.write_text(text, encoding="utf-8", newline="\n")
        print("wrote %s (%d bytes) sha256 %s" % (path.relative_to(REPO), path.stat().st_size,
                                                  hashlib.sha256(path.read_bytes()).hexdigest()))
    print("data sha256: %s" % sha)


if __name__ == "__main__":
    main()
