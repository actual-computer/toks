#!/usr/bin/env python3
"""toks: DeepSeek-Coder / DeepSeek-LLM (P19 / P29) character-class ranges and regex strings.

Derives the sorted disjoint code-point ranges of P19's step-2 letter class (84 ranges) and step-3 punctuation
class (6 ranges) directly from the exact tokenizer.json regex strings, and writes them alongside the UTF-8
regex literals into:

    src/gen/dsc_tables.h
    src/gen/dsc_tables.c

so src/core/classes.c and src/core/config.c share one generated source of truth that cannot drift.

Usage:
    python3 tools/gen/dsc.py
"""

import hashlib
import struct
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

P19_L_RE = (
    r"\s?[A-Za-z\u00b5\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u01ba\u01bc-\u01bf\u01c4-\u0293\u0295-\u02af"
    r"\u0370-\u0373\u0376\u0377\u037b-\u037d\u037f\u0386\u0388-\u038a\u038c\u038e-\u03a1\u03a3-\u03f5"
    r"\u03f7-\u0481\u048a-\u052f\u0531-\u0556\u10a0-\u10c5\u13a0-\u13f5\u13f8-\u13fd"
    r"\u1c90-\u1cba\u1cbd-\u1cbf\u1d00-\u1d2b\u1d6b-\u1d77\u1d79-\u1d9a"
    r"\u1e00-\u1f15\u1f18-\u1f1d\u1f20-\u1f45\u1f48-\u1f4d\u1f50-\u1f57"
    r"\u1f59\u1f5b\u1f5d\u1f5f-\u1f7d\u1f80-\u1fb4\u1fb6-\u1fbc\u1fbe"
    r"\u1fc2-\u1fc4\u1fc6-\u1fcc\u1fd0-\u1fd3\u1fd6-\u1fdb\u1fe0-\u1fec"
    r"\u1ff2-\u1ff4\u1ff6-\u1ffc\u2102\u2107\u210a-\u2113\u2115\u2119-\u211d"
    r"\u2124\u2126\u2128\u212a-\u212d\u212f-\u2134\u2139\u213c-\u213f"
    r"\u2145-\u2149\u214e\u2183\u2184\u2c00-\u2c7b\u2c7e-\u2ce4\u2ceb-\u2cee"
    r"\u2cf2\u2cf3\ua640-\ua66d\ua680-\ua69b\ua722-\ua76f\ua771-\ua787"
    r"\ua78b-\ua78e\uab70-\uabbf\ufb00-\ufb06\ufb13-\ufb17\uff21-\uff3a"
    r"\uff41-\uff5a\U00010400-\U0001044f\U000104b0-\U000104d3\U000104d8-\U000104fb"
    r"\U00010c80-\U00010cb2\U00010cc0-\U00010cf2\U000118a0-\U000118df\U0001e900-\U0001e943]+"
)

P19_P_RE = r"\s?[!-/:-~\uff01-\uff0f\uff1a-\uff5e\u2018-\u201f\u3000-\u3002]+"
DSC_J_RE = r"[\u4e00-\u9fa5\u0800-\u4e00\uac00-\ud7ff]+"


def unescape_u(s: str) -> str:
    """Decode \\uXXXX and \\UXXXXXXXX escapes while preserving regex escapes like \\s."""
    out = []
    i = 0
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s) and s[i + 1] in ("u", "U"):
            n = 4 if s[i + 1] == "u" else 8
            out.append(chr(int(s[i + 2:i + 2 + n], 16)))
            i += 2 + n
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def parse_bracket_ranges(regex: str) -> list[tuple[int, int]]:
    """Parse a simple [...] character class (no escapes inside brackets) into sorted, merged ranges."""
    lo_i = regex.index("[") + 1
    hi_i = regex.rindex("]")
    body = regex[lo_i:hi_i]
    raw = []
    i = 0
    while i < len(body):
        c = ord(body[i])
        if i + 2 < len(body) and body[i + 1] == "-":
            raw.append((c, ord(body[i + 2])))
            i += 3
        else:
            raw.append((c, c))
            i += 1
    raw.sort()
    merged = []
    for a, b in raw:
        assert a <= b
        if merged and a <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def c_str_lines(s: str, width: int = 104) -> str:
    """Format a UTF-8 string as C string literal lines with \\xHH escapes for non-ASCII."""
    parts = []
    for ch in s:
        o = ord(ch)
        if ch == "\\":
            parts.append("\\\\")
        elif ch == '"':
            parts.append('\\"')
        elif 0x20 <= o <= 0x7E:
            parts.append(ch)
        else:
            parts.append("".join(f"\\x{b:02X}" for b in ch.encode("utf-8")))
    lines, cur = [], ""
    for p in parts:
        if len(cur) + len(p) > width:
            lines.append(f'    "{cur}"')
            cur = p
        else:
            cur += p
    if cur:
        lines.append(f'    "{cur}"')
    return "\n".join(lines)


def fmt_ranges(rs: list[tuple[int, int]]) -> str:
    rows = []
    for i in range(0, len(rs), 8):
        rows.append("    " + " ".join(f"{{0x{a:X}u,0x{b:X}u}}," for a, b in rs[i:i + 8]))
    return "\n".join(rows)


def main() -> None:
    l_str = unescape_u(P19_L_RE)
    p_str = unescape_u(P19_P_RE)
    j_str = unescape_u(DSC_J_RE)

    l_ranges = parse_bracket_ranges(l_str)
    p_ranges = parse_bracket_ranges(p_str)
    assert len(l_ranges) == 84, f"expected 84 P19_L ranges, got {len(l_ranges)}"
    assert len(p_ranges) == 6, f"expected 6 P19_P ranges, got {len(p_ranges)}"

    data = b"".join(struct.pack("<II", a, b) for a, b in l_ranges + p_ranges)
    sha = hashlib.sha256(data).hexdigest()

    h_src = f"""/* toks: DeepSeek-Coder / DeepSeek-LLM (P19 / P29) class ranges and regex literals.
 * GENERATED FILE -- DO NOT EDIT.  Regenerate with: python3 tools/gen/dsc.py
 * table sha256: {sha}  ({len(l_ranges)} letter ranges, {len(p_ranges)} punct ranges)
 */
#ifndef TOKS_DSC_TABLES_H
#define TOKS_DSC_TABLES_H

#include <stdint.h>

#define TOKS_P19_L_N {len(l_ranges)}u
#define TOKS_P19_P_N {len(p_ranges)}u

extern const uint32_t toks_p19_l_ranges[TOKS_P19_L_N][2];
extern const uint32_t toks_p19_p_ranges[TOKS_P19_P_N][2];
extern const char toks_p19_l_re[];
extern const char toks_p19_p_re[];
extern const char toks_dsc_j_re[];

#endif /* TOKS_DSC_TABLES_H */
"""

    c_src = f"""/* toks: DeepSeek-Coder / DeepSeek-LLM (P19 / P29) class ranges and regex literals.
 * GENERATED FILE -- DO NOT EDIT.  Regenerate with: python3 tools/gen/dsc.py
 * table sha256: {sha}
 */
#include "dsc_tables.h"

const uint32_t toks_p19_l_ranges[TOKS_P19_L_N][2] = {{
{fmt_ranges(l_ranges)}
}};

const uint32_t toks_p19_p_ranges[TOKS_P19_P_N][2] = {{
{fmt_ranges(p_ranges)}
}};

const char toks_p19_l_re[] =
{c_str_lines(l_str)};

const char toks_p19_p_re[] =
{c_str_lines(p_str)};

const char toks_dsc_j_re[] =
{c_str_lines(j_str)};
"""

    for rel, text in (("src/gen/dsc_tables.h", h_src), ("src/gen/dsc_tables.c", c_src)):
        p = REPO / rel
        with p.open("w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print(f"wrote {rel} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
