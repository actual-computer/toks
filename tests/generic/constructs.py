#!/usr/bin/env python3
"""tests/generic/constructs.py: the generic pre-tokenizer's empty matches, nested lookaheads, code point escapes and
scripts (docs/algorithms/generic.md §3 - §5) against hf tokenizers 0.23.2, pattern by pattern.

    uv run --with tokenizers==0.23.2 python tests/generic/constructs.py --driver build/toks_driver [--n 1500] [--seed 5]

Each pattern is a Split of a tests/data/breadth/gen.py model, under every behavior, with and without invert, in three
chains (alone, after a whitespace Split, before a letter / digit Split). Random texts over a small alphabet are
compared by piece ends (toks_pieces, TOKS_ADDED_NONE) and ids. EMPTY's patterns can match the empty string: they must
load under Isolated and Removed and be refused under the three merging behaviors; LOOK's must load under all five.
Prints the counts; exit 1 on a mismatch or a load verdict other than those.
"""
import argparse
import itertools
import json
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "data", "breadth"))
sys.path.insert(0, os.path.join(HERE, "..", "parity"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
import gen as G  # noqa: E402
from run import Driver, DriverError  # noqa: E402

from tokenizers import Tokenizer  # noqa: E402

EMPTY = [r"a*", r"a?", r"(?=a)", r"(?!a)", r"\b", r"\B", r"^", r"$", r"a*|b", r"(?:ab)*", r"x*?", r"(?=(\d{3})+(?!\d))",
         r"\s*", r"(?i:a)*", r"[a-c]?+", r"\A", r"\z", r"\Z", r"a{0,2}", r"(?=[A-Z])", r"b|", r"|b", r"\b|,", r"(?=\n)|\s",
         r"a*+", r"(?!\s)(?=\p{L})", r"[^\s]*", r"\d*(?=\D)", r"(?=(?:a(?!b))*c)", r".*", r".?", r"\p{Hangul}*",
         r"\u4e2d?x*", r"(?=\x41)"]
LOOK = [r"x(?=a++b)", r"a(?=b(?!c))", r"a(?=(?:b(?!c))+x)", r"\d{1,3}(?=(?:\d{3})*(?!\d))", r"a(?!b(?=c))", r"a(?!(?!b))",
        r"(?=(?!b)[a-c])\p{L}", r"[a-c]++(?!\d)", r"(?=a*+b)a", r"a(?=(?:(?!b)a|c)x)", r"\x41(?=\x{42}|\u4e2d)",
        r"[\p{Hangul}\p{Han}]+(?=\P{Latin}(?!\p{Latin}))", r"\p{Latin}(?=\s*+\d)"]
ALPHA = ["a", "b", "c", "x", "A", "B", " ", "  ", "\n", ",", "1", "12", "123", "1234", "\u4e2d", "\ud55c", "\u00e9",
         "e\u0301", "ab", "aab", ".", "\t", "\r\n", "Z", "\U0001f600"]
BEHAVIORS = ["Isolated", "Removed", "MergedWithPrevious", "MergedWithNext", "Contiguous"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    path = os.path.join(tempfile.mkdtemp(), "tokenizer.json")
    texts = bad = refused = wrong = files = 0
    for pat, beh, inv, chain in itertools.product(EMPTY + LOOK, BEHAVIORS, (False, True), (0, 1, 2)):
        steps = [G.split(pat, beh, inv)]
        steps = [G.split(r"\s+")] + steps if chain == 1 else steps + [G.split(r"\p{L}+|\d")] if chain == 2 else steps
        j = G.tokenizer(G.bpe_model(), [], {"type": "Sequence", "pretokenizers": steps + [G.bytelevel()]})
        with open(path, "w", encoding="utf-8") as f:
            json.dump(j, f)
        tok = Tokenizer.from_file(path)
        loads = pat in LOOK or beh in ("Isolated", "Removed")
        d = Driver([a.driver])
        try:
            d.load(path)
        except DriverError:
            refused += 1
            wrong += loads
            continue
        wrong += not loads
        files += 1
        for _ in range(a.n):
            t = "".join(rng.choice(ALPHA) for _ in range(rng.randint(0, 16)))
            want_p = [len(t[:e].encode("utf-8")) for _piece, (_s, e) in tok.pre_tokenizer.pre_tokenize_str(t)]
            want_i = tok.encode(t, add_special_tokens=False).ids
            st, got_p = d.pieces(t.encode("utf-8"), 2)
            st2, got_i = d.encode(t.encode("utf-8"), 2 | 4)
            texts += 1
            if st != 0 or got_p != want_p or st2 != 0 or got_i != want_i:
                bad += 1
                if bad <= 5:
                    print(f"  MISMATCH {pat!r} {beh} invert={inv} chain {chain} {t!r}\n    hf {want_p}\n    toks {got_p}")
        d.close()
    print(f"constructs: {len(EMPTY)} empty-matching + {len(LOOK)} lookahead patterns, {files} files loaded, {refused} refused "
          f"(an empty match under a merging behavior), {wrong} wrong load verdicts, {texts} texts x pieces + ids, "
          f"{bad} mismatches")
    return 1 if bad or wrong else 0


if __name__ == "__main__":
    sys.exit(main())
