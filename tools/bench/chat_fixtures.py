#!/usr/bin/env python3
"""tools/bench/chat_fixtures.py: tests/data/chat/suite.txt, the cases tests/chat/test_chat.c replays on every
platform without python or a model download: the jinja semantics suite (tools/bench/chat_jinja.py's cases, each a
template written for the suite with jinja2 3.1.6's render as the reference) and native-format requests (written by
tools/bench/chat_native.py --fixtures, the model repos' own encoders as the reference). The expected renders and ids
are kept as sha256, so no third-party text is committed.

    python3 tools/bench/chat_fixtures.py --jinja build/chat/jinja --native build/chat/native_fixtures.txt \\
        --bin build/<platform>/chat_run [--out tests/data/chat/suite.txt]

Records (lengths in bytes; each body is followed by one newline):
  V <index> <length>                                  the template variables of the J records that name it
  J <name> ok|refuse|unsup <text sha256 or -> <vars index> <now> <template length>    then the template
  N <fmt> ok|refuse <text sha256> <ids sha256> <id count> <request length>           then the request
ok: renders to that text. refuse: the reference raised, so toks must return an error (any). unsup: jinja2 rendered
it but toks refuses the feature as TOKS_E_UNSUPPORTED today; the test holds it there (a change is a decision)."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jinja", default="build/chat/jinja")
    ap.add_argument("--native", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--out", default="tests/data/chat/suite.txt")
    a = ap.parse_args()
    out = bytearray(b"# tests/data/chat/suite.txt: written by tools/bench/chat_fixtures.py (its docstring has the format)\n")
    vars_ix = {}
    recs = bytearray()
    tally = {"ok": 0, "refuse": 0, "unsup": 0}
    for d in sorted(p for p in Path(a.jinja).iterdir() if p.is_dir()):
        tmpl, inp = d / "template.jinja", d / "t.in.json"
        if not tmpl.exists() or not inp.exists():
            continue
        doc = json.loads(inp.read_bytes())
        v = json.dumps(doc["vars"], ensure_ascii=False).encode()
        if v not in vars_ix:
            vars_ix[v] = len(vars_ix)
            out += f"V {vars_ix[v]} {len(v)}\n".encode() + v + b"\n"
        if (d / "t.err").exists():
            kind, h = "refuse", "-"
        else:
            want = (d / "t.txt").read_bytes()
            p = subprocess.run([a.bin, str(tmpl), str(inp)], capture_output=True)
            if p.returncode != 0 and b"unsupported" in p.stderr:
                kind, h = "unsup", "-"
            elif p.returncode == 0 and p.stdout == want:
                kind, h = "ok", hashlib.sha256(want).hexdigest()
            else:
                sys.exit(f"{d.name}: toks disagrees with the reference; fix that before writing fixtures")
        t = tmpl.read_bytes()
        recs += f"J {d.name} {kind} {h} {vars_ix[v]} {int(doc.get('now') or 0)} {len(t)}\n".encode() + t + b"\n"
        tally[kind] += 1
    out += recs
    nat = Path(a.native).read_bytes()
    out += nat
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_bytes(bytes(out))
    n_native = sum(1 for line in nat.split(b"\n") if line.startswith(b"N "))
    print(f"{a.out}: jinja " + " ".join(f"{k}={v}" for k, v in tally.items()) +
          f", native {n_native}, {len(out)} bytes")


if __name__ == "__main__":
    main()
