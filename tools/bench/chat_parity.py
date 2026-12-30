"""tools/bench/chat_parity.py: libtoks_chat's render against the golden renders of tools/bench/chat_ref.py.

    python3 tools/bench/chat_parity.py [build/chat/golden] [--bin build/chat/bin/chat_run] [-v]

For every <golden>/<model>/<case>.in.json: chat_run <model>/template.jinja <case>.in.json, byte-compared with
<case>.txt (a case transformers refused, <case>.err, must be refused too). Prints one line per case and a tally;
exit 1 on any difference."""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("golden", nargs="?", default="build/chat/golden")
    ap.add_argument("--bin", default="build/chat/bin/chat_run")
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--bench", type=float, default=0, help="also time each ok case (secs per case) beside the "
                    "reference's render_us from build/chat/ref.jsonl")
    ap.add_argument("--ref", default="build/chat/ref.jsonl")
    a = ap.parse_args()
    tally = {"ok": 0, "diff": 0, "err": 0, "unsup": 0}
    refs = {}
    if a.bench and Path(a.ref).exists():
        import json
        for line in open(a.ref):
            if line.startswith("REF "):
                d = json.loads(line[4:])
                refs[(d["model"], d["case"])] = d
    for md in sorted(Path(a.golden).iterdir()):
        tmpl = md / "template.jinja"
        if not tmpl.exists():
            continue
        for inp in sorted(md.glob("*.in.json")):
            case = inp.name[:-len(".in.json")]
            p = subprocess.run([a.bin, str(tmpl), str(inp)], capture_output=True)
            ref_err = (md / f"{case}.err").exists()
            name = f"{md.name}/{case}"
            if p.returncode != 0:
                msg = p.stderr.decode(errors="replace").strip()
                kind = "unsup" if "unsupported template feature" in msg else "err"
                if ref_err:
                    tally["ok"] += 1
                    print(f"ok    {name} (both refuse)")
                else:
                    tally[kind] += 1
                    print(f"{kind:5s} {name}: {msg}")
                continue
            if ref_err:
                tally["diff"] += 1
                print(f"diff  {name}: transformers raised, toks rendered")
                continue
            got, want = p.stdout, (md / f"{case}.txt").read_bytes()
            if got == want:
                tally["ok"] += 1
                if a.bench:
                    b = subprocess.run([a.bin, str(tmpl), str(inp), "--bench", str(a.bench)], capture_output=True)
                    us = float(b.stderr.decode().split("us=")[1].split()[0])
                    ref = refs.get((md.name, case), {})
                    rr = ref.get("render_us")
                    print(f"ok    {name:52s} toks {us:8.2f} us   transformers render {rr or float('nan'):8.1f} us   "
                          f"x{(rr / us) if rr else float('nan'):6.1f}   ({len(got)} B)")
                elif a.v:
                    print(f"ok    {name}")
                continue
            i = next((k for k in range(min(len(got), len(want))) if got[k] != want[k]), min(len(got), len(want)))
            tally["diff"] += 1
            print(f"diff  {name}: first difference at byte {i} (toks {len(got)} B, ref {len(want)} B)\n"
                  f"        toks: {got[max(0, i - 40):i + 40]!r}\n        ref:  {want[max(0, i - 40):i + 40]!r}")
    print(" ".join(f"{k}={v}" for k, v in tally.items()))
    sys.exit(0 if tally["diff"] == tally["err"] == tally["unsup"] == 0 else 1)


if __name__ == "__main__":
    main()
