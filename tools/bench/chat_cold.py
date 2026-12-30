# /// script
# requires-python = ">=3.10"
# dependencies = ["transformers==5.18.0", "jinja2==3.1.6"]
# ///
"""tools/bench/chat_cold.py: cold start, the first time a server sees a template: compile it, render once.

    uv run tools/bench/chat_cold.py [build/chat/golden] [--bin build/<platform>/chat_run] [--case agent] [--n 50]

transformers: _compile_jinja_template (the function apply_chat_template calls, its lru cache cleared each time:
jinja's parse + compile to python + exec) then the first render of the compiled template with the case's variables
(transformers' own render path minus tokenizer bookkeeping). toks: chat_run --cold (toks_chat_compile, the first
toks_chat_render, toks_chat_free). Medians, microseconds."""
import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("golden", nargs="?", default="build/chat/golden")
    ap.add_argument("--bin", default="build/macos-arm64/chat_run")
    ap.add_argument("--case", default="agent")
    ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    from transformers.utils import chat_template_utils as ctu
    print(f"{'model':44s} {'tf compile':>11s} {'tf 1st':>9s} {'toks compile':>13s} {'toks 1st':>9s} {'x total':>8s}")
    for md in sorted(Path(a.golden).iterdir()):
        tmpl, inp = md / "template.jinja", md / f"{a.case}.in.json"
        if not tmpl.exists() or not inp.exists():
            continue
        src = tmpl.read_text()
        j = json.loads(inp.read_text())
        v = j.get("vars", j)
        comp, first = [], []
        for _ in range(a.n):
            ctu._compile_jinja_template.cache_clear()
            t0 = time.perf_counter()
            t = ctu._compile_jinja_template(src)
            t1 = time.perf_counter()
            try:
                t.render(**v)
            except Exception:                                   # noqa: BLE001: timing only
                pass
            t2 = time.perf_counter()
            comp.append((t1 - t0) * 1e6)
            first.append((t2 - t1) * 1e6)
        p = subprocess.run([a.bin, str(tmpl), str(inp), "--cold", str(a.n * 4)], capture_output=True, text=True)
        line = next(x for x in p.stderr.splitlines() if x.startswith("COLD"))
        tc = float(line.split("compile_us=")[1].split()[0])
        tr = float(line.split("first_render_us=")[1].split()[0])
        cm, fm = statistics.median(comp), statistics.median(first)
        print(f"{md.name:44s} {cm:11.0f} {fm:9.0f} {tc:13.1f} {tr:9.1f} {(cm + fm) / (tc + tr):8.0f}")


if __name__ == "__main__":
    main()
