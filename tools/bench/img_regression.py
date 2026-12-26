#!/usr/bin/env python3
"""Check for image performance regressions between two toks builds, one file at a time.

    python3 tools/bench/img_regression.py --base master/libtoks_img.so --candidate branch/libtoks_img.so \\
        --fixtures "$TOKS_FIXTURES" [--format png,gif] [--sets grid] --out timing.jsonl

By default, time decoding only. Every file of the pinned sets (tools/corpora/<set>.json, files under
<fixtures>/<set>/) is timed on two routes when the format has both:

    decode   toks_img_decode: bytes to the full decoded frame (freed outside the timer)
    stream   toks_img_encode_rgb(ctx, buf, len, NULL, 0, NULL): PNG and JPEG size query. Decodes rows
             where supported, otherwise the full frame. No resize or tensor write.

Each case runs mirrored blocks (A B B A or B A A B, at random) on the same bytes in one process; a call that is too
short to time well is looped so one sample takes at least --min-sample-us. A case over +--recheck percent is timed
again with --confirm-rounds blocks and the second result stands. Files still over the gate are then timed again in
--recheck-processes fresh processes, the first with the candidate loaded first, and only a file slower in every one
of them counts. Where a library lands in memory moves its speed by a few percent: identical libraries measured up
to 6% apart on Zen 5 when always loaded in the same order. Outputs of the two builds are compared outside the
timer (Pillow exactness is tools/bench/decode_check.py's job). A file both builds refuse with the same code is a
pass (the damaged-file cases); anything else that differs is an exception.

Exit status: 0 when nothing differs and no single file is slower than --gate percent on any route, 1 otherwise. A
file counts as slower when its median change is over the gate and the candidate was slower in at least 80% of its
blocks (two identical builds land near 50%, so noise on tiny files does not fail a run). The slow files are printed
worst first. There is no averaging in the verdict: one slow file fails the run.

--tokenize adds full FP32 and BF16 tokenization for each preprocessing configuration in the images set.
"""
import argparse
from contextlib import ExitStack
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
from statistics import median
import sys
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests/img"))
sys.path.insert(0, str(REPO / "tools/corpora"))
from image_corpus import MANIFEST, SETS, manifest_path, verify
from parity import ToksImgGeo, ToksImgRaw, bind_lib
from vit_checkpoint import vit_checkpoint

FORMATS = ("png", "jpeg", "gif", "webp")
STREAMED = ("png", "jpeg")
CONSISTENT = 0.8                                # a slow file must be slower in this share of its blocks
NOCODEC = -4                                    # TOKS_IMG_E_NOCODEC: libwebp not loadable
STREAM_CONFIG = REPO / "tests/img/fixtures/qwen25vl.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sniff(data):
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def webp_from_pillow():
    """toks loads libwebp at run time. With none installed, re-run this script with Pillow's bundled copy on the
    loader path (macOS wheels ship it as libwebp.7.dylib, the name toks looks for), so WebP is tested, not skipped."""
    if sys.platform != "darwin" or os.environ.get("TOKS_WEBP_FROM_PILLOW"):
        return
    for d in ("/opt/homebrew/lib", "/usr/local/lib"):
        if (Path(d) / "libwebp.7.dylib").exists():
            return
    import PIL
    libs = Path(PIL.__file__).parent / ".dylibs"
    if (libs / "libwebp.7.dylib").exists():
        print(f"WebP: no libwebp installed; using Pillow's ({libs})", file=sys.stderr)
        env = dict(os.environ, TOKS_WEBP_FROM_PILLOW="1",
                   DYLD_LIBRARY_PATH=os.pathsep.join(filter(None, [str(libs), os.environ.get("DYLD_LIBRARY_PATH")])))
        os.execve(sys.executable, [sys.executable, *sys.argv], env)


def raw_call(lib, ctx, data):
    raw = ToksImgRaw()

    def call(check=False):
        rc = lib.toks_img_decode(ctx, data, len(data), C.byref(raw))
        if rc:
            return rc
        try:
            if check:
                channels = {1: 1, 2: 1, 3: 1, 4: 2, 5: 3, 6: 4, 7: 2, 8: 4}[raw.mode]
                pixels = (C.c_uint8 * (raw.w * raw.h * channels)).from_address(C.addressof(raw.pix.contents))
                return [raw.w, raw.h, raw.mode, raw.format, raw.has_trns, raw.trns_v, raw.pcore,
                        sha(bytes(raw.pal)) if raw.mode == 3 else None, sha(pixels)]
            return 0
        finally:
            lib.toks_img_raw_free(C.byref(raw))
    return call


def stream_call(lib, ctx, data):
    def call(check=False):
        n = lib.toks_img_encode_rgb(ctx, data, len(data), None, 0, None)
        if n <= 0:
            return n if n else -1
        return [n] if check else 0
    return call


def prepare(libs, contexts, data, kind, *, owner=None, capacities=None):
    """Calls for one case on both builds: kind decode, stream, f32 or bf16 (tokenization, --tokenize)."""
    if kind == "decode":
        return [raw_call(lib, ctx, data) for lib, ctx in zip(libs, contexts)], None
    if kind == "stream":
        return [stream_call(lib, ctx, data) for lib, ctx in zip(libs, contexts)], None
    funcs = [getattr(lib, "toks_img_encode_" + kind) for lib in libs]
    caps = capacities if capacities is not None else [f(c, data, len(data), None, 0, None) for f, c in zip(funcs, contexts)]
    if min(caps) <= 0 or caps[0] != caps[1]:
        return None, {"status": "size-error", "base_candidate": caps}
    count = caps[0]
    size = count * (4 if kind == "f32" else 2)
    if owner is None:
        owner = C.create_string_buffer(size + 63)
    elif C.sizeof(owner) < size + 63:
        raise ValueError("tensor workspace is too small")
    address = (C.addressof(owner) + 63) & ~63
    pixels = (C.c_uint8 * size).from_buffer(owner, address - C.addressof(owner))

    def make_call(fn, ctx, poison):
        def call(check=False):
            if check:
                C.memset(address, poison, size)
            geo = ToksImgGeo() if check else None
            rc = fn(ctx, data, len(data), address, count, C.byref(geo) if check else None)
            if rc != count:
                return rc
            return [sha(bytes(geo)), sha(pixels)] if check else 0
        return call

    return [make_call(f, c, poison) for f, c, poison in zip(funcs, contexts, (0xA5, 0x3C))], None


def loops_for(call, min_ns):
    """How many back-to-back calls make one sample of at least min_ns (1 for anything but tiny images)."""
    start = time.perf_counter_ns()
    call()
    one = max(time.perf_counter_ns() - start, 1)
    return max(1, math.ceil(min_ns / one))


def compare(calls, rounds, seed, min_ns=0):
    outputs = [call(True) for call in calls]
    if NOCODEC in outputs:
        return {"status": "no-codec", "base_candidate": outputs}
    if all(isinstance(v, int) for v in outputs):
        status = "refused" if outputs[0] == outputs[1] else "refusal-mismatch"
        return {"status": status, "base_candidate": outputs}
    if any(isinstance(value, int) for value in outputs):
        return {"status": "call-error", "base_candidate": outputs}
    if outputs[0] != outputs[1]:
        return {"status": "output-mismatch", "base_candidate": outputs}
    loops = max(loops_for(c, min_ns) for c in calls) if min_ns else 1
    rng = random.Random(seed)
    times = []
    changes = []
    for _ in range(rounds):
        samples = [[], []]
        for i in ((0, 1, 1, 0) if rng.randrange(2) else (1, 0, 0, 1)):
            call = calls[i]
            start = time.perf_counter_ns()
            for _ in range(loops):
                code = call()
            elapsed = (time.perf_counter_ns() - start) / loops
            if code:
                return {"status": "timed-call-error", "build": ["base", "candidate"][i], "code": code}
            samples[i].append(elapsed)
        a, b = map(median, samples)
        times.append([a, b])
        changes.append(100 * (b / a - 1))
    return {"status": "ok", "change_percent": median(changes), "slower_rounds": sum(c > 0 for c in changes) / rounds,
            "loops": loops,
            "base_ns": median(t[0] for t in times), "paired_ns": times, "output": outputs[0]}


def load_ctx(lib, path, model=None):
    ctx = C.c_void_p()
    if model == "vit":
        with vit_checkpoint(path.read_bytes()) as directory:
            rc = lib.toks_img_load(C.byref(ctx), os.fsencode(directory), None)
    else:
        rc = lib.toks_img_load(C.byref(ctx), os.fsencode(path), None)
    if rc:
        raise RuntimeError(f"{path} returned {rc} at load")
    return ctx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for arg in ("base", "candidate", "out"):
        ap.add_argument("--" + arg, type=Path, required=True)
    ap.add_argument("--fixtures", type=Path, default=os.environ.get("TOKS_FIXTURES"),
                    help="directory holding one folder per set (default $TOKS_FIXTURES)")
    ap.add_argument("--sets", default=",".join(SETS), help=f"comma list (default {','.join(SETS)})")
    ap.add_argument("--format", default="all", help="all, or a comma list of " + ", ".join(FORMATS))
    ap.add_argument("--route", default="decode,stream", help="decode, stream or both (default both)")
    ap.add_argument("--groups", default="", help="only these manifest groups (comma list)")
    ap.add_argument("--only", type=Path, help="only the image paths listed in this file, one per line")
    ap.add_argument("--tokenize", action="store_true", help="also time FP32 and BF16 tokenization per model")
    ap.add_argument("--rounds", type=int, default=9, help="mirrored four-call blocks per case (default 9)")
    ap.add_argument("--confirm-rounds", type=int, default=24, help="blocks when a case is rechecked (0: never)")
    ap.add_argument("--recheck", type=float, default=1.0, help="recheck cases slower than this percent (default 1)")
    ap.add_argument("--gate", type=float, default=2.0, help="fail if any file is slower than this percent (default 2)")
    ap.add_argument("--recheck-processes", type=int, default=2,
                    help="re-time slow files in this many fresh processes; slow in all of them fails (default 2)")
    ap.add_argument("--candidate-first", action="store_true", help="load the candidate library before the base")
    ap.add_argument("--min-sample-us", type=float, default=200.0, help="loop tiny calls up to this (default 200)")
    ap.add_argument("--stream-config", type=Path, default=STREAM_CONFIG,
                    help="config for the stream route; a large target keeps JPEG at full scale (default Qwen2.5-VL)")
    args = ap.parse_args()
    if args.fixtures is None:
        ap.error("give --fixtures or set TOKS_FIXTURES")
    formats = FORMATS if args.format == "all" else tuple(args.format.split(","))
    routes = tuple(args.route.split(","))
    if not set(formats) <= set(FORMATS) or not set(routes) <= {"decode", "stream"} or args.rounds < 1:
        ap.error("bad --format, --route or --rounds")
    groups = set(filter(None, args.groups.split(",")))
    only = set(args.only.read_text().split()) if args.only else None
    if "webp" in formats:
        webp_from_pillow()

    cases_in = []
    set_ids = {}
    for name in args.sets.split(","):
        root, man = args.fixtures / name, manifest_path(name)
        verify(root, man)
        data = json.loads(man.read_bytes())
        set_ids[name] = sha(man.read_bytes())
        for e in data["images"]:
            if (not groups or e["group"] in groups) and (only is None or e["path"] in only):
                cases_in.append((name, root, e))
    paths = [args.base.resolve(), args.candidate.resolve()]
    # Order matters: the second library and the second decoder context land at fixed offsets from the first, and on
    # Zen 5 identical JPEG decodes ran a few percent slower there. The fresh-process rechecks load in both orders.
    order = (1, 0) if args.candidate_first else (0, 1)
    # Each process times fresh copies: Linux keeps a file's pages at the same physical addresses from run to run, and
    # on Zen 5 that alone made one of two byte-identical libraries 2-5% slower on some JPEGs in every process.
    import shutil
    import tempfile
    fresh = Path(tempfile.mkdtemp(prefix="img_regression_"))
    copies = [fresh / f"{tag}{p.suffix}" for tag, p in zip(("base", "candidate"), paths)]
    for i in order:
        shutil.copyfile(paths[i], copies[i])
    loaded = {i: bind_lib(str(copies[i])) for i in order}
    libs = [loaded[0], loaded[1]]
    header = dict(record="run", tool="img_regression", candidate_first=args.candidate_first, sets=set_ids, formats=formats,
                  routes=routes, tokenize=args.tokenize,
                  rounds=args.rounds, confirm_rounds=args.confirm_rounds, recheck=args.recheck, gate=args.gate,
                  min_sample_us=args.min_sample_us, host=platform.platform(), tier=os.environ.get("TOKS_IMG_TIER", "auto"),
                  affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                  libraries=[{"file": str(p), "sha256": sha(p.read_bytes())} for p in paths])
    results = []
    with ExitStack() as stack:
        def pair(path, model=None):
            made = {i: load_ctx(libs[i], path, model) for i in order}   # contexts too: their tables' addresses matter
            ctxs = [made[0], made[1]]
            for lib, ctx in zip(libs, ctxs):
                stack.callback(lib.toks_img_unload, ctx)
            return ctxs
        stream_ctxs = pair(args.stream_config)
        models = {}
        if args.tokenize:
            corpus = json.loads(MANIFEST.read_bytes())
            for m in corpus["models"]:
                path = args.fixtures / MANIFEST.stem / m["path"]
                models[path.stem] = pair(path, path.stem)
        with args.out.open("x", buffering=1) as output:
            print(json.dumps(header), file=output)
            for name, root, image in cases_in:
                data = (root / image["path"]).read_bytes()
                fmt = sniff(data)
                if fmt not in formats:
                    continue
                tasks = [(None, r) for r in routes if r == "decode" or fmt in STREAMED]
                tasks += [(m, k) for m in models for k in ("f32", "bf16")]
                for model, kind in tasks:
                    ctxs = models[model] if model else stream_ctxs
                    calls, result = prepare(libs, ctxs, data, kind)
                    if calls is not None:
                        seed = image["path"] + str(model) + kind
                        result = compare(calls, args.rounds, seed, args.min_sample_us * 1e3)
                        if args.confirm_rounds and result.get("change_percent", 0) > args.recheck:
                            first = result
                            result = compare(calls, args.confirm_rounds, seed + "/repeat", args.min_sample_us * 1e3)
                            result["first_pass"] = {k: first[k] for k in ("change_percent", "paired_ns") if k in first}
                    row = dict(record="case", set=name, group=image["group"], image=image["path"], format=fmt,
                               model=model, kind=kind, **result)
                    results.append(row)
                    print(json.dumps(row), file=output)
            summary = summarize(results, args.gate)
            if summary["slow"] and args.recheck_processes > 0:
                try:
                    summary["slow"] = recheck(summary["slow"], results, args, output)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    print(f"FAIL: invalid recheck: {exc}")
                    return 2  # Leave the parent receipt incomplete, never report a pass.
            for rec in summary["groups"]:
                print(json.dumps(dict(record="group", **rec)), file=output)
            print(json.dumps(dict(record="complete", cases=len(results), exceptions=len(summary["exceptions"]),
                                  slower_than_gate=len(summary["slow"]))), file=output)
    report(summary, args.gate)
    return int(bool(summary["exceptions"] or summary["slow"]))


def case_key(row):
    return row["set"], row["image"], row["kind"], row["model"]


def is_slow(row, gate):
    return row["status"] == "ok" and row["change_percent"] > gate and row["slower_rounds"] >= CONSISTENT


def read_recheck(path, code, expected, gate):
    # A completed child exits 1 for a slowdown too, so the exit code alone is not a verdict.
    if code not in (0, 1):
        raise ValueError(f"{path.name}: process exited with {code}")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or rows[0]["record"] != "run" or rows[-1]["record"] != "complete":
        raise ValueError(f"{path.name}: incomplete receipt")
    end = rows[-1]
    cases = [r for r in rows if r["record"] == "case"]
    if end["exceptions"] or any(r["status"] not in ("ok", "refused") for r in cases):
        raise ValueError(f"{path.name}: recheck reported exceptions")
    if (end["cases"] != len(cases) or len(cases) != len(expected)
            or {case_key(r): r["status"] for r in cases} != expected):
        raise ValueError(f"{path.name}: missing, duplicate or changed cases")
    slow = {case_key(r) for r in cases if is_slow(r, gate)}
    if end["slower_than_gate"] != len(slow) or code != int(bool(slow)):
        raise ValueError(f"{path.name}: inconsistent verdict (exit {code})")
    return cases, slow


def recheck(slow, results, args, output):
    """Time the slow files again in fresh processes: two copies of one library can differ by a few percent in one
    process (where their code lands in memory), but that changes from process to process; a real slowdown does not."""
    import subprocess
    import tempfile
    keep = {case_key(r) for r in slow}
    # --only selects paths, so each child also times the other sets, routes and models for those paths.
    paths = {r["image"] for r in slow}
    expected = {case_key(r): r["status"] for r in results if r["image"] in paths}
    with tempfile.TemporaryDirectory() as tmp:
        only = Path(tmp) / "only.txt"
        only.write_text("\n".join(sorted(paths)) + "\n")
        for i in range(args.recheck_processes):
            out = Path(tmp) / f"recheck{i}.jsonl"
            cmd = [sys.executable, __file__, "--base", str(args.base), "--candidate", str(args.candidate),
                   "--fixtures", str(args.fixtures), "--sets", args.sets, "--format", args.format, "--route", args.route,
                   "--groups", args.groups, "--only", str(only), "--out", str(out),
                   "--recheck-processes", "0", "--gate", str(args.gate),
                   "--rounds", str(args.rounds), "--confirm-rounds", str(args.confirm_rounds),
                   "--recheck", str(args.recheck), "--min-sample-us", str(args.min_sample_us),
                   "--stream-config", str(args.stream_config)] + (["--tokenize"] if args.tokenize else []) \
                + (["--candidate-first"] if i % 2 == 0 else [])
            child = subprocess.run(cmd, stdout=subprocess.DEVNULL, check=False)
            rows, again = read_recheck(out, child.returncode, expected, args.gate)
            for r in rows:
                print(json.dumps(dict(r, record="recheck", process=i + 1)), file=output)
            keep &= again
    return [r for r in slow if case_key(r) in keep]


def summarize(results, gate):
    groups = {}
    for r in results:
        g = groups.setdefault((r["set"], r["group"], r["kind"]), [])
        g.append(r)
    out = []
    for (name, group, kind), rows in sorted(groups.items()):
        timed = [r for r in rows if r["status"] == "ok"]
        worst = max(timed, key=lambda r: r["change_percent"], default=None)
        base = sum(r["base_ns"] for r in timed)
        cand = sum(r["base_ns"] * (1 + r["change_percent"] / 100) for r in timed)
        out.append(dict(set=name, group=group, kind=kind, files=len(rows), timed=len(timed),
                        refused=sum(r["status"] == "refused" for r in rows),
                        exceptions=sum(r["status"] not in ("ok", "refused") for r in rows),
                        total_change_percent=100 * (cand / base - 1) if base else None,
                        median_percent=median(r["change_percent"] for r in timed) if timed else None,
                        worst_percent=worst["change_percent"] if worst else None,
                        worst_image=worst["image"] if worst else None))
    slow = sorted((r for r in results if is_slow(r, gate)),
                  key=lambda r: -r["change_percent"])
    exceptions = [r for r in results if r["status"] not in ("ok", "refused")]
    return dict(groups=out, slow=slow, exceptions=exceptions)


def report(summary, gate):
    print(f"{'set / group':40s} {'route':6s} {'files':>5s} {'refused':>7s} {'total':>7s} {'median':>7s} {'worst':>7s}"
          "  worst file")
    for g in summary["groups"]:
        pct = lambda v: f"{v:+6.1f}%" if v is not None else "      -"
        print(f"{g['set'] + ' / ' + g['group']:40s} {g['kind']:6s} {g['files']:5d} {g['refused']:7d} "
              f"{pct(g['total_change_percent'])} "
              f"{pct(g['median_percent'])} {pct(g['worst_percent'])}  {g['worst_image'] or ''}")
    if any(r["status"] == "no-codec" for r in summary["exceptions"]):
        print("libwebp could not be loaded, so WebP was not tested: install it (libwebp.so.7 / libwebp.7.dylib) "
              "or leave webp out of --format")
    for r in summary["exceptions"]:
        print(f"EXCEPTION {r['status']}: {r['image']} {r['kind']} {r.get('base_candidate', r.get('code'))}")
    for r in summary["slow"]:
        print(f"SLOWER {r['change_percent']:+.1f}% ({r['slower_rounds']:.0%} of blocks) {r['set']}/{r['image']} {r['kind']}"
              f"{' ' + r['model'] if r['model'] else ''} (base {r['base_ns'] / 1e6:.3f} ms)")
    verdict = "FAIL" if summary["exceptions"] or summary["slow"] else "pass"
    print(f"{verdict}: {len(summary['exceptions'])} exceptions, {len(summary['slow'])} cases slower than {gate:g}%")


if __name__ == "__main__":
    sys.exit(main())
