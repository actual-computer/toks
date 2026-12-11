#!/usr/bin/env python3
"""Compare two toks image libraries on a complete format from the frozen corpus."""
import argparse
from contextlib import ExitStack
import ctypes as C
import hashlib
import json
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
from image_corpus import MANIFEST, verify
from parity import ToksImgGeo, ToksImgRaw, bind_lib


def sha(data):
    return hashlib.sha256(data).hexdigest()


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


def prepare(libs, contexts, data, kind, *, owner=None, capacities=None):
    if kind == "decode":
        return [raw_call(lib, ctx, data) for lib, ctx in zip(libs, contexts)], None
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


def compare(calls, rounds, seed):
    outputs = [call(True) for call in calls]
    if any(isinstance(value, int) for value in outputs):
        return {"status": "call-error", "base_candidate": outputs}
    if outputs[0] != outputs[1]:
        return {"status": "output-mismatch", "base_candidate": outputs}
    rng = random.Random(seed)
    times = []
    changes = []
    for _ in range(rounds):
        samples = [[], []]
        for i in ((0, 1, 1, 0) if rng.randrange(2) else (1, 0, 0, 1)):
            start = time.perf_counter_ns()
            code = calls[i]()
            elapsed = time.perf_counter_ns() - start
            if code:
                return {"status": "timed-call-error", "build": ["base", "candidate"][i], "code": code}
            samples[i].append(elapsed)
        a, b = map(median, samples)
        times.append([a, b])
        changes.append(100 * (b / a - 1))
    return {"status": "ok", "change_percent": median(changes), "paired_ns": times, "output": outputs[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "candidate", "corpus", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--format", choices=("jpeg", "png", "all"), default="all")
    parser.add_argument("--rounds", type=int, default=9, help="mirrored four-call blocks per case (default 9)")
    parser.add_argument("--confirm-rounds", type=int, default=24,
                        help="blocks on repeat for cases above +1.5%% (0 disables repeats)")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.confirm_rounds and args.confirm_rounds < args.rounds:
        parser.error("--confirm-rounds must be zero or at least --rounds")
    verify(args.corpus)
    manifest = json.loads(MANIFEST.read_bytes())
    images = [e for e in manifest["images"] if args.format == "all" or e["path"].split("/")[0] == args.format]
    paths = [args.base.resolve(), args.candidate.resolve()]
    libs = [bind_lib(str(p)) for p in paths]
    expected = len(images) * (1 + 2 * len(manifest["models"]))
    header = dict(record="run", corpus=manifest["version"], manifest_sha256=sha(MANIFEST.read_bytes()),
                  format=args.format, expected=expected, rounds=args.rounds, confirm_rounds=args.confirm_rounds,
                  host=platform.platform(),
                  affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                  libraries=[{"file": p.name, "sha256": sha(p.read_bytes())} for p in paths])
    failed = slower = count = 0
    groups = {}
    with ExitStack() as stack:
        ctxs = {}
        for model in manifest["models"]:
            key = Path(model["path"]).stem
            pair = []
            for lib in libs:
                ctx = C.c_void_p()
                rc = lib.toks_img_load(C.byref(ctx), os.fsencode(args.corpus / model["path"]), None)
                if rc:
                    raise RuntimeError(f"{key} returned {rc} at load")
                pair.append(ctx)
                stack.callback(lib.toks_img_unload, ctx)
            ctxs[key] = pair
        tasks = [(None, "decode"), *((m, k) for m in ctxs for k in ("f32", "bf16"))]
        with args.out.open("x", buffering=1) as output:
            print(json.dumps(header), file=output)
            for image in images:
                data = (args.corpus / image["path"]).read_bytes()
                if sha(data) != image["sha256"]:
                    raise ValueError(f"{image['path']} changed during the run")
                for model, kind in tasks:
                    calls, result = prepare(libs, ctxs[model or next(iter(ctxs))], data, kind)
                    if calls is not None:
                        seed = image["path"] + str(model) + kind
                        result = compare(calls, args.rounds, seed)
                        if args.confirm_rounds and result.get("change_percent", 0) > 1.5:
                            first = result
                            result = compare(calls, args.confirm_rounds, seed + "/repeat")
                            result["first_pass"] = first
                    count += 1
                    failed += result["status"] != "ok"
                    slower += result.get("change_percent", 0) > 2
                    group = groups.setdefault((image["group"], kind), {"timed": [], "exceptions": 0})
                    if result["status"] == "ok":
                        group["timed"].append(result["change_percent"])
                    else:
                        group["exceptions"] += 1
                    print(json.dumps(dict(record="case", image=image["path"], model=model, kind=kind, **result)), file=output)
            for (group, kind), stats in sorted(groups.items()):
                changes = stats["timed"]
                print(json.dumps(dict(record="group", group=group, kind=kind, timed=len(changes),
                                      exceptions=stats["exceptions"], slower_over_2_percent=sum(d > 2 for d in changes),
                                      median_percent=median(changes) if changes else None,
                                      worst_percent=max(changes) if changes else None)), file=output)
            print(json.dumps(dict(record="complete", expected=expected, cases=count, exceptions=failed,
                                  slower_over_2_percent=slower)), file=output)
    print(f"{count}/{expected} cases, {failed} exceptions, {slower} slower by more than 2%")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
