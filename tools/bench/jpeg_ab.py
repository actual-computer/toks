#!/usr/bin/env python3
"""Compare two toks image builds on the same in-memory JPEGs, one thread.

Example: python3 tools/bench/jpeg_ab.py --base old.dylib --candidate new.dylib
  --config qwen25vl.json --images photo.jpg screenshot.jpg --out mac.json
Run with a fixed CPU affinity on Linux. All parity checks are outside the timer.
Use --fresh-processor to include context creation and release for every image.
"""
import argparse
import ctypes as C
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests/img"))
from parity import ToksImgGeo, ToksImgRaw, bind_lib


def digest(data):
    return hashlib.sha256(data).hexdigest()


def decode(lib, ctx, data):
    raw = ToksImgRaw()

    def call(check=False, ctx=ctx):
        rc = lib.toks_img_decode(ctx, data, len(data), C.byref(raw))
        if rc:
            raise ValueError(f"decode returned {rc}")
        try:
            if check:
                channels = {2: 1, 5: 3, 8: 4}[raw.mode]
                pixels = C.string_at(raw.pix, raw.w * raw.h * channels)
                return (raw.w, raw.h, raw.mode, raw.format), digest(pixels)
        finally:
            lib.toks_img_raw_free(C.byref(raw))
    return call


def encode(lib, ctx, data, kind, fill):
    fn = getattr(lib, "toks_img_encode_" + kind)
    n = fn(ctx, data, len(data), None, 0, None)
    if n <= 0:
        raise ValueError(f"size query returned {n}")
    size = n * {"rgb": 1, "bf16": 2, "f32": 4}[kind]
    memory = C.create_string_buffer(size + 63)
    address = (C.addressof(memory) + 63) & ~63
    C.memset(address, fill, size)

    def call(check=False, ctx=ctx):
        geo = ToksImgGeo() if check else None
        rc = fn(ctx, data, len(data), address, n, C.byref(geo) if check else None)
        if rc != n:
            raise ValueError(f"encode returned {rc}, expected {n}")
        if check:
            return bytes(geo), digest((C.c_ubyte * size).from_address(address))
        # Keep the owning allocation alive for as long as the closure is used.
        return memory
    return call


def load_processor(lib, config):
    ctx = C.c_void_p()
    rc = lib.toks_img_load(C.byref(ctx), config, None)
    if rc:
        raise ValueError(f"load returned {rc}")
    return ctx


def with_fresh_processor(lib, config, process):
    def call(check=False):
        ctx = load_processor(lib, config)
        try:
            return process(check, ctx)
        finally:
            lib.toks_img_unload(ctx)
    return call


def compare(calls, rounds):
    first, second = (f(True) for f in calls)
    if first != second:
        raise ValueError("output metadata or bytes differ")
    samples = [[], []]
    for r in range(rounds):
        for i in ((0, 1, 1, 0) if r % 2 == 0 else (1, 0, 0, 1)):
            t = time.perf_counter_ns()
            calls[i]()
            samples[i].append(time.perf_counter_ns() - t)
    a, b = (statistics.median(ns) for ns in samples)
    return dict(saving_percent=100 * (1 - b/a), output_sha256=first[1],
                base_ns=samples[0], candidate_ns=samples[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "candidate", "config", "out"):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument("--images", required=True, type=Path, nargs="+")
    ap.add_argument("--kinds", nargs="+", choices=("decode", "rgb", "bf16", "f32"), default=["decode", "f32"])
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--fresh-processor", action="store_true", help="time creation and release per image")
    args = ap.parse_args()
    if args.rounds < 1:
        ap.error("--rounds must be positive")
    results = []
    config = os.fsencode(args.config)
    receipt = dict(host=platform.platform(), machine=platform.machine(), load=os.getloadavg(),
                   fresh_processor=args.fresh_processor, command=sys.argv, config_sha256=digest(args.config.read_bytes()),
                   library_sha256=[digest(p.read_bytes()) for p in (args.base, args.candidate)], cases=results)
    with ExitStack() as stack:
        builds = []
        for path in (args.base, args.candidate):
            lib = bind_lib(str(path.resolve()))
            ctx = load_processor(lib, config)
            stack.callback(lib.toks_img_unload, ctx)
            builds.append((lib, ctx))
        for image in args.images:
            data = image.read_bytes()
            for kind in args.kinds:
                calls = [decode(lib, ctx, data) if kind == "decode" else encode(lib, ctx, data, kind, i * 255)
                         for i, (lib, ctx) in enumerate(builds)]
                if args.fresh_processor:
                    calls = [with_fresh_processor(lib, config, call) for (lib, _), call in zip(builds, calls)]
                case = compare(calls, args.rounds)
                case.update(image=str(image), image_sha256=digest(data), kind=kind)
                results.append(case)
                print(f"{image.name:28s} {kind:6s} {case['saving_percent']:+.2f}% latency saving", flush=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
