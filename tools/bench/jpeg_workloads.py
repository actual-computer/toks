#!/usr/bin/env python3
"""Measure JPEG decode or tokenization on repeated images, shuffled streams and after cache pressure."""
import argparse
from contextlib import ExitStack
import ctypes as C
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
import time

import numpy as np

from image_corpus_ab import MANIFEST, bind_lib, prepare, sha
from image_corpus import verify_stream


WORKLOADS = ("repeated", "shuffled", "cache-pressure")


def timed(call):
    start = time.perf_counter_ns()
    code = call()
    elapsed = time.perf_counter_ns() - start
    if code:
        raise RuntimeError(f"timed image call returned {code}")
    return elapsed


def mirror(rng):
    first = rng.randrange(2)
    return (first, 1 - first, 1 - first, first)


def make_cases(libs, contexts, images, kind):
    caps = {}
    workspace = None
    if kind != "decode":
        for name, blob in images.items():
            caps[name] = [getattr(lib, "toks_img_encode_" + kind)(ctx, blob, len(blob), None, 0, None)
                          for lib, ctx in zip(libs, contexts)]
        largest = max((pair[0] for pair in caps.values() if pair[0] == pair[1] and pair[0] > 0), default=0)
        workspace = C.create_string_buffer(largest * (4 if kind == "f32" else 2) + 63)

    comparable, checks = {}, {}
    for name, blob in images.items():
        calls, error = prepare(libs, contexts, blob, kind, owner=workspace, capacities=caps.get(name))
        if error is not None:
            checks[name] = error
            continue
        outputs = [call(True) for call in calls]
        if any(isinstance(out, int) for out in outputs) or outputs[0] != outputs[1]:
            checks[name] = {"status": "output-error", "base_candidate": outputs}
        else:
            comparable[name] = calls
            checks[name] = {"status": "ok", "output": outputs[0]}
    return comparable, checks


def measurements(cases, workload, rounds, seed, pressure):
    rng = random.Random(seed)
    names = sorted(cases)
    pairs = {name: [] for name in names}
    if workload == "shuffled":
        # The same permutation in each pass gives each decoder the same preceding
        # images. Reverse build order within the block to balance first/last effects.
        for _ in range(rounds):
            rng.shuffle(names)
            times = {name: [[], []] for name in names}
            for build in mirror(rng):
                for name in names:
                    times[name][build].append(timed(cases[name][build]))
            for name in names:
                pairs[name].append(list(map(median, times[name])))
        return pairs

    rng.shuffle(names)
    for name in names:
        calls = cases[name]
        for call in calls:
            if call():
                raise RuntimeError(f"warm-up failed for {name}")
        for _ in range(rounds):
            times = [[], []]
            for build in mirror(rng):
                if workload == "cache-pressure":
                    # Touch one byte per 64 bytes in committed private memory.
                    # Both builds get the same operation outside the timer.
                    np.bitwise_xor.reduce(pressure)
                times[build].append(timed(calls[build]))
            pairs[name].append(list(map(median, times)))
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "candidate", "corpus", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=MANIFEST,
                        help="pinned JPEG and model entries for this corpus")
    parser.add_argument("--reference-codec", type=Path,
                        help="record the exact libjpeg binary configured in the reference build")
    parser.add_argument("--workload", nargs="+", choices=WORKLOADS, default=WORKLOADS)
    parser.add_argument("--kind", nargs="+", choices=("decode", "f32", "bf16"), default=["decode"])
    parser.add_argument("--model", action="append", help="preprocessing config stem, default all for tensor timings")
    parser.add_argument("--image", action="append", help="exact manifest path for a focused run, e.g. jpeg/Canon_40D.jpg")
    parser.add_argument("--rounds", type=int, default=9, help="four-pass mirrored blocks per measurement")
    parser.add_argument("--seed", type=int, default=1773)
    parser.add_argument("--pressure-mib", type=int, default=128)
    args = parser.parse_args()
    if args.rounds < 1 or args.pressure_mib < 1:
        parser.error("--rounds and --pressure-mib must be positive")
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    entries = {e["path"]: e for e in manifest["images"] if e["path"].startswith("jpeg/")}
    configs = {Path(e["path"]).stem: args.corpus / e["path"] for e in manifest["models"]}
    models = sorted(configs) if args.model is None else sorted(set(args.model))
    selected = sorted(entries) if args.image is None else sorted(set(args.image))
    if not set(selected) <= entries.keys() or not set(models) <= configs.keys():
        parser.error("unknown JPEG path or model config")
    workloads = list(dict.fromkeys(args.workload))
    if "shuffled" in workloads and len(selected) < 2:
        parser.error("shuffled needs at least two distinct JPEGs")
    lanes = [(None, k) if k == "decode" else (m, k) for k in dict.fromkeys(args.kind)
             for m in ([None] if k == "decode" else models)]
    expected = len(selected) * len(lanes) * len(workloads)
    for model in manifest["models"]:
        with (args.corpus / model["path"]).open("rb") as config:
            verify_stream(config, model)
    files = [p.resolve() for p in (args.base, args.candidate)]
    codec = args.reference_codec.resolve(strict=True) if args.reference_codec is not None else None
    libs = [bind_lib(str(p)) for p in files]
    images = {name: (args.corpus / name).read_bytes() for name in selected}
    for name, blob in images.items():
        if len(blob) != entries[name]["bytes"] or sha(blob) != entries[name]["sha256"]:
            raise ValueError(f"{name} changed during the run")
    pressure = np.ones(args.pressure_mib * 1024**2, dtype=np.uint8)[::64] if "cache-pressure" in workloads else None
    complete = problems = 0
    with args.out.open("x", buffering=1) as output:
        def emit(record, **fields):
            print(json.dumps(dict(record=record, **fields), separators=(",", ":")), file=output)

        emit("run", corpus=manifest["version"], manifest_sha256=sha(manifest_bytes),
             libraries=[dict(name=p.name, sha256=sha(p.read_bytes())) for p in files],
             node=platform.node(), reference_codec=dict(name=codec.name, sha256=sha(codec.read_bytes())) if codec else None,
             platform=platform.platform(), affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
             seed=args.seed, rounds=args.rounds, pressure_mib=args.pressure_mib if pressure is not None else None,
             workloads=workloads, selected_images=selected, all_jpegs=len(entries) == len(selected),
             lanes=lanes, expected_cases=expected)
        for model, kind in lanes:
            with ExitStack() as stack:
                contexts = []
                for lib in libs:
                    ctx = C.c_void_p()
                    rc = lib.toks_img_load(C.byref(ctx), os.fsencode(configs[model or "kimik31"]), None)
                    if rc:
                        raise RuntimeError(f"cannot load {model} ({rc})")
                    stack.callback(lib.toks_img_unload, ctx)
                    contexts.append(ctx)
                comparable, checks = make_cases(libs, contexts, images, kind)
                for workload in workloads:
                    if workload == "shuffled" and len(comparable) < 2:
                        pairs = {}
                    else:
                        pairs = measurements(comparable, workload, args.rounds, f"{args.seed}/{kind}/{model}/{workload}", pressure)
                    deltas = []
                    for name in selected:
                        row = dict(checks[name])
                        if name in pairs:
                            ns = pairs[name]
                            delta = median(100 * (b / a - 1) for a, b in ns)
                            row.update(paired_ns=ns, change_percent=delta)
                            deltas.append(delta)
                        elif row["status"] == "ok":
                            row["status"] = "insufficient-comparable-images"
                        emit("case", image=name, group=entries[name]["group"], model=model, kind=kind, workload=workload, **row)
                    slower = sum(d > 2 for d in deltas)
                    missing = len(selected) - len(deltas)
                    emit("group", model=model, kind=kind, workload=workload, timed=len(deltas), exceptions=missing,
                         slower_over_2_percent=slower, median_percent=median(deltas) if deltas else None,
                         worst_percent=max(deltas, default=None))
                    print(f"{model or 'raw'} {kind} {workload}   {len(deltas)} timed   {slower} above +2%   {missing} exceptions", flush=True)
                    problems += missing
                    complete += len(selected)
        emit("complete", cases=complete, expected_cases=expected, exceptions=problems)
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
