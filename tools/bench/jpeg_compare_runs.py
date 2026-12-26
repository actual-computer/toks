#!/usr/bin/env python3
"""Compare two complete JPEG workload receipts and list repeatable slowdowns."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median


def load_receipt(path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if not records or records[0]["record"] != "run" or records[-1]["record"] != "complete":
        raise ValueError(f"{path}: incomplete receipt")
    run = records[0]
    keys = {(image, model, kind, workload) for image in run["selected_images"]
            for model, kind in run["lanes"] for workload in run["workloads"]}
    rows = [row for row in records if row["record"] == "case"]
    cases = {(r["image"], r["model"], r["kind"], r["workload"]): r for r in rows}
    if (set(cases) != keys or len(rows) != len(keys) or records[-1]["cases"] != len(keys)
            or run["expected_cases"] != len(keys) or records[-1]["expected_cases"] != len(keys)
            or records[-1]["exceptions"] != sum(r["status"] != "ok" for r in rows)):
        raise ValueError(f"{path}: incomplete or duplicated case matrix")
    return run, cases


def compare(first, second, threshold, expected_rejections=()):
    run, a = load_receipt(first)
    repeat, b = load_receipt(second)
    fields = ("corpus", "manifest_sha256", "libraries", "platform", "affinity", "pressure_mib")
    identities = ("node", "reference_codec")
    if (set(a) != set(b) or any(run[k] != repeat[k] for k in fields)
            or any(run.get(k) != repeat.get(k) for k in identities)):
        raise ValueError("Inputs, binaries, platform, core or cache conditions changed between runs")
    if run["seed"] == repeat["seed"]:
        raise ValueError("Run the repeat with a different seed")
    if set(expected_rejections) - set(run["selected_images"]):
        raise ValueError("An expected rejection is absent from the selected images")

    results = []
    for key, left in a.items():
        right = b[key]
        row = dict(zip(("image", "model", "kind", "workload"), key))
        row["group"] = left["group"]
        if left["status"] != "ok" or right["status"] != "ok":
            row.update(status="exception", first_error=left.get("base_candidate", left["status"]),
                       repeat_error=right.get("base_candidate", right["status"]))
            codes = row["first_error"]
            if (row["image"] in expected_rejections and isinstance(codes, list) and len(codes) == 2
                    and all(isinstance(code, int) and code < 0 for code in codes)
                    and row["repeat_error"] == codes):
                row["status"] = "expected-rejection"
        elif left["output"] != right["output"]:
            row.update(status="output-changed")
        else:
            initial, retest = left["change_percent"], right["change_percent"]
            if min(initial, retest) > threshold:
                status = "slower-both"
            elif max(initial, retest) > threshold:
                status = "slower-once"
            else:
                status = "within-threshold-or-faster"
            pairs = right["paired_ns"]
            row.update(status=status, first_pct=initial, repeat_pct=retest,
                       reference_ms=median(a for a, _ in pairs) / 1e6,
                       delta_ms=median(b - a for a, b in pairs) / 1e6,
                       repeat_blocks_above=sum(100 * (b / a - 1) > threshold for a, b in pairs),
                       repeat_blocks=len(pairs))
        results.append(row)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("first", type=Path)
    ap.add_argument("repeat", type=Path)
    ap.add_argument("--threshold", type=float, default=2)
    ap.add_argument("--expect-rejection", action="append", default=[], metavar="JPEG_PATH",
                    help="record an out-of-scope input if both builds reject it on both runs")
    ap.add_argument("--out", type=Path, help="write every case, including one-pass flags and exceptions")
    args = ap.parse_args()
    results = compare(args.first, args.repeat, args.threshold, args.expect_rejection)
    if args.out:
        with args.out.open("x") as out:
            for r in results:
                print(json.dumps(r), file=out)
    groups = defaultdict(list)
    for r in results:
        groups[r["group"], r["kind"], r["workload"]].append(r)
    for key, rows in groups.items():
        counts = Counter(r["status"] for r in rows)
        print(" / ".join(key), dict(counts))
    slower = sorted((r for r in results if r["status"] == "slower-both"),
                    key=lambda r: -r["repeat_pct"])
    for r in slower:
        print(r["image"], r["model"] or "raw", r["kind"], r["workload"],
              f"{r['first_pct']:+.1f}% and {r['repeat_pct']:+.1f}% ({r['delta_ms']:+.4f} ms)")
    return int(bool(slower or any(r["status"] in ("output-changed", "exception") for r in results)))


if __name__ == "__main__":
    raise SystemExit(main())
