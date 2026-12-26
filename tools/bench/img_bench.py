#!/usr/bin/env python3
"""tools/bench/img_bench.py: pinned single-thread image preprocessing benchmark + receipts.

Measures libtoks_img (fused SIMD f32/bf16/rgb8, scalar twin, and separate decode/resize/patch
stages) against Hugging Face transformers / Pillow on deterministic image fixtures, checking
0 differing IEEE-754 bits on every cell outside the timer.

Usage:
  taskset -c 12 uv run --with torch --with torchvision --with transformers --with pillow --with numpy \
      python3 tools/bench/img_bench.py \
      --host-key tr9970x-avx2 --pin-cpu 12 --lib build/linux-x86_64/libtoks_img.so \
      --configs-dir "$CONFIGS" --refs-dir "$REFS" --commit "$(git rev-parse HEAD)" --out-json docs/bench/raw/img-tr9970x.json
"""
import argparse
import ctypes
import hashlib
import io
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import PIL
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tests", "img"))
import parity  # noqa: E402
from image_models import MODELS, SIZES  # noqa: E402


def load1():
    try:
        return round(os.getloadavg()[0], 2)
    except OSError:
        return 0.0


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cpu_model():
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    try:
        out = subprocess.check_output(["lscpu"], text=True)
        for line in out.splitlines():
            if line.startswith("Model name:"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def compiler_ver():
    for cc in ("clang", "cc"):
        try:
            return subprocess.check_output([cc, "--version"], text=True).splitlines()[0].strip()
        except Exception:
            pass
    return "unknown"


def median_ms(fn, reps, warmup=3):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return ts[len(ts) // 2]


def bind_extra(lib):
    p = ctypes.POINTER
    vp, u32, u64, i64 = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int64
    extra = {
        "toks_img_resize_rgb": ([vp, p(parity.ToksImgRaw), u32, u32, vp, u64], i64),
        "toks_img_patchify_f32": ([vp, p(parity.ToksImgGeo), vp, u64, vp, u64], i64),
    }
    for fn, (at, rt) in extra.items():
        f = getattr(lib, fn)
        f.argtypes, f.restype = at, rt


def measure_cell(lib, model_id, model, config, ref_fn, w, h, fmt, blob):
    import torch

    from image_reference import load_model_pair
    ca, cs, info = load_model_pair(lib, model, config)
    geo, got_simd = parity.encode_checked(lib, ca, cs, blob)
    pixels = ref_fn(blob)
    want = pixels.numpy().reshape(-1)
    assert want.dtype == np.float32
    assert got_simd.size == want.size, f"{model_id}: size {got_simd.size} != {want.size}"
    assert np.array_equal(got_simd.view(np.uint32), want.view(np.uint32)), f"{model_id}: bit mismatch!"

    reps = 21 if w * h <= 2_500_000 else 11
    f32_buf = np.empty(geo.tensor_elems, dtype=np.float32)
    bf16_buf = np.empty(geo.tensor_elems, dtype=np.uint16)
    rgb_buf = np.zeros(geo.rgb_bytes, dtype=np.uint8)
    raw = parity.ToksImgRaw()

    expected_bf = pixels.bfloat16().view(torch.uint16).numpy().reshape(-1)
    for ctx in (ca, cs):
        n = lib.toks_img_encode_bf16(ctx, blob, len(blob), bf16_buf.ctypes.data, bf16_buf.size, None)
        assert n == bf16_buf.size and np.array_equal(bf16_buf, expected_bf), f"{model_id}: BF16 mismatch"

    # A float bicubic resize cannot round-trip through an RGB8 intermediate.
    # Still verify the actual fused FP32 and BF16 paths against NVIDIA above.
    staged = info.resample != 3  # TOKS_IMG_RESAMPLE_TORCH_F32_BICUBIC_AA
    stride = geo.padded_w * 3
    has_crop = (geo.resized_w > geo.padded_w) or (geo.resized_h > geo.padded_h)
    assert lib.toks_img_encode_rgb(ca, blob, len(blob), rgb_buf.ctypes.data, rgb_buf.nbytes, None) == geo.rgb_bytes
    if staged:
        assert lib.toks_img_decode(ca, blob, len(blob), ctypes.byref(raw)) == 0
        if not has_crop:
            rgb_buf.fill(0)
            assert lib.toks_img_resize_rgb(ca, ctypes.byref(raw), geo.resized_w, geo.resized_h,
                                           rgb_buf.ctypes.data, stride) == 0
        assert lib.toks_img_patchify_f32(ca, ctypes.byref(geo), rgb_buf.ctypes.data, stride,
                                         f32_buf.ctypes.data, f32_buf.size) == geo.tensor_elems
        assert np.array_equal(f32_buf.view(np.uint32), want.view(np.uint32)), f"{model_id}: separate-stage mismatch!"
        lib.toks_img_raw_free(ctypes.byref(raw))

    l0 = load1()
    hf_ms = median_ms(lambda: ref_fn(blob), reps)
    simd_f32_ms = median_ms(lambda: lib.toks_img_encode_f32(ca, blob, len(blob), f32_buf.ctypes.data, f32_buf.size, None), reps)
    scalar_f32_ms = median_ms(lambda: lib.toks_img_encode_f32(cs, blob, len(blob), f32_buf.ctypes.data, f32_buf.size, None), reps)
    simd_bf16_ms = median_ms(lambda: lib.toks_img_encode_bf16(ca, blob, len(blob), bf16_buf.ctypes.data, bf16_buf.size, None), reps)
    simd_rgb_ms = median_ms(lambda: lib.toks_img_encode_rgb(ca, blob, len(blob), rgb_buf.ctypes.data, rgb_buf.nbytes, None), reps)

    def do_dec():
        lib.toks_img_decode(ca, blob, len(blob), ctypes.byref(raw))
        lib.toks_img_raw_free(ctypes.byref(raw))

    decode_ms = median_ms(do_dec, reps)

    if staged:
        assert lib.toks_img_decode(ca, blob, len(blob), ctypes.byref(raw)) == 0
        if has_crop:
            tmp_rgb = np.empty(geo.resized_w * geo.resized_h * 3, dtype=np.uint8)
            resize_ms = median_ms(lambda: lib.toks_img_resize_rgb(ca, ctypes.byref(raw), geo.resized_w, geo.resized_h,
                                                                  tmp_rgb.ctypes.data, geo.resized_w * 3), reps)
        else:
            resize_ms = median_ms(lambda: lib.toks_img_resize_rgb(ca, ctypes.byref(raw), geo.resized_w, geo.resized_h,
                                                                  rgb_buf.ctypes.data, stride), reps)
        lib.toks_img_raw_free(ctypes.byref(raw))
        patch_ms = median_ms(lambda: lib.toks_img_patchify_f32(ca, ctypes.byref(geo), rgb_buf.ctypes.data, stride,
                                                               f32_buf.ctypes.data, f32_buf.size), reps)
    out_bytes = int(geo.tensor_elems) * 4
    write_floor_ms = median_ms(lambda: ctypes.memset(f32_buf.ctypes.data, 0, out_bytes), reps)
    l1 = load1()

    lib.toks_img_unload(ca)
    lib.toks_img_unload(cs)

    mp = (w * h) / 1e6
    return {
        "model_id": model_id,
        "config_sha256": hashlib.sha256(config).hexdigest(),
        "model": model.label,
        "input": f"{w}x{h} {fmt}",
        "w": w, "h": h, "fmt": fmt,
        "blob_bytes": len(blob),
        "blob_sha256": hashlib.sha256(blob).hexdigest()[:16],
        "out_elems": int(geo.tensor_elems),
        "out_mb": round(out_bytes / 1e6, 2),
        "n_patches": int(geo.n_patches),
        "n_tokens": int(geo.n_tokens),
        "family": int(info.family),
        "tier": int(info.tier),
        "hf_ms": round(hf_ms, 3),
        "simd_f32_ms": round(simd_f32_ms, 3),
        "scalar_f32_ms": round(scalar_f32_ms, 3),
        "simd_bf16_ms": round(simd_bf16_ms, 3),
        "simd_rgb_ms": round(simd_rgb_ms, 3),
        "speedup_hf": round(hf_ms / simd_f32_ms, 2),
        "speedup_scalar": round(scalar_f32_ms / simd_f32_ms, 2),
        "mp_per_s": round(mp / (simd_f32_ms / 1e3), 1),
        "hf_mp_per_s": round(mp / (hf_ms / 1e3), 1),
        "decode_ms": round(decode_ms, 3),
        "resize_ms": round(resize_ms, 3) if staged else None,
        "patch_ms": round(patch_ms, 3) if staged else None,
        "sum_stages_ms": round(decode_ms + resize_ms + patch_ms, 3) if staged else None,
        "saved_ms": round((decode_ms + resize_ms + patch_ms) - simd_f32_ms, 3) if staged else None,
        "write_floor_ms": round(write_floor_ms, 3),
        "exact_diff_bits": 0,
        "load": f"{l0:.2f}→{l1:.2f}",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host-key", required=True)
    ap.add_argument("--pin-cpu", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--lib", required=True)
    ap.add_argument("--configs-dir", required=True)
    ap.add_argument("--refs-dir", type=Path, required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    if not __debug__:
        ap.error("benchmark verification requires assertions")
    from image_reference import process, references
    import torch
    import torchvision
    import transformers
    torch.set_num_threads(1)

    lib = parity.bind_lib(args.lib)
    bind_extra(lib)

    fixtures = {}
    for w, h, fmt in SIZES.values():
        options = {"quality": 85} if fmt == "JPEG" else {}
        fixtures[w, h, fmt] = parity.make_photo(w, h, "RGB", fmt, **options)
    rows = []
    for model, config, proc in list(references(Path(args.configs_dir), args.refs_dir)):
        def reference(blob, model=model, proc=proc):
            with Image.open(io.BytesIO(blob)) as image:
                return process(model, proc, image)["pixel_values"]

        for profile in model.profiles:
            size = SIZES[profile]
            wid = f"{model.key}-{profile}"
            row = measure_cell(lib, wid, model, config, reference, *size, fixtures[size])
            rows.append(row)
            print(f"  {wid}: {row['simd_f32_ms']:.2f} ms vs reference {row['hf_ms']:.2f} ms", flush=True)

    expected = [f"{m.key}-{k}" for m in MODELS for k in m.profiles]
    assert [r["model_id"] for r in rows] == expected, "incomplete profiling matrix"
    doc = {
        "host_key": args.host_key,
        "cpu": cpu_model(),
        "pin_cpu": args.pin_cpu,
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "commit": args.commit,
        "compiler": compiler_ver(),
        "lib_sha256": sha256_file(args.lib),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "transformers": transformers.__version__,
            "pillow": PIL.__version__,
            "numpy": np.__version__,
        },
        "rows": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    print(f"wrote {args.out_json} ({len(rows)} cells, all 0 diff bits)")


if __name__ == "__main__":
    main()
