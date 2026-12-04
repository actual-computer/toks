#!/usr/bin/env python3
"""tools/bench/img_bench.py: pinned single-thread image preprocessing benchmark + receipts.

Measures libtoks_img (fused SIMD f32/bf16/rgb8, scalar twin, and separate decode/resize/patch
stages) against Hugging Face transformers / Pillow on deterministic image fixtures, checking
0 differing IEEE-754 bits on every cell outside the timer.

Usage:
  taskset -c 12 uv run --with torch --with torchvision --with transformers --with pillow --with numpy \
      python3 tools/bench/img_bench.py \
      --host-key tr9970x-avx2 --pin-cpu 12 --lib build/linux-x86_64/libtoks_img.so \
      --configs-dir /tmp/toks-img-cfgs --kimi-dir /tmp/kimi-img-ref --out-json docs/bench/raw/img-tr9970x.json
"""
import argparse
import ast
import ctypes
import dataclasses
import functools
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
import typing
import warnings

import numpy as np
import PIL
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tests", "img"))
import parity  # noqa: E402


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


def load_kimi_ref(kimi_dir):
    cfg = json.load(open(os.path.join(kimi_dir, "preprocessor_config.json"), encoding="utf-8"))["media_proc_cfg"]
    src = open(os.path.join(kimi_dir, "media_utils.py"), encoding="utf-8").read()
    keep = {"TransparentBgConfig", "_create_chessboard_background", "fill_transparent_bg_with",
            "image_to_np", "navit_resize_image", "normalize", "navit_patchify"}
    ns = {"np": np, "Image": Image, "math": math, "functools": functools,
          "dataclass": dataclasses.dataclass, "Optional": typing.Optional,
          "Literal": typing.Literal, "Tuple": typing.Tuple, "Dict": typing.Dict, "Any": typing.Any}
    for node in ast.parse(src).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in keep:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "media_utils.py", "exec"), ns)
    bg = ns["TransparentBgConfig"](**cfg["transparent_bg_config"])
    stage = cfg.get("transparent_bg_fill_stage", "before_resize")
    inv_std, mean = 1.0 / np.array(cfg["image_std"]), np.array(cfg["image_mean"])

    def run_kimi(blob):
        im = Image.open(io.BytesIO(blob))
        im.load()
        r = ns["navit_resize_image"](im.width, im.height, cfg["patch_size"], cfg["merge_kernel_size"],
                                     cfg["in_patch_limit"], cfg["patch_limit_on_one_side"], cfg["fixed_output_tokens"])
        rgb = ns["image_to_np"](im, (r["new_width"], r["new_height"]), "resize",
                                transparent_bg_config=bg, transparent_bg_fill_stage=stage)
        padded = np.pad(rgb, ((0, r["pad_height"]), (0, r["pad_width"]), (0, 0)), mode="constant")
        return ns["navit_patchify"](ns["normalize"](np.expand_dims(padded, 0), mean, inv_std),
                                    cfg["patch_size"])["pixel_values"].reshape(-1).astype(np.float32)

    return os.path.join(kimi_dir, "preprocessor_config.json"), run_kimi


def load_hf_ref(cfg_path, cls_name, transformers_mod):
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    sub = cfg["image_processor"] if isinstance(cfg.get("image_processor"), dict) else cfg
    kw = {k: v for k, v in sub.items() if k not in ("image_processor_type", "feature_extractor_type", "processor_class")}
    if "min_pixels" in kw or "max_pixels" in kw:
        sz = dict(kw.get("size") or {})
        if "min_pixels" in kw:
            sz.setdefault("shortest_edge", kw.pop("min_pixels"))
        if "max_pixels" in kw:
            sz.setdefault("longest_edge", kw.pop("max_pixels"))
        kw["size"] = sz
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        proc = getattr(transformers_mod, cls_name).from_dict(kw)

    def run_hf(blob):
        im = Image.open(io.BytesIO(blob))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return proc(images=im, return_tensors="pt")["pixel_values"].numpy().reshape(-1).astype(np.float32)

    return run_hf


def measure_cell(lib, model_id, model_label, cfg_path, ref_fn, w, h, fmt, blob):
    ca, cs, info = parity.load_ctx_pair(lib, cfg_path)
    geo, got_simd = parity.encode_checked(lib, ca, cs, blob)
    want = ref_fn(blob)
    assert got_simd.size == want.size, f"{model_id}: size {got_simd.size} != {want.size}"
    assert np.array_equal(got_simd.view(np.uint32), want.view(np.uint32)), f"{model_id}: bit mismatch!"

    reps = 21 if w * h <= 2_500_000 else 11
    f32_buf = np.empty(geo.tensor_elems, dtype=np.float32)
    bf16_buf = np.empty(geo.tensor_elems, dtype=np.uint16)
    rgb_buf = np.zeros(geo.rgb_bytes, dtype=np.uint8)
    raw = parity.ToksImgRaw()

    # Check separate-stage path produces exact same bits as fused path
    assert lib.toks_img_decode(ca, blob, len(blob), ctypes.byref(raw)) == 0
    stride = geo.padded_w * 3
    has_crop = (geo.resized_w > geo.padded_w) or (geo.resized_h > geo.padded_h)
    if has_crop:
        assert lib.toks_img_encode_rgb(ca, blob, len(blob), rgb_buf.ctypes.data, rgb_buf.nbytes, None) == geo.rgb_bytes
    else:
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
        "model": model_label,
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
        "resize_ms": round(resize_ms, 3),
        "patch_ms": round(patch_ms, 3),
        "sum_stages_ms": round(decode_ms + resize_ms + patch_ms, 3),
        "saved_ms": round((decode_ms + resize_ms + patch_ms) - simd_f32_ms, 3),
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
    ap.add_argument("--kimi-dir", default=None)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    import torch
    import torchvision
    import transformers
    torch.set_num_threads(1)

    lib = parity.bind_lib(args.lib)
    bind_extra(lib)

    fixtures = {
        (3840, 2160, "JPEG"): parity.make_photo(3840, 2160, "RGB", "JPEG", quality=85),
        (1920, 1080, "JPEG"): parity.make_photo(1920, 1080, "RGB", "JPEG", quality=85),
        (512, 512, "PNG"):    parity.make_photo(512, 512, "RGB", "PNG"),
    }

    workloads = [
        ("qwen3vl-2160p",    "Qwen3-VL",   "qwen3vl.json",  "Qwen2VLImageProcessor", 3840, 2160, "JPEG"),
        ("qwen3vl-1080",  "Qwen3-VL",   "qwen3vl.json",  "Qwen2VLImageProcessor", 1920, 1080, "JPEG"),
        ("qwen25vl-2160p",   "Qwen2.5-VL", "qwen25vl.json", "Qwen2VLImageProcessor", 3840, 2160, "JPEG"),
        ("qwen25vl-1080", "Qwen2.5-VL", "qwen25vl.json", "Qwen2VLImageProcessor", 1920, 1080, "JPEG"),
        ("glm45v-1080",   "GLM-4.5V",   "glm45v.json",   "Glm4vImageProcessor",   1920, 1080, "JPEG"),
        ("gemma4-2160p",     "Gemma 4",    "gemma4.json",   "Gemma4ImageProcessor",  3840, 2160, "JPEG"),
        ("gemma4-1080",   "Gemma 4",    "gemma4.json",   "Gemma4ImageProcessor",  1920, 1080, "JPEG"),
        ("siglip-1080",   "SigLIP-384", "siglip.json",   "SiglipImageProcessor",  1920, 1080, "JPEG"),
        ("clip-1080",     "CLIP-336",   "clip.json",     "CLIPImageProcessor",    1920, 1080, "JPEG"),
        ("siglip-512png", "SigLIP-384", "siglip.json",   "SiglipImageProcessor",   512,  512, "PNG"),
    ]

    ref_cache = {}
    rows = []
    for wid, label, cfg_fn, cls_name, w, h, fmt in workloads:
        cfg_path = os.path.join(args.configs_dir, cfg_fn)
        if cfg_path not in ref_cache:
            ref_cache[cfg_path] = load_hf_ref(cfg_path, cls_name, transformers)
        row = measure_cell(lib, wid, label, cfg_path, ref_cache[cfg_path], w, h, fmt, fixtures[(w, h, fmt)])
        rows.append(row)
        print(f"  {row['model']:12s} {row['input']:15s}: {row['simd_f32_ms']:6.2f} ms vs HF {row['hf_ms']:6.2f} ms "
              f"({row['speedup_hf']:4.2f}x, {row['mp_per_s']:5.1f} MP/s) | stages {row['sum_stages_ms']:5.2f} ms "
              f"(saved {row['saved_ms']:+5.2f} ms) | load {row['load']}")

    if args.kimi_dir and os.path.isdir(args.kimi_dir):
        kcfg, kref = load_kimi_ref(args.kimi_dir)
        row = measure_cell(lib, "kimik31-2160p", "Kimi K3.1", kcfg, kref, 3840, 2160, "JPEG",
                           fixtures[(3840, 2160, "JPEG")])
        rows.append(row)
        print(f"  {row['model']:12s} {row['input']:15s}: {row['simd_f32_ms']:6.2f} ms vs ref {row['hf_ms']:6.2f} ms "
              f"({row['speedup_hf']:4.2f}x, {row['mp_per_s']:5.1f} MP/s) | stages {row['sum_stages_ms']:5.2f} ms "
              f"(saved {row['saved_ms']:+5.2f} ms) | load {row['load']}")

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
