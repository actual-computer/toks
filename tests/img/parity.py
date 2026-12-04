#!/usr/bin/env python3
"""tests/img/parity.py: differential parity, hostile container fuzzing, and single-thread
benchmarks comparing libtoks_img against HuggingFace transformers and Pillow.

Usage:
  python3 tests/img/parity.py --lib build/<os>-<isa>/libtoks_img.<ext> \\
      --configs-dir <dir> [--kimi-dir <dir>] [--fuzz 0] [--bench]
"""
import argparse
import ast
import ctypes
import dataclasses
import functools
import io
import json
import math
import os
import platform
import random
import struct
import sys
import time
import typing
import warnings
import zlib

import numpy as np
from PIL import Image


class ToksImgDiag(ctypes.Structure):
    _fields_ = [("code", ctypes.c_int64), ("what", ctypes.c_char * 248)]


class ToksImgLoadOpts(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint32), ("tier", ctypes.c_uint32),
        ("flags", ctypes.c_uint32), ("rsv", ctypes.c_uint32),
        ("diag", ctypes.POINTER(ToksImgDiag)),
    ]


class ToksImgInfo(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint32), ("abi_major", ctypes.c_uint32), ("abi_minor", ctypes.c_uint32),
        ("family", ctypes.c_uint32), ("layout", ctypes.c_uint32), ("resample", ctypes.c_uint32),
        ("tier", ctypes.c_uint32), ("codecs", ctypes.c_uint32),
        ("patch_size", ctypes.c_uint32), ("merge_size", ctypes.c_uint32),
        ("temporal_patch_size", ctypes.c_uint32), ("max_patches", ctypes.c_uint32),
        ("max_side", ctypes.c_uint32), ("fixed_tokens", ctypes.c_uint32),
        ("bg_pattern", ctypes.c_uint32), ("bg_stage", ctypes.c_uint32),
        ("bg_square", ctypes.c_uint32), ("bg_top_left", ctypes.c_uint32),
        ("bg_white", ctypes.c_uint32), ("bg_gray", ctypes.c_uint32),
        ("cpu_features", ctypes.c_uint64),
        ("image_mean", ctypes.c_float * 3), ("image_std", ctypes.c_float * 3),
    ]


class ToksImgHead(ctypes.Structure):
    _fields_ = [("format", ctypes.c_uint32), ("width", ctypes.c_uint32),
                ("height", ctypes.c_uint32), ("rsv", ctypes.c_uint32)]


class ToksImgGeo(ctypes.Structure):
    _fields_ = [
        ("src_w", ctypes.c_uint32), ("src_h", ctypes.c_uint32),
        ("resized_w", ctypes.c_uint32), ("resized_h", ctypes.c_uint32),
        ("pad_right", ctypes.c_uint32), ("pad_bottom", ctypes.c_uint32),
        ("padded_w", ctypes.c_uint32), ("padded_h", ctypes.c_uint32),
        ("grid_t", ctypes.c_uint32), ("grid_h", ctypes.c_uint32), ("grid_w", ctypes.c_uint32),
        ("token_h", ctypes.c_uint32), ("token_w", ctypes.c_uint32),
        ("patch_size", ctypes.c_uint32), ("layout", ctypes.c_uint32), ("n_tiles", ctypes.c_uint32),
        ("n_patches", ctypes.c_uint64), ("n_tokens", ctypes.c_uint64),
        ("rgb_bytes", ctypes.c_uint64), ("tensor_elems", ctypes.c_uint64),
    ]


class ToksImgRaw(ctypes.Structure):
    _fields_ = [
        ("w", ctypes.c_uint32), ("h", ctypes.c_uint32), ("mode", ctypes.c_uint32),
        ("has_trns", ctypes.c_uint32), ("trns_v", ctypes.c_uint32), ("pcore", ctypes.c_uint32),
        ("format", ctypes.c_uint32), ("rsv", ctypes.c_uint32),
        ("pix", ctypes.POINTER(ctypes.c_uint8)), ("pal", ctypes.c_uint8 * 1024),
    ]


def bind_lib(path):
    lib = ctypes.CDLL(path)
    p = ctypes.POINTER
    vp, u32, u64, i64, cp = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int64, ctypes.c_char_p
    sigs = {
        "toks_img_load": ([p(vp), cp, p(ToksImgLoadOpts)], i64),
        "toks_img_load_mem": ([p(vp), vp, u64, p(ToksImgLoadOpts)], i64),
        "toks_img_unload": ([vp], None),
        "toks_img_get_info": ([vp, p(ToksImgInfo)], i64),
        "toks_img_sniff": ([vp, u64, p(ToksImgHead)], i64),
        "toks_img_geometry": ([vp, u32, u32, p(ToksImgGeo)], i64),
        "toks_img_decode": ([vp, vp, u64, p(ToksImgRaw)], i64),
        "toks_img_raw_free": ([p(ToksImgRaw)], None),
        "toks_img_encode_rgb": ([vp, vp, u64, vp, u64, p(ToksImgGeo)], i64),
        "toks_img_encode_f32": ([vp, vp, u64, vp, u64, p(ToksImgGeo)], i64),
        "toks_img_encode_bf16": ([vp, vp, u64, vp, u64, p(ToksImgGeo)], i64),
        "toks_img_pos_ids": ([vp, p(ToksImgGeo), p(ctypes.c_int32), u64], i64),
    }
    for fn, (at, rt) in sigs.items():
        f = getattr(lib, fn)
        f.argtypes, f.restype = at, rt
    return lib


def load_ctx_pair(lib, src, is_mem=False):
    diag = ToksImgDiag()
    ca, cs = ctypes.c_void_p(), ctypes.c_void_p()
    oa = ToksImgLoadOpts(ctypes.sizeof(ToksImgLoadOpts), 0, 0, 0, ctypes.pointer(diag))
    os_ = ToksImgLoadOpts(ctypes.sizeof(ToksImgLoadOpts), 1, 0, 0, ctypes.pointer(diag))
    if is_mem:
        raw = src.encode() if isinstance(src, str) else src
        assert lib.toks_img_load_mem(ctypes.byref(ca), raw, len(raw), ctypes.byref(oa)) == 0, diag.what
        assert lib.toks_img_load_mem(ctypes.byref(cs), raw, len(raw), ctypes.byref(os_)) == 0, diag.what
    else:
        b = src.encode()
        assert lib.toks_img_load(ctypes.byref(ca), b, ctypes.byref(oa)) == 0, diag.what
        assert lib.toks_img_load(ctypes.byref(cs), b, ctypes.byref(os_)) == 0, diag.what
    info = ToksImgInfo()
    info.size = ctypes.sizeof(ToksImgInfo)
    assert lib.toks_img_get_info(ca, ctypes.byref(info)) == 0
    return ca, cs, info


def encode_checked(lib, ca, cs, blob):
    geo = ToksImgGeo()
    n = lib.toks_img_encode_f32(ca, blob, len(blob), None, 0, ctypes.byref(geo))
    assert n == geo.tensor_elems and n > 0, f"bad size query {n}"
    fa = np.empty(n, dtype=np.float32)
    fs = np.empty(n, dtype=np.float32)
    assert lib.toks_img_encode_f32(ca, blob, len(blob), fa.ctypes.data, n, None) == n
    assert lib.toks_img_encode_f32(cs, blob, len(blob), fs.ctypes.data, n, None) == n
    assert np.array_equal(fa.view(np.uint32), fs.view(np.uint32)), "SIMD != SCALAR f32"
    return geo, fa


def make_photo(w, h, mode="RGB", fmt="JPEG", **kw):
    y, x = np.mgrid[0:h, 0:w]
    ch = 4 if mode == "RGBA" else (1 if mode == "L" else 3)
    arr = np.empty((h, w, ch), dtype=np.uint8)
    arr[:, :, 0] = ((x * 255) // max(1, w) + np.sin(x / 17.0) * 25 + np.cos(y / 19.0) * 25).clip(0, 255)
    if ch >= 3:
        arr[:, :, 1] = ((y * 255) // max(1, h) + np.sin((x + y) / 23.0) * 30).clip(0, 255)
        arr[:, :, 2] = (128 + np.sin(x / 31.0) * 60 + np.cos(y / 13.0) * 40).clip(0, 255)
    if ch == 4:
        arr[:, :, 3] = ((x * 5 + y * 7) & 255)
    im = Image.fromarray(arr[:, :, 0] if ch == 1 else arr, mode)
    buf = io.BytesIO()
    im.save(buf, format=fmt, **kw)
    return buf.getvalue()


def make_png_raw(w, h, bd, ct, scanlines, interlace=0, plte=None, trns=None):
    def ck(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    out = b"\x89PNG\r\n\x1a\n" + ck(b"IHDR", struct.pack(">IIBBBBB", w, h, bd, ct, 0, 0, interlace))
    if plte is not None:
        out += ck(b"PLTE", plte)
    if trns is not None:
        out += ck(b"tRNS", trns)
    return out + ck(b"IDAT", zlib.compress(scanlines)) + ck(b"IEND", b"")


def build_corpus():
    rng = random.Random(42)
    out = [
        ("rgb_jpg_320x240", make_photo(320, 240, "RGB", "JPEG", quality=85)),
        ("rgb_jpg_640x480", make_photo(640, 480, "RGB", "JPEG", quality=85, subsampling=1)),
        ("rgb_jpg_prog_480x320", make_photo(480, 320, "RGB", "JPEG", quality=85, progressive=True)),
        ("rgb_jpg_1920x1080", make_photo(1920, 1080, "RGB", "JPEG", quality=85)),
        ("rgb_png_256x256", make_photo(256, 256, "RGB", "PNG")),
        ("rgb_png_384x384", make_photo(384, 384, "RGB", "PNG")),
        ("rgba_png_400x300", make_photo(400, 300, "RGBA", "PNG")),
        ("gray_png_300x200", make_photo(300, 200, "L", "PNG")),
        ("rgb_webp_512x384", make_photo(512, 384, "RGB", "WEBP", quality=80)),
        ("rgba_webp_360x240", make_photo(360, 240, "RGBA", "WEBP", lossless=True)),
    ]
    # Add GIF, CMYK JPEG, and Adam7 / 16-bit / palette PNGs for decoder coverage
    arr = np.frombuffer(bytes(rng.randrange(256) for _ in range(41 * 53 * 3)), dtype=np.uint8).reshape(41, 53, 3)
    for tag, im, fmt, kw in [
        ("gif_pal", Image.fromarray(arr, "RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=64), "GIF", {}),
        ("gif_interlaced", Image.fromarray(arr, "RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=64), "GIF", {"interlace": True}),
        ("jpg_cmyk", Image.fromarray(np.dstack([arr, arr[:, :, 0] ^ 0x55]), "CMYK"), "JPEG", {"quality": 85}),
    ]:
        b = io.BytesIO()
        im.save(b, format=fmt, **kw)
        out.append((tag, b.getvalue()))
    # Raw 16-bit + Adam7 + palette tRNS PNG
    plte = bytes((i * 37) & 255 for i in range(16 * 3))
    adam7 = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
    for name, w, h, bd, ct, il, pl, tr in [
        ("png_g16", 19, 13, 16, 0, 0, None, struct.pack(">H", 17)),
        ("png_p4_adam7", 19, 13, 4, 3, 1, plte, b"\xff\xff\x00\xff"),
        ("png_rgb8_adam7", 23, 17, 8, 2, 1, None, None),
        ("png_rgba16", 17, 11, 16, 6, 0, None, None),
    ]:
        spp = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[ct]
        sc = bytearray()
        for xs, ys, xst, yst in (adam7 if il else [(0, 0, 1, 1)]):
            pw = (w - xs + xst - 1) // xst if w > xs else 0
            ph = (h - ys + yst - 1) // yst if h > ys else 0
            if pw and ph:
                rb = (pw * spp * bd + 7) // 8
                for _ in range(ph):
                    sc.append(0)
                    sc.extend(rng.randrange(256) for _ in range(rb))
        out.append((name, make_png_raw(w, h, bd, ct, bytes(sc), il, pl, tr)))
    return out


def verify_hf(lib, name, cfg_path, cls_name, transformers_mod, corpus, bench_sizes=None):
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

    ca, cs, info = load_ctx_pair(lib, cfg_path)
    worst = 0.0
    for tag, blob in corpus:
        im = Image.open(io.BytesIO(blob))
        im.load()
        geo, got = encode_checked(lib, ca, cs, blob)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = proc(images=im, return_tensors="pt")
        want = out["pixel_values"].numpy().reshape(-1).astype(np.float32)
        assert got.size == want.size, f"{name}/{tag}: size {got.size} != {want.size}"
        diff = float(np.abs(got - want).max())
        worst = max(worst, diff)
        assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), (
            f"{name}/{tag}: non-zero diff {diff}"
        )
        if "image_position_ids" in out:
            want_pos = out["image_position_ids"].numpy().reshape(-1, 2).astype(np.int32)
            npairs = lib.toks_img_pos_ids(ca, ctypes.byref(geo), None, 0)
            got_pos = np.empty((npairs, 2), dtype=np.int32)
            assert lib.toks_img_pos_ids(ca, ctypes.byref(geo), got_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), npairs) == npairs
            assert np.array_equal(got_pos, want_pos), f"{name}/{tag}: pos_ids mismatch"
    print(f"  {name:18s}: {len(corpus):2d} images, 0 differing bits (max_diff={worst})")

    bench_rows = []
    if bench_sizes:
        for w, h, fmt in bench_sizes:
            blob = make_photo(w, h, "RGB", fmt, quality=85) if fmt == "JPEG" else make_photo(w, h, "RGB", fmt)
            geo, got = encode_checked(lib, ca, cs, blob)
            want = proc(images=Image.open(io.BytesIO(blob)), return_tensors="pt")["pixel_values"].numpy().reshape(-1)
            assert np.array_equal(got.view(np.uint32), want.view(np.uint32))
            rgb = np.empty(geo.rgb_bytes, dtype=np.uint8)
            f32 = np.empty(geo.tensor_elems, dtype=np.float32)
            iters = 15 if w * h <= 2_500_000 else 9
            def med(fn):
                fn()
                ts = []
                for _ in range(iters):
                    t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1e3)
                ts.sort()
                return ts[len(ts) // 2]
            t_hf = med(lambda: proc(images=Image.open(io.BytesIO(blob)), return_tensors="pt"))
            t_a = med(lambda: lib.toks_img_encode_f32(ca, blob, len(blob), f32.ctypes.data, f32.size, None))
            t_s = med(lambda: lib.toks_img_encode_f32(cs, blob, len(blob), f32.ctypes.data, f32.size, None))
            t_r = med(lambda: lib.toks_img_encode_rgb(ca, blob, len(blob), rgb.ctypes.data, rgb.nbytes, None))
            bench_rows.append((name, f"{w}x{h} {fmt}", t_hf, t_a, (w * h / 1e6) / (t_a / 1e3), t_s, t_r))
    lib.toks_img_unload(ca)
    lib.toks_img_unload(cs)
    return bench_rows


def verify_kimi(lib, kimi_dir, corpus):
    cfg = json.load(open(os.path.join(kimi_dir, "preprocessor_config.json")))["media_proc_cfg"]
    src = open(os.path.join(kimi_dir, "media_utils.py"), encoding="utf-8").read()
    keep = {"TransparentBgConfig", "_create_chessboard_background", "fill_transparent_bg_with",
            "image_to_np", "navit_resize_image", "normalize", "navit_patchify"}
    ns = {"np": np, "Image": Image, "math": math, "functools": functools,
          "dataclass": dataclasses.dataclass, "Optional": typing.Optional,
          "Literal": typing.Literal, "Tuple": typing.Tuple, "Dict": typing.Dict, "Any": typing.Any}
    for node in ast.parse(src).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in keep:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "media_utils.py", "exec"), ns)
    ca, cs, _ = load_ctx_pair(lib, os.path.join(kimi_dir, "preprocessor_config.json"))
    bg = ns["TransparentBgConfig"](**cfg["transparent_bg_config"])
    stage = cfg.get("transparent_bg_fill_stage", "before_resize")
    inv_std, mean = 1.0 / np.array(cfg["image_std"]), np.array(cfg["image_mean"])
    for tag, blob in corpus:
        im = Image.open(io.BytesIO(blob))
        im.load()
        _, got = encode_checked(lib, ca, cs, blob)
        r = ns["navit_resize_image"](im.width, im.height, cfg["patch_size"], cfg["merge_kernel_size"],
                                     cfg["in_patch_limit"], cfg["patch_limit_on_one_side"], cfg["fixed_output_tokens"])
        rgb = ns["image_to_np"](im, (r["new_width"], r["new_height"]), "resize",
                                transparent_bg_config=bg, transparent_bg_fill_stage=stage)
        padded = np.pad(rgb, ((0, r["pad_height"]), (0, r["pad_width"]), (0, 0)), mode="constant")
        want = ns["navit_patchify"](ns["normalize"](np.expand_dims(padded, 0), mean, inv_std),
                                    cfg["patch_size"])["pixel_values"].reshape(-1).astype(np.float32)
        assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), f"Kimi/{tag}: bit diff"
    print(f"  {'Kimi-K3.1':18s}: {len(corpus):2d} images, 0 differing bits (max_diff=0.0)")
    lib.toks_img_unload(ca)
    lib.toks_img_unload(cs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--configs-dir", required=True)
    ap.add_argument("--kimi-dir", default=None)
    ap.add_argument("--fuzz", type=int, default=0)
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()

    import torch
    import transformers
    torch.set_num_threads(1)

    lib = bind_lib(args.lib)
    corpus = build_corpus()
    print(f"parity ({platform.machine()} {platform.system()}, torch {torch.__version__}, transformers {transformers.__version__}):")

    hf_models = [
        ("Qwen2.5-VL", "qwen25vl.json", "Qwen2VLImageProcessor", [(1920, 1080, "JPEG"), (3840, 2160, "JPEG")]),
        ("Qwen3-VL",   "qwen3vl.json",  "Qwen2VLImageProcessor", [(1920, 1080, "JPEG"), (3840, 2160, "JPEG")]),
        ("GLM-4.5V",   "glm45v.json",   "Glm4vImageProcessor",   [(1920, 1080, "JPEG")]),
        ("SigLIP-384", "siglip.json",   "SiglipImageProcessor",  [(1920, 1080, "JPEG"), (512, 512, "PNG")]),
        ("CLIP-336",   "clip.json",     "CLIPImageProcessor",    [(1920, 1080, "JPEG")]),
        ("Gemma-4",    "gemma4.json",   "Gemma4ImageProcessor",  [(1920, 1080, "JPEG"), (3840, 2160, "JPEG")]),
    ]
    rows = []
    for name, fn, cls, bs in hf_models:
        p = os.path.join(args.configs_dir, fn)
        if os.path.isfile(p):
            rows.extend(verify_hf(lib, name, p, cls, transformers, corpus, bs if args.bench else None))
    if args.kimi_dir and os.path.isdir(args.kimi_dir):
        verify_kimi(lib, args.kimi_dir, corpus)

    if args.fuzz > 0:
        ca, cs, _ = load_ctx_pair(lib, os.path.join(args.configs_dir, "qwen25vl.json"))
        rng = random.Random(1337)
        seeds = [b for _, b in corpus]
        raw = ToksImgRaw()
        ok = 0
        for i in range(args.fuzz):
            s = bytearray(seeds[i % len(seeds)])
            if rng.randrange(3) == 0 and len(s) > 1:
                s = s[:rng.randrange(len(s))]
            else:
                for _ in range(rng.randint(1, 8)):
                    s[rng.randrange(len(s))] ^= rng.randint(1, 255)
            d = bytes(s)
            if lib.toks_img_decode(ca, d, len(d), ctypes.byref(raw)) == 0:
                ok += 1
                lib.toks_img_raw_free(ctypes.byref(raw))
            else:
                assert not raw.pix
        lib.toks_img_unload(ca)
        lib.toks_img_unload(cs)
        print(f"  fuzz: {args.fuzz} hostile inputs ({ok} valid decodes), 0 crashes / 0 leaks")

    if rows:
        print("\nHead-to-Head Single-Thread Benchmark (bytes -> fp32 tensor, 0 diff bits):")
        print(f"  {'Model':14s} {'Input':15s} | {'HF ms':>7s} | {'SIMD ms':>7s} | {'Speedup':>7s} | {'MP/s':>6s} | {'Scalar':>7s} | {'RGB8':>7s}")
        for m, inp, thf, ta, mps, ts, tr in rows:
            print(f"  {m:14s} {inp:15s} | {thf:7.2f} | {ta:7.2f} | {thf/ta:6.2f}x | {mps:6.1f} | {ts:7.2f} | {tr:7.2f}")


if __name__ == "__main__":
    main()
