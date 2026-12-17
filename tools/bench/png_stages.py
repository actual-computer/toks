#!/usr/bin/env python3
"""tools/bench/png_stages.py: JPEG and PNG stage timings for one libtoks_img build, as JSON lines.

The six rows of the docs/image.md stage-breakdown chart (img_bench.py's cells), on img_bench.py's deterministic
fixture (tests/img/parity.py make_photo) encoded as PNG or quality-85 JPEG. Each row reports the median of
toks_img_encode_f32 (fused) and of the separate stages toks_img_decode (+ free), toks_img_resize_rgb and
toks_img_patchify_f32. The timer uses 21 reps (11 above 2.5 MP) after 3 warmups. Outside the timer it checks
SIMD against scalar and the separate stages against the fused output, bit for bit, and prints a hash of the
output so two builds can be compared.
tools/bench/png_ab.sh runs it pinned, for each build, and keeps its lines in the raw log.

    python3 tools/bench/png_stages.py --lib <libtoks_img.so> --configs-dir <dir> --tag <commit> --format JPEG
"""
import argparse
import ctypes
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tests", "img"))
sys.path.insert(0, os.path.join(ROOT, "tools", "bench"))
import parity  # noqa: E402
from img_bench import bind_extra, median_ms, sha256_file  # noqa: E402

CELLS = (  # id, model, config, width, height: the docs/image.md breakdown chart's rows
    ("qwen25vl-2160p", "Qwen2.5-VL", "qwen25vl.json", 3840, 2160),
    ("qwen3vl-2160p", "Qwen3-VL", "qwen3vl.json", 3840, 2160),
    ("kimik31-2160p", "Kimi K3.1", "kimik31.json", 3840, 2160),
    ("gemma4-2160p", "Gemma 4", "gemma4.json", 3840, 2160),
    ("glm45v-1080", "GLM-4.5V", "glm45v.json", 1920, 1080),
    ("siglip-1080", "SigLIP-384", "siglip.json", 1920, 1080),
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--configs-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--format", choices=("JPEG", "PNG"), default="PNG")
    a = ap.parse_args()
    lib = parity.bind_lib(a.lib)
    bind_extra(lib)
    opts = {"quality": 85} if a.format == "JPEG" else {}
    fx = {(w, h): parity.make_photo(w, h, "RGB", a.format, **opts) for w, h in {(c[3], c[4]) for c in CELLS}}
    for wid, model, cfg, w, h in CELLS:
        blob = fx[(w, h)]
        cfg_path = os.path.join(a.configs_dir, cfg)
        ca, cs, info = parity.load_ctx_pair(lib, cfg_path)
        geo, got = parity.encode_checked(lib, ca, cs, blob)  # SIMD against scalar: asserts 0 differing bits
        reps = 21 if w * h <= 2_500_000 else 11
        f32 = np.empty(geo.tensor_elems, dtype=np.float32)
        rgb = np.zeros(geo.rgb_bytes, dtype=np.uint8)
        raw = parity.ToksImgRaw()
        stride = geo.padded_w * 3
        crop = geo.resized_w > geo.padded_w or geo.resized_h > geo.padded_h
        assert lib.toks_img_decode(ca, blob, len(blob), ctypes.byref(raw)) == 0
        if crop:
            assert lib.toks_img_encode_rgb(ca, blob, len(blob), rgb.ctypes.data, rgb.nbytes, None) == geo.rgb_bytes
        else:
            assert lib.toks_img_resize_rgb(ca, ctypes.byref(raw), geo.resized_w, geo.resized_h, rgb.ctypes.data,
                                           stride) == 0
        assert lib.toks_img_patchify_f32(ca, ctypes.byref(geo), rgb.ctypes.data, stride, f32.ctypes.data,
                                         f32.size) == geo.tensor_elems
        assert np.array_equal(f32.view(np.uint32), got.view(np.uint32)), f"{wid}: separate stages != fused"
        lib.toks_img_raw_free(ctypes.byref(raw))

        l0 = os.getloadavg()[0]
        fused = median_ms(lambda: lib.toks_img_encode_f32(ca, blob, len(blob), f32.ctypes.data, f32.size, None),
                          reps)

        def decode():
            lib.toks_img_decode(ca, blob, len(blob), ctypes.byref(raw))
            lib.toks_img_raw_free(ctypes.byref(raw))
        dec = median_ms(decode, reps)
        assert lib.toks_img_decode(ca, blob, len(blob), ctypes.byref(raw)) == 0
        if crop:
            tmp = np.empty(geo.resized_w * geo.resized_h * 3, dtype=np.uint8)
            res = median_ms(lambda: lib.toks_img_resize_rgb(ca, ctypes.byref(raw), geo.resized_w, geo.resized_h,
                                                            tmp.ctypes.data, geo.resized_w * 3), reps)
        else:
            res = median_ms(lambda: lib.toks_img_resize_rgb(ca, ctypes.byref(raw), geo.resized_w, geo.resized_h,
                                                            rgb.ctypes.data, stride), reps)
        lib.toks_img_raw_free(ctypes.byref(raw))
        pat = median_ms(lambda: lib.toks_img_patchify_f32(ca, ctypes.byref(geo), rgb.ctypes.data, stride,
                                                          f32.ctypes.data, f32.size), reps)
        l1 = os.getloadavg()[0]
        lib.toks_img_unload(ca)
        lib.toks_img_unload(cs)
        print(json.dumps({
            "tag": a.tag, "id": wid, "model": model, "input": f"{w}x{h} {a.format}", "blob_bytes": len(blob),
            "tier": info.tier, "config_sha256": sha256_file(cfg_path)[:16],
            "blob_sha256": hashlib.sha256(blob).hexdigest()[:16], "out_sha256": hashlib.sha256(got).hexdigest()[:16],
            "reps": reps, "decode_ms": round(dec, 3), "resize_ms": round(res, 3), "patch_ms": round(pat, 3),
            "fused_ms": round(fused, 3), "load": f"{l0:.2f}->{l1:.2f}",
        }), flush=True)


if __name__ == "__main__":
    main()
