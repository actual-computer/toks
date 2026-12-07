#!/usr/bin/env python3
"""Check raw bytes and streamed tensors on large JPEGs with odd MCU and tile edges.

Run with --lib path/to/libtoks_img --config path/to/qwen25vl.json.
Requires Pillow, NumPy, and a runtime JPEG codec.
"""
import argparse
import ctypes as C
import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image
from parity import ToksImgGeo, ToksImgRaw, bind_lib, load_ctx_pair


def check(lib, ctx, blob, kind, channels, poison):
    if kind == "decode":
        raw = ToksImgRaw()
        rc = lib.toks_img_decode(ctx, blob, len(blob), C.byref(raw))
        if rc:
            return rc
        try:
            return (raw.w, raw.h, raw.mode, raw.format), hashlib.sha256(
                C.string_at(raw.pix, raw.w * raw.h * channels)).digest()
        finally:
            lib.toks_img_raw_free(C.byref(raw))
    fn = getattr(lib, "toks_img_encode_" + kind)
    g = ToksImgGeo()
    n = fn(ctx, blob, len(blob), None, 0, C.byref(g))
    if n <= 0:
        return n
    buf = C.create_string_buffer(n * {"rgb": 1, "bf16": 2, "f32": 4}[kind])
    C.memset(buf, poison, C.sizeof(buf))
    rc = fn(ctx, blob, len(blob), buf, n, C.byref(g))
    assert rc == n, (kind, rc, n)
    return bytes(g), hashlib.sha256(buf).digest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    args = ap.parse_args()
    lib = bind_lib(str(args.lib.resolve()))
    auto, scalar, _ = load_ctx_pair(lib, str(args.config))
    rng = np.random.default_rng(81024)
    a = np.zeros((1027, 1031, 3), np.uint8)
    a[:, :311] = (22, 153, 211)
    a[18:, 800:] = rng.integers(256, size=a[18:, 800:].shape, dtype=np.uint8)
    rgb = Image.fromarray(a)
    cases = [(rgb, dict(subsampling=k)) for k in (0, 1, 2)]
    cases += [(Image.fromarray(rng.integers(256, size=a.shape, dtype=np.uint8)), dict(quality=98)),
              (rgb, dict(optimize=True)), (rgb, dict(progressive=True)),
              (rgb, dict(restart_marker_blocks=4)), (rgb.convert("L"), {}), (rgb.convert("CMYK"), {})]
    try:
        for image, opts in cases:
            stream = io.BytesIO()
            image.save(stream, "JPEG", **({"quality": 85} | opts))
            blob = stream.getvalue()
            for kind in ("decode", "rgb", "bf16", "f32"):
                ref = check(lib, scalar, blob, kind, len(image.getbands()), 0)
                assert isinstance(ref, tuple), (opts, kind, ref)
                assert ref == check(lib, auto, blob, kind, len(image.getbands()), 255), (image.mode, opts, kind)
                if kind == "decode":
                    oracle = Image.open(io.BytesIO(blob))
                    assert ref[1] == hashlib.sha256(oracle.tobytes()).digest(), (image.mode, opts)
            for cut in (len(blob) // 2, len(blob) - 2):
                for kind in ("decode", "f32"):
                    ref = check(lib, scalar, blob[:cut], kind, len(image.getbands()), 0)
                    # Some raw streams have decoded all rows before the missing EOI.
                    if cut == len(blob) // 2:
                        assert isinstance(ref, int) and ref < 0, (image.mode, opts, kind)
                    assert ref == check(lib, auto, blob[:cut], kind, len(image.getbands()), 255)
        print(f"{len(cases)} JPEG variants passed raw, RGB8, BF16, FP32 and truncation checks")
    finally:
        lib.toks_img_unload(auto)
        lib.toks_img_unload(scalar)


if __name__ == "__main__":
    main()
