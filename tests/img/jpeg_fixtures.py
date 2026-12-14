"""Offline JPEG regression tests against the tiny checked-in fixtures."""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path

from img_abi import ToksImgGeo, ToksImgRaw, bind_lib, load_ctx_pair


def check(lib, ctx, blob, kind, channels, poison, *, allow_error=False):
    if kind == "decode":
        raw = ToksImgRaw()
        rc = lib.toks_img_decode(ctx, blob, len(blob), C.byref(raw))
        if rc:
            assert allow_error, (kind, rc)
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
        assert allow_error, (kind, n)
        return n
    buf = C.create_string_buffer(n * {"rgb": 1, "bf16": 2, "f32": 4}[kind])
    C.memset(buf, poison, C.sizeof(buf))
    rc = fn(ctx, blob, len(blob), buf, n, C.byref(g))
    assert rc == n, (kind, rc, n)
    return bytes(g), hashlib.sha256(buf).digest()


def check_coded_fixtures(lib, auto, scalar):
    fixtures = Path(__file__).with_name("fixtures")
    # Arithmetic transcodes preserve the source DCT coefficients. The lossless
    # fixtures use predictor 4, a two-bit point transform and restart intervals.
    cases = (
        ("lossless-gray.jpg", 41, 17, 2, 1, "7c0b7f68706f8ac28b36b5abf8fe27b61af0a6282f182a830eb7ba7b5b149b75"),
        ("lossless-rgb.jpg", 41, 17, 5, 3, "76118d9af4ab82c31a9d2720b909644f554930dc851d2c6ec4e8f8040fc5c545"),
        ("arithmetic-progressive.jpg", 41, 17, 5, 3, "0fa7a1b4b8853aac400bfc926f4ed435b3f92a2768c643e71273a9024c8f38a3"),
        ("arithmetic-cmyk.jpg", 41, 17, 8, 4, "fb25d1e55c3f2f2fdce165e1b7213eca07977b3c481bb3dadead116061522abd"),
        ("extraneous-data.jpg", 16, 16, 5, 3, "001671073b43bceefb1e6bdf8294a2cd22875165b63276058602dcf8caaf008e"),
        ("mjpeg.jpg", 41, 17, 5, 3, "0fa7a1b4b8853aac400bfc926f4ed435b3f92a2768c643e71273a9024c8f38a3"),
        ("partial_progressive.jpg", 4, 4, 5, 3, "4c7db9bc4b333b931c027e610ac6a67dcb4dfe54327788a205ded389feee7a0c"),
        ("progressive-missing-dc.jpg", 8, 8, 2, 1, "028ce0f404c7c0fd36b0d6ae9fae0fe53a67269c016ea3320ffff0a555fec078"),
    )
    for name, w, h, mode, channels, sha in cases:
        blob = (fixtures / name).read_bytes()
        expected = ((w, h, mode, 2), bytes.fromhex(sha))
        for ctx in (auto, scalar):
            assert check(lib, ctx, blob, "decode", channels, 0) == expected, name
        for kind in ("rgb", "bf16", "f32"):
            assert check(lib, auto, blob, kind, channels, 255) == check(lib, scalar, blob, kind, channels, 0), name
    return len(cases)


def check_resize_ramp(lib, config):
    blob = config.with_name("resize-ramp.jpg").read_bytes()
    spec = json.loads(config.read_text())
    # Straddle the eight-pixel matrix window and exercise the bounded right edge.
    # The final enlargement produces a tensor large enough for temporal patch stores.
    for min_pixels, max_pixels, resample, shape in (
        (3136, 80000, 3, (672, 112)),
        (3136, 20000, 3, (336, 56)),
        (3136, 49500, 3, (532, 84)),
        (3136, 46000, 3, (504, 84)),
        (130000, 1000000, 3, (868, 168)),
        (130000, 1000000, 2, (868, 168)),
        (240000, 1000000, 3, (1204, 224)),
    ):
        spec.update(min_pixels=min_pixels, max_pixels=max_pixels, resample=resample)
        auto, scalar, _ = load_ctx_pair(lib, json.dumps(spec), is_mem=True)
        try:
            for kind in ("rgb", "bf16", "f32"):
                expected = check(lib, scalar, blob, kind, 3, 0)
                geo = ToksImgGeo.from_buffer_copy(expected[0])
                assert (geo.resized_w, geo.resized_h) == shape
                assert check(lib, auto, blob, kind, 3, 255) == expected, (shape, resample, kind)
        finally:
            lib.toks_img_unload(auto)
            lib.toks_img_unload(scalar)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", type=Path, required=True)
    args = parser.parse_args()
    lib = bind_lib(str(args.lib.resolve()))
    config = Path(__file__).with_name("fixtures") / "qwen25vl.json"
    check_resize_ramp(lib, config)
    auto, scalar, _ = load_ctx_pair(lib, str(config))
    try:
        count = check_coded_fixtures(lib, auto, scalar)
        print(f"JPEG fixtures: {count} cases passed (pixels, RGB8, BF16, FP32; native and scalar)")
    finally:
        lib.toks_img_unload(auto)
        lib.toks_img_unload(scalar)


if __name__ == "__main__":
    main()
