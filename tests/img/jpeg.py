#!/usr/bin/env python3
"""Check raw bytes and streamed tensors on large JPEGs with odd MCU and tile edges.

Run with --lib path/to/libtoks_img --config path/to/qwen25vl.json.
Requires Pillow and NumPy. Use --without-libjpeg to exercise the standalone decoders against Pillow.
"""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import argparse
import ctypes as C
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from parity import ToksImgGeo, ToksImgHead, ToksImgRaw, bind_lib, load_ctx_pair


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


def check_concurrent_processors(lib, config, survivor):
    # Each worker decodes with its own processor while others create and release theirs.
    pixels = np.random.default_rng(73).integers(256, size=(129, 133, 3), dtype=np.uint8)
    cases = []
    for optimized in (False, True):
        stream = io.BytesIO()
        Image.fromarray(pixels).save(stream, "JPEG", optimize=optimized)
        digest = hashlib.sha256(Image.open(io.BytesIO(stream.getvalue())).tobytes()).digest()
        cases.append((stream.getvalue(), ((133, 129, 5, 2), digest)))

    start = Barrier(4, timeout=30)

    def worker():
        start.wait()
        for _ in range(4):
            ctx = C.c_void_p()
            assert lib.toks_img_load(C.byref(ctx), str(config).encode(), None) == 0
            try:
                for blob, expected in cases:
                    assert check(lib, ctx, blob, "decode", 3, 0) == expected
            finally:
                lib.toks_img_unload(ctx)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker) for _ in range(4)]
        for future in futures:
            future.result()
    for blob, expected in cases:
        assert check(lib, survivor, blob, "decode", 3, 0) == expected


def check_padded_jpeg(lib):
    config = {"image_processor_type": "Glm5NextImageProcessor", "resize_mode": "pad",
              "patch_size": 14, "merge_size": 2, "temporal_patch_size": 2,
              "min_pixels": 784, "max_pixels": 12544000,
              "image_mean": [0.5] * 3, "image_std": [0.5] * 3}
    auto, scalar, _ = load_ctx_pair(lib, json.dumps(config), is_mem=True)
    try:
        pixels = np.random.default_rng(64).integers(256, size=(119, 191, 3), dtype=np.uint8)
        for mode in ("L", "RGB"):
            jpeg = io.BytesIO()
            Image.fromarray(pixels).convert(mode).save(jpeg, "JPEG", subsampling=1)
            # PNG supplies exactly the same decoded pixels through another row reader.
            png = io.BytesIO()
            Image.open(io.BytesIO(jpeg.getvalue())).convert("RGB").save(png, "PNG")
            for kind in ("rgb", "bf16", "f32"):
                expected = check(lib, scalar, png.getvalue(), kind, 3, 0)
                geo = ToksImgGeo.from_buffer_copy(expected[0])
                assert (geo.resized_w, geo.resized_h) == (191, 119) and geo.pad_right and geo.pad_bottom
                assert check(lib, auto, jpeg.getvalue(), kind, len(mode), 255) == expected, (mode, kind)
    finally:
        lib.toks_img_unload(auto)
        lib.toks_img_unload(scalar)


def check_lossless_predictors(lib, auto, scalar):
    # A 4x3 grayscale frame. Each Huffman symbol is the one-bit code 0
    # for category 1. The following bit selects a difference of +1 or -1.
    frame = bytes.fromhex("ffd8 ffc3 000b 08 0003 0004 01 01 11 00")
    table = bytes.fromhex("ffc4 0014 00 01") + bytes(15) + b"\x01"
    scan = bytes.fromhex("ffda 0008 01 01 00")
    entropy = bytes.fromhex("41 14 45 ffd9")
    expected = (
        "81807f808081828181808182", "81807f808081807f81808180",
        "81807f808082817e817f8382", "81807f808080808081808182",
        "81807f808080807f81808181", "81807f808080807f817f8080",
        "81807f808081817f81808181",
    )
    for predictor, pixels in enumerate(expected, 1):
        blob = frame + table + scan + bytes((predictor, 0, 0)) + entropy
        digest = hashlib.sha256(bytes.fromhex(pixels)).digest()
        for ctx in (auto, scalar):
            assert check(lib, ctx, blob, "decode", 1, 0) == ((4, 3, 2, 2), digest), predictor


def check_lossless_category_tables(lib, auto, scalar):
    # Predictor 1 accumulates differences along this single grayscale row.
    differences = (0, 1, -1, 2, -3, 0, 3) * 6 + (1,)
    pixels = bytearray()
    value = 128
    for diff in differences:
        value = (value + diff) & 255
        pixels.append(value)
    frame = bytes.fromhex("ffd8 ffc3 000b 08 0001") + len(pixels).to_bytes(2, "big") + bytes.fromhex("01 01 11 00")
    scan = bytes.fromhex("ffda 0008 01 01 00 01 00 00")
    expected = ((len(pixels), 1, 2, 2), hashlib.sha256(pixels).digest())
    for width, categories in ((2, (0, 1, 2)), (3, (0, 1, 2)), (4, (0, 1, 2)), (3, (2, 0, 1))):
        counts = bytearray(16)
        counts[width - 1] = len(categories)
        table = bytes.fromhex("ffc4 0016 00") + counts + bytes(categories)
        bits = ""
        for diff in differences:
            category = abs(diff).bit_length()
            bits += format(categories.index(category), f"0{width}b")
            if category:
                bits += format(diff if diff > 0 else (1 << category) - 1 + diff, f"0{category}b")
        bits += "1" * (-len(bits) % 8)
        data = int(bits, 2).to_bytes(len(bits) // 8, "big").replace(b"\xff", b"\xff\x00")
        blob = frame + table + scan + data + bytes.fromhex("ffd9")
        for ctx in (auto, scalar):
            assert check(lib, ctx, blob, "decode", 1, 0) == expected, (width, categories)


def check_coded_fixtures(lib, auto, scalar):
    fixtures = Path(__file__).with_name("fixtures")
    # Arithmetic transcodes preserve the source DCT coefficients. The lossless
    # fixtures use predictor 4, a two-bit point transform and restart intervals.
    for name, w, h, mode, channels, sha in (
        ("lossless-gray.jpg", 41, 17, 2, 1, "7c0b7f68706f8ac28b36b5abf8fe27b61af0a6282f182a830eb7ba7b5b149b75"),
        ("lossless-rgb.jpg", 41, 17, 5, 3, "76118d9af4ab82c31a9d2720b909644f554930dc851d2c6ec4e8f8040fc5c545"),
        ("arithmetic-progressive.jpg", 41, 17, 5, 3, "0fa7a1b4b8853aac400bfc926f4ed435b3f92a2768c643e71273a9024c8f38a3"),
        ("arithmetic-cmyk.jpg", 41, 17, 8, 4, "fb25d1e55c3f2f2fdce165e1b7213eca07977b3c481bb3dadead116061522abd"),
        ("extraneous-data.jpg", 16, 16, 5, 3, "001671073b43bceefb1e6bdf8294a2cd22875165b63276058602dcf8caaf008e"),
        ("mjpeg.jpg", 41, 17, 5, 3, "0fa7a1b4b8853aac400bfc926f4ed435b3f92a2768c643e71273a9024c8f38a3"),
        ("partial_progressive.jpg", 4, 4, 5, 3, "4c7db9bc4b333b931c027e610ac6a67dcb4dfe54327788a205ded389feee7a0c"),
        ("progressive-missing-dc.jpg", 8, 8, 2, 1, "028ce0f404c7c0fd36b0d6ae9fae0fe53a67269c016ea3320ffff0a555fec078"),
    ):
        blob = (fixtures / name).read_bytes()
        expected = ((w, h, mode, 2), bytes.fromhex(sha))
        for ctx in (auto, scalar):
            assert check(lib, ctx, blob, "decode", channels, 0) == expected, name
        for kind in ("rgb", "bf16", "f32"):
            assert check(lib, auto, blob, kind, channels, 255) == check(lib, scalar, blob, kind, channels, 0), name


def check_without_libjpeg(lib, auto, scalar, info):
    rng = np.random.default_rng(422)
    count = 0
    for w, h in ((1, 1), (3, 9), (17, 9), (193, 119)):
        img = Image.fromarray(rng.integers(256, size=(h, w, 3), dtype=np.uint8))
        for mode, sampling in (("L", 0), ("RGB", 0), ("RGB", 1), ("RGB", 2)):
            src = img.convert(mode)
            for optimized in (False, True):
                stream = io.BytesIO()
                src.save(stream, "JPEG", quality=93, subsampling=sampling, optimize=optimized,
                         restart_marker_blocks=3)
                blob = stream.getvalue()
                if optimized:
                    # Conventional component IDs suffice even without JFIF.
                    assert blob[2:4] == b"\xff\xe0"
                    blob = blob[:2] + blob[4 + int.from_bytes(blob[4:6], "big"):]
                if count == 0:
                    assert info.codecs & 2, "JPEG must be available on every CPU"
                ref = Image.open(io.BytesIO(blob))
                expected = ((w, h, 2 if mode == "L" else 5, 2), hashlib.sha256(ref.tobytes()).digest())
                for ctx in (scalar, auto):
                    assert check(lib, ctx, blob, "decode", len(mode), 0) == expected, (w, h, mode, sampling)
                png = io.BytesIO()
                ref.save(png, "PNG")
                for kind in ("rgb", "bf16", "f32"):
                    assert check(lib, auto, blob, kind, len(mode), 255) == check(
                        lib, scalar, png.getvalue(), kind, len(mode), 0), (w, h, mode, sampling, kind)
                if w == 193:
                    fn = lib.toks_img_encode_f32
                    geo = ToksImgGeo()
                    n = fn(auto, blob, len(blob), None, 0, C.byref(geo))
                    guard = C.create_string_buffer(b"unchanged")
                    assert fn(auto, blob, len(blob), guard, n - 1, C.byref(geo)) == -8
                    assert geo.tensor_elems == n and guard.value == b"unchanged"
                    assert fn(auto, blob, len(blob) // 2, None, 0, None) < 0
                count += 1
    # Custom Huffman scans with no restart markers cross both lookup-size
    # boundaries. A high-contrast patch exercises wider block reconstruction.
    texture = rng.integers(256, size=(364, 361, 3), dtype=np.uint8)
    texture[32:64, 32:64] = 255 * (texture[32:64, 32:64] > 127)
    for w, h in ((255, 257), (256, 257), (361, 363), (361, 364)):
        stream = io.BytesIO()
        Image.fromarray(texture[:h, :w]).save(stream, "JPEG", quality=91, optimize=True, subsampling=2)
        blob = stream.getvalue()
        decoded = Image.open(io.BytesIO(blob))
        expected = ((w, h, 5, 2), hashlib.sha256(decoded.tobytes()).digest())
        assert check(lib, auto, blob, "decode", 3, 0) == expected, (w, h)
        png = io.BytesIO()
        decoded.save(png, "PNG")
        for kind in ("rgb", "bf16", "f32"):
            assert check(lib, auto, blob, kind, 3, 255) == check(lib, scalar, png.getvalue(), kind, 3, 0), (w, h, kind)
        count += 1
    # Moderately compressed large images exercise the dense AVX2 reader.
    # Flat runs meet a textured stripe on both MCU-aligned and odd edges.
    large = np.empty((1023, 1031, 3), dtype=np.uint8)
    large[:] = [25, 119, 203]
    large[511:] = [177, 51, 9]
    large[:, 449:569] = rng.integers(256, size=(1023, 120, 3), dtype=np.uint8)
    for sampling in (0, 1, 2):
        stream = io.BytesIO()
        Image.fromarray(large).save(stream, "JPEG", quality=95, subsampling=sampling)
        blob = stream.getvalue()
        oracle = Image.open(io.BytesIO(blob))
        digest = hashlib.sha256(oracle.tobytes()).digest()
        assert check(lib, auto, blob, "decode", 3, 0)[1] == digest, sampling
        png = io.BytesIO()
        oracle.save(png, "PNG")
        for kind in ("rgb", "bf16", "f32"):
            assert check(lib, auto, blob, kind, 3, 255) == check(lib, scalar, png.getvalue(), kind, 3, 0), sampling
        count += 1
    # Some encoders leave padding, including a stuffed FF, between segments.
    # The next marker still defines the same image and its dimensions.
    stream = io.BytesIO()
    img.save(stream, "JPEG")
    original = stream.getvalue()
    first = 4 + int.from_bytes(original[4:6], "big")
    padded = original[:first] + bytes.fromhex("00 ff00 00") + original[first:]
    header = ToksImgHead()
    assert lib.toks_img_sniff(padded, len(padded), C.byref(header)) == 0
    assert (header.width, header.height) == img.size
    for ctx in (scalar, auto):
        for kind in ("decode", "f32", "bf16"):
            assert check(lib, ctx, padded, kind, 3, 255) == check(lib, ctx, original, kind, 3, 0)
    count += 1
    for mode in ("RGB", "L", "CMYK"):
        for progressive in (False, True):
            stream = io.BytesIO()
            img.convert(mode).save(stream, "JPEG", progressive=progressive, restart_marker_blocks=3)
            blob = stream.getvalue()
            ref = Image.open(io.BytesIO(blob))
            digest = hashlib.sha256(ref.tobytes()).digest()
            for ctx in (auto, scalar):
                assert check(lib, ctx, blob, "decode", len(mode), 0)[1] == digest
            for kind in ("rgb", "bf16", "f32"):
                assert check(lib, auto, blob, kind, len(mode), 255) == check(lib, scalar, blob, kind, len(mode), 0)
            count += 1
    # Extended sequential frames can use a 16-bit AC or DC multiplier.
    # Exercise both the streaming and portable paths, with custom Huffman codes.
    for dc in (7, 257):
        quant = [dc] + [7, 269, 17] * 21
        encoded = io.BytesIO()
        img.save(encoded, "JPEG", qtables=[quant], optimize=True, subsampling=1)
        blob = encoded.getvalue()
        assert b"\xff\xc1" in blob
        ref = Image.open(io.BytesIO(blob))
        digest = hashlib.sha256(ref.tobytes()).digest()
        for ctx in (auto, scalar):
            assert check(lib, ctx, blob, "decode", 3, 0)[1] == digest, dc
        for kind in ("rgb", "bf16", "f32"):
            assert check(lib, auto, blob, kind, 3, 255) == check(lib, scalar, blob, kind, 3, 0), (dc, kind)
        count += 1
    # The Adobe transform byte selects YCCK for a four-component frame.
    # Reinterpret valid component samples and compare the conversion with Pillow.
    encoded = io.BytesIO()
    img.convert("CMYK").save(encoded, "JPEG", quality=89, subsampling=2)
    ycck = bytearray(encoded.getvalue())
    adobe = ycck.index(b"Adobe")
    assert ycck[adobe + 11] == 0
    ycck[adobe + 11] = 2
    ycck = bytes(ycck)
    raw = Image.open(io.BytesIO(ycck))
    digest = hashlib.sha256(raw.tobytes()).digest()
    for ctx in (auto, scalar):
        assert check(lib, ctx, ycck, "decode", 4, 0)[1] == digest
    count += 1
    print(f"{count} standalone JPEG variants passed raw, RGB8, BF16 and FP32 parity")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path(__file__).with_name("fixtures") / "qwen25vl.json")
    ap.add_argument("--without-libjpeg", action="store_true")
    args = ap.parse_args()
    lib = bind_lib(str(args.lib.resolve()))
    auto, scalar, info = load_ctx_pair(lib, str(args.config))
    check_lossless_predictors(lib, auto, scalar)
    check_lossless_category_tables(lib, auto, scalar)
    check_coded_fixtures(lib, auto, scalar)
    if args.without_libjpeg:
        check_concurrent_processors(lib, args.config, auto)
        try:
            check_without_libjpeg(lib, auto, scalar, info)
            check_padded_jpeg(lib)
        finally:
            lib.toks_img_unload(auto)
            lib.toks_img_unload(scalar)
        return
    check_padded_jpeg(lib)
    rng = np.random.default_rng(81024)
    a = np.zeros((1027, 1031, 3), np.uint8)
    a[:, :311] = (22, 153, 211)
    a[18:, 800:] = rng.integers(256, size=a[18:, 800:].shape, dtype=np.uint8)
    rgb = Image.fromarray(a)
    cases = [(rgb, dict(subsampling=k)) for k in (0, 1, 2)]
    cases.extend((rgb.convert(mode), dict(quality=100, subsampling=k, optimize=opt))
                 for mode, k, opt in (("L", 0, False), ("RGB", 1, False), ("RGB", 0, True), ("RGB", 2, False)))
    cases += [(Image.fromarray(rng.integers(256, size=a.shape, dtype=np.uint8)), dict(quality=98)),
              (rgb, dict(optimize=True)), (rgb, dict(progressive=True)),
              (rgb, dict(restart_marker_blocks=4)), (rgb.convert("L"), {}), (rgb.convert("CMYK"), {})]
    # Smooth 8x8 blocks exercise the sparse IDCT. Alternating chroma at MCU
    # boundaries makes stale ring rows visible, including at the odd right edge.
    y, x = np.indices((1033, 1049))
    luma = 76 + 3 * (x % 8) + 2 * (y % 8)
    band = ((y // 16) % 2) * 29
    ramp = np.stack((luma + band, luma, luma + 29 - band), axis=-1).astype(np.uint8)
    smooth = Image.fromarray(ramp)
    cases.extend((smooth, dict(subsampling=k)) for k in (0, 2))
    cases.extend((smooth, dict(restart_marker_blocks=k)) for k in (1, 257))
    # A horizontal and vertical gradient plus a mixed frequency tests both
    # rounding passes of the sparse IDCT in sequential and progressive scans.
    y, x = np.indices((91, 125))
    phase = (np.arange(8) + 0.5) * np.pi / 8
    u, v = phase[x % 8], phase[y % 8]
    samples = 128 + 39 * np.cos(3 * u) - 31 * np.cos(2 * v) + 17 * np.cos(u) * np.cos(v)
    cross = Image.fromarray(np.rint(samples).astype(np.uint8))
    cases.extend((cross, dict(quality=94, progressive=p, restart_marker_blocks=3)) for p in (False, True))
    # Even widths can end in a partial SIMD group. Keep the last chroma
    # sample distinct so clamping it to the neighboring sample is observable.
    edge = ramp[:338, :600].copy()
    edge[:, -2:] = (231, 13, 75)
    cases.append((Image.fromarray(edge), dict(subsampling=2)))
    # The first band is flat enough to enable repeated RGB spans. Change
    # chroma at tile and band edges, including the partial final tile.
    y, x = np.indices((1025, 1041))
    checker = ((x // 16 + y // 16) % 2).astype(bool)
    bands = np.where(checker[..., None], [201, 43, 86], [28, 166, 91]).astype(np.uint8)
    bands[16:, 63::128, 2] = (y[16:, 63::128] % 251).astype(np.uint8)
    tiled = Image.fromarray(bands)
    cases.extend((tiled, dict(subsampling=k, restart_marker_blocks=5)) for k in (0, 2))
    # Progressive 4:2:0 keeps two block rows for chroma interpolation. The last
    # row and column are partial, and both colors change at block boundaries.
    cases.append((tiled, dict(subsampling=2, progressive=True, restart_marker_blocks=5)))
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
                    ref = check(lib, scalar, blob[:cut], kind, len(image.getbands()), 0, allow_error=True)
                    # Some raw streams have decoded all rows before the missing EOI.
                    if cut == len(blob) // 2:
                        assert isinstance(ref, int) and ref < 0, (image.mode, opts, kind)
                    assert ref == check(lib, auto, blob[:cut], kind, len(image.getbands()), 255, allow_error=True)
        print(f"{len(cases)} JPEG variants passed raw, RGB8, BF16, FP32 and truncation checks")
    finally:
        lib.toks_img_unload(auto)
        lib.toks_img_unload(scalar)


if __name__ == "__main__":
    main()
