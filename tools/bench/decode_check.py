#!/usr/bin/env python3
"""Check that one toks image library decodes every pinned image exactly as Pillow does, on every SIMD tier.

    python3 tools/bench/decode_check.py --lib build/<os>-<isa>/libtoks_img.so --fixtures "$TOKS_FIXTURES" \\
        [--format png,gif] [--sets grid-v1] [--independent]

For each file of the sets (tools/corpora/<set>.json, files under <fixtures>/<set>/) and each tier (the machine's SIMD
tier and scalar):

    pixels    toks_img_decode must give Pillow's mode, size and bytes for the first frame. Palette images must give
              Pillow's indexes and, expanded through the palette and its transparency, Pillow's RGBA. If Pillow
              refuses the file, toks must refuse it too.
    stream    PNG and JPEG: the row-by-row decode tokenization uses (toks_img_encode_rgb) must give the same RGB as
              resizing the full decoded frame (toks_img_resize_rgb) to the same size.
    tiers     scalar and SIMD must agree byte for byte.

Pillow is the reference because toks promises Hugging Face's output and Hugging Face opens images with Pillow.
--independent also decodes each PNG with OpenCV (libpng): with Pillow's conventions applied (16-bit truecolor keeps
the high byte), it must agree too, so a Pillow quirk is found rather than copied. JPEG has no single right answer
(IDCT and upsampling differ between decoders), so for JPEG OpenCV's difference is only reported.

A file Pillow refuses but toks decodes (arithmetic-coded JPEG: Pillow's libjpeg-turbo build leaves it out) needs
--independent: OpenCV must then decode it to the same pixels. Exit status 1 if any file differs. WebP needs libwebp at run time; on macOS without one, Pillow's copy is used.
"""
import argparse
import ctypes as C
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests/img"))
sys.path.insert(0, str(REPO / "tools/corpora"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from decode_ab import FORMATS, SETS, STREAM_CONFIG, STREAMED, sniff, webp_from_pillow
from image_corpus import manifest_path, verify
from img_abi import ToksImgGeo, ToksImgRaw, bind_lib, load_ctx_pair

TOKS_MODE = {"1": 1, "L": 2, "P": 3, "LA": 4, "RGB": 5, "RGBA": 6, "I;16": 7, "I;16B": 7, "I": 7, "CMYK": 8}
CHANNELS = {1: 1, 2: 1, 3: 1, 4: 2, 5: 3, 6: 4, 7: 2, 8: 4}


def pillow_ref(data):
    """(toks mode, w, h, pixel bytes, RGBA expansion or None, has tRNS) of frame 0, or None if Pillow refuses."""
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception:
        return None
    mode = TOKS_MODE.get(im.mode)
    if mode is None:
        return ("unmapped", im.mode)
    if im.mode == "1":
        pix = (np.asarray(im, np.uint8) * 255).tobytes()
    elif mode == 7:
        pix = np.asarray(im).astype("<u2").tobytes()
    else:
        pix = im.tobytes()
    rgba = np.asarray(im.convert("RGBA")).tobytes() if im.mode == "P" else None
    return (mode, im.width, im.height, pix, rgba, "transparency" in im.info)


def toks_decode(lib, ctx, data):
    raw = ToksImgRaw()
    rc = lib.toks_img_decode(ctx, data, len(data), C.byref(raw))
    if rc:
        return rc, None
    n = raw.w * raw.h * CHANNELS[raw.mode]
    pix = C.string_at(raw.pix, n)
    rgba = None
    if raw.mode == 3:
        pal = np.frombuffer(bytes(raw.pal), np.uint8).reshape(256, 4)
        rgba = pal[np.frombuffer(pix, np.uint8)].tobytes()
    out = (raw.mode, raw.w, raw.h, pix, rgba, bool(raw.has_trns))
    return 0, (out, raw)


def stream_vs_frame(lib, ctx, data, raw):
    """RGB from the streaming decode vs the full frame resized to the same size: None if equal, else a reason."""
    geo = ToksImgGeo()
    if lib.toks_img_geometry(ctx, raw.w, raw.h, C.byref(geo)) != 0:
        return None                                   # the config cannot size it (1000x1: aspect limit), so no stream
    need = lib.toks_img_encode_rgb(ctx, data, len(data), None, 0, C.byref(geo))
    if need <= 0:
        return f"stream route refused ({need}) a file the full decode accepts"
    if geo.padded_w != geo.resized_w or geo.padded_h != geo.resized_h:
        return None
    a = C.create_string_buffer(need)
    b = C.create_string_buffer(need)
    if lib.toks_img_encode_rgb(ctx, data, len(data), a, need, None) != need:
        return "stream route failed"
    rc = lib.toks_img_resize_rgb(ctx, C.byref(raw), geo.resized_w, geo.resized_h, b, geo.resized_w * 3)
    if rc:
        return f"resize of the full frame returned {rc}"
    if a.raw != b.raw:
        d = np.abs(np.frombuffer(a.raw, np.uint8).astype(int) - np.frombuffer(b.raw, np.uint8))
        return f"stream RGB differs from the full frame: {np.count_nonzero(d)} bytes, max {d.max()}"
    return None


def describe(got, want):
    if got[:3] != want[:3]:
        return f"mode/size toks {got[:3]} Pillow {want[:3]}"
    a, b = np.frombuffer(got[3], np.uint8), np.frombuffer(want[3], np.uint8)
    if len(a) != len(b):
        return f"length toks {len(a)} Pillow {len(b)}"
    if (a != b).any():
        d = np.abs(a.astype(int) - b)
        return f"pixels: {np.count_nonzero(d)} bytes differ, max {d.max()}, first at byte {int(np.argmax(d != 0))}"
    if got[4] != want[4]:
        return "palette or its transparency differs (RGBA expansion)"
    if got[5] != want[5] and got[0] in (1, 2, 7):   # toks keeps tRNS only where it can change RGB output
        return f"tRNS flag toks {got[5]} Pillow {want[5]}"
    return None


def independent_png(data, got):
    """OpenCV (libpng) vs toks for a PNG, with Pillow's conventions; None if equal or not comparable."""
    import cv2
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        return None                                   # damaged files Pillow accepts (bad Adler-32): libpng is stricter
    mode, w, h, pix, rgba, trns = got
    if trns and mode != 3:
        return None                                   # libpng turns a color key into alpha; Pillow keeps it apart
    if arr.ndim == 3:
        arr = arr[..., [2, 1, 0, 3][: arr.shape[2]]] if arr.shape[2] in (3, 4) else arr
        if mode in (2, 5, 7) and arr.shape[2] in (2, 4):
            arr = arr[..., :-1] if mode == 5 else arr[..., 0]   # tRNS on RGB: toks ignores it (see the header)
    if mode == 7:
        want = arr.astype("<u2").tobytes()
    else:
        if arr.dtype == np.uint16:
            arr = (arr >> 8).astype(np.uint8)
        want = arr.astype(np.uint8).tobytes()
    if mode == 3:
        mine = np.frombuffer(rgba, np.uint8).reshape(h, w, 4)
        mine = mine[..., : arr.shape[2]] if arr.ndim == 3 else mine[..., 0]
        return None if mine.tobytes() == want else "palette expansion differs from OpenCV"
    if mode == 4 and arr.ndim == 3:                   # OpenCV gives gray + alpha as BGRA
        want = np.stack([arr[..., 0], arr[..., 3]], axis=-1).tobytes()
    return None if pix == want else "pixels differ from OpenCV"


def opencv_only(data, got, fmt):
    """A file Pillow refuses and toks decodes (arithmetic-coded JPEG): OpenCV must decode it to the same pixels."""
    import cv2
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION)
    if arr is None:
        return "Pillow and OpenCV both refuse a file toks decodes"
    if fmt == "png":
        return independent_png(data, got)
    if got[0] == 8:
        # OpenCV only gives CMYK as BGR, and its CMYK -> RGB rounding is up to 2 levels from Pillow's (measured on the
        # CMYK JPEGs both read, where toks equals Pillow exactly); compare through Pillow's conversion within that.
        mine = np.asarray(Image.frombytes("CMYK", (got[1], got[2]), got[3]).convert("RGB")).astype(int)
        d = int(np.abs(mine - arr[..., ::-1]).max()) if arr.shape[:2] == mine.shape[:2] else 255
        return None if d <= 2 else f"CMYK differs from OpenCV by {d} levels after conversion"
    d = jpeg_vs_opencv(data, got)
    if d is None:
        return f"cannot compare mode {got[0]} with OpenCV"
    return None if d[0] == 0 else f"differs from OpenCV by up to {d[0]} levels on {d[1]:.1%} of bytes"


def jpeg_vs_opencv(data, got):
    import cv2
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION)
    mode, w, h, pix = got[:4]
    if arr is None or mode not in (2, 5):
        return None
    if arr.ndim == 3:
        arr = arr[..., ::-1]
    if arr.shape[:2] != (h, w):
        return None
    d = np.abs(np.frombuffer(pix, np.uint8).astype(int) - arr.reshape(-1))
    return int(d.max()), float(np.count_nonzero(d)) / d.size


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--fixtures", type=Path, default=os.environ.get("TOKS_FIXTURES"))
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--format", default="all")
    ap.add_argument("--groups", default="")
    ap.add_argument("--independent", action="store_true", help="also compare with OpenCV (needs opencv-python)")
    ap.add_argument("--out", type=Path, help="write one JSON line per file")
    args = ap.parse_args()
    if args.fixtures is None:
        ap.error("give --fixtures or set TOKS_FIXTURES")
    formats = FORMATS if args.format == "all" else tuple(args.format.split(","))
    groups = set(filter(None, args.groups.split(",")))
    if "webp" in formats:
        webp_from_pillow()
    lib = bind_lib(str(args.lib.resolve()))
    lib.toks_img_resize_rgb.argtypes = [C.c_void_p, C.POINTER(ToksImgRaw), C.c_uint32, C.c_uint32, C.c_void_p, C.c_uint64]
    lib.toks_img_resize_rgb.restype = C.c_int64
    auto, scalar, _ = load_ctx_pair(lib, str(STREAM_CONFIG))
    tally, failures, jpeg_diff = {}, [], []
    out = args.out.open("w") if args.out else None
    for name in args.sets.split(","):
        root, man = args.fixtures / name, manifest_path(name)
        verify(root, man)
        for e in json.loads(man.read_bytes())["images"]:
            if groups and e["group"] not in groups:
                continue
            data = (root / e["path"]).read_bytes()
            fmt = sniff(data)
            if fmt not in formats:
                continue
            want = pillow_ref(data)
            problems, results = [], []
            for tier, ctx in (("simd", auto), ("scalar", scalar)):
                rc, got = toks_decode(lib, ctx, data)
                results.append((rc, got))
                if want is None:
                    if rc == 0 and not args.independent:
                        problems.append(f"{tier}: decodes a file Pillow refuses (check it with --independent)")
                    elif rc == 0:
                        why = opencv_only(data, got[0], fmt)
                        if why:
                            problems.append(f"{tier}: {why}")
                elif want[0] == "unmapped":
                    problems.append(f"Pillow mode {want[1]} has no toks mode")
                elif rc:
                    problems.append(f"{tier}: refused ({rc}) a file Pillow decodes")
                else:
                    why = describe(got[0], want)
                    if why:
                        problems.append(f"{tier}: {why}")
                    if fmt in STREAMED:
                        why = stream_vs_frame(lib, ctx, data, got[1])
                        if why:
                            problems.append(f"{tier}: {why}")
            if all(rc == 0 for rc, _ in results) and results[0][1][0] != results[1][1][0]:
                problems.append("scalar and SIMD differ")
            first = results[0][1]
            if args.independent and first and want and fmt == "png" and not problems:
                why = independent_png(data, first[0])
                if why:
                    problems.append(f"independent: {why}")
            if args.independent and first and fmt == "jpeg":
                d = jpeg_vs_opencv(data, first[0])
                if d:
                    jpeg_diff.append((d, e["path"]))
            for _, got in results:
                if got:
                    lib.toks_img_raw_free(C.byref(got[1]))
            beyond = want is None and results[0][0] == 0
            status = "fail" if problems else ("beyond" if beyond else "refused" if want is None else "ok")
            t = tally.setdefault((name, e["group"]), {"ok": 0, "beyond": 0, "refused": 0, "fail": 0})
            t[status] += 1
            if problems:
                failures.append((e["path"], problems))
            if out:
                print(json.dumps(dict(set=name, group=e["group"], image=e["path"], format=fmt, status=status,
                                      problems=problems)), file=out)
    print(f"{'set / group':44s} {'exact':>5s} {'beyond':>6s} {'refused':>7s} {'fail':>5s}")
    for (name, group), t in sorted(tally.items()):
        print(f"{name + ' / ' + group:44s} {t['ok']:5d} {t['beyond']:6d} {t['refused']:7d} {t['fail']:5d}")
    print("exact: as Pillow on every tier. beyond: Pillow refuses it, toks decodes it exactly as OpenCV does. "
          "refused: Pillow and toks both refuse it.")
    if jpeg_diff:
        worst = max(jpeg_diff)
        exact = sum(d[0] == 0 for d, _ in jpeg_diff)
        print(f"JPEG vs OpenCV (information only): {exact}/{len(jpeg_diff)} identical; largest difference "
              f"{worst[0][0]} levels on {worst[0][1]:.1%} of bytes ({worst[1]})")
    for path, problems in failures:
        print(f"FAIL {path}: " + "; ".join(problems))
    print(f"{'FAIL' if failures else 'pass'}: {sum(t['ok'] for t in tally.values())} exact, "
          f"{sum(t['beyond'] for t in tally.values())} beyond Pillow, "
          f"{sum(t['refused'] for t in tally.values())} refused by both, {len(failures)} differ")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
