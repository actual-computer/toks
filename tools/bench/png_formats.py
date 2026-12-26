#!/usr/bin/env python3
"""tools/bench/png_formats.py: make the PNG format variants that tools/bench/png_ab.sh times next to the RGB/RGBA set.

    python3 tools/bench/png_formats.py <PNG set dir> <out dir>

The PNG set (screenshots, photos, charts; see docs/bench/png.md) is all 8-bit RGB and RGBA. This writes one file per
other PNG kind, each made from a picture of that set, so the content stays real:

    gray8_wiki_2160      8-bit grayscale      2160p wiki screenshot as gray (a scanned or gray document)
    gray8_photo_2160     8-bit grayscale      2160p photo as gray
    gray16_photo_2160    16-bit grayscale     2160p photo, low byte pseudo-random (sensor noise)
    gray1_wiki_1080      1-bit grayscale      1080p wiki screenshot, thresholded (a bilevel scan)
    la8_chart_2160       8-bit gray + alpha   2160p RGBA chart as gray + alpha
    pal8_github_2160     8-bit palette        2160p GitHub screenshot quantized to 256 colours (as pngquant does)
    pal4_deck_3187       4-bit palette        slide-deck chart quantized to 16 colours
    rgb16_photo_2160     16-bit RGB           2160p photo, low byte pseudo-random (sensor noise)
    rgba16_chart_2160    16-bit RGBA          2160p RGBA chart widened to 16 bits (v * 257, as editors save it)
    adam7_github_2160    8-bit RGB, Adam7     2160p GitHub screenshot, interlaced

Pillow writes the kinds it can (gray, 1-bit, LA, palette); the 16-bit RGB/RGBA and interlaced files come from the
writer below: per-row adaptive filter choice (least sum of absolute differences, libpng's default), zlib level 6,
IDAT in 64 KiB chunks. The output is deterministic, so a log's PNG sha256 lines identify it.
"""
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

ADAM7 = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2))


def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def filter_rows(rows, bpp):
    """rows: uint8 array (h, row bytes). Returns the filtered stream, one filter byte per row."""
    out = []
    prev = np.zeros(rows.shape[1], np.int16)
    for r in rows.astype(np.int16):
        a = np.concatenate((np.zeros(bpp, np.int16), r[:-bpp]))
        c = np.concatenate((np.zeros(bpp, np.int16), prev[:-bpp]))
        p = a + prev - c
        pa, pb, pc = np.abs(p - a), np.abs(p - prev), np.abs(p - c)
        paeth = np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, prev, c))
        cands = (r, r - a, r - prev, r - ((a + prev) >> 1), r - paeth)
        best = min(range(5), key=lambda f: int(np.abs(cands[f].astype(np.int8).astype(np.int16)).sum()))
        out.append(bytes((best,)) + (cands[best] & 0xFF).astype(np.uint8).tobytes())
        prev = r
    return b"".join(out)


def write_png(path, pix, ctype, depth, interlace=False):
    """pix: (h, w, channels) uint8 or uint16 array."""
    h, w, ch = pix.shape
    bpp = ch * depth // 8
    data = pix.astype(">u2").view(np.uint8).reshape(h, w, ch * 2) if depth == 16 else pix
    passes = ADAM7 if interlace else ((0, 0, 1, 1),)
    raw = b""
    for x0, y0, dx, dy in passes:
        sub = data[y0::dy, x0::dx]
        if sub.shape[0] and sub.shape[1]:
            raw += filter_rows(sub.reshape(sub.shape[0], -1), bpp)
    z = zlib.compress(raw, 6)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, int(interlace)))
    png += b"".join(chunk(b"IDAT", z[i:i + 65536]) for i in range(0, len(z), 65536))
    path.write_bytes(png + chunk(b"IEND", b""))


def noisy16(img8, seed):
    rng = np.random.default_rng(seed)
    hi = np.asarray(img8, np.uint16)
    return (hi << 8) | rng.integers(0, 256, hi.shape, np.uint16)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)

    def load(name):
        return Image.open(src / f"{name}.png")

    wiki, photo, github = load("shot_wiki_2160"), load("photo_2160").convert("RGB"), load("shot_github_2160")
    chart, deck = load("chart_rgba_2160").convert("RGBA"), load("deck_chart_3187").convert("RGB")

    wiki.convert("L").save(out / "gray8_wiki_2160.png")
    photo.convert("L").save(out / "gray8_photo_2160.png")
    Image.fromarray(noisy16(photo.convert("L"), 1)).save(out / "gray16_photo_2160.png")
    load("shot_wiki_1080").convert("L").point(lambda v: 255 if v >= 160 else 0).convert("1").save(
        out / "gray1_wiki_1080.png")
    chart.convert("LA").save(out / "la8_chart_2160.png")
    github.convert("RGB").quantize(256, dither=Image.Dither.NONE).save(out / "pal8_github_2160.png")
    deck.quantize(16, dither=Image.Dither.NONE).save(out / "pal4_deck_3187.png", bits=4)
    write_png(out / "rgb16_photo_2160.png", noisy16(photo, 2), 2, 16)
    write_png(out / "rgba16_chart_2160.png", np.asarray(chart, np.uint16) * 257, 6, 16)
    write_png(out / "adam7_github_2160.png", np.asarray(github.convert("RGB")), 2, 8, interlace=True)

    for p in sorted(out.glob("*.png")):
        with Image.open(p) as im:
            hdr = p.read_bytes()[16:29]
            w, h, depth, ctype, _, _, lace = struct.unpack(">IIBBBBB", hdr)
            print(f"{p.name:24s} {w}x{h} depth {depth} ctype {ctype} interlace {lace} mode {im.mode} "
                  f"{p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
