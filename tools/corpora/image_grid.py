#!/usr/bin/env python3
"""Make the generated image grid: one file for each case the PNG, GIF and WebP specs allow, from fixed seeds.

    python3 tools/corpora/image_grid.py <out dir> [--manifest tools/corpora/grid-v1.json]

Real images (tools/corpora/images-v2.json, png-extra-v1.json) show how fast we are on what people send. This grid
covers the rest systematically, so a code path no real image happens to reach is still decoded and timed:

    png-conformance   every PNG color type and bit depth (15), plain and Adam7 interlaced, each row filter alone
                      and the per-row choice an encoder makes, at sizes from 1x1 to 257x65 (widths that end mid
                      byte and mid vector), plus tRNS, one IDAT per row, stored (level 0) and level 9 zlib
    png-kinds-1080p   the same 15 kinds at 1920x1080 for timing, screenshot-like content, plus photo-like content
                      for the 8 and 16-bit truecolor and gray kinds, and Adam7 for 8-bit RGB and RGBA
    gif-conformance   2, 16 and 256 colors, interlaced, transparent, odd sizes, animations (frame 0 is what is
                      decoded) with each disposal method, sub-rectangle frames and local color tables
    gif-1080p         static and animated 1920x1080 screens
    webp-conformance  lossy and lossless, with and without alpha, odd sizes, animated
    webp-1080p        the same at 1920x1080

PNG files are written by the small encoder below (Pillow cannot pick row filters); GIF and WebP by Pillow. Encoders
change bytes between versions, so the committed manifest pins every file by SHA-256 and records the versions used:
regenerate only to make a new grid version, and share the files themselves through the fixtures archive.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import zlib

import numpy as np
from PIL import Image, features

VERSION = "toks-grid-v1"
SEED = 20261211

# PNG color type -> (name, samples per pixel, allowed bit depths)
PNG_KINDS = {0: ("gray", 1, (1, 2, 4, 8, 16)), 2: ("rgb", 3, (8, 16)), 3: ("pal", 1, (1, 2, 4, 8)),
             4: ("la", 2, (8, 16)), 6: ("rgba", 4, (8, 16))}
FILTERS = ("none", "sub", "up", "avg", "paeth", "adaptive")
ADAM7 = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2))


# ---- content ------------------------------------------------------------------------------------------------------

def photo(rng, w, h, channels, depth):
    """Smooth gradients and soft blobs plus sensor-like noise: compresses like a photo."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    out = np.zeros((h, w, channels))
    for c in range(channels):
        f = rng.uniform(0.5, 3.0, 4) / max(w, h)
        p = rng.uniform(0, 2 * np.pi, 4)
        out[..., c] = (np.sin(2 * np.pi * f[0] * x + p[0]) + np.sin(2 * np.pi * f[1] * y + p[1])
                       + 0.5 * np.sin(2 * np.pi * (f[2] * x + f[3] * y) + p[2]))
    out = (out - out.min()) / max(np.ptp(out), 1e-9)
    top = (1 << depth) - 1
    noise = rng.normal(0, 0.02, out.shape)
    return np.clip(np.rint((out + noise) * top), 0, top).astype(np.uint16 if depth == 16 else np.uint8)


def screen(rng, w, h, channels, depth):
    """Flat background, panels, and rows of short dark strokes like text: compresses like a screenshot."""
    top = (1 << depth) - 1
    img = np.full((h, w, channels), top, np.int64)
    for _ in range(max(1, w * h // 40000)):
        x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
        x1, y1 = min(w, x0 + int(rng.integers(8, max(9, w // 3)))), min(h, y0 + int(rng.integers(4, max(5, h // 4))))
        img[y0:y1, x0:x1] = rng.integers(0, top + 1, channels)
    line = max(2, h // 60)
    for y0 in range(line, h - line, 2 * line):
        x = int(rng.integers(0, max(1, w // 10)))
        while x < w:
            n = int(rng.integers(2, 12))
            img[y0:y0 + line - 1, x:x + n] = rng.integers(0, max(1, top // 3), channels)
            x += n + int(rng.integers(1, 6))
    if channels in (2, 4):                      # alpha: opaque panels, a soft edge, a few clear holes
        img[..., -1] = top
        img[: h // 3, :, -1] = np.linspace(0, top, w, dtype=np.int64)[None, :]
        img[h // 2: h // 2 + max(1, h // 20), : w // 2, -1] = 0
    return img.astype(np.uint16 if depth == 16 else np.uint8)


# ---- PNG writer with row filter control ---------------------------------------------------------------------------

def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def pack_rows(samples, depth):
    """(h, w, c) samples -> (h, row bytes) uint8, PNG byte order."""
    h, w, c = samples.shape
    if depth == 16:
        return samples.astype(">u2").view(np.uint8).reshape(h, w * c * 2)
    if depth == 8:
        return samples.astype(np.uint8).reshape(h, w * c)
    per = 8 // depth
    flat = samples.reshape(h, w * c).astype(np.uint8)
    pad = (-flat.shape[1]) % per
    flat = np.pad(flat, ((0, 0), (0, pad)))
    flat = flat.reshape(h, -1, per)
    shifts = np.array([8 - depth * (i + 1) for i in range(per)], np.uint8)
    return np.bitwise_or.reduce(flat << shifts, axis=2).astype(np.uint8)


def filter_rows(rows, bpp, how):
    """Filter every row; 'adaptive' picks per row the filter with the least sum of absolute values (as libpng)."""
    h, n = rows.shape
    raw = rows.astype(np.int16)
    up = np.vstack([np.zeros((1, n), np.int16), raw[:-1]])
    left = np.hstack([np.zeros((h, bpp), np.int16), raw[:, :-bpp]]) if n > bpp else np.zeros_like(raw)
    upleft = np.hstack([np.zeros((h, bpp), np.int16), up[:, :-bpp]]) if n > bpp else np.zeros_like(raw)
    p = left + up - upleft
    pa, pb, pc = np.abs(p - left), np.abs(p - up), np.abs(p - upleft)
    paeth = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, up, upleft))
    cand = [raw, raw - left, raw - up, raw - (left + up) // 2, raw - paeth]
    cand = [(c & 0xFF).astype(np.uint8) for c in cand]
    if how == "adaptive":
        cost = np.stack([np.minimum(c, 256 - c.astype(np.int16)).sum(axis=1) for c in cand])
        pick = cost.argmin(axis=0)
    elif how == "cycle":
        pick = np.arange(h) % 5
    else:
        pick = np.full(h, FILTERS.index(how))
    body = np.stack([cand[k][i] for i, k in enumerate(pick)]) if h else np.zeros((0, n), np.uint8)
    return np.hstack([pick.astype(np.uint8)[:, None], body])


def png_bytes(samples, ctype, depth, *, interlace=0, filt="adaptive", level=6, idat_rows=0, plte=None, trns=None):
    h, w, c = samples.shape
    bpp = max(1, c * depth // 8)
    if interlace:
        parts = []
        for x0, y0, dx, dy in ADAM7:
            sub = samples[y0::dy, x0::dx]
            if sub.shape[0] and sub.shape[1]:
                parts.append(filter_rows(pack_rows(sub, depth), bpp, filt))
        data = b"".join(p.tobytes() for p in parts)
    else:
        data = filter_rows(pack_rows(samples, depth), bpp, filt).tobytes()
    z = zlib.compress(data, level)
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, interlace))
    if plte is not None:
        out += chunk(b"PLTE", plte)
    if trns is not None:
        out += chunk(b"tRNS", trns)
    step = max(1, len(z) // max(1, h)) if idat_rows else len(z) or 1
    for i in range(0, max(len(z), 1), step):
        out += chunk(b"IDAT", z[i:i + step])
    return out + chunk(b"IEND", b"")


def png_case(rng, w, h, ctype, depth, content, **kw):
    name, channels, _ = PNG_KINDS[ctype]
    if ctype == 3:
        colors = 1 << depth
        samples = (content(rng, w, h, 1, 8).astype(np.int64) * colors // 256).astype(np.uint8)
        pal = rng.integers(0, 256, (colors, 3), dtype=np.uint8)
        kw.setdefault("plte", pal.tobytes())
        if kw.pop("with_trns", False):
            kw["trns"] = bytes(rng.integers(0, 256, colors // 2 + 1, dtype=np.uint8))
        return png_bytes(samples, ctype, depth, **kw)
    samples = content(rng, w, h, channels, depth)
    if kw.pop("with_trns", False):
        if ctype == 0:
            kw["trns"] = struct.pack(">H", int(samples[0, 0, 0]))
        elif ctype == 2:
            kw["trns"] = struct.pack(">HHH", *(int(v) for v in samples[0, 0]))
    return png_bytes(samples, ctype, depth, **kw)


# ---- the grid -----------------------------------------------------------------------------------------------------

def png_cases(rng):
    sizes = ((1, 1), (5, 3), (33, 17), (257, 65))
    for ctype, (name, _, depths) in PNG_KINDS.items():
        for depth in depths:
            kind = f"{name}{depth}"
            for lace in (0, 1):
                for filt in FILTERS:
                    for w, h in sizes:
                        tag = f"{kind}_{'adam7' if lace else 'plain'}_{filt}_{w}x{h}"
                        yield "png-conformance", f"png/conformance/{tag}.png", lambda w=w, h=h, c=ctype, d=depth, i=lace, f=filt: \
                            png_case(rng, w, h, c, d, screen, interlace=i, filt=f)
            for extra, kw in (("trns", dict(with_trns=True)), ("idat-per-row", dict(idat_rows=1)),
                              ("stored", dict(level=0)), ("level9", dict(level=9)), ("cycle", dict(filt="cycle"))):
                if extra == "trns" and ctype not in (0, 2, 3):
                    continue
                yield "png-conformance", f"png/conformance/{kind}_plain_{extra}_257x65.png", \
                    lambda c=ctype, d=depth, kw=kw: png_case(rng, 257, 65, c, d, screen, **kw)
            yield "png-kinds-1080p", f"png/kinds/{kind}_screen_1080.png", \
                lambda c=ctype, d=depth: png_case(rng, 1920, 1080, c, d, screen)
            if ctype in (0, 2, 6) and depth in (8, 16):
                yield "png-kinds-1080p", f"png/kinds/{kind}_photo_1080.png", \
                    lambda c=ctype, d=depth: png_case(rng, 1920, 1080, c, d, photo)
            if ctype in (2, 6) and depth == 8:
                yield "png-kinds-1080p", f"png/kinds/{kind}_screen_1080_adam7.png", \
                    lambda c=ctype, d=depth: png_case(rng, 1920, 1080, c, d, screen, interlace=1)


def pil_bytes(img, fmt, **kw):
    buf = io.BytesIO()
    img.save(buf, fmt, **kw)
    return buf.getvalue()


def rgb_image(rng, w, h, content, alpha=False):
    return Image.fromarray(content(rng, w, h, 4 if alpha else 3, 8), "RGBA" if alpha else "RGB")


def gif_frames(rng, w, h, n, colors):
    base = rgb_image(rng, w, h, screen)
    frames = [base.quantize(colors, dither=Image.Dither.NONE)]
    for i in range(1, n):
        f = base.copy()
        x0, y0 = (i * w) // (2 * n), (i * h) // (2 * n)
        f.paste(rgb_image(rng, max(1, w // 3), max(1, h // 3), photo), (x0, y0))
        frames.append(f.quantize(colors, dither=Image.Dither.NONE))
    return frames


def anim_gif(frames, **kw):
    return pil_bytes(frames[0], "GIF", save_all=True, append_images=frames[1:], duration=50, **kw)


def gif_cases(rng):
    for colors in (2, 16, 256):
        for w, h in ((1, 1), (33, 17), (640, 480)):
            for lace in (False, True):
                for trns in (False, True):
                    tag = f"c{colors}_{w}x{h}{'_interlaced' if lace else ''}{'_trns' if trns else ''}"
                    kw = dict(interlace=lace, optimize=False)
                    if trns:
                        kw["transparency"] = 0
                    yield "gif-conformance", f"gif/conformance/{tag}.gif", \
                        lambda w=w, h=h, colors=colors, kw=kw: pil_bytes(gif_frames(rng, w, h, 1, colors)[0], "GIF", **kw)
    for disposal in (0, 1, 2, 3):
        yield "gif-conformance", f"gif/conformance/anim_disposal{disposal}_320x200.gif", \
            lambda d=disposal: anim_gif(gif_frames(rng, 320, 200, 3, 64), disposal=d, loop=0)
    yield "gif-conformance", "gif/conformance/anim_local_palettes_320x200.gif", lambda: pil_bytes(
        gif_frames(rng, 320, 200, 1, 16)[0], "GIF", save_all=True,
        append_images=[rgb_image(rng, 320, 200, photo).quantize(32) for _ in range(2)], duration=50)
    yield "gif-conformance", "gif/conformance/anim_subrect_320x200.gif", \
        lambda: anim_gif(gif_frames(rng, 320, 200, 3, 64), optimize=True)
    yield "gif-1080p", "gif/1080p/screen_c256_1080.gif", lambda: pil_bytes(gif_frames(rng, 1920, 1080, 1, 256)[0], "GIF")
    yield "gif-1080p", "gif/1080p/screen_c256_1080_interlaced.gif", lambda: pil_bytes(
        gif_frames(rng, 1920, 1080, 1, 256)[0], "GIF", interlace=True)
    yield "gif-1080p", "gif/1080p/anim_c256_1080.gif", lambda: anim_gif(gif_frames(rng, 1920, 1080, 3, 256))


def webp_cases(rng):
    for group, sizes in (("webp-conformance", ((1, 1), (33, 17), (640, 480))), ("webp-1080p", ((1920, 1080),))):
        for w, h in sizes:
            for alpha in (False, True):
                for mode, kw in (("lossy_q50", dict(quality=50)), ("lossy_q90", dict(quality=90)),
                                 ("lossless", dict(lossless=True))):
                    for content in (screen, photo):
                        tag = f"{content.__name__}_{mode}{'_alpha' if alpha else ''}_{w}x{h}"
                        yield group, f"webp/{group.split('-')[1]}/{tag}.webp", \
                            lambda w=w, h=h, a=alpha, kw=kw, c=content: pil_bytes(rgb_image(rng, w, h, c, a), "WEBP", **kw)
            for mode, kw in (("lossy", dict(quality=80)), ("lossless", dict(lossless=True))):
                tag = f"anim_{mode}_{w}x{h}"
                yield group, f"webp/{group.split('-')[1]}/{tag}.webp", lambda w=w, h=h, kw=kw: pil_bytes(
                    rgb_image(rng, w, h, screen, True), "WEBP", save_all=True, duration=50,
                    append_images=[rgb_image(rng, w, h, photo, True) for _ in range(2)], **kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--manifest", type=Path, help="also write the manifest (normally tools/corpora/grid-v1.json)")
    args = ap.parse_args()
    if not features.check("webp"):
        sys.exit("image_grid: this Pillow has no WebP support")
    images = []
    for maker in (png_cases, gif_cases, webp_cases):
        rng = np.random.default_rng([SEED, len(images)])
        for group, path, make in maker(rng):
            data = make()
            dest = args.out / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            with Image.open(io.BytesIO(data)) as im:
                size = im.size
            images.append(dict(path=path, group=group, width=size[0], height=size[1], bytes=len(data),
                               sha256=hashlib.sha256(data).hexdigest()))
    print(f"{len(images)} files in {args.out}")
    if args.manifest:
        made_with = dict(pillow=Image.__version__, zlib=zlib.ZLIB_RUNTIME_VERSION, numpy=np.__version__,
                         libwebp=features.version("webp"))
        args.manifest.write_text(json.dumps(dict(version=VERSION, generator="tools/corpora/image_grid.py", seed=SEED,
                                                 made_with=made_with, images=images), indent=1) + "\n")


if __name__ == "__main__":
    main()
