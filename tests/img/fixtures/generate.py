"""Rebuild the synthetic JPEG fixtures. Requires Pillow, NumPy and jpegtran on PATH."""
import io
from pathlib import Path
import struct
import subprocess

import numpy as np
from PIL import Image


def segment(marker, data):
    return bytes((255, marker)) + struct.pack(">H", len(data) + 2) + data


def lossless(channels, precision):
    width, height = 41, 17
    samples = np.random.default_rng(42).integers(1 << precision, size=(height, width, channels), dtype=np.uint8)
    values = samples.astype(int) >> 2
    ids = b"RGB" if channels == 3 else bytes([1])
    frame = struct.pack(">BHHB", precision, height, width, channels)
    frame += b"".join(bytes([i, 17, 0]) for i in ids)
    header = segment(0xc3, frame) + segment(0xc4, bytes([0, 0, 0, 0, 11]) + bytes(12) + bytes(range(11)))
    scan = bytes([channels]) + b"".join(bytes([i, 0]) for i in ids) + bytes([4, 0, 2])
    data = bytearray(b"\xff\xd8" + header + segment(0xdd, struct.pack(">H", width * 2)) + segment(0xda, scan))
    for start in range(0, height, 2):
        if start:
            data.extend((255, 208 + (start // 2 - 1) % 8))
        codes = []
        for y in range(start, min(start + 2, height)):
            for x in range(width):
                for c in range(channels):
                    if y == start:
                        prediction = values[y, x - 1, c] if x else 1 << (precision - 3)
                    elif x == 0:
                        prediction = values[y - 1, x, c]
                    else:
                        prediction = values[y, x - 1, c] + values[y - 1, x, c] - values[y - 1, x - 1, c]
                    delta = int(values[y, x, c] - prediction)
                    size = abs(delta).bit_length()
                    codes.append(f"{size:04b}")
                    if size:
                        amplitude = delta if delta > 0 else (1 << size) - 1 + delta
                        codes.append(f"{amplitude:0{size}b}")
        bits = "".join(codes)
        bits += "1" * (-len(bits) % 8)
        data.extend(int(bits, 2).to_bytes(len(bits) // 8, "big").replace(b"\xff", b"\xff\x00"))
    return bytes(data) + b"\xff\xd9"


def abbreviated(jpeg):
    # A Motion JPEG frame can omit the standard Huffman tables.
    frame = bytearray(b"\xff\xd8" + segment(0xe0, b"AVI1" + bytes(10)))
    pos = 2
    while jpeg[pos:pos + 2] != b"\xff\xda":
        end = pos + 2 + int.from_bytes(jpeg[pos + 2:pos + 4], "big")
        if jpeg[pos + 1] not in (0xc4, 0xe0):
            frame.extend(jpeg[pos:end])
        pos = end
    return bytes(frame) + jpeg[pos:]


def main():
    dest = Path(__file__).parent
    y, x = np.indices((133, 769))
    ramp = np.stack((x // 3 + y, x // 5 + (y // 8) * 19, (x // 17) * 11 + y // 2), axis=-1).astype(np.uint8)
    Image.fromarray(ramp).save(dest / "resize-ramp.jpg", "JPEG", quality=78, subsampling=2, optimize=True)
    for name, channels, precision in (("gray", 1, 5), ("rgb", 3, 8)):
        (dest / f"lossless-{name}.jpg").write_bytes(lossless(channels, precision))
    y, x = np.indices((17, 41))
    pixels = np.stack((13*x + 3*y, 29*y + x*x, 7*(x ^ y)), axis=-1).astype(np.uint8)
    image = Image.fromarray(pixels)
    for mode, name, options in (("RGB", "progressive", ["-progressive"]), ("CMYK", "cmyk", [])):
        buf = io.BytesIO()
        image.convert(mode).save(buf, format="JPEG", quality=89, subsampling=2)
        encoded = buf.getvalue()
        if mode == "RGB":
            (dest / "mjpeg.jpg").write_bytes(abbreviated(encoded))
        result = subprocess.run(["jpegtran", "-arithmetic", *options], input=encoded, stdout=subprocess.PIPE, check=True)
        (dest / f"arithmetic-{name}.jpg").write_bytes(result.stdout)


if __name__ == "__main__":
    main()
