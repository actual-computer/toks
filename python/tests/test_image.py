"""Offline tests of the installed wheel. No external model or image packages."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import zlib

import pytest

from toks.image import ImageProcessor

FIXTURES = Path(__file__).resolve().parents[2] / "tests/img/fixtures"
QWEN = FIXTURES / "qwen25vl.json"
JPEG = (FIXTURES / "lossless-rgb.jpg").read_bytes()
NORM = dict(image_mean=[0.5] * 3, image_std=[0.5] * 3)


def test_lazy_import():
    subprocess.run([sys.executable, "-c", "import sys, toks; assert 'toks.image' not in sys.modules"], check=True)


def test_qwen_jpeg():
    proc = ImageProcessor.from_file(QWEN)
    assert proc.inspect(JPEG) == {"size": (41, 17), "grid_thw": (1, 4, 8), "n_tokens": 8, "shape": (32, 1176)}
    with ThreadPoolExecutor(4) as pool:
        tensors = list(pool.map(proc.encode, [JPEG] * 8))
    del proc  # the views own the storage, independent of processor lifetime and subsequent calls
    for t in tensors:
        assert t.shape == (32, 1176) and t.format == "f" and t.readonly and t.c_contiguous
        # Native toks_img_encode_f32 on the checked-in Qwen config and lossless RGB fixture.
        assert hashlib.sha256(t).hexdigest() == "206f30d994e9f89e96fa1f9a66e70be3e58bffa28eb5c6c5a0e62c8d3c7f48f1"


def test_planar_png(tmp_path):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    # A solid red 16x16 RGB image. Mean and std 0.5 give exact +1, -1, -1 planes.
    ihdr = struct.pack(">IIBBBBB", 16, 16, 8, 2, 0, 0, 0)
    pixels = (b"\0" + b"\xff\0\0" * 16) * 16
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")
    cfg = dict(image_processor_type="SiglipImageProcessor", size=dict(height=16, width=16), **NORM)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(cfg))
    proc = ImageProcessor.from_file(tmp_path)
    assert proc.inspect(png[:33])["shape"] == (3, 16, 16)  # only the header
    with pytest.raises(ValueError):
        proc.encode(png[:33])
    t = proc.encode(png)
    assert t.shape == (3, 16, 16)
    assert t.tolist() == [[[v] * 16] * 16 for v in (1.0, -1.0, -1.0)]


@pytest.mark.parametrize("cfg, shape", [
    (dict(media_proc_cfg=dict(in_patch_limit=65536, patch_size=14, merge_kernel_size=2,
                              patch_limit_on_one_side=512, **NORM)), (8, 3, 14, 14)),
    (dict(image_processor_type="Gemma4ImageProcessor", max_soft_tokens=16, patch_size=16,
          pooling_kernel_size=3, image_mean=[0.0] * 3, image_std=[1.0] * 3), (144, 768)),
])
def test_patch_layouts(tmp_path, cfg, shape):
    (tmp_path / "processor_config.json").write_text(json.dumps(cfg))
    proc = ImageProcessor.from_file(str(tmp_path))
    assert proc.inspect(JPEG)["shape"] == proc.encode(JPEG).shape == shape


def test_non_ascii_path(tmp_path):
    d = tmp_path / "cfg-\u00e9"       # Windows: the binding hands the library the ANSI code page's bytes
    d.mkdir()
    (d / "preprocessor_config.json").write_bytes(QWEN.read_bytes())
    assert ImageProcessor.from_file(d).inspect(JPEG)["n_tokens"] == 8
    assert ImageProcessor.from_file(str(d / "preprocessor_config.json")).inspect(JPEG)["n_tokens"] == 8


def test_errors(tmp_path):
    with pytest.raises(OSError):
        ImageProcessor.from_file(tmp_path)
    (tmp_path / "processor_config.json").write_text("{")
    with pytest.raises(ValueError):
        ImageProcessor.from_file(tmp_path)
    proc = ImageProcessor.from_file(QWEN)
    for method in (proc.inspect, proc.encode):
        with pytest.raises(TypeError):
            method("photo.jpg")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            method(b"not an image")
    # WebP decodes through a libwebp found at run time: without one the input is refused as such (RuntimeError);
    # with one, this header without a bitstream is a malformed image (ValueError)
    webp = b"RIFF\x1a\x00\x00\x00WEBPVP8L\x0d\x00\x00\x00\x2f" + b"\0" * 12
    with pytest.raises((RuntimeError, ValueError)):
        proc.encode(webp)
