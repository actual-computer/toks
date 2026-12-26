#!/usr/bin/env python3
"""Compare libtoks_img to NVIDIA's pinned Nemotron-VL processor, without model weights.

Use the two files below from nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4
revision ae1368329b1fc76b71534c5d04b87b35d9cc6e15. No downloads at test time.
"""
import argparse
import hashlib
import io
import json
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from img_abi import bind_lib, load_ctx_pair
from parity import encode_checked


def processor(directory):
    source = (directory / 'image_processing_nemotron_h_omni.py').read_bytes()
    config = (directory / 'preprocessor_config.json').read_bytes()
    if (hashlib.sha256(source).hexdigest() != '0344e8432097e0718672d6529c68fd6095c36bea176500f131d203d1c7d497e0'
            or hashlib.sha256(config).hexdigest() != '0b80e5c895052ff2d8e528eca719a6b6e39b7b1b60afb0b94553ffae948e22bc'):
        raise ValueError('unexpected NVIDIA processor or config revision')
    namespace = {'__name__': 'image_processing_nemotron_h_omni'}
    exec(compile(source, 'image_processing_nemotron_h_omni.py', 'exec'), namespace)
    return namespace['NemotronH_Omni_Reasoning_V3ImageProcessor'].from_dict(json.loads(config)), config


def check_native_reference(proc):
    # Same RGB pattern as test_multi_families. Regenerate from NVIDIA, never from libtoks_img.
    rgb = np.arange(64 * 48 * 3, dtype=np.uint8).reshape(48, 64, 3) * 29 + 7
    values = proc(images=Image.fromarray(rgb), return_tensors='pt').pixel_values[0].contiguous()
    assert zlib.crc32(values.numpy().tobytes()) == 0x265a0450
    assert zlib.crc32(values.bfloat16().view(torch.uint16).numpy().tobytes()) == 0xd122eba9


def cases(directory):
    for w, h in [(512, 512), (800, 608), (1024, 768), (513, 757), (97, 61), (1919, 1081), (4096, 2048)]:
        a = np.random.default_rng(113).integers(256, size=(h, w, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(a).save(buf, format='PNG', compress_level=1)
        yield f'rgb-{w}x{h}.png', buf.getvalue()
    if directory is not None:
        paths = sorted(directory.glob('*.png'))
        if not paths:
            raise ValueError('no PNG fixtures found')
        for path in paths:
            yield path.name, path.read_bytes()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lib', required=True)
    ap.add_argument('--refs-dir', type=Path, required=True)
    ap.add_argument('--png-dir', type=Path)
    args = ap.parse_args()
    if not __debug__:
        ap.error('parity checks require assertions')
    torch.set_num_threads(1)
    proc, config = processor(args.refs_dir)
    check_native_reference(proc)
    lib = bind_lib(args.lib)
    ca, cs, _ = load_ctx_pair(lib, config, is_mem=True)
    total = resized = failed = 0
    worst = (0.0, '')
    for name, blob in cases(args.png_dir):
        with Image.open(io.BytesIO(blob)) as image:
            ref = proc(images=image, return_tensors='pt')
            want = ref.pixel_values[0].numpy()
            _, h, w = want.shape
            resized += image.size != (w, h)
        geo, got = encode_checked(lib, ca, cs, blob)
        assert (geo.padded_w, geo.padded_h, geo.n_tokens) == (w, h, int(ref.num_tokens[0])), name
        got = got.reshape(want.shape)
        diff = np.count_nonzero(got.view(np.uint32) != want.view(np.uint32))
        if diff:
            error = float(np.abs(got - want).max())
            worst = max(worst, (error, name))
            print(f'{name}: {diff} differing floats, max absolute error {error}')
            failed += 1
        total += 1
    lib.toks_img_unload(ca)
    lib.toks_img_unload(cs)
    print(f'Nemotron-VL: {total - failed}/{total} FP32 exact ({resized} resized), torch {torch.__version__}')
    if failed:
        raise SystemExit(f'worst: {worst[1]} ({worst[0]})')


if __name__ == '__main__':
    main()
