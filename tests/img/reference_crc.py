#!/usr/bin/env python3
"""Print the offline test_multi_families tensor checksums without loading toks.

Use the same snapshot layout and versions as parity_custom.py and parity.py.
The small SigLIP and CLIP sizes and CLIP filter mirror test_img.c.
"""
import argparse
import json
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import transformers

from parity_custom import GLM_CONFIG, KIMI_CONFIG, checked, kimi_class


def pattern(w, h, step, offset):
    return Image.fromarray(np.arange(w * h * 3, dtype=np.uint8).reshape(h, w, 3) * step + offset)


def emit(name, tensor):
    fp = tensor.contiguous()
    bf = fp.bfloat16().view(torch.uint16)
    print(f'{name}: {fp.numel()} floats, 0x{zlib.crc32(fp.numpy().tobytes()):08x}u, '
          f'0x{zlib.crc32(bf.numpy().tobytes()):08x}u')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--configs-dir', type=Path, required=True)
    ap.add_argument('--refs-dir', type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    small = pattern(64, 48, 29, 7)
    wide = pattern(80, 50, 37, 19)
    for model, cls, image in [
        ('qwen2vl', 'Qwen2VL', small), ('qwen25vl', 'Qwen2VL', small), ('qwen3vl', 'Qwen2VL', small),
        ('glm45v', 'Glm4v', small), ('glm53', 'Glm5Next', small), ('vit', 'ViT', wide),
        ('siglip', 'Siglip', wide), ('clip', 'CLIP', wide), ('gemma3', 'Gemma3', wide),
        ('gemma4', 'Gemma4', wide),
    ]:
        if model == 'glm53':
            cfg = json.loads(checked(args.refs_dir / 'glm53/processor_config.json', GLM_CONFIG))
        else:
            cfg = json.loads((args.configs_dir / f'{model}.json').read_bytes())
        cfg = cfg.get('image_processor', cfg)
        if model == 'siglip':
            cfg.update(size={'height': 64, 'width': 64})
        if model == 'clip':
            cfg.update(size=48, crop_size=48, resample=2)
        processor = getattr(transformers, cls + 'ImageProcessor').from_dict(cfg)
        emit(model, processor(images=image, return_tensors='pt').pixel_values)
    cls = kimi_class(args.refs_dir)
    for name in ('kimik3', 'kimik31'):
        config = checked(args.refs_dir / name / 'preprocessor_config.json', KIMI_CONFIG)
        media = {'type': 'image', 'image': small}
        emit(name, cls.from_dict(json.loads(config)).preprocess([media], return_tensors='pt')['pixel_values'])


if __name__ == '__main__':
    main()
