#!/usr/bin/env python3
"""Offline parity with Transformers 5.25.1 and reviewed Hugging Face snapshots.

Under --refs-dir, put preprocessor_config.json, kimi_k3_vision_processing.py
and media_utils.py in each of the first two directories, processor_config.json
in the third (download only those files at the indicated revisions):

  kimik3  moonshotai/Kimi-K3         f831ab66814297da540d832a5235f8e904f29d06
  kimik31 moonshotai/Kimi-K3.1-Pro   d9e99b0792a5e93b78ea9bea62a68167e36ddd9e
  glm53   zai-org/GLM-5.3-Flash      46a050bec13002ad29ee795c16e61cf4fa3c4a9c
"""
import argparse
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import Glm5NextImageProcessor

from img_abi import bind_lib, load_ctx_pair
from parity import encode_checked, make_photo


# Both Moonshot snapshots ship byte-identical processors and configs.
KIMI_FILES = {
    "media_utils.py": "78403540328f9847d6b7ebc5c44eb2e6a752863de0afb7d0710728bb161dc60d",
    "kimi_k3_vision_processing.py": "d122b30bfd3a51a6f05d4bfcfda1e657827322b1353f7caefeebc2835d7736b5",
}
KIMI_CONFIG = "4be333605990c53a816e586dee9d5dd545afb7a59947c17f8f7ef26b4782668e"
GLM_CONFIG = "aae38374c94b08cc9b0547c6e64f05b951bd9735cea571c6988f5ed552bed3ed"


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"unexpected SHA-256: {path}")
    return data


def kimi_class(refs):
    # Import only verified bytes, never a snapshot's __init__.py or cached bytecode.
    with tempfile.TemporaryDirectory() as tmp:
        package = Path(tmp) / "_kimi_reference"
        package.mkdir()
        (package / "__init__.py").touch()
        for filename, digest in KIMI_FILES.items():
            data = checked(refs / "kimik3" / filename, digest)
            checked(refs / "kimik31" / filename, digest)
            (package / filename).write_bytes(data)
        sys.path.insert(0, tmp)
        try:
            from _kimi_reference.kimi_k3_vision_processing import KimiK3VisionProcessor
            return KimiK3VisionProcessor
        finally:
            sys.path.pop(0)


def verify(lib, name, config, processor, corpus, *, kimi):
    ca, cs, _ = load_ctx_pair(lib, config, is_mem=True)
    try:
        for tag, blob in corpus:
            label = f"{name}/{tag}"
            geo, got = encode_checked(lib, ca, cs, blob)
            with Image.open(io.BytesIO(blob)) as image:
                if kimi:
                    media = {"type": "image", "image": image}
                    out = processor.preprocess([media], return_tensors="pt")
                    grid = out["grid_thws"][0].tolist()
                    tokens = processor.media_tokens_calculator(media)
                else:
                    out = processor(images=image, return_tensors="pt")
                    grid = out["image_grid_thw"][0].tolist()
                    tokens = grid[1] * grid[2] // processor.merge_size**2
            assert [geo.grid_t, geo.grid_h, geo.grid_w] == grid, f"{label}: grid != {grid}"
            assert geo.n_tokens == tokens, f"{label}: {geo.n_tokens} != {tokens} tokens"
            want = out["pixel_values"].numpy().reshape(-1)
            assert want.dtype == np.float32 and got.shape == want.shape, label
            np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32), err_msg=label)
            bf = out["pixel_values"].bfloat16().view(torch.uint16).numpy().reshape(-1)
            result = np.empty(bf.size, dtype=np.uint16)
            for ctx in (ca, cs):
                n = lib.toks_img_encode_bf16(ctx, blob, len(blob), result.ctypes.data, result.size, None)
                assert n == bf.size, label
                np.testing.assert_array_equal(result, bf, err_msg=label)
    finally:
        lib.toks_img_unload(ca)
        lib.toks_img_unload(cs)
    print(f"{name}: {len(corpus)} images, grids and tokens match, bit-exact f32/bf16")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lib", required=True)
    ap.add_argument("--configs-dir", required=True, type=Path)
    ap.add_argument("--refs-dir", required=True, type=Path)
    args = ap.parse_args()
    if not __debug__:
        ap.error("parity checks require assertions; disable Python optimization")
    torch.set_num_threads(1)
    lib = bind_lib(args.lib)
    corpus = [
        ("aligned", make_photo(168, 112, fmt="PNG")),
        ("pad", make_photo(311, 217, fmt="JPEG")),
        ("small", make_photo(41, 53, fmt="PNG")),
        ("alpha", make_photo(123, 179, "RGBA", "PNG")),
        # Exceed Kimi's 512-patch side limit; composite after actual resizing.
        ("wide-alpha", make_photo(7311, 39, "RGBA", "PNG")),
    ]
    cls = kimi_class(args.refs_dir)
    for name in ("kimik3", "kimik31"):
        cfg = (args.configs_dir / f"{name}.json").read_bytes()
        ref = json.loads(checked(args.refs_dir / name / "preprocessor_config.json", KIMI_CONFIG))
        assert json.loads(cfg) == ref, f"{name}: config drift"
        verify(lib, name, cfg, cls.from_dict(ref), corpus, kimi=True)

    # The fixture spells the Flash token budgets in pixels. Test both it and
    # the untouched nested config against Flash's actual token-based processor.
    flash = checked(args.refs_dir / "glm53/processor_config.json", GLM_CONFIG)
    processor = Glm5NextImageProcessor.from_dict(json.loads(flash)["image_processor"])
    verify(lib, "glm53", (args.configs_dir / "glm53.json").read_bytes(), processor, corpus, kimi=False)
    verify(lib, "GLM-5.3-Flash", flash, processor, corpus, kimi=False)


if __name__ == "__main__":
    main()
