"""Offline model identity for the hash-pinned legacy ViT fixture."""
import hashlib
import tempfile
from contextlib import contextmanager
from pathlib import Path

# google/vit-base-patch16-224 @ 3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3
# Its preprocessor JSON equals the fixture after parsing. Only model_type is
# needed from config.json; keep the original preprocessing bytes unchanged.
VIT_SHA256 = "877b22dd0bd05976bfc648997d3dcd36974b7b1711c26cf599202b1f96ac6c65"


@contextmanager
def vit_checkpoint(data):
    if hashlib.sha256(data).hexdigest() != VIT_SHA256:
        raise ValueError("unrecognized legacy ViT fixture")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "preprocessor_config.json").write_bytes(data)
        (root / "config.json").write_text('{"model_type":"vit"}', encoding="utf-8")
        yield directory
