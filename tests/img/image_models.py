"""Shared image parity and profiling inventory. Only stdlib for the offline gate."""
import json
import re
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
SIZES = {"1080": (1920, 1080, "JPEG"), "2160p": (3840, 2160, "JPEG"), "512png": (512, 512, "PNG")}


class Model(NamedTuple):
    key: str
    label: str
    family: str
    processor: str
    profiles: tuple = ("1080",)


MODELS = (
    Model("kimik3", "Kimi K3", "NAVIT", "kimi"),
    Model("kimik31", "Kimi K3.1", "NAVIT", "kimi", ("1080", "2160p")),
    Model("qwen2vl", "Qwen2-VL", "SMART_RESIZE", "Qwen2VLImageProcessor"),
    Model("qwen25vl", "Qwen2.5-VL", "SMART_RESIZE", "Qwen2VLImageProcessor", ("1080", "2160p")),
    Model("qwen3vl", "Qwen3-VL", "SMART_RESIZE", "Qwen2VLImageProcessor", ("1080", "2160p")),
    Model("glm45v", "GLM-4.5V", "SMART_RESIZE", "Glm4vImageProcessor"),
    Model("glm53", "GLM-5.3", "SMART_RESIZE_PAD", "Glm5NextImageProcessor"),
    Model("nemotron", "Nemotron-VL", "TARGET_PATCHES", "nvidia"),
    Model("gemma4", "Gemma 4", "FIXED", "Gemma4ImageProcessor", ("1080", "2160p")),
    Model("siglip", "SigLIP", "FIXED", "SiglipImageProcessor", ("1080", "512png")),
    Model("clip", "CLIP", "FIXED", "CLIPImageProcessor"),
    Model("vit", "ViT", "FIXED", "ViTImageProcessor"),
    Model("gemma3", "Gemma 3", "FIXED", "Gemma3ImageProcessor"),
)


def inventory():
    pins = json.loads((ROOT / "tools/corpora/jpeg-everyday.json").read_bytes())["models"]
    if pins != json.loads((ROOT / "tools/corpora/images.json").read_bytes())["models"]:
        raise ValueError("image fixture manifests disagree on model configs")
    hashes = {row["path"]: row["sha256"] for row in pins}
    expected = {f"configs/{m.key}.json" for m in MODELS}
    if len(expected) != len(MODELS) or len(hashes) != len(pins) or expected != hashes.keys():
        raise ValueError(f"duplicate or unmatched model configs: {expected ^ hashes.keys()}")
    docs = (ROOT / "docs/image.md").read_text(encoding="utf-8")
    table = docs.split("Example checkpoints |", 1)[1].split("\n\n", 1)[0]
    documented = {}
    for line in table.splitlines():
        if line.startswith("| `"):
            family = line.split("`")[1]
            for name in line.split("|")[-2].strip().split(", "):
                if name in documented:
                    raise ValueError(f"duplicate documented checkpoint: {name}")
                documented[name] = family
    if len(documented) != len(MODELS) or documented != {m.label: m.family for m in MODELS}:
        raise ValueError("docs/image.md checkpoint table differs from image_models.MODELS")
    for m in MODELS:
        if (not m.processor or not m.profiles or not set(m.profiles) <= SIZES.keys()
                or len(set(m.profiles)) != len(m.profiles)):
            raise ValueError(f"{m.key}: missing processor or invalid profiling workloads")
    return hashes


def check_offline():
    rows = Path(__file__).with_name("model_crc.inc").read_text(encoding="utf-8")
    keys = re.findall(r'^\{"([^"]+)",', rows, re.MULTILINE)
    if keys != [m.key for m in MODELS]:
        raise ValueError("missing, duplicate or stale native model reference; check reference_crc.py")


if __name__ == "__main__":
    check_offline()
    print(f"Image inventory: {len(inventory())} models, {sum(len(m.profiles) for m in MODELS)} profiling cells")
