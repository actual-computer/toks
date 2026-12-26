"""Load the same pinned config and reference for profiling and correctness."""
import json

import transformers

from image_models import MODELS, inventory
from img_abi import load_ctx_pair
from vit_checkpoint import vit_checkpoint
from parity import hf_processor
from parity_custom import GLM_CONFIG, KIMI_CONFIG, checked, kimi_class
from parity_nemotron import processor as nvidia_processor


def references(configs, refs, models=MODELS):
    pins = inventory()
    for model in models:
        name = model.key + ".json"
        data = checked(configs / name, pins["configs/" + name])
        if model.processor == "kimi":
            snap = checked(refs / model.key / "preprocessor_config.json", KIMI_CONFIG)
            if json.loads(data) != json.loads(snap):
                raise ValueError(f"{name}: Kimi snapshot drift")
            proc = kimi_class(refs).from_dict(json.loads(snap))
        elif model.processor == "nvidia":
            # The historical benchmark fixture is NOT NVIDIA's V3 config.
            proc, data = nvidia_processor(refs / "nv")
        elif model.key == "vit":
            with vit_checkpoint(data) as directory:
                proc = transformers.AutoImageProcessor.from_pretrained(directory, local_files_only=True, do_convert_rgb=True)
        elif model.key == "glm53":
            data = checked(refs / "glm53/processor_config.json", GLM_CONFIG)
            proc = transformers.Glm5NextImageProcessor.from_dict(json.loads(data)["image_processor"])
        else:
            proc = hf_processor(json.loads(data), model.processor, transformers)
        yield model, data, proc


def load_model_pair(lib, model, data):
    if model.key == "vit":
        with vit_checkpoint(data) as directory:
            return load_ctx_pair(lib, directory)
    return load_ctx_pair(lib, data, is_mem=True)


def process(model, proc, image):
    if model.processor == "kimi":
        return proc.preprocess([{"type": "image", "image": image}], return_tensors="pt")
    return proc(images=image, return_tensors="pt")
