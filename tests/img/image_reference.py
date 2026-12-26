"""Load the same pinned config and reference for profiling and correctness."""
import json

import transformers

from image_models import MODELS, inventory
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
        elif model.key == "glm53":
            data = checked(refs / "glm53/processor_config.json", GLM_CONFIG)
            proc = transformers.Glm5NextImageProcessor.from_dict(json.loads(data)["image_processor"])
        else:
            proc = hf_processor(json.loads(data), model.processor, transformers)
        yield model, data, proc


def process(model, proc, image):
    if model.processor == "kimi":
        return proc.preprocess([{"type": "image", "image": image}], return_tensors="pt")
    return proc(images=image, return_tensors="pt")
