"""Offline regression: one preprocessor, different model metadata."""
import argparse
import ctypes as C
import json
import os
import tempfile
from pathlib import Path

from img_abi import ToksImgDiag, ToksImgGeo, ToksImgInfo, ToksImgLoadOpts, bind_lib


def check(lib, source, expected, field=""):
    ctx, diag = C.c_void_p(), ToksImgDiag()
    opts = ToksImgLoadOpts(C.sizeof(ToksImgLoadOpts), 0, 0, 0, C.pointer(diag))
    if isinstance(source, bytes):
        rc = lib.toks_img_load_mem(C.byref(ctx), source, len(source), C.byref(opts))
    else:
        rc = lib.toks_img_load(C.byref(ctx), os.fsencode(source), C.byref(opts))
    try:
        if isinstance(expected, int):
            assert rc == expected and not ctx and field.encode() in diag.what, (rc, diag.what, expected)
            return
        assert rc == 0, (rc, diag.what)
        info, geo = ToksImgInfo(), ToksImgGeo()
        info.size = C.sizeof(info)
        assert lib.toks_img_get_info(ctx, C.byref(info)) == 0
        assert lib.toks_img_geometry(ctx, 320, 240, C.byref(geo)) == 0
        got = (geo.resized_w, geo.resized_h, info.resample)
        assert got == expected[:3], (source, got, expected)
        output = expected[3:] or expected[:2]
        assert (geo.padded_w, geo.padded_h) == output, (source, output)
    finally:
        lib.toks_img_unload(ctx)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lib", required=True)
    if not __debug__:
        parser.error("processor checks require assertions")
    lib = bind_lib(str(Path(parser.parse_args().lib).resolve()))
    cfg = dict(size=224, image_mean=[0.5] * 3, image_std=[0.5] * 3)
    raw = json.dumps(cfg).encode()
    square, short = (224, 224, 5), (298, 224, 2)  # bilinear / bicubic
    with tempfile.TemporaryDirectory() as path:
        root = Path(path)
        pre, meta = root / "preprocessor_config.json", root / "config.json"
        pre.write_bytes(raw)
        check(lib, raw, -3, "image_processor_type")
        check(lib, root, -3, "config.json")
        for bad, rc in [("{", -2), ("[]", -2), ('{"model_type":3}', -2),
                        ('{"model_type":"unknown"}', -3), ("{}", -3)]:
            meta.write_text(bad, encoding="utf-8")
            check(lib, root, rc, "config.json")
        meta.write_text('{"model_type":"vit"}', encoding="utf-8")
        check(lib, pre, -3, "image_processor_type")  # no implicit sibling reads
        check(lib, root, square)
        pre.write_text(json.dumps(dict(cfg, resample=3)), encoding="utf-8")
        check(lib, root, (224, 224, short[2]))
        pre.write_text(json.dumps(dict(cfg, image_processor_type="Unknown")), encoding="utf-8")
        check(lib, root, -3)
        pre.unlink()
        pre = root / "processor_config.json"
        pre.write_text(json.dumps(dict(image_processor=cfg)), encoding="utf-8")
        check(lib, root, square)
        meta.write_text('{"model_type":"clip"}', encoding="utf-8")
        cropped = (*short, 224, 224)
        check(lib, root, cropped)
        meta.write_text('{"model_type":"siglip"}', encoding="utf-8")
        check(lib, root, short)
        meta.write_text('{"model_type":"gemma3"}', encoding="utf-8")
        check(lib, root, square)
        meta.write_text("{", encoding="utf-8")  # irrelevant if processor identified
        legacy = dict(cfg, feature_extractor_type="ViTFeatureExtractor")
        pre.write_text(json.dumps(legacy), encoding="utf-8")
        check(lib, root, square)
        check(lib, json.dumps(dict(legacy, image_processor_type="CLIPImageProcessor")).encode(), cropped)
        check(lib, json.dumps(dict(cfg, image_processor_type="ViTImageProcessorFast")).encode(), square)
        check(lib, json.dumps(dict(cfg, do_center_crop=False, resample=2)).encode(), -3)
        check(lib, json.dumps(dict(cfg, size={"width": 224, "height": 224})).encode(), -3)
        check(lib, json.dumps(dict(cfg, size={"shortest_edge": 224}, resample=3)).encode(), short)
        check(lib, json.dumps(dict(cfg, size={"width": 224, "height": 224}, resample=2)).encode(), square)
    print("Processor identity: directory, file, memory, precedence and refusals passed")


if __name__ == "__main__":
    main()
