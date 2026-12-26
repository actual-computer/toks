"""Differential coverage for every documented image processor. No downloads."""
import argparse
import ctypes as C
import hashlib
import io
import json
import platform
from pathlib import Path

import numpy as np
import PIL
from PIL import Image
import torch
import transformers

from image_models import MODELS, ROOT
from image_reference import load_model_pair, process, references
from img_abi import ToksImgDiag, ToksImgLoadOpts, bind_lib, load_ctx_pair
from parity import build_corpus, encode_checked, make_photo


def generated(info):
    yield from build_corpus()
    # One-byte ramps cover all 256 values in each channel. Include single-axis
    # perturbations on either side of a patch/merge boundary and a downsample.
    unit = info.patch_size * max(1, info.merge_size)
    edge = ((256 + unit - 1) // unit) * unit
    for w, h in [(edge - 1, edge), (edge, edge), (edge, edge + 1), (512, 512), (2049, 1729)]:
        ramp = np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)
        buf = io.BytesIO()
        Image.fromarray(ramp).save(buf, format="PNG")
        yield f"ramp-{w}x{h}", buf.getvalue()
    yield "portrait-alpha", make_photo(99, 513, "RGBA", "PNG")
    # Fixed-size processors need an unresized input at each advertised size.
    for side in (224, 336, 896):
        yield f"square-{side}", make_photo(side, side, fmt="PNG")
    for mode, color in [("RGB", "black"), ("RGB", "white"), ("RGBA", (255, 0, 128, 0))]:
        buf = io.BytesIO()
        Image.new(mode, (63, 65), color).save(buf, format="PNG")
        yield f"constant-{color}", buf.getvalue()
    # High frequencies exercise kernel edges and channels independently.
    y, x = np.indices((255, 257))
    impulse = np.stack((x % 2, y % 2, (x == 128) & (y == 127)), axis=2)
    buf = io.BytesIO()
    Image.fromarray((impulse * 255).astype(np.uint8)).save(buf, format="PNG")
    yield "stripes-impulse", buf.getvalue()


def cases(info, files):
    for tag, blob in generated(info):
        yield tag, blob, False
    for path, pin in files:
        blob = path.read_bytes()
        if pin and hashlib.sha256(blob).hexdigest() != pin["sha256"]:
            raise ValueError(f"fixture hash mismatch: {path}")
        # Only the pinned 12-bit JPEG is an expected refusal. Never infer
        # unsupported input from a failed encode or a Pillow exception.
        yield path.name, blob, bool(pin and pin.get("precision") == 12)


def check_refusal(lib, ca, cs, blob):
    for ctx in (ca, cs):
        for encode in (lib.toks_img_encode_f32, lib.toks_img_encode_bf16, lib.toks_img_encode_rgb):
            rc = encode(ctx, blob, len(blob), None, 0, None)
            assert rc == -3, (encode.__name__, "expected TOKS_IMG_E_UNSUPPORTED", rc)
    return {"ok": True, "refused": "12-bit JPEG"}


def check_config(lib, data, model, proc):
    # Remove each half of the actual checkpoint pair independently, including
    # nested processors. Explicitly enable Gemma 4 normalization for this test.
    # Mutations use the memory API. Keep identity explicit so the loader
    # reaches normalization validation rather than refusing the bare size.
    if model.key == "vit":
        data = json.dumps(dict(json.loads(data), image_processor_type=model.processor)).encode()
    for suffix in ("mean", "std"):
        for mutation in ("remove", "null", "rename"):
            cfg = json.loads(data)
            sub = cfg.get("media_proc_cfg", cfg.get("image_processor", cfg))
            if "media_proc_cfg" not in cfg:
                sub["do_normalize"] = True
            key = ("norm_" if "norm_mean" in sub else "image_") + suffix
            value = sub.pop(key)
            if mutation == "null":
                sub[key] = None
            elif mutation == "rename":
                sub["unknown_" + key] = value
            raw = json.dumps(cfg).encode()
            ctx, diag = C.c_void_p(), ToksImgDiag()
            opts = ToksImgLoadOpts(C.sizeof(ToksImgLoadOpts), 0, 0, 0, C.pointer(diag))
            rc = lib.toks_img_load_mem(C.byref(ctx), raw, len(raw), C.byref(opts))
            try:
                assert rc == -2 and not ctx and key.encode() in diag.what, (mutation, key, rc, diag.what)
            finally:
                lib.toks_img_unload(ctx)

    # A hard-coded normalization pair could pass the original checkpoint.
    # Exercise channel order and non-default values against a fresh processor.
    cfg = json.loads(data)
    sub = cfg.get("media_proc_cfg", cfg.get("image_processor", cfg))
    prefix = "norm_" if model.processor == "nvidia" else "image_"
    sub[prefix + "mean"] = [0.1875, 0.625, 0.875]
    sub[prefix + "std"] = [0.25, 0.5, 0.75]
    if model.key == "gemma4":
        sub["do_normalize"] = True
    variant = type(proc).from_dict(cfg.get("image_processor", cfg))
    ca, cs, _ = load_ctx_pair(lib, json.dumps(cfg), is_mem=True)
    try:
        row = compare(lib, ca, cs, model, variant, make_photo(137, 203, fmt="PNG"))
        assert row["ok"], row
    finally:
        lib.toks_img_unload(ca)
        lib.toks_img_unload(cs)


def decode(blob):
    image = Image.open(io.BytesIO(blob))
    try:
        image.load()
        return image, "pillow"
    except OSError:
        # Some Pillow wheels omit arithmetic JPEG support. Keep the original
        # bytes for toks; decode independently for the upstream processor.
        if image.format != "JPEG" or not any(marker in blob for marker in (b"\xff\xc9", b"\xff\xca")):
            raise
        import imagecodecs
        arr = imagecodecs.jpeg8_decode(blob)
        if image.mode == "CMYK":
            # Pillow exposes inverted Adobe CMYK, not libjpeg's raw planes.
            image = Image.frombytes("CMYK", image.size, (255 - arr).tobytes())
        else:
            image = Image.fromarray(arr)
        return image, "imagecodecs-" + imagecodecs.__version__


def geometry(lib, ctx, model, proc, image, geo, out):
    assert image.size == (geo.src_w, geo.src_h), "source size"
    if model.processor == "kimi":
        tokens = proc.media_tokens_calculator({"type": "image", "image": image})
        assert geo.n_tokens == tokens, "media tokens"
        assert out["grid_thws"].tolist() == [[geo.grid_t, geo.grid_h, geo.grid_w]], "grid"
        return (geo.n_patches, 3, geo.patch_size, geo.patch_size)
    if model.family in ("SMART_RESIZE", "SMART_RESIZE_PAD"):
        t, h, w = out["image_grid_thw"][0].tolist()
        assert (geo.grid_t, geo.grid_h, geo.grid_w) == (t, h, w), "grid"
        assert geo.n_tokens == t * h * w // proc.merge_size**2, "merged tokens"
        return (t * h * w, 3 * proc.temporal_patch_size * proc.patch_size**2)
    if model.key == "gemma4":
        assert out["num_soft_tokens_per_image"].tolist() == [geo.n_tokens], "soft tokens"
        want = out["image_position_ids"].numpy().reshape(-1, 2)
        ids = np.empty(want.shape, dtype=np.int32)
        ptr = ids.ctypes.data_as(C.POINTER(C.c_int32))
        assert lib.toks_img_pos_ids(ctx, C.byref(geo), ptr, len(ids)) == len(ids), "position count"
        np.testing.assert_array_equal(ids, want)
        return (1, proc.max_soft_tokens * proc.pooling_kernel_size**2, 3 * proc.patch_size**2)
    if model.processor == "nvidia":
        assert int(out["num_tokens"][0]) == geo.n_tokens, "tokens"
        # NVIDIA's num_patches counts image tiles, not the ViT patch grid.
        h, w = map(int, out["imgs_sizes"][0])
        assert (geo.grid_h, geo.grid_w) == (h // proc.patch_size, w // proc.patch_size), "patch grid"
    return (1, 3, geo.padded_h, geo.padded_w)


def compare(lib, ca, cs, model, proc, blob):
    image, decoder = decode(blob)
    out = process(model, proc, image)
    pixels = out["pixel_values"]
    assert pixels.dtype == torch.float32, pixels.dtype
    geo, got = encode_checked(lib, ca, cs, blob)
    shape = geometry(lib, ca, model, proc, image, geo, out)
    assert tuple(pixels.shape) == shape and pixels.numel() == got.size, (pixels.shape, shape, got.size)
    want = pixels.numpy().reshape(-1)
    diff = got.view(np.uint32) != want.view(np.uint32)
    row = {"decoder": decoder, "fp32_diff": int(diff.sum()), "max_abs": 0.0, "tokens": geo.n_tokens,
           "shape": list(shape), "fp32_sha256": hashlib.sha256(got).hexdigest()}
    if row["fp32_diff"]:
        # Map sign/magnitude float bits onto an ordered integer axis for ULPs.
        def ordered(values):
            bits = values.view(np.int32).astype(np.int64)
            return np.where(bits < 0, -2147483648 - bits, bits)

        row["max_ulp"] = int(np.abs(ordered(got[diff]) - ordered(want[diff])).max())
        i = int(diff.argmax())
        row.update(first_index=i, actual=float(got[i]), expected=float(want[i]),
                   actual_bits=hex(int(got.view(np.uint32)[i])), expected_bits=hex(int(want.view(np.uint32)[i])),
                   max_abs=float(np.abs(got - want).max()))
    bf = pixels.bfloat16().view(torch.uint16).numpy().reshape(-1)
    buf = np.empty_like(bf)
    for tier, ctx in (("auto", ca), ("scalar", cs)):
        n = lib.toks_img_encode_bf16(ctx, blob, len(blob), buf.ctypes.data, buf.size, None)
        assert n == bf.size, (tier, "bf16 count", n)
        row[tier + "_bf16_diff"] = int(np.count_nonzero(buf != bf))
    row["ok"] = not (row["fp32_diff"] or row["auto_bf16_diff"] or row["scalar_bf16_diff"])
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lib", required=True)
    ap.add_argument("--configs-dir", type=Path, required=True)
    ap.add_argument("--refs-dir", type=Path, required=True)
    ap.add_argument("--model", choices=[m.key for m in MODELS], help="explicit single-model diagnostic")
    ap.add_argument("--corpus", type=Path, help="full pinned images fixture directory")
    ap.add_argument("--everyday", type=Path, help="pinned jpeg-everyday directory")
    ap.add_argument("--images", type=Path, action="append", default=[])
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()
    if not __debug__:
        ap.error("assertions required; do not use -O")
    files = []
    for root, manifest in ((args.corpus, "images"), (args.everyday, "jpeg-everyday")):
        if root:
            pins = json.loads((ROOT / f"tools/corpora/{manifest}.json").read_bytes())["images"]
            if not pins or len({p["path"] for p in pins}) != len(pins):
                ap.error(f"empty or duplicate fixture entries in {manifest}")
            files.extend((root / p["path"], p) for p in pins)
    for directory in args.images:
        matches = sorted(f for f in directory.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".gif", ".webp"))
        if not matches:
            ap.error(f"no images in {directory}")
        files.extend((path, None) for path in matches)
    torch.set_num_threads(1)
    lib = bind_lib(args.lib)
    selected = [m for m in MODELS if not args.model or m.key == args.model]
    refs = list(references(args.configs_dir, args.refs_dir, selected))
    assert selected and [m for m, _, _ in refs] == selected, "incomplete model inventory"
    results = []
    config_errors = 0
    with args.report.open("w", encoding="utf-8", buffering=1) as report:
        print(json.dumps(dict(torch=torch.__version__, transformers=transformers.__version__,
                              pillow=PIL.__version__, platform=platform.machine(),
                              library=hashlib.sha256(Path(args.lib).read_bytes()).hexdigest())), file=report)
        for model, data, proc in refs:
            ca, cs, info = load_model_pair(lib, model, data)
            rows = []
            try:
                if not info.codecs & 8:
                    raise RuntimeError("WebP parity requires a runtime libwebp; see docs/image.md")
                print(f"{model.key}: checking config and tensors on tier {info.tier}", flush=True)
                try:
                    check_config(lib, data, model, proc)
                except Exception as exc:
                    config_errors += 1
                    print(f"{model.key}: configuration checks failed: {exc}")
                    print(json.dumps(dict(model=model.key, config_error=repr(exc))), file=report)
                for tag, blob, unsupported in cases(info, files):
                    try:
                        if unsupported:
                            row = check_refusal(lib, ca, cs, blob)
                        else:
                            row = compare(lib, ca, cs, model, proc, blob)
                    except Exception as exc:
                        row = dict(ok=False, error=repr(exc))
                    row.update(model=model.key, image=tag, tier=info.tier,
                               config=hashlib.sha256(data).hexdigest(), input=hashlib.sha256(blob).hexdigest())
                    print(json.dumps(row), file=report)
                    rows.append(row)
            finally:
                lib.toks_img_unload(ca)
                lib.toks_img_unload(cs)
            if len(rows) != 30 + len(files):
                raise ValueError(f"{model.key}: incomplete corpus ({len(rows)} inputs)")
            bad = [r for r in rows if not r["ok"]]
            refused = sum("refused" in r for r in rows)
            worst = max(rows, key=lambda r: r.get("max_abs", -1))
            print(f"{model.key}: {len(rows)-len(bad)-refused} exact, {refused} expected refusals, "
                  f"{len(bad)} failed, worst FP32 {worst.get('max_abs')} "
                  f"on {worst['image']}", flush=True)
            if bad:
                print("first failure:", bad[0], flush=True)
            results.extend(rows)
        failures = config_errors + sum(not r["ok"] for r in results)
        print(json.dumps(dict(models=len(refs), comparisons=len(results), failures=failures,
                              config_errors=config_errors, refusals=sum("refused" in r for r in results))), file=report)
    print(f"{len(refs)} models, {len(results)} comparisons, {failures} failures")
    if failures:
        raise SystemExit(f"{failures} failures; see {args.report}")


if __name__ == "__main__":
    main()
