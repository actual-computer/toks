#!/usr/bin/env python3
"""Materialize the pinned everyday JPEG benchmark from an archive or public sources."""
import argparse
from contextlib import ExitStack
import io
import json
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen
from urllib.error import URLError
from zipfile import ZipFile

from image_corpus import verify_stream

MANIFEST = Path(__file__).with_name("jpeg-everyday-v1.json")
PHOTO = "jpeg/HMD_Nokia_8.3_5G_hdr.jpg"


def materialize(root, archive, prior, manifest_path=MANIFEST):
    manifest = manifest_path.read_bytes()
    records = json.loads(manifest)
    entries = records["models"] + records["images"]
    if root.exists():
        raise FileExistsError(f"{root} already exists. Choose a fresh destination.")
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as temp, ExitStack() as stack:
        dest = Path(temp) / "files"
        bundle = stack.enter_context(ZipFile(archive)) if archive else None
        if bundle:
            names = [e["path"] for e in entries] + ["manifest.json"]
            if sorted(bundle.namelist()) != sorted(names) or bundle.read("manifest.json") != manifest:
                raise ValueError("Archive does not match the pinned corpus manifest")
        elif any(e.get("group") == "boundary" for e in entries):
            from PIL import Image, ImageOps
            source = prior / PHOTO
            prior_manifest = json.loads(MANIFEST.with_name("images-v2.json").read_bytes())
            original = next(e for e in prior_manifest["images"] if e["path"] == PHOTO)
            with source.open("rb") as stream:
                verify_stream(stream, original)
                stream.seek(0)
                photo = Image.open(stream).convert("RGB")
        for entry in entries:
            path = entry["path"]
            target = dest / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if bundle:
                stream = bundle.open(path)
            elif path.startswith("configs/"):
                stream = (prior / path).open("rb")
            elif entry["group"] == "boundary":
                tile = ImageOps.fit(photo, (entry["width"], entry["height"]), method=Image.Resampling.LANCZOS)
                stream = io.BytesIO()
                tile.save(stream, "JPEG", quality=85, subsampling=2, optimize=entry["subject"] != "standard",
                          progressive=entry["subject"] == "progressive")
                stream.seek(0)
            else:
                request = Request(entry["url"], headers={"User-Agent": "toks-benchmark/1.0"})
                try:
                    stream = urlopen(request, timeout=45)
                except URLError as exc:
                    raise RuntimeError(f"Could not fetch {path} from {entry['url']}. "
                                       "Use the frozen archive for an offline copy.") from exc
            with stream, target.open("wb") as out:
                verify_stream(stream, entry, out)
        dest.rename(root)
    print(f"Verified {len(records['images'])} JPEGs and {len(records['models'])} model configs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("everyday", "public-valid"), default="everyday")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--archive", type=Path, help="frozen everyday-v1.zip")
    group.add_argument("--from-v1", type=Path, help="unpacked toks-images-v1 for generating thumbnails and configs")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    manifest = MANIFEST if args.suite == "everyday" else MANIFEST.with_name("jpeg-public-valid-v1.json")
    materialize(args.destination, args.archive, args.from_v1, manifest)
