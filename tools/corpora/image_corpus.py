#!/usr/bin/env python3
"""Verify or unpack a pinned image set using Python's standard library.

Each set is a manifest in tools/corpora (images-v2.json, grid-v1.json, png-extra-v1.json) listing every file's path,
length and SHA-256. The files themselves live outside Git; see docs/bench/decode.md.

    python3 tools/corpora/image_corpus.py verify <dir> [--manifest grid-v1]
    python3 tools/corpora/image_corpus.py unpack <archive.zip> <dir> [--manifest images-v2]
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

SETS = ("images-v2", "jpeg-everyday-v1", "jpeg-public-valid-v1", "png-extra-v1", "grid-v1")
MANIFEST = Path(__file__).with_name("images-v2.json")


def manifest_path(name):
    """A set's manifest: a bare name (images-v2) is looked up in tools/corpora."""
    path = Path(name)
    return path if path.suffix == ".json" else MANIFEST.with_name(name + ".json")


def records(manifest=MANIFEST):
    data = json.loads(Path(manifest).read_bytes())
    return data["images"] + data.get("models", []) + data.get("metadata", [])


def verify_stream(stream, entry, output=None):
    digest = hashlib.sha256()
    size = 0
    while chunk := stream.read(1 << 20):
        size += len(chunk)
        if size > entry["bytes"]:
            raise ValueError(f"{entry['path']} exceeds its pinned size")
        digest.update(chunk)
        if output is not None:
            output.write(chunk)
    if size != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
        raise ValueError(f"{entry['path']} differs from the pinned corpus")


def verify(root, manifest=MANIFEST):
    expected = records(manifest)
    actual = {f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file()}
    names = {entry["path"] for entry in expected}
    if actual != names:
        raise ValueError(f"Missing files {sorted(names - actual)}. Extra files {sorted(actual - names)}.")
    for entry in expected:
        with (root / entry["path"]).open("rb") as stream:
            verify_stream(stream, entry)


def unpack(archive, root, manifest=MANIFEST):
    if root.exists():
        raise FileExistsError(f"{root} already exists. Use verify to check it.")
    root.parent.mkdir(parents=True, exist_ok=True)
    entries = records(manifest)
    with tempfile.TemporaryDirectory(dir=root.parent) as temp, zipfile.ZipFile(archive) as bundle:
        if sorted(bundle.namelist()) != sorted(entry["path"] for entry in entries):
            raise ValueError("Archive members differ from the pinned manifest")
        staged = Path(temp) / "corpus"
        for entry in entries:
            dest = staged / entry["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(entry["path"]) as src, dest.open("wb") as dst:
                verify_stream(src, entry, dst)
        staged.rename(root)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="command", required=True)
    check = commands.add_parser("verify")
    check.add_argument("directory", type=Path)
    extract = commands.add_parser("unpack")
    extract.add_argument("archive", type=Path)
    extract.add_argument("directory", type=Path)
    for sub in (check, extract):
        sub.add_argument("--manifest", default="images-v2", help="set name in tools/corpora, or a .json path")
    args = ap.parse_args()
    manifest = manifest_path(args.manifest)
    if args.command == "unpack":
        unpack(args.archive, args.directory, manifest)
    else:
        verify(args.directory, manifest)
    print(f"Verified {len(records(manifest))} files against {manifest.name}")


if __name__ == "__main__":
    main()
