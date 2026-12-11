#!/usr/bin/env python3
"""Verify or unpack the frozen image benchmark corpus using Python's standard library."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

MANIFEST = Path(__file__).with_name("images-v1.json")


def records():
    manifest = json.loads(MANIFEST.read_bytes())
    return manifest["images"] + manifest["models"] + manifest["metadata"]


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


def verify(root):
    expected = records()
    actual = {f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file()}
    names = {entry["path"] for entry in expected}
    if actual != names:
        raise ValueError(f"Missing files {sorted(names - actual)}. Extra files {sorted(actual - names)}.")
    for entry in expected:
        with (root / entry["path"]).open("rb") as stream:
            verify_stream(stream, entry)


def unpack(archive, root):
    if root.exists():
        raise FileExistsError(f"{root} already exists. Use verify to check it.")
    root.parent.mkdir(parents=True, exist_ok=True)
    entries = records()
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
    commands.add_parser("verify").add_argument("directory", type=Path)
    extract = commands.add_parser("unpack")
    extract.add_argument("archive", type=Path)
    extract.add_argument("directory", type=Path)
    args = ap.parse_args()
    if args.command == "unpack":
        unpack(args.archive, args.directory)
    else:
        verify(args.directory)
    print(f"Verified {len(records())} files against {MANIFEST.name}")


if __name__ == "__main__":
    main()
