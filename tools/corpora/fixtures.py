#!/usr/bin/env python3
"""Fetch one pinned decoder set or the full suite from private S3 storage."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile

import image_corpus
import jpeg_everyday


def fetch(root, url, name):
    dest = root / name
    manifest = image_corpus.manifest_path(name)
    if dest.exists():
        image_corpus.verify(dest, manifest)
        print(f"{name}: verified existing files")
        return

    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        archive = Path(tmp) / (name + ".zip")
        result = subprocess.run(["aws", "s3", "cp", f"{url}/{name}.zip", str(archive), "--only-show-errors"])
        if result.returncode:
            raise SystemExit(f"{name}: download failed")
        # The two JPEG archives also pin an embedded copy of the manifest.
        if name in ("jpeg-everyday-v1", "jpeg-public-valid-v1"):
            jpeg_everyday.materialize(dest, archive, None, manifest)
        else:
            image_corpus.unpack(archive, dest, manifest)
    print(f"{name}: fetched and verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("fetch", help="download and verify; check existing sets in place")
    get.add_argument("set", nargs="?", choices=image_corpus.SETS, help="default: all sets")
    args = parser.parse_args()
    root = os.environ.get("TOKS_FIXTURES")
    url = os.environ.get("TOKS_FIXTURES_S3_URL", "").rstrip("/")
    if not root:
        parser.error("set TOKS_FIXTURES to a directory outside the repository")
    if not url.startswith("s3://") or url.startswith("s3:///"):
        parser.error("set TOKS_FIXTURES_S3_URL to the private S3 bucket or prefix (s3://...)")
    for name in (args.set,) if args.set else image_corpus.SETS:
        try:
            fetch(Path(root), url, name)
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            raise SystemExit(f"{name}: {exc}") from exc


if __name__ == "__main__":
    main()
