"""Run python3 tests/chat/encode_matrix.py after tools/ci/fetch_tokenizers.py.

Strict offline integration test: every pinned tokenizer must be present.
"""

import os
from pathlib import Path
import runpy
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
BUILD = Path("build/matrix")


def contexts(tmp):
    pins = runpy.run_path(str(ROOT / "tools/ci/fetch_tokenizers.py"))
    dirs = pins["cache_dirs"]()
    table, errors = pins["pin_table"]()
    for (group, name), (_, digest) in table.items():
        path = Path(dirs[group]) / name
        if not path.is_file() or pins["sha256_file"](path) != digest:
            errors.append(f"missing or wrong pin: {group}/{name}")
    if errors:
        sys.exit("\n".join(errors))

    with open(pins["LEDGER"], encoding="utf-8") as ledger:
        rows = [line.split() for line in ledger if line.strip() and not line.startswith("#")]
    refused = {row[1] for row in rows if row[3] == "refused"}
    cache = Path(dirs["tokenizers"])
    # The flat cache duplicates Kimi's model and companions. Load each Kimi
    # directory once, and stage Qwen's three files under their hub names.
    names = {name for group, name in table if group == "tokenizers"}
    for model in sorted(n for n in names if n.endswith(".tiktoken")):
        stem = Path(model).stem
        companions = {n for n in names if n.startswith(stem + "_")}
        names -= companions | {model}
        if stem in dirs:
            yield "load", stem, dirs[stem]
        else:
            directory = tmp / stem
            directory.mkdir()
            shutil.copyfile(cache / model, directory / "qwen.tiktoken")
            for name in companions:
                shutil.copyfile(cache / name, directory / name[len(stem) + 1:])
            yield "load", stem, directory
    for name in sorted(names):
        yield "refuse" if name in refused else "load", name, cache / name


def main():
    sys.dont_write_bytecode = True
    os.chdir(ROOT)
    with tempfile.TemporaryDirectory() as tmp:
        args = [arg for case in contexts(Path(tmp)) for arg in case]
        subprocess.run(["make", "-s", f"BUILD_DIR={BUILD}", "chat"], check=True)
        exe = BUILD / "encode_matrix"
        subprocess.run([*shlex.split(os.getenv("CC", "cc")), "-std=c17", "-Wall", "-Wextra",
                        "-Wconversion", "-Werror", "-Iinclude", "tests/chat/encode_matrix.c",
                        BUILD / "libtoks_chat.a", BUILD / "libtoks.a", "-lm", "-pthread", "-o", exe], check=True)
        sys.exit(subprocess.run([exe, *args]).returncode)


if __name__ == "__main__":
    main()
