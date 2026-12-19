#!/usr/bin/env python3
"""tools/ci/cmake_sync.py: the Makefile and CMakeLists.txt build libtoks the same way (`make cmake-sync`).

The Makefile is the build of record; CMakeLists.txt is the reference for projects that embed toks with CMake. For
each configuration the host can build (its asm tier, and PORTABLE=1 / TOKS_PORTABLE=ON), this compares the compile
command of every library source: `make -n -B lib` on one side, CMake's compile_commands.json on the other
(TOKS_WARNINGS=ON, no build type, the Makefile's compiler). The two must name the same sources, and each source the
same flags, as a set: paths made absolute, and what only says where the output or the dependency file goes, or which
macOS sdk CMake picked, left out. Exit 1 with the differences. Needs cmake >= 3.21 and ninja or make. docs/portable.md.
"""

import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAKES_ARG = {"-o", "-MF", "-MT", "-MQ", "-arch", "-isysroot"}          # dropped with their argument
DROP = {"-c", "-MMD", "-MP", "-MD"}
DROP_PREFIX = ("-mmacosx-version-min=", "-mmacos-version-min=")


def norm(tokens, src):
    """the flags of one compile as a set; tokens[0] is the compiler"""
    out, i = set(), 1
    while i < len(tokens):
        t = tokens[i]
        i += 1
        if t in TAKES_ARG:
            i += 1
        elif t in DROP or t.startswith(DROP_PREFIX) or os.path.abspath(os.path.join(ROOT, t)) == src:
            pass
        elif t == "-I":
            out.add("-I" + os.path.abspath(os.path.join(ROOT, tokens[i])))
            i += 1
        elif t.startswith("-I"):
            out.add("-I" + os.path.abspath(os.path.join(ROOT, t[2:])))
        else:
            out.add(t)
    return out


def from_make(tmp, portable, cc):
    cmd = ["make", "-n", "-B", "lib", "CC=" + cc, "BUILD_DIR=" + os.path.join(tmp, "make")]
    cmd += ["PORTABLE=1"] if portable else []
    text = subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True).stdout
    out = {}
    for line in text.splitlines():
        if " -c " not in line:
            continue
        tok = shlex.split(line)
        src = tok[tok.index("-c") + 1]
        if src.startswith("src/img/") or src.startswith("tools/"):          # libtoks_img: the Makefile's alone
            continue
        src = os.path.join(ROOT, src)
        out[src] = norm(tok, src)
    return out


def from_cmake(tmp, portable, cc):
    b = os.path.join(tmp, "cmake")
    gen = ["-G", "Ninja"] if shutil.which("ninja") else []
    cmd = ["cmake", "-S", ROOT, "-B", b, *gen, "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", "-DCMAKE_BUILD_TYPE=",
           "-DTOKS_WARNINGS=ON", "-DTOKS_BUILD_TESTS=OFF", "-DCMAKE_C_COMPILER=" + shutil.which(cc),
           "-DTOKS_PORTABLE=" + ("ON" if portable else "OFF")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("cmake_sync: cmake failed:\n" + r.stdout + r.stderr)
    out = {}
    for e in json.load(open(os.path.join(b, "compile_commands.json"))):
        src = os.path.abspath(e["file"])
        out[src] = norm(shlex.split(e["command"]) if "command" in e else e["arguments"], src)
    return out


def main():
    bad, cc = 0, os.environ.get("CC", "clang")           # the Makefile's default compiler
    for portable in (False, True):
        name = "portable" if portable else "asm"
        with tempfile.TemporaryDirectory() as tmp:
            mk = from_make(tmp, portable, cc)
            cm = from_cmake(tmp, portable, cc)
        for src in sorted(set(mk) | set(cm)):
            rel = os.path.relpath(src, ROOT)
            if src not in cm or src not in mk:
                print(f"cmake_sync: {name}: {rel} is built by {'the Makefile' if src in mk else 'CMake'} only")
                bad += 1
            elif mk[src] != cm[src]:
                print(f"cmake_sync: {name}: {rel}: Makefile only: {' '.join(sorted(mk[src] - cm[src])) or '-'}; "
                      f"CMake only: {' '.join(sorted(cm[src] - mk[src])) or '-'}")
                bad += 1
        print(f"cmake_sync: {name}: {len(mk)} sources by the Makefile, {len(cm)} by CMake ({cc})")
    print("cmake_sync: " + (f"FAIL, {bad} differences" if bad else "ok: the same sources, the same flags"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
