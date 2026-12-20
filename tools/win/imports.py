#!/usr/bin/env python3
r"""tools/win/imports.py: the dlls a Windows binary imports, checked against what a stock Windows has.

    python tools/win/imports.py [--allow NAME[,NAME...]] <file.dll | file.pyd | file.exe | file.whl> ...

Prints one line per binary (`imports <file>: <dll> <dll> ...`, llvm-objdump -p's "DLL Name" lines; a wheel is read
member by member, every .pyd and .dll in it) and exits 1 when a binary imports a dll that is not allowed. Allowed
without --allow: KERNEL32.dll and api-ms-win-core-synch-l1-2-0.dll (Windows' own api set for WaitOnAddress, since
Windows 8: toks_par's threads wait on it) and nothing else: the libraries link the static C runtime, so no
vcruntime, no ucrt and no clang runtime dll. --allow adds names; `python3*.dll` style patterns match with fnmatch, case-insensitively.
A wheel must also hold no linker by-product (.pdb, .ilk, .lib, .exp): link.exe writes them beside a module when
it is asked for debug information, and setuptools packs whatever sits in the package directory.
llvm-objdump: beside clang in %TOKS_LLVM_BIN% (default %USERPROFILE%\.cache\toks-llvm\21.1.8\bin), else on PATH.
The release bundle's MANIFEST and the wheel jobs carry these lines (tools/release.sh, docs/release.md).
"""
import fnmatch
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile


def objdump():
    d = os.environ.get("TOKS_LLVM_BIN") or os.path.join(os.path.expanduser("~"), ".cache", "toks-llvm", "21.1.8", "bin")
    for cand in (os.path.join(d, "llvm-objdump.exe"), os.path.join(d, "llvm-objdump")):
        if os.path.isfile(cand):
            return cand
    return shutil.which("llvm-objdump") or sys.exit("imports.py: no llvm-objdump (TOKS_LLVM_BIN, PATH)")


def imports(tool, path):
    out = subprocess.run([tool, "-p", path], check=True, capture_output=True, text=True).stdout
    if "file format coff" not in out.lower():
        sys.exit(f"imports.py: {path} is not a PE/COFF binary")
    return sorted(set(re.findall(r"^\s*DLL Name: (\S+)", out, re.M)), key=str.lower)


def main(argv):
    allow = ["KERNEL32.dll", "api-ms-win-core-synch-l1-2-0.dll"]
    if argv[:1] == ["--allow"]:
        allow += argv[1].split(",")
        argv = argv[2:]
    if not argv:
        sys.exit(__doc__)
    tool, bad, n = objdump(), 0, 0
    with tempfile.TemporaryDirectory() as tmp:
        for arg in argv:
            files = [(os.path.basename(arg), arg)]
            if arg.endswith(".whl"):
                with zipfile.ZipFile(arg) as z:
                    names = [m for m in z.namelist() if m.lower().endswith((".pyd", ".dll"))]
                    if not names:
                        sys.exit(f"imports.py: no .pyd in {arg}")
                    stray = [m for m in z.namelist() if m.lower().endswith((".pdb", ".ilk", ".lib", ".exp"))]
                    if stray:
                        print(f"imports {os.path.basename(arg)}: NOT ALLOWED in a wheel: {' '.join(stray)}")
                        bad += 1
                    sub = os.path.join(tmp, str(n))
                    files = [(f"{os.path.basename(arg)}:{m}", z.extract(m, sub)) for m in names]
            for label, path in files:
                n += 1
                dlls = imports(tool, path)
                extra = [d for d in dlls if not any(fnmatch.fnmatch(d.lower(), a.lower()) for a in allow)]
                print(f"imports {label}: {' '.join(dlls) or '(none)'}" + (f"   NOT ALLOWED: {' '.join(extra)}" if extra else ""))
                bad += bool(extra)
    print(f"imports.py: {n} binaries, {bad} findings (a dll outside {' '.join(allow)}; a wheel's linker by-products)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
