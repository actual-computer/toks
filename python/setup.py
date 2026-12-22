"""python/setup.py: the toks extension module (PEP 517 via setuptools; pyproject.toml has the metadata).

    uv build --wheel python --out-dir build/wheels          # from the repository root

The Makefile builds a separate static archive for each extension. Only the PyInit_* symbols are
exported, and importing toks alone does not load the image code.

Windows (x86-64) has no make: tools\\win\\build.cmd lib builds the two static libraries (libtoks.lib,
libtoks_img.lib) with the clang it always uses (%TOKS_LLVM_BIN%, docs/portable.md), and the same clang compiles
and links each module against the static C runtime, so a .pyd imports KERNEL32.dll and python3XX.dll alone.
"""
import os
import platform
import re
import subprocess
import sys
import sysconfig

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# PEP 639 license-files are read relative to this directory, so the repository's texts are copied here first
# (the copies are gitignored); the wheel then carries them under libtoks-*.dist-info/licenses/.
for _name in ("LICENSE", "NOTICE", "LICENSING.md", "THIRD_PARTY_NOTICES.md"):
    _src = os.path.join(ROOT, _name)
    if os.path.isfile(_src):
        with open(_src, "rb") as _f:
            _data = _f.read()
        with open(os.path.join(HERE, _name), "wb") as _f:
            _f.write(_data)


def _version():
    """TOKS_VERSION of include/toks.h: the wheel's version is the library's, never a second number"""
    with open(os.path.join(ROOT, "include", "toks.h"), encoding="utf-8") as f:
        m = re.search(r'^#define TOKS_VERSION +"([0-9]+\.[0-9]+\.[0-9]+)"', f.read(), re.M)
    if m is None:
        raise RuntimeError("toks: no TOKS_VERSION in include/toks.h")
    return m.group(1)


def _isa():
    m = platform.machine().lower()
    return "arm64" if m in ("arm64", "aarch64") else "x86_64" if m in ("x86_64", "amd64") else m


def _win_clang():
    """the clang tools\\win\\build.cmd runs: %TOKS_LLVM_BIN%, default %USERPROFILE%\\.cache\\toks-llvm\\21.1.8\\bin"""
    d = os.environ.get("TOKS_LLVM_BIN") or os.path.join(os.path.expanduser("~"), ".cache", "toks-llvm", "21.1.8", "bin")
    return os.path.join(d, "clang.exe")


def _win_libs(bdir):
    """tools\\win\\build.cmd lib into <root>/<bdir>; nothing to do when both libraries are newer than every input (the
    wheels of five CPythons share one build)"""
    libs = [os.path.join(ROOT, bdir, n) for n in ("libtoks.lib", "libtoks_img.lib")]
    tops = [os.path.join(ROOT, *t) for t in (("src",), ("include",), ("tools", "win"), ("tools", "gen"))]
    newest = max(os.path.getmtime(os.path.join(d, f)) for top in tops for d, _, fs in os.walk(top) for f in fs)
    if all(os.path.isfile(lib) and os.path.getmtime(lib) > newest for lib in libs):
        return
    r = subprocess.run(["cmd", "/c", "tools\\win\\build.cmd", "lib"], cwd=ROOT,
                       env=dict(os.environ, TOKS_WIN_BUILD=bdir.replace("/", "\\")))
    if r.returncode != 0:
        for lib in libs:
            if os.path.isfile(lib):
                os.remove(lib)
        raise RuntimeError(f"toks: tools\\win\\build.cmd lib failed (exit {r.returncode})")


class BuildExt(build_ext):
    def _build_windows(self, ext, bdir):
        if _isa() != "x86_64":
            raise RuntimeError("toks: the Windows wheel is x86-64 only (tools\\win\\build.cmd)")
        _win_libs(bdir)
        lib = os.path.join(ROOT, bdir, "libtoks_img.lib" if ext.name == "toks.image" else "libtoks.lib")
        out = os.path.abspath(self.get_ext_fullpath(ext.name))
        tmp = os.path.abspath(os.path.join(self.build_temp, ext.name))   # the import library link.exe writes: not shipped
        os.makedirs(os.path.dirname(out), exist_ok=True)
        os.makedirs(tmp, exist_ok=True)
        inc = dict.fromkeys(p for p in (sysconfig.get_path("include"), sysconfig.get_path("platinclude"),
                                        os.path.join(sys.base_prefix, "include")) if p)
        # no -g flag at all, not even -g0: any of them makes clang's driver hand link.exe /debug, which writes a .pdb
        # and an incremental-link .ilk beside the module (they ended up in the wheel) and pads the module itself
        flags = [a for a in ext.extra_compile_args if not a.startswith("-g")]
        cmd = [_win_clang(), *flags, "-D_CRT_SECURE_NO_WARNINGS", *(f"-I{d}" for d in ext.include_dirs),
               *(a for d in inc for a in ("-isystem", d)), "-shared", "-o", out, *ext.sources, lib,
               f"-L{os.path.join(sys.base_prefix, 'libs')}", f"-Wl,/implib:{os.path.join(tmp, 'module.lib')}"]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=HERE)

    def build_extension(self, ext):
        if not os.path.isfile(os.path.join(ROOT, "include", "toks.h")):
            raise RuntimeError(f"toks: build the wheel from the toks repository (no include/toks.h under {ROOT})")
        plat = sysconfig.get_platform().replace("-", "_").replace(".", "_")
        bdir = f"build/python/{plat}"
        if sys.platform == "win32":
            return self._build_windows(ext, bdir)
        env = dict(os.environ)
        env.setdefault("CC", "clang")
        if sys.platform == "darwin":
            env.setdefault("MACOSX_DEPLOYMENT_TARGET", sysconfig.get_config_var("MACOSX_DEPLOYMENT_TARGET") or "11.0")
        jobs = str(min(8, os.cpu_count() or 1))
        archive = "libtoks_img.a" if ext.name == "toks.image" else "libtoks.a"
        make = ["make", "-C", ROOT, "-j", jobs, f"BUILD_DIR={bdir}"]
        if sys.platform.startswith("linux"):
            make.append("TFLAGS=-include python/manylinux.h")
        subprocess.run([*make, f"{bdir}/{archive}"], check=True, env=env)
        lib = os.path.join(ROOT, bdir, archive)
        ext.extra_objects = [lib]
        ext.depends = [lib]                 # setuptools relinks only when a source or a dependency is newer
        super().build_extension(ext)


os.environ.setdefault("CC", "clang")     # the library's compiler (LLVM) for the module too

cflags = ["-std=c11", "-O3", "-g0", "-fvisibility=hidden", "-Wall", "-Wextra", "-Werror",
          "-Wno-missing-field-initializers"]
if sys.platform.startswith("linux"):
    cflags += ["-fcf-protection=full"] if _isa() == "x86_64" else ["-mbranch-protection=bti"]


def extension(name):
    ldflags = []
    if sys.platform == "darwin":
        ldflags = [f"-Wl,-exported_symbol,_PyInit_{name}", "-Wl,-dead_strip"]
    elif sys.platform.startswith("linux"):
        ldflags = ["-Wl,--exclude-libs,ALL", "-Wl,--gc-sections", "-Wl,-z,noexecstack", "-Wl,-z,relro,-z,now"]
        # Before glibc 2.34 the loader's entry points (image) live in libdl and the threads' (_toks) in libpthread.
        lib, so = ("dl", "libdl.so.2") if name == "image" else ("pthread", "libpthread.so.0")
        glibc = platform.libc_ver()[0] == "glibc"
        ldflags += ["-lm", f"-Wl,--no-as-needed,-l:{so},--as-needed" if glibc else f"-l{lib}"]
    return Extension(f"toks.{name}", sources=[f"toks/{name}.c"],
                     include_dirs=[os.path.join(ROOT, "include"), os.path.join(ROOT, "src", "par")],
                     extra_compile_args=cflags, extra_link_args=ldflags)


setup(
    version=_version(),
    ext_modules=[extension("_toks"), extension("image")],
    cmdclass={"build_ext": BuildExt},
)
