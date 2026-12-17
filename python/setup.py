"""python/setup.py: the toks extension module (PEP 517 via setuptools; pyproject.toml has the metadata).

    uv build --wheel python --out-dir build/wheels          # from the repository root

The Makefile builds a separate static archive for each extension. Only the PyInit_* symbols are
exported, and importing toks alone does not load the image code.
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


class BuildExt(build_ext):
    def build_extension(self, ext):
        if not os.path.isfile(os.path.join(ROOT, "include", "toks.h")):
            raise RuntimeError(f"toks: build the wheel from the toks repository (no include/toks.h under {ROOT})")
        plat = sysconfig.get_platform().replace("-", "_").replace(".", "_")
        bdir = f"build/python/{plat}"
        env = dict(os.environ)
        env.setdefault("CC", "clang")
        if sys.platform == "darwin":
            env.setdefault("MACOSX_DEPLOYMENT_TARGET", sysconfig.get_config_var("MACOSX_DEPLOYMENT_TARGET") or "11.0")
        jobs = str(min(8, os.cpu_count() or 1))
        archive = "libtoks_img.a" if ext.name == "toks.image" else "libtoks.a"
        make = ["make", "-C", ROOT, "-j", jobs, f"BUILD_DIR={bdir}"]
        if ext.name == "toks.image" and sys.platform.startswith("linux"):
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
        if name == "image":
            # Before glibc 2.34 the loader entry points live in libdl, not libc.
            dl = "-Wl,--no-as-needed,-l:libdl.so.2,--as-needed" if platform.libc_ver()[0] == "glibc" else "-ldl"
            ldflags += ["-lm", dl]
    return Extension(f"toks.{name}", sources=[f"toks/{name}.c"], include_dirs=[os.path.join(ROOT, "include")],
                     extra_compile_args=cflags, extra_link_args=ldflags)


setup(
    version=_version(),
    ext_modules=[extension("_toks"), extension("image")],
    cmdclass={"build_ext": BuildExt},
)
