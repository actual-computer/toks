#!/bin/sh
# tools/release.sh: the toks release artifacts of this host (docs/release.md), from the repository root:
#
#   build/release/toks-<version>-<os>-<isa>.tar.gz   include/{toks.h, toks.inc, toks_asm.h}, lib/libtoks.{a,so|dylib},
#                                                    LICENSE, NOTICE, LICENSING.md, THIRD_PARTY_NOTICES.md,
#                                                    MANIFEST (version, commit, compiler, kernels, sha256 of each file)
#   build/release/toks-<version>-windows-x86_64.zip  the same on Windows (Git Bash): lib/libtoks.lib (static),
#                                                    lib/toks.dll + lib/toks.lib (its import library), and
#                                                    libtoks_img.lib, toks_img.dll + toks_img.lib beside them
#   build/wheels/libtoks-<version>-cp3XX-*.whl       python/build.sh (every CPython, tested)
#
# The library in the tarball is the one `make test` just tested (same BUILD_DIR). Windows has no make: there the
# library is the one tools\win\build.cmd built and tools\win\test.cmd tested (build/windows-x86_64), with the clang
# of %TOKS_LLVM_BIN% (default %USERPROFILE%\.cache\toks-llvm\21.1.8\bin), and tools\win\consumer.cmd then builds a
# program against the packed bundle with clang and with cl. On a lab host the tree has no
# .git (tools/remote.sh): pass TOKS_COMMIT=$(git rev-parse HEAD). At a tag, the tag must be v<TOKS_VERSION>.
#
#   tools/remote.sh <host> "TOKS_COMMIT=$(git rev-parse HEAD) sh tools/release.sh"
set -eu
v=$(sed -n 's/^#define TOKS_VERSION  *"\([0-9.]*\)".*/\1/p' include/toks.h)
[ -n "$v" ] || { echo "release: no TOKS_VERSION in include/toks.h" >&2; exit 1; }
commit=${TOKS_COMMIT:-$(git rev-parse HEAD 2>/dev/null || echo unknown)}
if tag=$(git describe --tags --exact-match 2>/dev/null); then
    [ "$tag" = "v$v" ] || { echo "release: HEAD is tag $tag but toks.h says $v" >&2; exit 1; }
    [ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "release: $tag with local changes" >&2; exit 1; }
fi
cc=${CC:-clang}
export UV_PYTHON_PREFERENCE=only-managed            # python only through uv, kept under build/ (python/build.sh)
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$PWD/build/uv-python}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/build/uv-cache}"
if command -v sha256sum >/dev/null 2>&1; then sum=sha256sum; else sum="shasum -a 256"; fi
case "$(uname -s)" in
    Darwin) os=macos; so=libtoks.dylib; img_so=libtoks_img.dylib ;;
    MINGW*|MSYS*) os=windows ;;
    *) os=linux; so=libtoks.so; img_so=libtoks_img.so ;;
esac
case "$(uname -m)" in arm64|aarch64) isa=arm64 ;; *) isa=x86_64 ;; esac
name=toks-$v-$os-$isa
obj=build/release/obj-$os-$isa
out=build/release/$name
py="uv run -q --no-project --python 3.13 python"
rm -rf "$out" "$out.tar.gz" "$out.zip"
mkdir -p "$out/include" "$out/lib"
if [ "$os" = windows ]; then
    [ "$isa" = x86_64 ] || { echo "release: the Windows bundle is x86-64 only (tools/win/build.cmd)" >&2; exit 1; }
    export TOKS_LLVM_BIN="${TOKS_LLVM_BIN:-$(cygpath -w "$USERPROFILE/.cache/toks-llvm/21.1.8/bin")}"
    cc=${CC:-$(cygpath -m "$TOKS_LLVM_BIN")/clang}
    obj=build/windows-x86_64                         # build.cmd's own directory: test.cmd runs what is there
    rm -rf "$obj"
    cmd //c "tools\\win\\build.cmd"
    cmd //c "tools\\win\\test.cmd"
    $py -E tests/img/jpeg_fixtures.py --lib "$obj/toks_img.dll"
    cp "$obj/libtoks.lib" "$obj/toks.dll" "$obj/toks.lib" "$obj/libtoks_img.lib" "$obj/toks_img.dll" "$obj/toks_img.lib" "$out/lib/"
    # the dlls' own imports: Windows' own KERNEL32.dll and synch api set (the static C runtime, nothing of clang's),
    # or imports.py fails the release here
    $py tools/win/imports.py "$out/lib/toks.dll" "$out/lib/toks_img.dll" > "$obj/imports.txt" || { cat "$obj/imports.txt"; exit 1; }
else
    ${TASKSET:-} make -j "${JOBS:-8}" BUILD_DIR="$obj" lib test
    cp "$obj/libtoks.a" "$obj/$so" "$out/lib/"
    [ ! -f "$obj/libtoks_img.a" ] || cp "$obj/libtoks_img.a" "$obj/$img_so" "$out/lib/"
fi
cp include/toks.h "$out/include/"
[ ! -f include/toks_img.h ] || cp include/toks_img.h "$out/include/"
$py tools/gen/asm_inc.py "$out/include" "$cc" >/dev/null
cp LICENSE NOTICE LICENSING.md THIRD_PARTY_NOTICES.md "$out/"
{
    echo "toks $v"
    echo "commit $commit"
    echo "target $os-$isa"
    echo "cc $($cc --version | head -1)"
    echo "kernels $(tr -d '\r' < "$obj/have.txt" | sed 's/^ *//')"
    # the .so's glibc floor: the newest symbol version it binds (libtoks.a binds none until it is linked)
    [ "$os" != linux ] || echo "glibc $(llvm-objdump -T "$obj/$so" | sed -n 's/.*GLIBC_\([0-9.]*\).*/\1/p' | sort -t. -k1,1n -k2,2n | tail -1)"
    [ "$os" != windows ] || grep '^imports ' "$obj/imports.txt" | tr -d '\r'
    (cd "$out" && find include lib LICENSE NOTICE LICENSING.md THIRD_PARTY_NOTICES.md -type f | sort | while read -r f; do
        echo "sha256 $($sum "$f" | cut -d' ' -f1) $f"
    done)
} > "$out/MANIFEST"
if [ "$os" = windows ]; then
    (cd build/release && $py -m zipfile -c "$name.zip" "$name")
    echo "== $out.zip"
    cat "$out/MANIFEST"
    # the consumer check on what the zip holds, not on the directory it was packed from
    rm -rf build/consumer-bundle && mkdir -p build/consumer-bundle
    $py -m zipfile -e "$out.zip" build/consumer-bundle
    cmd //c "tools\\win\\consumer.cmd build\\consumer-bundle\\$name"
else
    COPYFILE_DISABLE=1 tar -C build/release -czf "$out.tar.gz" "$name"   # no macOS ._ xattr files
    echo "== $out.tar.gz"
    cat "$out/MANIFEST"
fi
[ "${WHEELS:-1}" = 0 ] || sh python/build.sh
