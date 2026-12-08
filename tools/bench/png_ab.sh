#!/bin/sh
# tools/bench/png_ab.sh: PNG decode and bytes-to-tensor time of two libtoks_img builds (A, B), the raw log behind
# docs/bench/png.md. Run from this source root (B's tools are used for both); A and B are source trees, e.g. a
# master worktree and this one.
#
#   PINCPU=8 TOKS_HOST_KEY=gb10 tools/bench/png_ab.sh <treeA> <treeB> <png dir> <configs dir> > docs/bench/raw/png-<A>-<B>-<host>.log
#
# env: PINCPU (pins with taskset on linux), TOKS_HOST_KEY (docs/machines.md), REPS (11), PY (python3 with numpy and
#      Pillow, for png_stages.py), CC (clang)
# Per model config (<configs dir>/*.json, a checkpoint's preprocessor_config.json), tools/bench/png_ab.c times every
# <png dir>/*.png, once per build in the order A B B A so a drift in the host's load cancels. Then
# tools/bench/png_stages.py times the stage breakdown, A B B A. The log starts with the host, both builds (git
# commit, libtoks_img sha256), the configs and the PNGs (size, sha256), and records the load around every run.
# Exactness is test_png_fast's job (make test); this script only times. tools/bench/png_table.py reads the logs.
set -e
TA=$1
TB=$2
FX=$3
CFG=$4
[ -d "$TA" ] && [ -d "$TB" ] && [ -d "$FX" ] && [ -d "$CFG" ] || { sed -n '6p' "$0" >&2; exit 2; }
TOKS_BENCH_TEXT=${TOKS_BENCH_TEXT:-none}   # common.sh is sourced for its host and load receipts; no text corpus here
. tools/bench/common.sh
REPS=${REPS:-11}
PY=${PY:-python3}
CC=${CC:-clang}
PIN=""
[ -n "${PINCPU:-}" ] && [ "$(uname)" = Linux ] && PIN="taskset -c $PINCPU"
mkvar() { (cd "$1" && printf 'print-%%:\n\t@echo $($*)\n' | make -s -f Makefile -f - "print-$2"); }
host_lines
[ -n "$PIN" ] && echo "CORE cpu $PINCPU $(lscpu -p=CPU,MODELNAME 2>/dev/null | grep "^$PINCPU," | cut -d, -f2)"
echo "COMPILER $($CC --version | head -1)"
echo "PYTHON $($PY -c 'import platform, numpy, PIL; print(platform.python_version(), "numpy", numpy.__version__, "pillow", PIL.__version__)')"
echo "PIN '$PIN' REPS $REPS"
mkdir -p build
for t in A B; do
    if [ $t = A ]; then d=$TA; else d=$TB; fi
    make -C "$d" -j8 img >/dev/null
    bd=$d/$(mkvar "$d" BUILD_DIR)
    $CC -std=c17 -O2 -Wall -Wextra -Werror -I"$d/include" -o "build/png_ab_$t" tools/bench/png_ab.c \
        "$bd/libtoks_img.a" -lm -lpthread
    so=$bd/libtoks_img.so
    [ -f "$so" ] || so=$bd/libtoks_img.dylib
    eval "LIB_$t=\$so"
    echo "BUILD $t git $(git -C "$d" rev-parse --short HEAD)$(git -C "$d" diff --quiet HEAD -- src include || echo -dirty)" \
         "libtoks_img.a $($SHA "$bd/libtoks_img.a" | cut -c1-64)"
done
for f in "$CFG"/*.json; do echo "CONFIG $(basename "$f") $($SHA "$f" | cut -c1-16)"; done
for f in "$FX"/*.png; do echo "PNG $(basename "$f") $(wc -c < "$f" | tr -d ' ') $($SHA "$f" | cut -c1-16)"; done
echo "UPTIME $(uptime)"
for f in "$CFG"/*.json; do
    m=$(basename "$f" .json)
    for t in A B B A; do
        echo "RUN $t $m load $(load1)"
        # shellcheck disable=SC2086
        $PIN "./build/png_ab_$t" "$f" "$REPS" "$FX"/*.png | sed "s/^/AB $t $m /"
    done
done
for t in A B B A; do
    eval "lib=\$LIB_$t"
    echo "RUN $t stages load $(load1)"
    # shellcheck disable=SC2086
    $PIN $PY tools/bench/png_stages.py --lib "$lib" --configs-dir "$CFG" --tag $t | sed 's/^/STAGE /'
done
echo "UPTIME $(uptime)"
