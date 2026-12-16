#!/usr/bin/env bash
# Image regression suite. Build a base ref (default origin/master) and the working tree.
# Check decoding against Pillow on both tiers (decode_check.py), then compare performance
# file by file (img_regression.py). Exit nonzero on any mismatch or sustained slowdown.
# See docs/bench/decode.md for setup, options and the per-file gate.
#
#   TOKS_FIXTURES=<dir> FORMAT=jpeg,png tools/bench/img_regression.sh [base ref] [timing options, e.g. --tokenize]
#
# env: TOKS_FIXTURES (one folder per set), FORMAT (all, or e.g. png,gif), SETS (default all five), PINCPU (taskset
#      on Linux), PY (python3 with numpy, Pillow and opencv-python-headless), OUT (default build/img-regression)
set -eo pipefail  # tee must not hide a failure from either decoder tool
BASE=${1:-origin/master}
[ $# -gt 0 ] && shift
[ -n "${TOKS_FIXTURES:-}" ] && [ -d "$TOKS_FIXTURES" ] || { sed -n '7p' "$0" >&2; exit 2; }
TOKS_BENCH_TEXT=${TOKS_BENCH_TEXT:-none}   # common.sh is sourced for its host and load receipts; no text corpus here
. tools/bench/common.sh
PY=${PY:-python3}
FORMAT=${FORMAT:-all}
SETS=${SETS:-images-v2,jpeg-everyday-v1,jpeg-public-valid-v1,png-extra-v1,grid-v1}
OUT=${OUT:-build/img-regression}
PIN=""
[ -n "${PINCPU:-}" ] && [ "$(uname)" = Linux ] && PIN="taskset -c $PINCPU"
mkvar() { (cd "$1" && printf 'print-%%:\n\t@echo $($*)\n' | make -s -f Makefile -f - "print-$2"); }
ext=so
[ "$(uname)" = Darwin ] && ext=dylib
stamp=$(date +%Y%m%d-%H%M%S)
log="$OUT/img-regression-$stamp.log"
check="$OUT/check-$stamp.jsonl"
timing="$OUT/timing-$stamp.jsonl"
rm -rf "$OUT/base"
mkdir -p "$OUT/base"
git archive "$BASE" | tar -x -C "$OUT/base"
make -C "$OUT/base" -j8 img >/dev/null
make -j8 img >/dev/null
cp "$OUT/base/$(mkvar "$OUT/base" BUILD_DIR)/libtoks_img.$ext" "$OUT/A.$ext"
cp "$(mkvar . BUILD_DIR)/libtoks_img.$ext" "$OUT/B.$ext"
{
    host_lines
    [ -n "$PIN" ] && echo "CORE cpu $PINCPU $(lscpu -p=CPU,MODELNAME 2>/dev/null | grep "^$PINCPU," | cut -d, -f2)"
    echo "BUILD A $BASE $(git rev-parse --short "$BASE") B $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src include || echo -dirty)"
    echo "PYTHON $($PY -c 'import platform, numpy, PIL, cv2; print(platform.python_version(), "numpy", numpy.__version__, "pillow", PIL.__version__, "opencv", cv2.__version__)')"
    echo "UPTIME $(uptime)"
} > "$log"
cat "$log"
status=0
# shellcheck disable=SC2086
$PIN $PY tools/bench/decode_check.py --lib "$OUT/B.$ext" --fixtures "$TOKS_FIXTURES" --sets "$SETS" \
    --format "$FORMAT" --independent --out "$check" | tee -a "$log" || status=1
echo "RUN timing load $(load1)" | tee -a "$log"
# shellcheck disable=SC2086
$PIN $PY tools/bench/img_regression.py --base "$OUT/A.$ext" --candidate "$OUT/B.$ext" --fixtures "$TOKS_FIXTURES" \
    --sets "$SETS" --format "$FORMAT" --out "$timing" "$@" | tee -a "$log" || status=1
echo "UPTIME $(uptime)" >> "$log"
echo "receipts: $log $check $timing"
exit $status
