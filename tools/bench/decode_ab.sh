#!/usr/bin/env bash
# tools/bench/decode_ab.sh: the image decoder suite, run before merging any change to a decoder. It builds a base (a
# git ref, default origin/master) and this tree, checks this tree's decoders against Pillow on every tier
# (decode_check.py), then times every file against the base (decode_ab.py). It fails if any file decodes wrong or
# any single file got slower. See docs/bench/decode.md.
#
#   TOKS_FIXTURES=<dir> PINCPU=8 tools/bench/decode_ab.sh [base ref] [decode_ab.py options, e.g. --gate 3]
#
# env: TOKS_FIXTURES (one folder per set), FORMAT (all, or e.g. png,gif), SETS (default all five), PINCPU (taskset
#      on Linux), PY (python3 with numpy, Pillow and opencv-python-headless), OUT (default build/decode-ab)
set -eo pipefail  # tee must not hide a failure from either decoder tool
BASE=${1:-origin/master}
[ $# -gt 0 ] && shift
[ -n "${TOKS_FIXTURES:-}" ] && [ -d "$TOKS_FIXTURES" ] || { sed -n '7p' "$0" >&2; exit 2; }
TOKS_BENCH_TEXT=${TOKS_BENCH_TEXT:-none}   # common.sh is sourced for its host and load receipts; no text corpus here
. tools/bench/common.sh
PY=${PY:-python3}
FORMAT=${FORMAT:-all}
SETS=${SETS:-images-v2,jpeg-everyday-v1,jpeg-public-valid-v1,png-extra-v1,grid-v1}
OUT=${OUT:-build/decode-ab}
PIN=""
[ -n "${PINCPU:-}" ] && [ "$(uname)" = Linux ] && PIN="taskset -c $PINCPU"
mkvar() { (cd "$1" && printf 'print-%%:\n\t@echo $($*)\n' | make -s -f Makefile -f - "print-$2"); }
ext=so
[ "$(uname)" = Darwin ] && ext=dylib
stamp=$(date +%Y%m%d-%H%M%S)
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
} > "$OUT/decode-$stamp.log"
cat "$OUT/decode-$stamp.log"
status=0
# shellcheck disable=SC2086
$PIN $PY tools/bench/decode_check.py --lib "$OUT/B.$ext" --fixtures "$TOKS_FIXTURES" --sets "$SETS" \
    --format "$FORMAT" --independent --out "$OUT/check-$stamp.jsonl" | tee -a "$OUT/decode-$stamp.log" || status=1
echo "RUN timing load $(load1)" | tee -a "$OUT/decode-$stamp.log"
# shellcheck disable=SC2086
$PIN $PY tools/bench/decode_ab.py --base "$OUT/A.$ext" --candidate "$OUT/B.$ext" --fixtures "$TOKS_FIXTURES" \
    --sets "$SETS" --format "$FORMAT" --out "$OUT/ab-$stamp.jsonl" "$@" | tee -a "$OUT/decode-$stamp.log" || status=1
echo "UPTIME $(uptime)" >> "$OUT/decode-$stamp.log"
echo "receipts: $OUT/decode-$stamp.log $OUT/check-$stamp.jsonl $OUT/ab-$stamp.jsonl"
exit $status
