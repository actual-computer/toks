#!/bin/sh
# Run from the root with the installed wheels in PATH's python; redirect stdout to a log.
set -eu
: "${PINCPU:?}" "${TOKS_HOST_KEY:?}" "${GIT_SHA:?}"
. tools/bench/common.sh
host_lines
echo "GIT $GIT_SHA PINCPU $PINCPU"
python -V
python -c 'import hashlib, toks._toks, tokenizers.tokenizers as hf
for module in (toks._toks, hf):
    print("BIN", module.__name__, hashlib.sha256(open(module.__file__, "rb").read()).hexdigest())'
corpus_lines en code ml cjk
for model in ${MODELS:-gpt2 llama3 glm53 qwen38 o200k gemma4 nemotron3-4b llama4 minimaxm2 dsv4}; do
    path=$(tpath "$model")
    echo "TOKENIZER $model $(tsha "$path")"
    for corpus in ${CORPORA:-en code ml cjk}; do
        echo "== $model $corpus"
        echo "LOAD before $(loadavg)"
        pinned
        start=$(cpustat)
        taskset -c "$PINCPU" python tools/bench/hf_python.py "$path" $(files "$corpus")
        pinned
        busy "$start" "$(cpustat)"
        echo "LOAD after $(loadavg)"
    done
done
