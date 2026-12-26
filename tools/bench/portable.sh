#!/bin/sh
# tools/bench/portable.sh: the portable configuration (make PORTABLE=1: C only, docs/portable.md) against this host's
# asm tier, one thread: tools/bench/e2e.c's cells (e2e.sh's binary, chunks and states: cold, pass, warm) for both
# builds, each cell run asm, portable, portable, asm (abba; best of both runs of a build, each best of REPS), with
# e2e.sh's receipts: host, load before and after every cell, binary / corpus / tokenizer sha-256, every raw line.
# Exactness on the measured chunks, outside every timer: both builds' id streams must have one sha-256 (else the
# cell is void), and with REF=1 it must be hf tokenizers 0.23.2's (tools/bench/e2e_ref.py).
# A quick look, like e2e.sh: no intervals, not a certified cell; a receipt needs a quiet benchmark machine.
#
#   tools/bench/portable.sh [pin]      e.g. PINCPU=12 tools/bench/portable.sh "taskset -c 12"   (macOS: no pin)
#
# env: TOKS_LIST (gpt2 llama3 o200k qwen38 gemma4)  CORPORA (en cjk)  CHUNKS (4096 0)  REPS (5)  REF (1)
#      FILES_<corpus>: the files of a corpus, for a host that holds only part of the pinned set (default:
#      tools/bench/common.sh's list). Every file used must be one of tools/bench/corpus.sha256's, by sha-256.
#      The OTHER text of the pass state is the files of this run's other corpora.
#      TOKS_BENCH_TEXT, TOKS_TOKENIZER_DIR, TOKS_KIMI_DIR, TOKS_HOST_KEY, GIT_SHA, PINCPU: as e2e.sh
set -e
PIN="$1"
TOKS_BENCH_TEXT=${TOKS_BENCH_TEXT:-build/text}
. tools/bench/common.sh
TOKS_LIST=${TOKS_LIST:-"gpt2 llama3 o200k qwen38 gemma4"}
CORPORA=${CORPORA:-"en cjk"}
CHUNKS=${CHUNKS:-"4096 0"}
REPS=${REPS:-5}
REF=${REF:-1}
CC=${CC:-clang}
export UV_PYTHON_PREFERENCE=${UV_PYTHON_PREFERENCE:-only-managed}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$PWD/build/uv-python}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$PWD/build/uv-cache}
mkvar() { printf 'print-%%:\n\t@echo $($*)\n' | make -s -f Makefile -f - "print-$1" $2; }
cfiles() { eval "f=\${FILES_$1:-}"; if [ -n "$f" ]; then echo "$f"; else files "$1"; fi; }

# ---- build: both libraries and e2e.sh's bench binary against each -----------------------------------------
make -j8 lib >/dev/null
make -j8 PORTABLE=1 lib >/dev/null
BD_asm=$(mkvar BUILD_DIR)
BD_portable=$(mkvar BUILD_DIR PORTABLE=1)
case $(mkvar ISA) in x86_64) NATIVE=-march=native ;; arm64) NATIVE=-mcpu=native ;; *) NATIVE= ;; esac
for cfg in asm portable; do
    eval "bd=\$BD_$cfg"
    # shellcheck disable=SC2086
    $CC -std=c17 -O3 $NATIVE -Wall -Wextra -Werror $(mkvar CPPFLAGS) -o "build/e2e-$cfg" tools/bench/e2e.c "$bd/libtoks.a" -lpthread
done

# ---- receipts ---------------------------------------------------------------------------------------------
host_lines
echo "PIN '${PIN}' PINCPU '${PINCPU}' REPS $REPS REF $REF"
echo "GIT ${GIT_SHA:-$(git rev-parse HEAD 2>/dev/null || cat .toks-rev 2>/dev/null || echo unknown)}"
echo "CC $($CC --version | head -1)"
echo "KERNELS asm: $(cat "$BD_asm/have.txt") | portable: $(cat "$BD_portable/have.txt")"
$SHA build/e2e-asm "$BD_asm/libtoks.a" build/e2e-portable "$BD_portable/libtoks.a" | sed 's/^/BIN /'
for tk in $TOKS_LIST; do
    p=$(tpath "$tk")
    if [ -e "$p" ]; then echo "TOKENIZER $tk $(tsha "$p")"; else echo "TOKENIZER $tk SKIP missing $(rel "$p")"; fi
done
for corp in $CORPORA; do
    for f in $(cfiles "$corp"); do
        [ -s "$f" ] || { echo "$f missing" >&2; exit 1; }
        grep -q "^$($SHA "$f" | cut -c1-64)  $(basename "$f")\$" tools/bench/corpus.sha256 ||
            { echo "$f is not tools/bench/corpus.sha256's $(basename "$f")" >&2; exit 1; }
    done
    # shellcheck disable=SC2046
    echo "CORPUS $corp $(cat $(cfiles "$corp") | $SHA | cut -c1-64) $(cat $(cfiles "$corp") | wc -c | tr -d ' ') bytes: $(cfiles "$corp")"
done
echo "UPTIME $(uptime)"

# ---- cells ------------------------------------------------------------------------------------------------
field() { sed -n "s/^E2E .* $1=\([^ ]*\).*/\1/p"; }
nx=0 voids=""
for tk in $TOKS_LIST; do
    P=$(tpath "$tk")
    [ -e "$P" ] || continue
    for corp in $CORPORA; do
        F=$(cfiles "$corp")
        W=""
        for o in $CORPORA; do [ "$o" = "$corp" ] || W="$W $(cfiles "$o")"; done
        for ch in $CHUNKS; do
            echo "== $tk $corp chunk $ch"
            echo "LOAD before $(loadavg)"
            pinned
            n=0
            for cfg in asm portable portable asm; do
                n=$((n + 1))
                # shellcheck disable=SC2086
                E2E_IDS_OUT="build/ids-$cfg.u32" E2E_WARM_ON="$W" $PIN "./build/e2e-$cfg" "$P" "$ch" "$REPS" $F > "build/cell-$n.out"
                sed "s/^/$cfg: /" "build/cell-$n.out"
            done
            sa=$(field sha < build/cell-1.out) sp=$(field sha < build/cell-2.out)
            ok=1
            [ -n "$sa" ] && [ "$sa" = "$sp" ] && [ "$sa" = "$(field sha < build/cell-4.out)" ] || ok=0
            if [ "$ok" = 1 ] && [ "$REF" = 1 ]; then
                # shellcheck disable=SC2086
                $PIN uv run -q tools/bench/e2e_ref.py "$P" "$ch" 1 $F --ids build/ids-portable.u32 > build/ref.out
                grep '^REF tool=hf' build/ref.out
                a=$(sed -n 's/^E2E .* ids=\([0-9]*\) sha=\([0-9a-f]*\).*/\1 \2/p' build/cell-2.out)
                b=$(sed -n 's/^REF tool=hf .* ids=\([0-9]*\) sha=\([0-9a-f]*\).*/\1 \2/p' build/ref.out)
                [ -n "$a" ] && [ "$a" = "$b" ] || ok=0
            fi
            if [ "$ok" = 1 ]; then
                echo "EXACT yes: asm ids == portable ids$([ "$REF" = 1 ] && echo ' == hf 0.23.2 ids') (sha $sa)"
                nx=$((nx + 1))
            else
                echo "EXACT NO: asm sha '$sa', portable sha '$sp': cell void"
                voids="$voids $tk/$corp/$ch"
            fi
            # the ratio: the portable build's best time over the asm build's, per state (> 1: asm is faster)
            for st in cold pass warm; do
                a=$( (field "${st}_s" < build/cell-1.out; field "${st}_s" < build/cell-4.out) | sort -g | head -1)
                p=$( (field "${st}_s" < build/cell-2.out; field "${st}_s" < build/cell-3.out) | sort -g | head -1)
                by=$(field bytes < build/cell-1.out)
                echo "$st $a $p $by"
            done | awk -v tk="$tk" -v corp="$corp" -v ch="$ch" -v tier="$(field tier < build/cell-1.out)" '
                { r = r sprintf(" %s asm %.1f MB/s portable %.1f MB/s x%.2f |", $1, $4 / $2 / 1e6, $4 / $3 / 1e6, $3 / $2) }
                END { print "RATIO " tk " " corp " chunk " ch " (" tier " over portable):" r }'
            pinned
            echo "LOAD after $(loadavg)"
        done
    done
done
echo "UPTIME $(uptime)"
if [ -z "$voids" ] && [ "$nx" -gt 0 ]; then echo "PASS $nx cells exact"; else echo "FAIL void:$voids"; exit 1; fi
