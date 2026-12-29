# Byte-level BPE on tokbench (#119)

The candidate is `d355605`, not a release. It beats or ties pipeline in **10/17** reported cells on NEON
and **15/17** on AVX2 (121/130 and 128/130 across the matrix). It does **not** clear the no-regression gate.
[All 260 comparisons](raw/tokbench-119-matrix.csv) · [native e2e](raw/tokbench-119-e2e.csv).

## What still costs time

The three byte-level models have no effective normalizer. The dense fixture repeats uppercase words;
it does not make these models lowercase anything. On llama-3 the compiled template stays active. Before,
5,251 of 5,256 slow calls on the full dense file produced more than four ids from at most 15 bytes.
A fixed 1+1 MiB split lost 5–7% on some Chinese and Japanese inputs. Sharing pairs retains all 32,768
short buckets until a wide answer actually needs space. Backing off for seven rounds after a dry sample
also hurt reuse on mixed input; the candidate instead resets its probe budget each round.

Below are all reported cells still below pipeline. Counts are from a separate NEON build counting entries
to `toks_k5_long_neon`, shared hits, direct bypasses over 32 bytes and probed misses returning over 16 ids
on the five timed slices (not the warmup). Counts are not timings. A hit still pays the split, and for
short keys the existing short and static lookups. The shared lookup runs **after** those, not instead.

| Model / fixture | NEON × | AVX2 × if below 1 | slow calls | hits | >32 bytes | >16 ids on probe |
|---|---:|---:|---:|---:|---:|---:|
| llama-3 / added-normalized-dense | 0.910 | | 3338 | 3334 | 0 | 0 |
| llama-3 / georgian | 0.624 | 0.873 | 36879 | 14990 | 4897 | 10119 |
| llama-3 / amharic | 0.976 | | 60352 | 32558 | 14 | 8718 |
| gpt2 / georgian | 0.931 | 0.922 | 37042 | 10369 | 4892 | 18806 |
| gpt2 / bengali | 0.921 | | 25902 | 23384 | 6 | 3 |
| gpt2 / tamil | 0.964 | | 34885 | 33355 | 0 | 10 |
| gpt2 / thai | 0.760 | | 33881 | 14951 | 1865 | 2093 |

On dense llama-3, five isolated NEON reruns also gave 0.91×. Eliminating the remaining four merge-path
calls alone is unlikely to close that gap. On Georgian many answers cannot fit at all. The two mechanisms
need different follow-ups; these are not claims of a hardware limit.

## Method

Baseline `v0.4.2` (same `src/core` as `46038f4`); `actual-computer/tokbench` `engine/toks` at `b79a258`,
pipeline `76f57f25`. Apple M6 macOS arm64 NEON (one-minute load 4.04 → 5.92); `tr9970x` Linux
`TOKS_TIER=avx2 taskset -c 12` (4.70 → 3.22). Shared machines. One thread, default scratch, no postprocess,
10 KiB UTF-8 chunks, at most 100, disjoint warmup and five timed slices, median seconds/byte.

```sh
make fixtures models
bash engines/toks/scripts/vendor_toks.sh
cargo build --release -p tokbench --features 'hf-tokenizers pipeline toks'
target/release/tokbench measure encode --engine toks --compare-to pipeline --out base.json
# TOKS_SRC points at the candidate checkout; replace only the static archive.
make -C "$TOKS_SRC" -j8 BUILD_DIR=build build/libtoks.a
cp "$TOKS_SRC/build/libtoks.a" engines/toks/vendor/lib/
cargo build --release -p tokbench --features 'hf-tokenizers pipeline toks'
target/release/tokbench measure encode --engine toks --engine hf-tokenizers --compare-to pipeline --out final.json
```

The vendor version label still names the baseline. Candidate ids hashes match both baseline and HF 0.23.1
in every cell on both machines. Separately, the NEON C API matched every id from Python tokenizers 0.23.2
on all 130 cells using the same chunks. Encode only, not a decode comparison.

Matrix `ratio` = candidate / pipeline throughput. `paired1..6` are separate timing checks, **not** tokbench
ratios: Python ctypes over both static archives linked as shared libraries, preallocated output and scratch,
same chunks/slices, reset scratch before warmup, ABBA three times per check, median baseline ns/B divided by
median candidate ns/B. AVX2 first three on CPU 18, last three on 12. The worst raw candidate/base changes
(NEON t5-base/amharic −28.0%, AVX2 deepseek-v4/chat-mistral −30.7%) did not repeat. Worst median rechecks:
NEON t5-base/added-special-sparse −6.4% (outside K5; isolated tokbench ABBA ×3 instead gave +3.7%),
AVX2 llama-3/chinese −2.6%. The latter had just 99 shared hits in 27,112 slow calls in the NEON profile.

Native: build `tools/bench/e2e.c` with clang `-O3 -Iinclude -Isrc/core -Isrc/platform` against each archive
and `-lpthread`. Run `e2e data/models/$model/tokenizer.json 4096 5 data/fixtures/$corpus.txt` in ABBA order,
no other warmup text, load 3.84 / 3.19, AVX2 CPU 18. Ratios = baseline / candidate median of the two best-of-five
seconds, larger is better. All 42 counts and digests match. Worst pass: gpt2/chinese −2.3% NEON,
llama-3/chinese −2.8% AVX2. Worst exact replay: deepseek-v4/chinese −6.9% / −8.8%. Replay is a different
workload from tokbench's disjoint slices.
