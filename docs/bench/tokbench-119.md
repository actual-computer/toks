# Native encode versus HF Tokenizers 1.0.1 (#119)

Toks `8d219b2` on NEON and `4a8bd28` on AVX2 (the subsequent change only touches ARM assembly, tests and docs) versus released `v0.4.2` (`aceb2e4`); `master` at `46038f4` has the same text core as the release. The HF comparator is the Rust pipeline from **v1.0.1**, not the older development snapshot pinned by tokbench. This is single-text native encode, not the Python API or the replay benchmark in the README.

| CPU / tier | Release wins | Candidate wins by run | Median vs HF | BPE only | #119 wins | #119 paired vs release |
|---|---:|---:|---:|---:|---:|---:|
| Apple M6 / NEON | 108/130 | 130 / 129 / 130 | 1.826× | 1.453× | 17/17 | 2.070× |
| tr9970x / AVX2 | 119/130 | 130 / 130 / 130 | 1.921× | 1.672× | 17/17 | 1.637× |

[All cells and runs](raw/tokbench-119-matrix.csv) · [native e2e](raw/tokbench-119-e2e.csv) · [NEON rechecks](raw/tokbench-119-neon.csv) · [AVX2 rechecks](raw/tokbench-119-avx2.csv)

The candidate won on all 130 per-cell medians on each host (779 of 780 individual measurements). The exception was llama-3/chat-deepseek on NEON: 1.557×, **0.898×**, 1.600×. All three isolated rechecks won. There is no remaining median loss to HF in the tested matrix. This does not mean every workload improved over toks 0.4.2, or that the result generalizes to every model, CPU or chunk size.

## Closest comparisons and regressions

### NEON

Closest to HF: deepseek-v4/bengali at 1.1252×. Toks 208.9 vs HF 185.7 MB/s (separate medians).
Isolated deepseek-v4/bengali: 1.143×, 1.159×, 1.096×.
Isolated llama-3/chat-deepseek: 1.511×, 1.481×, 1.453×.

Worst unpaired change vs v0.4.2: bert-base-uncased/chat-llama3 -8.50%; paired -1.32%. Worst paired: t5-base/added-special-dense -4.75%; six-block recheck -4.48%. Worst recheck: t5-base/added-special-dense -4.48%.
Worst native pass: deepseek-v4/english -0.26%.
Worst native cold: deepseek-v4/chinese -1.28%.
Worst native warm: llama-3/english -1.69%.

One-minute load before the three matrices: 10.29, 7.62, 5.76. Baseline load: 2.22.

Isolated candidate / release through tokbench (ABBA ×3): t5-base/added-special-dense +3.27%, t5-base/agentic-swe +1.03%, deepseek-v4/bengali +76.94%, llama-3/chat-mistral +0.28%, deepseek-v4/chinese +1.70%.
Native ABBA ×3 follow-up: deepseek-v4/added-normalized-dense pass +472.08%, deepseek-v4/added-normalized-dense cold +381.76%, deepseek-v4/added-normalized-dense warm +2.13%, gpt2/english pass -0.07%, gpt2/english cold -0.69%, gpt2/english warm -1.54%, deepseek-v4/chinese pass +1.03%, deepseek-v4/chinese cold -1.54%, deepseek-v4/chinese warm -0.11%.

### AVX2

Closest to HF: llama-3/added-normalized-dense at 1.1412×. Toks 590.6 vs HF 517.5 MB/s (separate medians).
Isolated llama-3/added-normalized-dense: 1.169×, 1.189×, 1.153×.

Worst unpaired change vs v0.4.2: llama-3/korean -6.60%; paired +2.05%. Worst paired: deepseek-v4/hebrew -2.20%; six-block recheck -1.88%. Worst recheck: llama-3/chat-llama3 -2.12%.
Worst native pass: llama-3/thai -2.17%.
Worst native cold: deepseek-v4/chinese -2.72%.
Worst native warm: llama-3/thai -6.73%.

One-minute load before the three matrices: 0.69, 0.98, 1.08. Baseline load: 0.94.

Isolated candidate / release through tokbench (ABBA ×3): deepseek-v4/hebrew -1.41%, deepseek-v4/russian -2.34%, llama-3/chat-llama3 -1.29%, llama-3/thai +8.81%.
Native ABBA ×3 follow-up: llama-3/thai pass +65.15%, llama-3/thai cold +34.16%, llama-3/thai warm +43.27%, deepseek-v4/chinese pass -1.29%, deepseek-v4/chinese cold -2.98%, deepseek-v4/chinese warm -2.54%.

The AVX2 Thai recheck on CPU 12 was unstable: pass times went from ~60 ms to ~26 ms for **both** binaries. Do not treat its apparent gain as an improvement. A second ABBA ×3 on CPU 18, load 0.18: deepseek-v4/russian -1.62%, deepseek-v4/hebrew -2.01%, llama-3/thai -1.45%, llama-3/chat-llama3 -1.97%. In native e2e on CPU 18: llama-3/thai pass -2.07%, llama-3/thai cold -2.23%, llama-3/thai warm -6.97%, deepseek-v4/chinese pass -1.46%, deepseek-v4/chinese cold -2.76%, deepseek-v4/chinese warm -2.60%. The HF comparisons and the no-regression criterion are separate: these small paired losses and the larger replay loss are not a clean pass against the release.

## Why these cells changed

The added-normalized text repeats uppercase words. The three byte-level models have no effective normalizer. On the release, 5,251 of 5,256 slow calls over the llama-3 dense file produced more than four ids in at most 15 bytes. The default cache could not retain those answers. A fixed 1+1 MiB partition slowed some Chinese and Japanese inputs by 5–7%. The candidate instead borrows two short buckets and backs off on low reuse. No increase in scratch or model-table size.

On Georgian many answers exceed even the wider entry. Vocabulary checks now prove when a run reduces to independent byte pairs. NEON also classifies dense three-byte blocks by Unicode row, checks small wide hits inline and skips unnecessary merge records. Both SIMD tiers handle unmerged continuation bytes together. See [kernel invariants](../kernels.md).

## Run locally

From a Git checkout on macOS or Linux, use the normal toks build tools plus Python 3.9+, Git, curl,
and a current stable Rust toolchain (Cargo on `PATH`, Rust 2024 edition). No Python packages or HF CLI
are required. The first run fetches and builds the driver and downloads only the selected inputs. The
external code, data and results stay under `build/tokbench/`. No CI workflow or normal build runs it.

```sh
make tokbench                                            # 5 × 26, one run
make tokbench TOKBENCH_ARGS='--model llama-3 --corpus georgian --runs 3'
python3 tools/bench/tokbench.py --model gpt2              # all 26 corpora for one model
TOKS_TIER=avx2 taskset -c 12 make tokbench              # Linux, choose an available core
```

Use `--data DIR` for an existing tokbench data directory containing `models/` and `fixtures/`.
Selected files must match `tools/bench/tokbench.sha256`, even when supplied locally. Inputs come from
`huggingface/tokbench-corpora` and `hf-internal-testing/tokenizers-test-data`; don't redistribute the
cache. In particular, upstream excludes `agentic-traces` and `code-mixed` from its public corpus bundle.

The runner rebuilds the **local** static library, not tokbench's vendored release. It prints the results
directory: `run.json` identifies the checkout, archive hash and benchmark settings, `run-N.json` is the raw
output, and `summary.csv` is sorted slowest relative to HF first. Ratios above 1 favor toks. The terminal
shows the worst median and any cell at or below parity in any run. Slower results are measurements, not
errors. Missing cells, wrong engine versions, invalid timings, token count or ID hash mismatches fail the run.
The two-engine driver leaves `verified` null, so the runner compares counts and hashes itself.

## Method

The runner uses `actual-computer/tokbench` at `b79a258`. Its [adapter and lockfile patch](../../tools/bench/tokbench-hf-1.0.1.patch) pins `tk-encode`, `tk-serialize` and `tk-convert` to HF `45b5067c34858d4e1f1fdf89cd2ee67dd6cea48a` (v1.0.1; component versions 0.1.1). The timed single-text `encode_into` call is unchanged. The release baseline in this report came from the fork's vendor script. To recreate the two builds manually in a clean checkout of that fork, with `TOKS_SRC` pointing to the candidate:

```sh
git apply --unidiff-zero "$TOKS_SRC/tools/bench/tokbench-hf-1.0.1.patch"
make fixtures models
bash engines/toks/scripts/vendor_toks.sh
cargo build --locked --release -p tokbench --features 'hf-tokenizers pipeline toks'
target/release/tokbench measure encode --engine toks --compare-to pipeline --out base.json
# TOKS_SRC: 8d219b2 (4a8bd28 on x86-64)
make -C "$TOKS_SRC" -j8 BUILD_DIR=build build/libtoks.a
cp "$TOKS_SRC/build/libtoks.a" engines/toks/vendor/lib/
git -C "$TOKS_SRC" rev-parse HEAD > engines/toks/vendor/COMMIT
cargo build --locked --release -p tokbench --features 'hf-tokenizers pipeline toks'
for i in 1 2 3; do
  target/release/tokbench measure encode --engine toks --compare-to pipeline --out "run$i.json"
done
```

One thread; macOS arm64 auto (NEON), Linux `TOKS_TIER=avx2 taskset -c 12`. Same input bytes on both machines, default scratch, no special tokens, up to 100 UTF-8 aligned 10 KiB chunks, disjoint warmup and five timed slices. Each run takes median seconds/byte. The matrix reports the median of the three candidate/HF throughput ratios for each cell and the median of those cell ratios for each group. Speeds are the driver’s MB/s. All token counts and id hashes match HF 1.0.1 for both toks builds. Hashes also match the previous HF 0.23.1 run. A separate comparison checked each candidate id directly against Python tokenizers 0.23.2 on NEON. No decode claim.

Paired columns compare candidate to v0.4.2, not HF: ctypes over shared libraries linked from each archive, reused output buffer, fresh scratch epoch per warmup, same chunks and slices. Three ABBA blocks per measurement, median baseline ns/B divided by median candidate ns/B. Three measurements, then six more with alternating order for outliers (median below 0.985 or any below 0.93), close races and controls. T5 and BERT do not run K5. Separate native check: `tools/bench/e2e.c` compiled with `clang -O3 -Iinclude -Isrc/core -Isrc/platform` and each archive plus `-lpthread`, `e2e data/models/$model/tokenizer.json 4096 5 data/fixtures/$corpus.txt` in ABBA order. Native ratios compare median best-of-five times; higher is faster. All 42 counts and digests agree. Exact replay is not the disjoint tokbench workload.
