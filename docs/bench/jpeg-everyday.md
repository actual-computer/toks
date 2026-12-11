# JPEG decoder comparisons

The everyday set freezes 43 files before timing. Nine JPEGs came from public uploads, including parties, basketball, circuit diagrams, handwritten equations, a desktop screenshot and a photographed CRT. They range from 255×192 to 6048×4024. Each original has a source, credit and SHA-256 in the manifest. The chalkboard file is the JPEG served by the photographer’s image CDN. Benchmark inputs keep the downloaded bytes.

Thirty controlled cases use one photo at ten sizes with standard Huffman tables, optimized Huffman tables and progressive coding at Q85 and 4:2:0. The sizes bracket the decoder’s 65,536- and 262,144-pixel cutoffs, including odd dimensions. The source is the Nokia photo in toks-images-v1. The other four JPEGs are the JPEG files shipped in libjpeg-turbo 3.2.0’s testimages directory. The 12-bit DCT file exercises a known limit of the toks 8-bit pipeline. A rejection has no elapsed-time result.

A second manifest freezes all 41 named entries in the public codec-corpus valid JPEG directory, including restart intervals, alternate component arrangements, camera samples and progressive scans. Two pairs of entries have duplicate bytes. Keep their original names for upstream comparisons and use hashes when counting unique inputs across suites. This corpus supplements the 278-file quality, chroma and size sweep. These are empirical comparisons. ITU-T T.83 is the separate formal compliance test.

[Libjpeg-turbo test images](https://github.com/libjpeg-turbo/libjpeg-turbo/tree/3.2.0/testimages) · [Public corpus and attribution](https://github.com/imazen/codec-corpus/blob/370c70db1afef36792b0234814801e5d9a0968b4/jpeg-conformance/SOURCES.md) · [Nokia source](https://github.com/ianare/exif-samples/blob/5332a9cf0220e9c6c93f88a187daa90808051e10/jpg/mobile/HMD_Nokia_8.3_5G_hdr.jpg) · [Formal compliance standard](https://www.itu.int/rec/T-REC-T.83/en)

## Replay

Both archives are kept with the image fixtures, outside the repository ([decode.md](decode.md)). Extraction checks the embedded manifest and every input and config hash. It writes into a new directory only after verification succeeds. The alternative `--from-v1` option downloads pinned sources and regenerates the controlled thumbnails with Pillow. The frozen thumbnails were generated with Pillow 13.0.0 and libjpeg-turbo 3.2.0.

```sh
python3 tools/corpora/jpeg_everyday.py --archive <fixtures>/archives/jpeg-everyday-v1.zip build/jpeg-everyday
python3 tools/corpora/jpeg_everyday.py --suite public-valid \
  --archive <fixtures>/archives/jpeg-public-valid-v1.zip build/jpeg-public-valid
```

Build the baseline from master with libjpeg-turbo 3.2.0 and the candidate with the same compiler and options. Confirm which JPEG library the baseline actually loads. On Linux pin both builds to the same idle physical core and check the SMT sibling and shared cache for other tenants. On macOS record the CPU and host load. The following shell function runs the full shuffled tensor comparison twice. Supply the two toks shared-library paths through `BASE` and `CANDIDATE` and the actual libjpeg binary through `JPEG_LIB`. The runner records all three hashes.

```sh
bench() {
  python3 tools/bench/jpeg_workloads.py --base "$BASE" --candidate "$CANDIDATE" \
    --reference-codec "$JPEG_LIB" --corpus build/jpeg-everyday --manifest tools/corpora/jpeg-everyday-v1.json "$@"
}
bench --kind f32 bf16 --workload shuffled --seed 1773 --rounds 5 --out screen.jsonl
bench --kind f32 bf16 --workload shuffled --seed 98003 --rounds 11 --out repeat.jsonl
python3 tools/bench/jpeg_compare_runs.py screen.jsonl repeat.jsonl \
  --expect-rejection jpeg/upstream-monkey12.jpg --out comparisons.jsonl
```

The workload runner returns nonzero for any exception, including 12-bit input. Inspect the final completion record in both receipts before comparing. The comparison command accepts the named rejection only when both builds consistently return negative error codes. It retains the codes, checks the inputs, binaries and outputs, and returns nonzero for repeatable slowdowns or unexpected exceptions. Output mismatches never get timed.

For decode, use `--kind decode --workload shuffled repeated cache-pressure` and 9 then 13 rounds. Raw decode is independent of model. The full tokenization operation covers decode, resize, normalization and a write into an aligned output tensor. Model loading, file I/O, the optional size query and inference are outside the timer. Shuffled runs present every file to both builds in the same order. Repeated runs reuse one file. Cache-pressure runs touch a separate 128 MiB buffer before each timed call. They measure cache pressure with resident input and loaded libraries.

Each round measures both builds twice in mirrored order. Percent change is 100 × (candidate time / reference time − 1). Report file, model, precision, workload and hardware. Show the median and the worst case. Record a slowdown when the median exceeds +2% in both independent runs. Keep single-run flags visible. This threshold is a reporting convention. When tuning on a newly exposed case, keep its bytes as a permanent regression test and reserve fresh uploads for the next independent check.
