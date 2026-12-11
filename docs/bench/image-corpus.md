# Image benchmark corpus v2

The manifest freezes 278 JPEGs, 81 PNGs and 13 model preprocessing configurations. Every entry has a full SHA-256. The canonical archive is `toks-images-v2.zip`, SHA-256 `b6d7f7a8d39ff294376d4e985e76c72744358d0d46957c287d4f6a86639ae430`. v2 is v1 with three file names changed: the progressive 3840x2160 JPEGs are now `prog-chart-2160p.jpg`, `prog-photo-2160p.jpg` and `prog-screen-2160p.jpg`. The 359 images and their bytes are unchanged. `images-v2.json` records the change. The v1 archive (SHA-256 `089d51c8…`) stays with the fixtures for older receipts. The archive is distributed separately from the Git checkout.

| Group | Inputs | Selection |
| --- | ---: | --- |
| Original JPEG sweep | 207 | Photo, screenshot and chart at 144p, 1080p and 2160p, Q30/60/85/95/100, grayscale and three chroma samplings, plus 27 special encodings |
| Extended JPEG sweep | 71 | Camera originals, small and odd dimensions, EXIF/ICC, separate scans, unusual subsampling, lossless predictors, progressive with restarts and additional 2160p content |
| Published PNG benchmark | 21 | The exact bytes identified in the published PNG benchmark receipt, including the screenshots, photos, charts and Mac inputs |
| libpng PNGSuite | 60 | Every PNG under `contrib/pngsuite/` in libpng v1.6.54, including its interlaced subdirectory |

The archive includes the PNGSuite attribution, the original PNG receipt, and provenance for the external JPEG fixtures added during the audit. The JPEG header-tolerance case stays in the suite when a decoder rejects it. Report PNGSuite and the published PNG group separately so the small conformance images do not dominate a claim about full-resolution images.

## Reproduce a comparison

Use two builds of the toks image library and a Python environment with Pillow and NumPy. The corpus utility itself needs only Python 3.8 or newer.

```sh
python3 tools/corpora/image_corpus.py unpack toks-images-v2.zip build/image-corpus-v2 --manifest images-v2
python3 tools/corpora/image_corpus.py verify build/image-corpus-v2 --manifest images-v2
python3 tools/bench/decode_ab.py \
  --base /path/to/reference/libtoks_img.so \
  --candidate /path/to/candidate/libtoks_img.so \
  --fixtures <dir holding images-v2/> --sets images-v2 --format jpeg --tokenize --out jpeg-results.jsonl
```

The decoder suite ([decode.md](decode.md)) runs this corpus with the other sets, decoding only. `--tokenize` adds the
model lanes described here. Use `--format png` for the full PNG set or `--format all` for both. On macOS use the corresponding dylibs. Pin to an idle physical core on Linux and record the reference codec version and CPU dispatch alongside the receipt. A comparison against libjpeg needs a reference build configured to use libjpeg for every JPEG. A libjpeg-turbo 3.2.0 reference can read the lossless fixtures.

The runner checks the manifest before timing. It times raw decode once per image and full FP32 and BF16 tokenization for every model. Each block alternates the two builds in mirrored, randomized order on the same input. Tensor timing uses an aligned, preallocated output. The default run uses nine blocks. Cases above +1.5% get 24 new blocks, and the receipt retains both timings. Negative change means less elapsed time. Geometry and output hashes are checked outside the timer.

The JSONL includes a row for every selected case, including size errors, decode failures and mismatches. Group records show median, worst, exception count and count above +2%. The final record gives expected and observed case counts. An incomplete receipt is a partial run. A complete run has 7,506 JPEG cases or 2,187 PNG cases. Retain the original receipt when remeasuring apparent slowdowns with more rounds or a second core.

Tie performance claims to the corpus version, reference, output, hardware and measured exceptions. Change the corpus with a new version and keep older versions available for historical comparisons.

## JPEG workload comparisons

Run the same two libraries on identical JPEG bytes under three conditions. Use libjpeg-turbo 3.2.0 as the reference when the selection includes lossless JPEGs.

```sh
python3 tools/bench/jpeg_workloads.py \
  --base /path/to/reference/libtoks_img.so --candidate /path/to/candidate/libtoks_img.so \
  --corpus build/image-corpus-v2 --out jpeg-decode-workloads.jsonl
```

| Workload | What happens before the timed call |
| --- | --- |
| Repeated | The same image and the same two loaded contexts are reused. Each build gets an untimed warm-up. |
| Shuffled | Each build processes the entire selection in the same shuffled order. A new permutation is used for each four-pass block. |
| Cache pressure | The benchmark reads one byte per 64 bytes across a separate 128 MiB buffer before **every** measured call. Image bytes and model contexts stay resident. |

Every block uses mirrored build order. Each result retains its reference and candidate timings. The report counts slow cases above +2% independently for each workload, model and output. It verifies pixels or tensor bytes and geometry before timing. It records reference failures as exceptions. Compare the same file and workload on the previous and proposed revisions to determine whether a slowdown is new. An independent run with another seed can test repeatability. Retain both receipts.

The default measures decode on all 278 JPEGs. Add `--kind decode f32 bf16` to include all 13 vision preprocessing configurations with both tensor types. Use repeated `--model` or `--image` arguments for diagnosis. At least two JPEGs are needed for a shuffled run. The run header records the selection and whether it covers all JPEGs. Use `--pressure-mib` to set a working set appropriate for the machine. Cache pressure measures the effect of touching that buffer. First process startup, model loading and filesystem I/O are separate costs outside these measurements.
