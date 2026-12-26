# `libtoks_img`: Image Preprocessing and Patch Tokenization

`libtoks_img` is an optional companion C17 library shipped beside `libtoks.a` for CPU image
preprocessing: container decoding, exact dynamic-resolution geometry, resampling, alpha compositing,
normalization, and patch packing directly from a checkpoint's `preprocessor_config.json` or
`processor_config.json`.

## Isolation and linkage

- `libtoks.a` (the text tokenizer) is completely independent: zero added bytes, zero added
  dependencies, and separate object trees (`$(BUILD_DIR)/obj/` vs `$(BUILD_DIR)/img_obj/`).
- `libtoks_img.a` has no link dependency on `libtoks.a`. Consumers link either or both.
- Zero writable global state: a `toks_img_ctx` is read-only after `toks_img_load()` and safe to
  share concurrently across any number of threads.
- Release bundles include `include/toks_img.h`, generated `toks_img.inc` (NASM) and
  `toks_img_asm.h` (GNU as), and `lib/libtoks_img.{a,so|dylib}`.

## Supported processor families (data-driven)

`toks_img_load(path)` accepts `preprocessor_config.json`, `processor_config.json`, or a model
directory containing one. For fixed-size processors, `image_processor_type` takes precedence over
legacy `feature_extractor_type`. When neither is present and the size or filter is ambiguous,
pass a **directory** so the loader can read `model_type` from `config.json` (`vit`, `clip`,
`siglip` or `gemma3`). Loading a file or bytes never reads neighboring files. An unresolved
resize returns `TOKS_IMG_E_UNSUPPORTED`; specify the processor or both an explicit size object
(`height` and `width`, or `shortest_edge`) and `resample` instead.

The `vit.json` fixture matches the parsed [Google ViT preprocessing config](https://huggingface.co/google/vit-base-patch16-224/blob/3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3/preprocessor_config.json).
It has no type. The [model config](https://huggingface.co/google/vit-base-patch16-224/blob/3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3/config.json)
identifies `vit`. Tests pair the hash-checked fixture with this metadata field, not a filename guess.

| Family (`TOKS_IMG_FAMILY_*`) | Resizer (`TOKS_IMG_RESAMPLE_*`) | Layout (`TOKS_IMG_LAYOUT_*`) | Example checkpoints |
|---|---|---|---|
| `NAVIT` | `PIL_BICUBIC` | `PATCH_CHW`: `[N][3][P][P]` | Kimi K3, Kimi K3.1 |
| `SMART_RESIZE` | `TORCH_U8_BICUBIC_AA` / `TORCH_U8_BILINEAR_AA` | `PATCH_MERGE2_TCHW`: `[N][3*T*P*P]` | Qwen2-VL, Qwen2.5-VL, Qwen3-VL, GLM-4.5V |
| `SMART_RESIZE_PAD` | `TORCH_U8_BICUBIC_AA` | `PATCH_MERGE2_TCHW`: `[N][3*T*P*P]` | GLM-5.3 |
| `TARGET_PATCHES` | `TORCH_F32_BICUBIC_AA` | `CHW`: `[3][H][W]` | Nemotron-VL |
| `FIXED` | `TORCH_U8_*` / `PIL_*` | `CHW` or `PATCH_HWC_PAD` (`[max_patches][P*P*3]`) | Gemma 4, SigLIP, CLIP, ViT, Gemma 3 |

GLM-5.3 uses `resize_mode: "pad"`. The checkpoint table, the two image fixture manifests and
[the model inventory](../tests/img/image_models.py) must agree. A new checkpoint needs a reference
processor, an offline FP32/BF16 checksum pair and at least one profiling input.

## Codecs and exactness

- **PNG** (`dec_png.c` + `pinf.c` + `inflate.c`): built-in pure C17 RFC 1950/1951 inflate and
  Pillow-compatible decoder (all 15 `(color_type, bit_depth)` combinations, 5 row filters with
  NEON/AVX2 unfilters, Adam7, `PLTE`, simple/array/late `tRNS`, APNG frame 0). Zero external deps.
  Two paths, one result:
  - **Fast path** (every non-interlaced PNG): `pinf.c` inflates the whole IDAT stream into a
    cache-sized sliding window (about 300 KB, not a full frame) and checks its Adler-32. The row
    filters are undone 8 rows at a time: a wavefront that has 8 rows in flight in SIMD registers
    (two of them for pixels of 1 to 4 bytes, four for 16-bit RGB and RGBA), row `r` running 2
    pixels behind row `r - 1`. Paeth and Avg rows, serial within a row, then decode at SIMD width.
    1, 2 and 4-bit images are filtered byte by byte, so they take the same path as 1-byte pixels.
  - **Exact path** (`inflate.c`): one inflate step per row, which is what reproduces Pillow on
    malformed input (truncated streams, data after the last row, an unreached trailer).

  The fast path only keeps a stream it decodes completely: exactly `height` rows, the final
  block, a matching Adler-32, and valid filter bytes. For anything else it starts over on the
  exact path, so results and error codes are identical by construction. `make test` checks this
  byte for byte (`tests/img/test_png_fast.c`).
- **GIF** (`dec_gif.c`): built-in pure C17 frame-0 LZW decoder matching Pillow's `GifDecode.c`,
  GCE transparency, interlacing, and palette/gray-ramp rules. Zero external deps.
- **JPEG** is built in on every CPU. It decodes 8-bit sequential and progressive DCT images
  using Huffman or arithmetic coding, including grayscale, RGB, YCbCr, CMYK and YCCK.
  NEON, AVX2 and AVX-512 accelerate common single-scan grayscale and YCbCr layouts. Progressive
  scans retain coefficients until reconstruction. All processors share standard Huffman tables generated
  at build time. Custom Huffman tables belong to each scan. The decoder also supports 2–8-bit Huffman-coded
  lossless JPEG with all seven predictors and point transforms. The JPEG capability bit is always set.
- **WebP** (`dec_webp.c`): runtime-bound `libwebp` (`libwebp.so.7` / `libwebp.7.dylib`), loaded once
  into `toks_img_ctx`, with a full RIFF/VP8X/ANIM/ANMF frame-0 demuxer.
- If `libwebp` is absent on a host, `toks_img_load()` still succeeds,
  `toks_img_info.codecs` reports active codecs, and decoding an unavailable format returns
  `TOKS_IMG_E_NOCODEC`.
- All decoders enforce Pillow's decompression-bomb limit (`TOKS_IMG_MAX_PIXELS = 178,956,970`) in
  64-bit arithmetic before allocation and leave `raw->pix == NULL` on any failure.

## API overview (`include/toks_img.h`)

- **Load / info**: `toks_img_load`, `toks_img_load_mem`, `toks_img_unload`, `toks_img_get_info`,
  `toks_img_version`, `toks_img_strerror`.
  When normalization is enabled, supply both `image_mean` and `image_std`. For `TARGET_PATCHES`,
  `norm_mean` and `norm_std` take precedence as a pair. Missing or null parameters return
  `TOKS_IMG_E_FORMAT` at load time; the loader never infers identity normalization.
- **Zero-decode inspect & geometry**: `toks_img_sniff` (container magic + header dimensions),
  `toks_img_geometry` (exact dimensions, padding, grid, token count, buffer sizes),
  `toks_img_inspect`, `toks_img_pos_ids` (2D patch coordinates).
- **Decode & compact RGB8 output**: `toks_img_decode` / `toks_img_raw_free` (original PIL mode
  preserved), `toks_img_resize_rgb`, `toks_img_encode_rgb`.
- **Normalized tensors (fp32 / bf16)**: `toks_img_normalize_u8`, `toks_img_patchify_f32` /
  `toks_img_patchify_bf16`, and streaming `toks_img_encode_f32` /
  `toks_img_encode_bf16`. Supported single-scan JPEG and PNG paths feed scanlines through the resize
  ring and strip buffer into caller output. Progressive JPEGs store coefficients across scans.
- **Sizing & bounds**: passing `out == NULL && cap == 0` validates the input, populates `*geo`, and
  returns the exact required byte or element count. Smaller non-NULL buffers return
  `TOKS_IMG_E_CAP` without writing output.

## Streaming pipeline and stage breakdown

For supported single-scan JPEGs and PNGs, `toks_img_encode_f32` and `toks_img_encode_bf16` can consume
scanlines as they are decoded. The resize ring uses native `int16` / 22-bit SIMD kernels. The pipeline
normalizes in registers and writes large tensors with 64-byte-aligned non-temporal stores
(`_mm256_stream_ps` / `stnp`).

Both charts show milliseconds per image on one pinned core. **Lower is faster.** The stacked bar adds
three separately timed calls: `toks_img_decode` (including free), `toks_img_resize_rgb`, and
`toks_img_patchify_f32`. The blue bar times one `toks_img_encode_f32` call from compressed bytes to the
same FP32 tensor.

### JPEG

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/img-breakdown-dark.svg">
  <img alt="JPEG: separate stages vs. fused streaming in milliseconds per image on GB10 (NEON) and Threadripper 9970X (AVX2)." src="img/img-breakdown-light.svg">
</picture>

### PNG

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/img-breakdown-png-dark.svg">
  <img alt="PNG: separate stages vs. fused streaming in milliseconds per image on GB10 (NEON) and Threadripper 9970X (AVX2)." src="img/img-breakdown-png-light.svg">
</picture>

Both formats use the same synthetic RGB inputs, encoded as JPEG (quality 85) or PNG. Each timing is the
median of three runs, each taking the median of 11 iterations at 2160p or 21 at 1080p after three warmups.
[Benchmark](../tools/bench/png_stages.py) and raw timings at `deafad2`:
[GB10](bench/raw/stages-gb10.json) · [Threadripper 9970X](bench/raw/stages-tr9970x.json).

## Tiers, building, and testing

- SIMD dispatch is selected at `toks_img_load()` (`SCALAR`, `NEON`, `AVX2`) and overridable via
  `opts.tier` or `TOKS_IMG_TIER=scalar|neon|avx2`. All tiers are verified bit-identical (`0`
  differing bits across scalar, arm64 NEON, and x86-64 AVX2).
- Build and test:
  ```sh
  make img          # build libtoks_img.a and libtoks_img.{so,dylib}
  make test-img     # run standalone C ABI, multi-family, guard-page, thread, and fuzz suite,
                    # PNG fast-path parity, and the offline JPEG fixture tests
  ```
- `make test-img` and `make test` check FP32 and BF16 tensor checksums computed by upstream
  processors, in addition to comparing native and scalar output. Kimi K3 and K3.1 share
  a reference, as do Qwen2-VL and Qwen2.5-VL. These checks run offline without Python ML packages.
- For live comparisons use the `images/configs` fixtures, a runtime libwebp, and the pinned
  snapshot files listed in `tests/img/parity_custom.py` and `tests/img/parity_nemotron.py`.
  Under `$IMG_REFS`, put the snapshots in `kimik3/`, `kimik31/`, `glm53/` and `nv/`, respectively.
  No model weights or runtime downloads are needed. Reference environment: Python 3.12,
  torch 2.16.0, torchvision 0.29.2, transformers 5.25.1, Pillow 13.0.0 and NumPy. No model weights needed.
  ```sh
  export CONFIGS="$TOKS_FIXTURES/images/configs" REFS="$IMG_REFS"
  make test-img-parity                       # all models, generated cases and config checks
  make test-img-parity MODEL=nemotron        # explicitly partial diagnostic
  make test-img-exhaustive                   # also images + jpeg-everyday (both required)
  python3 tests/img/reference_crc.py --configs-dir "$CONFIGS" --refs-dir "$REFS" --check
  ```
  Set `IMG_PY` to the reference Python if needed. If macOS Make strips the WebP library path, use
  `make test-img-parity IMG_PY="env DYLD_LIBRARY_PATH=$WEBP_DIR python3"` with `WEBP_DIR` set to
  the directory containing `libwebp.7.dylib`. The exhaustive run requires `imagecodecs`
  (tested with 2026.11.11) for arithmetic JPEGs if Pillow cannot decode them. It uses libjpeg's
  independent decode only for the reference; toks always receives the original file. The pinned
  12-bit JPEG must return `TOKS_IMG_E_UNSUPPORTED` and is not counted as a tensor match.

  Both targets write JSONL under the build directory. Require a final summary and zero failures.
  A full run uses 30 generated inputs per model (JPEG, PNG, GIF and WebP, including channel ramps,
  transparency, interlace, high bit depth, constant colors and patch boundaries). Each model also
  gets six missing/null/renamed normalization field checks and a non-default per-channel pair.
  `--images DIR` on `tests/img/model_parity.py` adds user images. FP32 and BF16 comparisons are
  bitwise on auto and scalar. Check `tier` in the report: auto can select scalar. A local Torch
  build can disagree with the canonical arm64 Nemotron reference; this is reported as a failure,
  not converted to a tolerance pass.

  `tools/bench/img_bench.py` uses the same registry and snapshot loader (`--refs-dir`, replacing
  `--kimi-dir`). Each cell checks fused FP32/BF16 before timing. The separate RGB8 path cannot
  represent Nemotron's float intermediate. The historical `nemotron.json` uses legacy parameters;
  both tools use the pinned NVIDIA V3 config instead. GLM-5.3 uses the original nested Flash config.
  The other processors use the hash-checked config fixtures. The narrower tools are still useful:
  ```sh
  python3 tests/img/parity.py --lib "$LIB" --configs-dir "$CONFIGS" --fuzz 0
  python3 tests/img/parity_custom.py --lib "$LIB" --configs-dir "$CONFIGS" --refs-dir "$REFS"
  python3 tests/img/parity_nemotron.py --lib "$LIB" --refs-dir "$REFS/nv"
  ```
  The first command requires nine Transformers configs; use `--fuzz 50000` or `--bench` for extra runs.
  ViT and Gemma 3 use explicit RGB conversion for non-RGB inputs. The second command checks both Moonshot snapshots and
  GLM-5.3-Flash, including the original nested config. The last checks NVIDIA V3. To inspect the offline table, run
  `reference_crc.py` without `--check`. Never generate expected values from the library under test.

Tiny JPEG regression fixtures live in `tests/img/fixtures/`. Both `make test` and `make test-img`
check their decoded pixels and RGB8, BF16, and FP32 outputs on native and scalar paths.
For the larger benchmarks, see the [image regression suite](bench/decode.md). Fetch the everyday JPEG set
with `python3 tools/corpora/fixtures.py fetch jpeg-everyday`.
Its [manifest](../tools/corpora/jpeg-everyday.json) pins the 43 images and 13 model
configurations by path, size, and SHA-256 so benchmarks on different machines use identical inputs.
