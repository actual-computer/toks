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
directory containing one.

| Family (`TOKS_IMG_FAMILY_*`) | Resizer (`TOKS_IMG_RESAMPLE_*`) | Layout (`TOKS_IMG_LAYOUT_*`) | Example checkpoints |
|---|---|---|---|
| `NAVIT` | `PIL_BICUBIC` | `PATCH_CHW`: `[N][3][P][P]` | Kimi K3 / K3.1 |
| `SMART_RESIZE` | `TORCH_U8_BICUBIC_AA` / `TORCH_U8_BILINEAR_AA` | `PATCH_MERGE2_TCHW`: `[N][3*T*P*P]` | Qwen2-VL, Qwen2.5-VL, Qwen3-VL, GLM-4.5V |
| `SMART_RESIZE_PAD` | `TORCH_U8_BICUBIC_AA` | `PATCH_MERGE2_TCHW`: `[N][3*T*P*P]` | GLM-5.3 (`resize_mode: "pad"`) |
| `TARGET_PATCHES` | `TORCH_F32_BICUBIC_AA` | `CHW`: `[3][H][W]` | Nemotron-VL |
| `FIXED` | `TORCH_U8_*` / `PIL_*` | `CHW` or `PATCH_HWC_PAD` (`[max_patches][P*P*3]`) | Gemma 4, SigLIP, CLIP, ViT, Gemma 3 |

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/img-breakdown-dark.svg">
  <img alt="Separate decode + resize + normalize/patch stages vs fused streaming libtoks_img latency in milliseconds on GB10 (NEON) and Threadripper 9970X (AVX2)." src="img/img-breakdown-light.svg">
</picture>

*Separate stages (`toks_img_decode` + `toks_img_resize_rgb` + `toks_img_patchify_f32`) vs fused streaming
(`toks_img_encode_f32`), one pinned core, commit `68c7c24` ([`docs/bench/img.md`](bench/img.md)). On Threadripper
9970X (AVX2), that build used `libjpeg-turbo` for JPEG decode, which accounted for 50% of Qwen3-VL 2160p (17.9 ms), 67% of Kimi K3.1
2160p (13.4 ms), 69% of Gemma 4 2160p (12.8 ms), and 68% of SigLIP-384 1080p (3.3 ms).*

### PNG speed: decode and tokenization

Whole PNG tokenization, bytes to model tensor (`toks_img_encode_f32`), one pinned core, against the per-row decoder
it replaces. The inputs are 21 PNGs: web, docs and macOS screenshots at 1080p to 2160p, charts, slides, an icon and
photos. The figure is the change in total time; negative is faster. The numbers are from
[`docs/bench/png.md`](bench/png.md), which `tools/bench/png_table.py` generates from the raw logs.

| model | arm64 NEON (`gb10`, Cortex-X925) | x86-64 AVX2 (`tr9970x`, Zen 5) |
|---|---:|---:|
| SigLIP | -58% | -56% |
| Gemma 4 | -56% | -54% |
| CLIP | -54% | -53% |
| Kimi K3.1 | -52% | -54% |
| Qwen3-VL | -50% | -49% |
| GLM-4.5V | -47% | -47% |
| Qwen2.5-VL | -44% | -45% |

Decode alone (`toks_img_decode`) is 2.8x as fast over all 21 files on arm64 and 2.5x on x86-64 (2.3x on a GB10
Cortex-A725 core). On the median file it is 3.4x and 2.8x, from 1.7x on the largest image (a 4860 px chart) to 4.9x
on a slide-deck chart.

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
- Differential parity, hostile fuzzing, and benchmarks against HuggingFace `transformers` / Pillow:
  ```sh
  python3 tests/img/parity.py --lib build/<os>-<isa>/libtoks_img.<ext> --configs-dir <dir> [--fuzz 50000] [--bench]
  ```

Tiny JPEG regression fixtures live in `tests/img/fixtures/`. Both `make test` and `make test-img`
check their decoded pixels and RGB8, BF16, and FP32 outputs on native and scalar paths.
The larger JPEG benchmark inputs belong in the fixtures bucket. For the everyday upload benchmark,
use `everyday-v1.zip` (SHA-256 `654f3f7c9d0e3ef0eb4f1e58f938abfac894ee55e47db20837632d084f895fbd`).
Its [versioned manifest](../tools/corpora/jpeg-everyday-v1.json) pins the 43 images and 13 model
configurations by path, size, and SHA-256 so benchmarks on different machines use identical inputs.
