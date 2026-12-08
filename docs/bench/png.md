# PNG decode and tokenization: master vs the fast source

`master` (`7bdb41a`) against `18b77fb`, the commit that adds the fast PNG source (whole-stream `pinf.c` inflate,
8-row wavefront unfilter). Both are built on the host with the same compiler and timed by the same program,
[`tests/img/bench_png.c`](../../tests/img/bench_png.c). It reports the median of 11 reps after one untimed run, on
one thread pinned to one core. Host names are chipset keys (see [`docs/machines.md`](../machines.md)). The raw
output, with the exact commands and the load before and after, is in `raw/png-7bdb41a-18b77fb-*.log`.

- **Task**: PNG file bytes to the model's normalized fp32 tensor (`toks_img_encode_f32`), with each model's
  preprocessor config. Decode alone (`toks_img_decode`: bytes to the decoded raster) is timed separately.
- **Comparator**: the same library at `master`. Its PNG decoder steps inflate once per row and unfilters one row
  at a time. Output is identical: `tests/img/test_png_fast.c` checks the two decoders byte for byte.
- **Fixtures**: 21 PNGs, listed with size and sha256 prefix in each raw log. They are not in the tree.
  - 13 browser screenshots of public pages (GitHub, Wikipedia, Hacker News, Python docs) at 1080p and 2160p, two of
    them re-encoded by Pillow at level 9.
  - Two 2160p photos (zlib levels 1 and 6) and one 2160p synthetic gradient.
  - Seven images from a Mac: a Retina screenshot, charts, slides, a 3200 px icon, a splash image.
- **Change**: the time with the fast source minus the time on master, over master's time. Negative is faster.

## Bytes to tensor: total over the 21 files

| model | gb10 master ms | gb10 fast ms | gb10 change | gb10 per file | tr9970x master ms | tr9970x fast ms | tr9970x change | tr9970x per file |
|---|---:|---:|---:|---|---:|---:|---:|---|
| SigLIP | 839.6 | 352.9 | -58% | -40% to -69% | 705.0 | 315.8 | -55% | -37% to -64% |
| Gemma 4 | 867.5 | 381.4 | -56% | -38% to -68% | 731.8 | 336.3 | -54% | -42% to -63% |
| CLIP | 898.1 | 408.4 | -55% | -34% to -68% | 733.7 | 345.0 | -53% | -33% to -63% |
| Kimi K3.1 | 935.9 | 449.7 | -52% | -33% to -65% | 729.0 | 343.8 | -53% | -37% to -63% |
| Qwen3-VL | 973.7 | 486.4 | -50% | -27% to -64% | 810.2 | 409.7 | -49% | -31% to -61% |
| GLM-4.5V | 1025.7 | 539.7 | -47% | -27% to -63% | 838.4 | 444.1 | -47% | -31% to -59% |
| Qwen2.5-VL | 1108.2 | 620.8 | -44% | -26% to -60% | 888.7 | 490.9 | -45% | -30% to -57% |

## Decode alone (`toks_img_decode`), per file

| file | gb10 master ms | gb10 fast ms | gb10 speedup | tr9970x master ms | tr9970x fast ms | tr9970x speedup |
|---|---:|---:|---:|---:|---:|---:|
| blog_1920.png | 10.91 | 3.51 | 3.11x | 10.38 | 3.43 | 3.03x |
| chart_mem_4860.png | 53.54 | 30.67 | 1.75x | 43.92 | 22.89 | 1.92x |
| chart_rgba_2160.png | 24.23 | 7.36 | 3.29x | 18.12 | 6.47 | 2.80x |
| deck_chart_3187.png | 26.32 | 5.38 | 4.89x | 19.12 | 4.58 | 4.17x |
| icon_3200.png | 44.82 | 24.75 | 1.81x | 40.30 | 19.04 | 2.12x |
| mac_screenshot_retina.png | 14.94 | 6.49 | 2.30x | 11.91 | 5.33 | 2.23x |
| mpl_chart_2720.png | 19.66 | 5.15 | 3.81x | 14.53 | 4.50 | 3.23x |
| photo_2160.png | 124.78 | 46.76 | 2.67x | 121.36 | 49.72 | 2.44x |
| photo_2160_l6.png | 106.17 | 45.97 | 2.31x | 98.83 | 45.54 | 2.17x |
| shot_github_1080.png | 7.33 | 2.10 | 3.50x | 5.62 | 2.04 | 2.75x |
| shot_github_2160.png | 28.09 | 7.70 | 3.65x | 20.45 | 6.94 | 2.95x |
| shot_github_2160_pil9.png | 27.61 | 7.51 | 3.67x | 19.95 | 6.67 | 2.99x |
| shot_hn_1080.png | 7.18 | 2.32 | 3.10x | 5.65 | 2.28 | 2.47x |
| shot_hn_2160.png | 30.66 | 8.30 | 3.69x | 22.34 | 7.55 | 2.96x |
| shot_pydocs_1080.png | 6.20 | 2.04 | 3.05x | 4.93 | 2.00 | 2.47x |
| shot_pydocs_2160.png | 24.62 | 7.28 | 3.38x | 18.21 | 6.54 | 2.78x |
| shot_wiki_1080.png | 9.59 | 2.73 | 3.51x | 7.66 | 2.78 | 2.75x |
| shot_wiki_2160.png | 33.36 | 8.98 | 3.71x | 25.06 | 8.39 | 2.99x |
| shot_wiki_2160_pil9.png | 32.23 | 8.71 | 3.70x | 23.93 | 7.95 | 3.01x |
| splash_1536.png | 9.12 | 3.46 | 2.63x | 9.23 | 3.22 | 2.86x |
| synth_2160.png | 111.83 | 31.54 | 3.55x | 106.17 | 37.47 | 2.83x |

Over all 21 files, decode is 2.80x as fast on gb10 (753.2 to 268.7 ms; median file 3.38x) and 2.54x on tr9970x
(647.7 to 255.3 ms; median file 2.80x). The smallest gains are on the two largest images (4860 px chart, 3200 px
icon), where allocating and writing the full raster is a larger share, and on Sub-filtered Mac images.

## Where the time goes: stage breakdown, before and after

The [`docs/image.md`](../image.md) stage-breakdown chart, drawn for PNG input at `master` (`7bdb41a`) and at
`4aaba1d` on one shared millisecond scale. The input is the bench's synthetic PNG (`parity.make_photo` at
3840x2160 and 1920x1080, the fixture `tools/bench/img_bench.py` uses), not a screenshot. Each bar is the median of
21 reps (11 above 2.5 MP) after 3 warmups, averaged over two runs, on one pinned core. The separate-stage output
equals the fused output, and master's output equals the fast source's, bit for bit on every row. Raw output, with
commands and load: `raw/png-breakdown-7bdb41a-4aaba1d-*.log`.

**Before** (`master` `7bdb41a`):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/png-breakdown-before-dark.svg">
  <img alt="PNG stage breakdown on master: decode is 80 to 95 percent of each model's time, 91 to 107 ms per 2160p image." src="../img/png-breakdown-before-light.svg">
</picture>

**After** (`4aaba1d`):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/png-breakdown-after-dark.svg">
  <img alt="PNG stage breakdown with the fast source: 27 to 42 ms per 2160p image on the same scale." src="../img/png-breakdown-after-light.svg">
</picture>

Bytes to tensor (`toks_img_encode_f32`), master to fast:

| model · input | gb10 (Cortex-X925) | tr9970x (Zen 5) |
|---|---:|---:|
| Qwen2.5-VL · 2160p | 106.6 → 42.4 ms (-60%) | 91.8 → 35.2 ms (-62%) |
| Qwen3-VL · 2160p | 97.8 → 33.7 ms (-65%) | 86.5 → 29.9 ms (-65%) |
| Kimi K3.1 · 2160p | 95.7 → 31.7 ms (-67%) | 82.1 → 25.2 ms (-69%) |
| Gemma 4 · 2160p | 91.1 → 27.3 ms (-70%) | 82.5 → 26.2 ms (-68%) |
| GLM-4.5V · 1080p | 26.9 → 10.8 ms (-60%) | 23.7 → 9.3 ms (-61%) |
| SigLIP-384 · 1080p | 22.9 → 6.8 ms (-70%) | 20.7 → 6.3 ms (-69%) |

The synthetic image decodes faster than the 21-file average, so these gains are larger than the totals above.

## Receipts

### gb10 (one of `gb10a` .. `gb10e`; identical units): `raw/png-7bdb41a-18b77fb-gb10.log`

- cpu: `Cortex-X925` (pinned cpu `8`, an X925 core)
- os: `Linux 6.17.0-1021-nvidia (aarch64)`
- compiler: `clang version 21.1.8 (https://github.com/llvm/llvm-project 2078da43e25a4623cab2d0d60decddf709aaea28)`
- libtoks_img.a sha256: master `1e480c707a0a6c2f`, fast `ee578153e4db64b1`
- load: 0.10 before, 1.00 after (1-minute average)

### tr9970x: `raw/png-7bdb41a-18b77fb-tr9970x.log`

- cpu: `AMD Ryzen Threadripper 9970X 32-Cores` (pinned cpu `12`)
- os: `Linux 6.8.0-117-generic (x86_64)`
- compiler: `clang version 21.1.8 (https://github.com/llvm/llvm-project 2078da43e25a4623cab2d0d60decddf709aaea28)`
- libtoks_img.a sha256: master `f646d3adfcd96bb8`, fast `15b8e19560067e19`
- load: 1.62 before, 1.28 after (1-minute average, 32 cores)
