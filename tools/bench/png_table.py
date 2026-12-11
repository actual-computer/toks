#!/usr/bin/env python3
"""tools/bench/png_table.py: generate docs/bench/png.md from tools/bench/png_ab.sh raw logs in docs/bench/raw/.

    python3 tools/bench/png_table.py docs/bench/raw/png-<A>-<B>-<host>.log...
    python3 tools/bench/png_table.py --formats docs/bench/raw/png-formats-<A>-<B>-<host>.log...

The first form writes docs/bench/png.md (the 8-bit RGB / RGBA set); --formats writes docs/bench/png-formats.md (that
set plus the other PNG kinds, made by tools/bench/png_formats.py).

Every number in png.md comes from these logs; never edit it by hand. A per-file time is the mean of the two runs'
medians of a build (png_ab.sh runs A B B A). Decode alone does not depend on the model config, so its per-file time
is the median over every config's runs. A change is B's time minus A's over A's: negative is faster.
"""
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "docs/bench/png.md"
OUT_FORMATS = ROOT / "docs/bench/png-formats.md"
MODELS = (("qwen25vl", "Qwen2.5-VL"), ("qwen3vl", "Qwen3-VL"), ("glm45v", "GLM-4.5V"), ("kimik31", "Kimi K3.1"),
          ("gemma4", "Gemma 4"), ("siglip", "SigLIP"), ("clip", "CLIP"))
# picture types of the fixture set (the PNG files in each log, by sha256); a file in no group is listed as "other"
GROUPS = (
    ("2160p web screenshots", ("shot_github_2160.png", "shot_github_2160_pil9.png", "shot_hn_2160.png",
                               "shot_pydocs_2160.png", "shot_wiki_2160.png", "shot_wiki_2160_pil9.png")),
    ("1080p web screenshots", ("shot_github_1080.png", "shot_hn_1080.png", "shot_pydocs_1080.png",
                               "shot_wiki_1080.png")),
    ("macOS Retina screenshot", ("mac_screenshot_retina.png",)),
    ("charts and slides", ("chart_rgba_2160.png", "mpl_chart_2720.png", "deck_chart_3187.png", "chart_mem_4860.png")),
    ("slide-deck chart, best case", ("deck_chart_3187.png",)),
    ("2160p photos", ("photo_2160.png", "photo_2160_l6.png")),
    ("icon, splash, blog page, synthetic", ("icon_3200.png", "splash_1536.png", "blog_1920.png", "synth_2160.png")),
)
# tools/bench/png_formats.py's files: (name, PNG kind, made from)
FORMATS = (
    ("gray8_wiki_2160.png", "8-bit gray", "2160p wiki screenshot"),
    ("gray8_photo_2160.png", "8-bit gray", "2160p photo"),
    ("gray16_photo_2160.png", "16-bit gray", "2160p photo, noisy low byte"),
    ("gray1_wiki_1080.png", "1-bit gray", "1080p wiki screenshot, thresholded"),
    ("la8_chart_2160.png", "8-bit gray + alpha", "2160p RGBA chart"),
    ("pal8_github_2160.png", "8-bit palette", "2160p GitHub screenshot, 256 colours"),
    ("pal4_deck_3187.png", "4-bit palette", "slide-deck chart, 16 colours"),
    ("rgb16_photo_2160.png", "16-bit RGB", "2160p photo, noisy low byte"),
    ("rgba16_chart_2160.png", "16-bit RGBA", "2160p RGBA chart"),
    ("adam7_github_2160.png", "8-bit RGB, interlaced", "2160p GitHub screenshot"),
)


def parse(path):
    h = {"path": path, "head": {}, "builds": {}, "configs": {}, "pngs": {}, "uptime": [], "runs": [],
         "enc": defaultdict(list), "dec": defaultdict(list), "err": {}, "stages": defaultdict(list)}
    for line in path.read_text(encoding="utf-8").splitlines():
        tag, _, rest = line.partition(" ")
        if tag in ("HOST", "CPU", "CORE", "OS", "GOVERNOR", "THP", "COMPILER", "PYTHON", "PIN"):
            h["head"][tag] = rest
        elif tag == "BUILD":
            m = re.match(r"(\w) git (\S+) libtoks_img.a (\w+)", rest)
            h["builds"][m.group(1)] = (m.group(2), m.group(3))
        elif tag == "CONFIG":
            n, s = rest.split()
            h["configs"][n] = s
        elif tag == "PNG":
            n, size, s = rest.split()
            h["pngs"][n] = (int(size), s)
        elif tag == "UPTIME":
            h["uptime"].append(rest)
        elif tag == "RUN":
            h["runs"].append(float(rest.split()[-1]))
        elif tag == "AB":
            p = rest.split()
            t, model, name = p[0], p[1], p[2]
            if p[4] == "error":
                h["err"][(t, model, name)] = p[5]
            else:
                h["enc"][(t, model, name)].append(float(p[4]))
                h["dec"][(t, name)].append(float(p[5]))
        elif tag == "STAGE":
            r = json.loads(rest)
            h["stages"][(r["tag"], r["id"])].append(r)
    h["key"] = h["head"]["HOST"].split()[0]
    for (t, model, name), v in list(h["enc"].items()):
        assert len(v) == 2, f"{path}: {t} {model} {name}: {len(v)} runs"
    return h


def enc(h, t, model, name):
    return statistics.mean(h["enc"][(t, model, name)])


def dec(h, t, name):
    return statistics.median(h["dec"][(t, name)])


def change(a, b):
    return f"{(b - a) / a * 100:+.0f}%".replace("+-", "-")


def change1(a, b):
    c = (b - a) / a * 100
    return "0.0%" if abs(c) < 0.05 else f"{c:+.1f}%"


def files(h, group=None):
    return sorted(h["pngs"]) if group is None else [f for f in group if f in h["pngs"]]


def total_enc(h, t, model, fs):
    return sum(enc(h, t, model, f) for f in fs)


def total_dec(h, t, fs):
    return sum(dec(h, t, f) for f in fs)


def core(h):
    """The pinned core's model (CORE, from lscpu), else the CPU line's model name."""
    if "CORE" in h["head"]:
        return h["head"]["CORE"].split(" ", 2)[2]
    return h["head"]["CPU"].split(" microcode")[0].strip()


def stage(h, t, wid, k):
    return statistics.mean(r[k] for r in h["stages"][(t, wid)])


def main():
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        sys.exit("usage: tools/bench/png_table.py <png_ab.sh log>...")
    hs = [parse(p) for p in paths]
    a_git, b_git = check(hs)
    keys = [h["key"] for h in hs]
    n = len(hs[0]["pngs"])
    L = []
    w = L.append
    w("# PNG decode and tokenization: two builds of libtoks_img")
    w("")
    w(f"Generated by `tools/bench/png_table.py` from the raw logs `docs/bench/raw/png-{a_git}-{b_git}-*.log`")
    w("(`tools/bench/png_ab.sh` on each pinned host; never edit the numbers by hand). Host names are chipset keys (see")
    w("[`docs/machines.md`](../machines.md)); `gb10-a725` is a `gb10` unit pinned to one of its Cortex-A725 cores.")
    w("")
    w(f"- **Builds**: A is `{a_git}` (master), B is `{b_git}` (the fast PNG source: whole-stream `pinf.c` inflate,")
    w("  8-row wavefront unfilter). Each host builds both with the same compiler and times them with the same program,")
    w("  one thread pinned to one core.")
    w("- **Task**: PNG file bytes to the model's normalized fp32 tensor (`toks_img_encode_f32`), with each model's")
    w("  preprocessor config. Decode alone (`toks_img_decode`: bytes to the decoded raster) is timed separately.")
    w("- **Timer**: `tools/bench/png_ab.c`, the median of 11 reps per file after one untimed run, each build run twice")
    w("  in the order A B B A; a file's time is the mean of its two medians. Output is identical: `make test` runs")
    w("  `tests/img/test_png_fast.c`, which checks the two decoders byte for byte.")
    w(f"- **Fixtures**: {n} PNGs, listed with size and sha256 prefix in each raw log. They are not in the tree.")
    w("  - 10 browser screenshots of public pages (GitHub, Wikipedia, Hacker News, Python docs) at 1080p and 2160p,")
    w("    two of them re-encoded by Pillow at level 9.")
    w("  - Two 2160p photos (zlib levels 1 and 6), one 2160p synthetic gradient, and one 2160p RGBA chart drawn")
    w("    with matplotlib.")
    w("  - Seven images from a Mac: a Retina screenshot, two charts, a slide-deck chart, a 3200 px icon, a splash")
    w("    image, a blog page.")
    w("- **Change**: B's time minus A's, over A's time. Negative is faster.")
    w("")
    w(f"## Summary: total over the {n} files")
    w("")
    w("| | " + " | ".join(keys) + " |")
    w("|---|" + "---:|" * len(hs))
    fs = files(hs[0])
    cells = []
    for h in hs:
        a, b = total_dec(h, "A", fs), total_dec(h, "B", fs)
        cells.append(f"**{change(a, b)}** ({a / b:.2f}x)")
    w("| PNG decode | " + " | ".join(cells) + " |")
    for m, label in MODELS:
        cells = []
        for h in hs:
            a, b = total_enc(h, "A", m, fs), total_enc(h, "B", m, fs)
            cells.append(f"{change(a, b)} ({a / b:.2f}x)")
        w(f"| tokenize: {label} | " + " | ".join(cells) + " |")
    w("")
    w("## By picture type")
    w("")
    w("Each row is the total over the files of that type. PNG decode is decode alone; the model columns are the whole")
    w("PNG tokenization (decode, resize, normalize, patchify).")
    for h in hs:
        w("")
        w(f"**{h['key']}** ({core(h)})")
        w("")
        w("| picture type | PNG decode | " + " | ".join(lbl for _, lbl in MODELS) + " |")
        w("|---|" + "---:|" * (1 + len(MODELS)))
        for name, g in list(GROUPS) + [(None, None)]:
            gf = files(h, g)
            if not gf:
                continue
            name = f"**all {n} PNGs**" if g is None else f"{name} ({len(gf)})"
            cells = [f"**{change(total_dec(h, 'A', gf), total_dec(h, 'B', gf))}**"]
            cells += [change(total_enc(h, "A", m, gf), total_enc(h, "B", m, gf)) for m, _ in MODELS]
            w(f"| {name} | " + " | ".join(cells) + " |")
    w("")
    w("## Bytes to tensor, by model")
    for h in hs:
        w("")
        w(f"**{h['key']}**")
        w("")
        w("| model | A ms | B ms | change | per file |")
        w("|---|---:|---:|---:|---|")
        for m, label in MODELS:
            a, b = total_enc(h, "A", m, fs), total_enc(h, "B", m, fs)
            per = [(enc(h, "B", m, f) - enc(h, "A", m, f)) / enc(h, "A", m, f) * 100 for f in fs]
            w(f"| {label} | {a:.1f} | {b:.1f} | {change(a, b)} | {max(per):+.0f}% to {min(per):+.0f}% |"
              .replace("+-", "-"))
    w("")
    w("## Decode alone (`toks_img_decode`), per file")
    w("")
    w("| file | " + " | ".join(f"{k} A ms | {k} B ms | {k} speedup" for k in keys) + " |")
    w("|---|" + "---:|" * (3 * len(hs)))
    for f in fs:
        cells = []
        for h in hs:
            a, b = dec(h, "A", f), dec(h, "B", f)
            cells += [f"{a:.2f}", f"{b:.2f}", f"{a / b:.2f}x"]
        w(f"| {f} | " + " | ".join(cells) + " |")
    w("")
    w("## Where the time goes: stage breakdown")
    w("")
    w("`tools/bench/png_stages.py`: the [`docs/image.md`](../image.md) stage-breakdown cells on img_bench.py's")
    w("synthetic fixture (`tests/img/parity.py` `make_photo`, 3840x2160 and 1920x1080) encoded as PNG. Each value is")
    w("the median of 21 reps (11 above 2.5 MP) after 3 warmups, averaged over the A B B A runs. The separate stages")
    w("equal the fused output and A's output equals B's, bit for bit, on every row (the logs carry the hashes).")
    w("`tools/readme_charts.py` draws the chart from these tables.")
    w("")
    w("<picture>")
    w('  <source media="(prefers-color-scheme: dark)" srcset="../img/png-breakdown-dark.svg">')
    w('  <img alt="PNG stage breakdown, build A above and build B below on one millisecond scale." '
      'src="../img/png-breakdown-light.svg">')
    w("</picture>")
    sh = [h for h in hs if h["stages"]]
    for h in sh:
        w("")
        w(f"**{h['key']}**")
        w("")
        w("| build | id | model | input | decode ms | resize ms | patch ms | sum stages ms | fused ms | out sha256 |")
        w("|---|---|---|---|---:|---:|---:|---:|---:|---|")
        for t in ("A", "B"):
            for wid in [wid for (tt, wid) in h["stages"] if tt == t]:
                r0 = h["stages"][(t, wid)][0]
                d, rz, p, fu = (stage(h, t, wid, k) for k in ("decode_ms", "resize_ms", "patch_ms", "fused_ms"))
                w(f"| {t} | {wid} | {r0['model']} | {r0['input']} | {d:.2f} | {rz:.2f} | {p:.2f} | {d + rz + p:.2f} |"
                  f" {fu:.2f} | `{r0['out_sha256']}` |")
    receipts(w, hs)
    w("")
    OUT.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


def receipts(w, hs):
    w("")
    w("## Receipts")
    for h in hs:
        w("")
        w(f"### {h['key']}: `raw/{h['path'].name}`")
        w("")
        pin, reps = re.match(r"'(.*)' REPS (\d+)", h["head"]["PIN"]).groups()
        w(f"- host: `{h['head']['HOST']}`, core `{core(h)}`, pin `{pin or 'none'}`, reps {reps}")
        if "GOVERNOR" in h["head"]:
            w(f"- governor: `{h['head']['GOVERNOR']}`")
        w(f"- compiler: `{h['head']['COMPILER']}`; python: `{h['head']['PYTHON']}`")
        for t in ("A", "B"):
            g, s = h["builds"][t]
            w(f"- build {t}: `{g}`, libtoks_img.a sha256 `{s[:16]}`")
        w(f"- 1-minute load at each run's start: {min(h['runs']):.2f} to {max(h['runs']):.2f}")
        w("- uptime before and after: " + " / ".join(f"`{u.strip()}`" for u in h["uptime"]))


def check(hs):
    a_git, b_git = hs[0]["builds"]["A"][0], hs[0]["builds"]["B"][0]
    for h in hs:
        assert (h["builds"]["A"][0], h["builds"]["B"][0]) == (a_git, b_git), f"{h['path']}: other builds"
        assert h["pngs"] == hs[0]["pngs"] and h["configs"] == hs[0]["configs"], f"{h['path']}: other inputs"
        assert not h["err"] or all(h["err"].get(("A",) + k[1:]) == v for k, v in h["err"].items()), "rc differs"
        for (t, wid), rows in h["stages"].items():
            assert len(rows) == 2 and len({r["out_sha256"] for r in rows}) == 1, f"{h['path']}: {wid} runs differ"
            assert rows[0]["out_sha256"] == h["stages"][("A", wid)][0]["out_sha256"], f"{wid}: A and B outputs differ"
    return a_git, b_git


def main_formats(paths):
    hs = [parse(p) for p in paths]
    a_git, b_git = check(hs)
    keys = [h["key"] for h in hs]
    fmt = [f for f, _, _ in FORMATS if f in hs[0]["pngs"]]
    rgb = [f for f in files(hs[0]) if f not in fmt]
    L = []
    w = L.append
    w("# PNG kinds beyond 8-bit RGB: two builds of libtoks_img")
    w("")
    w(f"Generated by `tools/bench/png_table.py --formats` from the raw logs")
    w(f"`docs/bench/raw/png-formats-{a_git}-{b_git}-*.log` (`tools/bench/png_ab.sh` on each pinned host; never edit")
    w("the numbers by hand). Host names are chipset keys (see [`docs/machines.md`](../machines.md)); `gb10-a725` is a")
    w("`gb10` unit pinned to one of its Cortex-A725 cores. Same builds, timer and method as [`png.md`](png.md):")
    w("the median of 11 reps per file, each build run twice in the order A B B A, one thread on one core.")
    w("")
    w(f"- **Builds**: A is `{a_git}` (master), B is `{b_git}` (the 8-row wavefront unfilter for every whole-byte")
    w("  pixel, 1 to 8 bytes; 1, 2 and 4-bit images on the fast path; whole-byte 16-bit and 1, 2, 4-bit unpack).")
    w(f"- **Fixtures**: the {len(rgb)} 8-bit RGB / RGBA PNGs of [`png.md`](png.md), whose path this does not change,")
    w(f"  and {len(fmt)} PNGs of the other kinds, each made from one of those pictures by")
    w("  `tools/bench/png_formats.py` (deterministic; sha256 in each raw log). Not in the tree.")
    w("- **Change**: B's time minus A's, over A's time. Negative is faster. Tokenization is bytes to the model's")
    w("  fp32 tensor (`toks_img_encode_f32`) with each of the 7 model configs; decode is `toks_img_decode` alone.")
    w("")
    w("## Summary")
    w("")
    w("| | " + " | ".join(keys) + " |")
    w("|---|" + "---:|" * len(hs))
    for label, fs in ((f"other PNG kinds ({len(fmt)} files)", fmt), (f"8-bit RGB / RGBA set ({len(rgb)} files)", rgb)):
        cells = []
        for h in hs:
            a, b = total_dec(h, "A", fs), total_dec(h, "B", fs)
            cells.append(f"**{change(a, b)}** ({a / b:.2f}x)")
        w(f"| PNG decode, {label} | " + " | ".join(cells) + " |")
        cells = []
        for h in hs:
            per = [change(total_enc(h, "A", m, fs), total_enc(h, "B", m, fs)) for m, _ in MODELS]
            lo = min(per, key=lambda c: float(c.rstrip("%")))
            hi = max(per, key=lambda c: float(c.rstrip("%")))
            cells.append(lo if lo == hi else f"{hi} to {lo}")
        w(f"| tokenize (7 models), {label} | " + " | ".join(cells) + " |")
        cells = []
        for h in hs:
            f = max(fs, key=lambda f: dec(h, "B", f) / dec(h, "A", f))
            cells.append(f"{change1(dec(h, 'A', f), dec(h, 'B', f))} `{f}`")
        w(f"| slowest file vs A, PNG decode, {label} | " + " | ".join(cells) + " |")
        cells = []
        for h in hs:
            f, m = max(((f, m) for f in fs for m, _ in MODELS),
                       key=lambda x: enc(h, "B", x[1], x[0]) / enc(h, "A", x[1], x[0]))
            cells.append(f"{change1(enc(h, 'A', m, f), enc(h, 'B', m, f))} `{f}` ({m})")
        w(f"| slowest file and model vs A, tokenize, {label} | " + " | ".join(cells) + " |")
    w("")
    w("A total can hide one slow file, so the slowest single file of each set is listed too, and every file below.")
    w("")
    w("## Per file")
    w("")
    w("Decode alone in ms (A, B, change), then the whole tokenization's change over the 7 model configs.")
    for h in hs:
        w("")
        w(f"**{h['key']}** ({core(h)})")
        w("")
        w("| file | PNG kind | made from | decode A ms | decode B ms | decode change | tokenize change |")
        w("|---|---|---|---:|---:|---:|---:|")
        for f, kind, src in FORMATS:
            if f not in fmt:
                continue
            a, b = dec(h, "A", f), dec(h, "B", f)
            per = sorted((enc(h, "B", m, f) - enc(h, "A", m, f)) / enc(h, "A", m, f) * 100 for m, _ in MODELS)
            rng = f"{per[-1]:+.0f}% to {per[0]:+.0f}%".replace("+-", "-")
            w(f"| {f} | {kind} | {src} | {a:.2f} | {b:.2f} | **{change(a, b)}** | {rng} |")
        for f in rgb:
            a, b = dec(h, "A", f), dec(h, "B", f)
            per = sorted((enc(h, "B", m, f) - enc(h, "A", m, f)) / enc(h, "A", m, f) * 100 for m, _ in MODELS)
            rng = f"{per[-1]:+.1f}% to {per[0]:+.1f}%".replace("+-", "-")
            w(f"| {f} | 8-bit RGB / RGBA | [`png.md`](png.md) | {a:.2f} | {b:.2f} | {change1(a, b)} | {rng} |")
    receipts(w, hs)
    w("")
    OUT_FORMATS.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {OUT_FORMATS.relative_to(ROOT)}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--formats"]:
        main_formats([Path(p) for p in sys.argv[2:]])
    else:
        main()
