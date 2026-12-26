# /// script
# requires-python = ">=3.10"
# dependencies = ["transformers==5.18.0", "jinja2==3.1.6"]
# ///
"""Check pinned upstream default chat templates against Transformers' Jinja renderer.

    make BUILD_DIR=build/models chat
    uv run tools/bench/chat_models.py --fetch
    uv run tools/bench/chat_models.py --model glm53 --case image

Offline by default. --fetch gets only missing, hash-pinned tokenizer configs, special
maps and templates, never weights or model code. The manifest records all tokenizer
pins, including those without a default template (null). For a new pin, inspect those
three files at the tokenizer revision, record SHA256 of each available file and of
the selected UTF-8 template (standalone takes precedence over embedded). Resolve
floating revisions to commits. Missing assets for a declared template fail the run.
This tests render bytes and refusals, not tokenization or media preprocessing.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

from jinja2 import TemplateError

from chat_corpus import cases
from chat_ref import NOW, freeze_clock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ci"))
from fetch_tokenizers import pin_table  # noqa: E402

CONFIG = "tokenizer_config.json"
TEMPLATE = "chat_template.jinja"
SPECIAL = "special_tokens_map.json"
LIMIT = 2 * 1024 * 1024


def sources(models):
    table, conflicts = pin_table()
    if conflicts:
        sys.exit("; ".join(conflicts))
    urls = {key: url for (group, key), (url, _) in table.items()
            if group == "tokenizers" and url.endswith(("/tokenizer.json", "/tiktoken.model", ".tiktoken"))}
    if urls.keys() != models.keys():
        sys.exit(f"Update models.json: {sorted(urls.keys() ^ models.keys())}")
    bases = {}
    for key, url in urls.items():
        repo, tail = url.split("/resolve/")
        rev = models[key]["revision"]
        if tail.split("/")[0] not in (rev, "main"):
            sys.exit(f"{key}: tokenizer revision changed")
        bases[key] = f"{repo}/resolve/{rev}"
    return bases


def asset(path, base, digest, fetch):
    download = fetch and not path.exists()
    if download:
        with urllib.request.urlopen(f"{base}/{path.name}", timeout=20) as response:
            data = response.read(LIMIT + 1)
    else:
        data = path.read_bytes()
    if len(data) > LIMIT or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path.name}: size or SHA256 mismatch")
    if download:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data


def load(folder, base, pin, fetch):
    raw = {f: asset(folder / f, base, pin[f], fetch) for f in (CONFIG, TEMPLATE, SPECIAL) if f in pin}
    config = json.loads(raw[CONFIG])
    text = raw[TEMPLATE].decode() if TEMPLATE in raw else config["chat_template"]
    if hashlib.sha256(text.encode()).hexdigest() != pin["template_sha256"]:
        raise ValueError("selected template SHA256 mismatch")
    tokens = json.loads(raw.get(SPECIAL, b"{}"))
    tokens.update(config)
    special = {}
    for key in ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token"):
        value = tokens.get(key)
        if value is not None:
            special[key] = value["content"] if isinstance(value, dict) else value
    return text, special


def requests():
    suite = cases()
    for kind in ("image", "video", "audio"):
        parts = [{"type": kind}, {"type": "text", "text": "Describe this."}]
        suite[kind] = ([{"role": "user", "content": parts}], None, {}, True)
    for name, (messages, tools, extra, _) in suite.items():
        yield name, dict(messages=messages, tools=tools, documents=None) | extra


def compare(binary, folder, template, variables):
    inp = folder / "input.json"
    inp.write_bytes(json.dumps({"vars": variables, "now": NOW}, ensure_ascii=False).encode())
    try:
        want = template.render(**variables).encode()
    except (TypeError, ValueError, LookupError, AttributeError, TemplateError) as e:
        want = None
        error = type(e).__name__
    proc = subprocess.run([binary, folder / TEMPLATE, inp], capture_output=True, timeout=10)
    if proc.returncode:
        if want is None and proc.returncode == 2 and proc.stderr.startswith((b"ERR -100 ", b"ERR -101 ")):
            return "refused", ""
        return "failed", f"exit {proc.returncode}: {proc.stderr.decode(errors='replace')[:160].strip()}"
    if want is None:
        return "failed", f"Jinja raised {error}, toks rendered"
    if want != proc.stdout:
        pos = next((i for i, (a, b) in enumerate(zip(want, proc.stdout)) if a != b), min(len(want), len(proc.stdout)))
        return "failed", f"byte {pos}: Jinja {want[pos:pos+40]!r}, toks {proc.stdout[pos:pos+40]!r}"
    return "matched", ""


def main():
    models = json.loads((ROOT / "tests/data/chat/models.json").read_bytes())
    bases = sources(models)
    suite = dict(requests())
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("build/models/cache"))
    ap.add_argument("--bin", default="build/models/chat_run")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--model", choices=models, action="append")
    ap.add_argument("--case", choices=suite, action="append")
    args = ap.parse_args()
    freeze_clock()
    from transformers.utils.chat_template_utils import _compile_jinja_template

    totals = Counter()
    for key in args.model or models:
        pin = models[key]
        if not pin["template_sha256"]:
            reason = "no default template" if CONFIG in pin else "no config or template"
            print(f"SKIP {key}: {reason}")
            totals["skipped"] += 1
            continue
        try:
            text, special = load(args.cache / key, bases[key], pin, args.fetch)
            template = _compile_jinja_template(text)
        except (OSError, ValueError, TemplateError) as e:
            print(f"ERROR {key}: {e}")
            totals["errors"] += 1
            continue
        counts = Counter()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / TEMPLATE).write_bytes(text.encode())
            for name in args.case or suite:
                for gen in (False, True):
                    variables = dict(suite[name], **special, add_generation_prompt=gen)
                    status, detail = compare(args.bin, folder, template, variables)
                    counts[status] += 1
                    if detail:
                        print(f"FAIL {key} {name} gen={int(gen)}: {detail}")
        print(key, dict(counts))
        totals.update(counts)
        totals["models"] += 1
    print("TOTAL", dict(totals))
    return int(bool(totals["errors"] or totals["failed"] or not totals["matched"]))


if __name__ == "__main__":
    sys.exit(main())
