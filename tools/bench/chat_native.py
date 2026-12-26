# /// script
# requires-python = ">=3.10"
# dependencies = ["tokenizers==0.23.2", "transformers==5.18.0", "tiktoken==0.12.0"]
# ///
"""tools/bench/chat_native.py: libtoks_chat's native formats (toks_chat_native) against the model repos' own
python encoders, text and ids, over random conversations. --fmt k31=<K3.1 model dir> starts with nine fixed
image, thinking and segment-boundary cases before random conversations.

    uv run tools/bench/chat_native.py --fmt dsv32=<encoding_dsv32.py>,<dir with tokenizer.json> \\
        --fmt dsv4=<encoding_dsv4.py>,<dir> --fmt dsv4_0731=<V4-Pro-0813 encoding_dsv4.py>,<dir> \\
        --fmt k3=<model dir: tokenization_kimi.py, encoding_k3.py, tiktoken.model> [--n 500] [--seed 1] \\
        [--bin build/<platform>/chat_run] [--keep build/chat/native]

The references:
  dsv32 / dsv4 / dsv4_0731  encode_messages(messages, thinking_mode=..., drop_thinking=..., add_default_bos_token=...,
                            [reasoning_effort=...]) from the repo's encoding/*.py; a top-level "tools" goes on the
                            leading system message (one inserted when there is none), as the repos' tests do. Ids:
                            tokenizers' Tokenizer.encode(text, add_special_tokens=False) on tokenizer.json.
  k3 / k31                  the repo's TikTokenTokenizer (AutoTokenizer, trust_remote_code) apply_chat_template(
                            messages, tools=..., tokenize=True / False, **the request's other members).
A case the reference refuses must be refused by toks; a case toks refuses as unsupported counts as unsup.
--keep writes every non-ok case (request, reference text / error) for replay with chat_run.
--fixtures FILE appends the first --fixtures-n agreeing cases per format (rendered or refused by both) as records for
tests/chat/test_chat.c, via tools/bench/chat_fixtures.py: "N <fmt> ok|refuse <text sha256> <ids sha256> <id count>
<request bytes>" then the request (ids hashed as little-endian uint32)."""
import argparse
import copy
import hashlib
import importlib.util
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

# ---- random conversations ------------------------------------------------------------------------------------
WORDS = ["hello", "world", "天气", "北京", "naïve", "Ünïcödé", "😀", "a\nb", "  spaced  ", "tab\there", "x", "",
         "<think>", "</think>", "<｜User｜>", "<｜Assistant｜>", "<｜end▁of▁sentence｜>", "｜DSML｜", "<|open|>",
         "<|sep|>", "<|close|>", "<|end_of_msg|>", "<|kimi_image_placeholder|>", "&amp;", '"quoted"', "{brace}",
         "{dsml_token}", "\\u00e9", "ß", "İ", "\u001f", "\r\n", "1e-07", "None", "True", " nbsp"]


def rtext(r, n=None):
    n = r.randint(0, 6) if n is None else n
    return "".join(r.choice(WORDS) + r.choice(["", " ", "\n", ", "]) for _ in range(n))


def rscalar(r):
    return r.choice([0, 1, -3, 2 ** 70, 1.0, 1e-07, 3.14, 1e16, -0.0, True, False, None, "s", rtext(r, 2), ""])


def rjson(r, depth=0):
    k = r.random()
    if depth > 2 or k < 0.5:
        return rscalar(r)
    if k < 0.75:
        return [rjson(r, depth + 1) for _ in range(r.randint(0, 3))]
    return {r.choice(["b", "a", "名", "z", "type", "A", "_x", "é"]) + str(i): rjson(r, depth + 1)
            for i in range(r.randint(0, 3))}


def rschema(r):
    props = {}
    for i in range(r.randint(0, 3)):
        p = {"type": r.choice(["string", "number", "integer", "boolean", "array", "object", ["string", "null"]])}
        if r.random() < 0.6:
            p["description"] = rtext(r, 2)
        if r.random() < 0.2:
            p["default"] = rscalar(r)
        if r.random() < 0.2:
            p["enum"] = [rscalar(r) for _ in range(2)]
        props[r.choice(["city", "date", "q", "名前", "unit", "n"]) + str(i)] = p
    s = {"type": "object", "properties": props}
    if r.random() < 0.5:
        s["required"] = list(props)[:1]
    return s


def rtool(r, fmt=""):
    f = {"name": r.choice(["get_weather", "search", "calc", "工具", "f"]) + str(r.randint(0, 9))}
    if fmt == "dsv41" and r.random() < 0.2:
        f["name"] = "ns::" + f["name"]
    if r.random() < 0.8:
        f["description"] = rtext(r, 3)
    f["parameters"] = rschema(r)
    if r.random() < 0.1:
        f["strict"] = True
    t = {"type": "function", "function": f}
    if fmt == "dsv41" and r.random() < 0.2:
        t["namespace"] = r.choice(["ns", {"name": "ns", "description": rtext(r, 2)}, {"name": "other"}])
    return t


def rargs(r, clean=False):
    k = r.random() * (0.6 if clean else 1)
    obj = {r.choice(["city", "q", "n", "名", "x"]) + str(i): rjson(r) for i in range(r.randint(0, 3))}
    if k < 0.6:
        return json.dumps(obj, ensure_ascii=r.random() < 0.3, separators=r.choice([(", ", ": "), (",", ":")]))
    if k < 0.7:
        return obj                                          # a dict, not a string
    return r.choice(["", "{}", "{ }", "not json", "[1, 2]", "5", '{"a": 1,}', '{"a": 01}', '{"a": 1} trailing',
                     '{"a": 1e5, "b": 1.50, "a": 2}', '  {"k": "v\\n"}  ', '{"k": "tab\there"}', "null",
                     '{"n": NaN, "i": -Infinity}', '{"big": 123456789012345678901234567890}', '{"x": {"y": [1, {}]}}'])


def rcontent(r, allow_parts=True, clean=False):
    k = r.random() * (0.75 if clean else 1)
    if k < 0.75:
        return rtext(r)
    if k < 0.82:
        return None
    if k < 0.86 or not allow_parts:
        return ""
    parts = []
    for _ in range(r.randint(1, 3)):
        t = r.random()
        if t < 0.7:
            parts.append({"type": "text", "text": rtext(r, 2)})
        elif t < 0.9:
            parts.append(r.choice([{"type": "image_url", "image_url": {"url": "data:"}},
                                   {"type": "image_url", "image_url": "x.png"}, {"type": "image", "url": "y"},
                                   {"type": "image_url", "image_url": {"url": ""}}]))
        else:
            parts.append({"type": "input_audio", "text": "a"})
    return parts


def rconv(r, fmt):
    msgs = []
    clean = r.random() < 0.75                              # most cases valid input: they render, not refuse
    if r.random() < 0.6:
        m = {"role": "system", "content": rcontent(r, False)}
        if r.random() < 0.2 and fmt != "k3":
            m["response_format"] = {"type": "json_object"}
        msgs.append(m)
    for turn in range(r.randint(0, 4)):
        k = r.random()
        if fmt.startswith("dsv") and k < 0.08 and not (fmt == "dsv41" and clean):
            m = {"role": "developer", "content": rtext(r, 3) or "dev"}
            if r.random() < 0.3:
                m["tools"] = [rtool(r, fmt) for _ in range(r.randint(1, 2))]
            msgs.append(m)
        elif fmt.startswith("dsv4") and k < 0.14:
            msgs.append({"role": "latest_reminder", "content": rtext(r, 2)})
        elif fmt == "dsv41" and k < 0.22:
            msgs.append({"role": "system", "content": rcontent(r, True, clean)})
        else:
            u = {"role": "user", "content": rcontent(r, clean=clean)}
            if fmt == "k3" and r.random() < 0.1:
                u["name"] = rtext(r, 1)
            if fmt.startswith("dsv4") and r.random() < 0.05:
                u["task"] = r.choice(["action", "query", "title"] + ([] if clean else ["bogus"]))
            msgs.append(u)
            if r.random() < 0.05:
                msgs.append({"role": "user", "content": rtext(r, 1)})
        if r.random() < 0.2 and turn > 0:
            break
        a = {"role": "assistant", "content": rcontent(r, fmt == "k3", clean)}
        if r.random() < 0.6:
            a["reasoning_content"] = rtext(r, 2) if r.random() < 0.9 else ""
        if fmt == "k3" and r.random() < 0.05:
            a["reasoning"] = rtext(r, 1)
        calls = []
        if r.random() < 0.4:
            for c in range(r.randint(1, 3)):
                cid = r.choice([f"call_{r.randint(0, 99)}", f"functions.f:{c}", "", None, 7])
                tc = {"type": "function", "function": {"name": r.choice(["get_weather", "search", "工具"]
                                                                        + (["ns::get"] + ([] if clean else ["a::b::c"]) if fmt == "dsv41" else [])),
                                                       "arguments": rargs(r, clean)}}
                if cid is not None:
                    tc["id"] = cid
                if fmt == "k3" and r.random() < 0.05:
                    tc = {"name": "flat", "arguments": rargs(r), "id": cid}
                if fmt == "dsv41" and r.random() < 0.1:
                    tc["namespace"] = "ns"
                if fmt == "dsv41" and r.random() < 0.1:
                    tc["function"]["arguments"] = json.dumps(tc["function"]["arguments"])
                calls.append(tc)
            a["tool_calls"] = calls
        if fmt.startswith("dsv4") and r.random() < 0.05:
            a["wo_eos"] = True
        msgs.append(a)
        if calls and r.random() < 0.9:
            order = list(range(len(calls)))
            if r.random() < 0.4:
                r.shuffle(order)
            for i in order[:len(order) if r.random() < 0.85 else max(1, len(order) - 1)]:
                t = {"role": "tool", "content": rcontent(r, fmt != "dsv32", clean)}
                cid = calls[i].get("id")
                if r.random() < 0.9 and cid is not None:
                    t["tool_call_id"] = cid
                if fmt == "k3" and r.random() < 0.3:
                    t[r.choice(["name", "tool"])] = r.choice(["get_weather", None, "x"])
                msgs.append(t)
            if r.random() < 0.3:
                msgs.append({"role": "assistant", "content": rtext(r, 2), "reasoning_content": rtext(r, 1)})
    if r.random() < 0.7 and (not msgs or msgs[-1]["role"] != "user"):
        msgs.append({"role": "user", "content": rcontent(r, clean=clean)})
    if not clean and r.random() < 0.1:
        msgs.append({"role": r.choice(["bogus", "tool"]), "content": "?"})
    req = {"messages": msgs}
    if r.random() < 0.35:
        req["tools"] = [rtool(r, fmt) for _ in range(r.randint(1, 3))]
    if fmt == "k3":
        if r.random() < 0.3:
            req["thinking"] = r.random() < 0.5
        if r.random() < 0.3:
            req["thinking_effort"] = r.choice(["low", "high", "max", None] + ([] if clean else ["medium"]))
        if r.random() < 0.2:
            req["tool_choice"] = r.choice(["required", "none", "auto"])
        if r.random() < 0.2:
            req["response_format"] = r.choice([{"type": "json_object"}, "json_object",
                                               {"type": "json_schema", "json_schema": {"name": "x", "schema": rschema(r)}},
                                               {"type": "json_schema", "json_schema": rschema(r)}, {"type": "text"}])
        if r.random() < 0.1:
            req["add_generation_prompt"] = False
        if any(m["role"] == "system" for m in msgs) and r.random() < 0.1:
            for m in msgs:
                if m["role"] == "system":
                    m["tools"] = [rtool(r)]
                    break
    else:
        req["thinking_mode"] = r.choice(["chat", "thinking", "thinking"]) if clean or r.random() > 0.05 else "think"
        if r.random() < 0.2:
            req["drop_thinking"] = r.random() < 0.5
        if r.random() < 0.05:
            req["add_default_bos_token"] = False
        if fmt.startswith("dsv4") and r.random() < 0.4:
            req["reasoning_effort"] = r.choice(["max", "high", "low", None, "", "ultra"] if not clean else
                                               ["max", "high", None] if fmt == "dsv4" else ["max", "high", "low", None, ""])
            if fmt == "dsv41":
                req["reasoning_effort"] = r.choice(["max", "high", "low", None, 1, 37, 100] if clean
                                                   else [0, 101, 50.0, True, "", "ultra", [1]])
    return req


# ---- references ----------------------------------------------------------------------------------------------
def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class DeepSeek:
    def __init__(self, fmt, enc, d):
        from tokenizers import Tokenizer
        self.fmt, self.m = fmt, load_module(enc, "enc_" + fmt)
        self.tok = Tokenizer.from_file(str(Path(d) / "tokenizer.json"))
        self.tokpath = str(Path(d) / "tokenizer.json")

    def ref(self, req):
        req = copy.deepcopy(req)
        msgs = req["messages"]
        if req.get("tools"):
            if not msgs or msgs[0].get("role") != "system":
                msgs.insert(0, {"role": "system", "content": ""})
            msgs[0]["tools"] = req["tools"]
        kw = {"thinking_mode": req["thinking_mode"]}
        for k in ("drop_thinking", "add_default_bos_token"):
            if k in req:
                kw[k] = req[k]
        if self.fmt != "dsv32" and "reasoning_effort" in req:
            kw["reasoning_effort"] = req["reasoning_effort"]
        text = self.m.encode_messages(msgs, **kw)
        return text, self.tok.encode(text, add_special_tokens=False).ids


def kimi_probes():
    """Exercise K3.1's shared K3 format before random cases, including per-segment special-token policy."""
    marker = "<|kimi_image_placeholder|>"
    media = "<|media_begin|>image<|media_content|><|media_pad|><|media_end|>"
    user = {"role": "user", "content": [{"type": "text", "text": "<|media_pad|>" + marker},
                                       {"type": "image"}, {"type": "image_url"}]}
    history = [{"role": "assistant", "reasoning_content": "why" + marker, "content": "answer"}, user]
    return [
        {"messages": [user]},  # omitted prompts leave literal placeholders alone
        {"messages": [user], "image_prompts": [media, "two", "three"], "thinking_effort": "low"},
        {"messages": history, "image_prompts": ["one", media, "", "four"], "thinking_effort": "high"},
        {"messages": history, "image_prompts": [media, "two", "three"], "thinking": False, "thinking_effort": "medium"},
        {"messages": [user], "image_prompts": None, "thinking_effort": None, "add_generation_prompt": False},
        {"messages": [user], "image_prompts": [media, "two"]},
        {"messages": [user], "image_prompts": [media, "two", "three", "four"]},
        {"messages": [user], "thinking_effort": "medium"},  # advertised in the prompt, rejected by the encoder
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "hel"}, {"type": "text", "text": "lo"}]}],
         "thinking_effort": "max"},
    ]


class Kimi:
    def __init__(self, d):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(d, trust_remote_code=True)
        self.tokpath = str(Path(d) / "tiktoken.model")

    def ref(self, req):
        req = copy.deepcopy(req)
        msgs = req.pop("messages")
        text = self.tok.apply_chat_template(copy.deepcopy(msgs), tokenize=False, **copy.deepcopy(req))
        ids = self.tok.apply_chat_template(msgs, tokenize=True, return_dict=False, **req)
        return text, list(ids)


def run(binp, fmt, path, tok=None):
    cmd = [binp, "@" + fmt, path] + (["--tok", tok] if tok else [])
    p = subprocess.run(cmd, capture_output=True)
    return p.returncode, p.stdout, p.stderr.decode(errors="replace").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", action="append", required=True, help="name=encoder.py,tokenizer_dir (k3 or k31=model_dir)")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--bin", default="build/macos-arm64/chat_run")
    ap.add_argument("--keep", default=None)
    ap.add_argument("--fixtures", default=None)
    ap.add_argument("--fixtures-n", type=int, default=40)
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    bad = 0
    tmp = Path(tempfile.mkdtemp())
    fx = open(a.fixtures, "ab") if a.fixtures else None
    for spec in a.fmt:
        fmt, rest = spec.split("=", 1)
        family = "k3" if fmt == "k31" else fmt
        ref = Kimi(rest) if family == "k3" else DeepSeek(fmt, *rest.split(","))
        r = random.Random(f"{a.seed}:{fmt}")
        tally = {"ok": 0, "ok_both_refuse": 0, "diff": 0, "ids": 0, "err": 0, "unsup": 0}
        nfx = 0
        probes = kimi_probes() if fmt == "k31" else []
        for i in range(a.n):
            req = probes[i] if i < len(probes) else rconv(r, family)
            inp = tmp / "in.json"
            inp.write_text(json.dumps(req, ensure_ascii=False))
            try:
                text, ids = ref.ref(req)
                rerr = None
            except Exception as e:                          # noqa: BLE001: any python error is a refusal
                text, ids, rerr = None, None, f"{type(e).__name__}: {e}"[:200]
            rc, out, err = run(a.bin, fmt, str(inp))
            kind, note = "ok", ""
            if rc != 0:
                if rerr is not None:
                    kind = "ok_both_refuse"
                else:
                    kind = "unsup" if "unsupported" in err else "err"
                    note = err
            elif rerr is not None:
                kind, note = "diff", f"reference raised {rerr}; toks rendered"
            elif out != text.encode():
                got, want = out, text.encode()
                j = next((k for k in range(min(len(got), len(want))) if got[k] != want[k]), min(len(got), len(want)))
                kind, note = "diff", f"byte {j}: toks {got[max(0, j - 50):j + 50]!r}\n          ref  {want[max(0, j - 50):j + 50]!r}"
            else:
                rc2, out2, err2 = run(a.bin, fmt, str(inp), ref.tokpath)
                got = json.loads(out2) if rc2 == 0 else None
                if got != ids:
                    j = next((k for k in range(min(len(got or []), len(ids))) if got[k] != ids[k]), None)
                    kind, note = "ids", f"{err2 or ''} first differing id #{j}: toks {(got or [])[j:j + 6] if j is not None else len(got or [])} ref {ids[j:j + 6] if j is not None else len(ids)}"
            tally[kind] += 1
            if fx and kind in ("ok", "ok_both_refuse") and nfx < a.fixtures_n:
                nfx += 1
                body = json.dumps(req, ensure_ascii=False).encode()
                if kind == "ok":
                    th = hashlib.sha256(text.encode()).hexdigest()
                    ih = hashlib.sha256(b"".join(int(t).to_bytes(4, "little") for t in ids)).hexdigest()
                    head = f"N {fmt} ok {th} {ih} {len(ids)} {len(body)}\n"
                else:
                    head = f"N {fmt} refuse - - 0 {len(body)}\n"
                fx.write(head.encode() + body + b"\n")
            if kind not in ("ok", "ok_both_refuse") or a.v:
                print(f"{kind:6s} {fmt}/{i:04d} {note}" + (f"  [ref: {rerr}]" if a.v and rerr else ""))
                if a.keep and kind not in ("ok", "ok_both_refuse"):
                    d = Path(a.keep) / fmt / f"{i:04d}"
                    d.mkdir(parents=True, exist_ok=True)
                    (d / "in.json").write_text(json.dumps(req, ensure_ascii=False))
                    (d / ("ref.txt" if rerr is None else "ref.err")).write_text(text if rerr is None else rerr)
        print(f"{fmt}: " + " ".join(f"{k}={v}" for k, v in tally.items()))
        bad += tally["diff"] + tally["ids"] + tally["err"] + tally["unsup"]
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
