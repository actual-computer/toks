# /// script
# requires-python = ">=3.10"
# dependencies = ["transformers==5.18.0", "jinja2==3.1.6"]
# ///
"""tools/bench/chat_corpus.py: a parity corpus for libtoks_chat: many templates x many conversations, rendered by
transformers 5.18's own jinja environment (chat_template_utils._compile_jinja_template: the environment
apply_chat_template uses, its tojson, raise_exception and strftime_now, the clock frozen at chat_ref.NOW).

    uv run tools/bench/chat_corpus.py <templates.json | dir of *.jinja> [--out build/chat/corpus]

templates.json: {"templates": {sha: {"text": ...}, ...}} (the chat-template survey's intermediate.json). Writes
<out>/<sha12>/template.jinja and per case <case>.in.json ({"vars", "now"}) plus <case>.txt, or <case>.err when
transformers raises (toks must refuse it too). tools/bench/chat_parity.py <out> checks toks against it.

The cases are the shapes requests take in serving (OpenAI-style chat completions) and the shapes templates
mishandle: tool calls with dict and with json-string arguments, reasoning in earlier turns, enable_thinking,
content as a list of parts, hard unicode, floats and nesting in tool schemas, documents, empty / None content."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from chat_ref import NOW, TOOLS, freeze_clock, prose  # noqa: E402

SPECIAL = {"bos_token": "<|bos|>", "eos_token": "<|eos|>", "unk_token": "<|unk|>", "pad_token": "<|pad|>"}

HARD = ("quotes ' \" `, backslash \\ \\n literal, tab\there, newline\nnext, emoji 🤖🎉, CJK 東京 中文, RTL שלום, "
        "combining é, zero-width ​, line sep  , control \u0001, nbsp  , null-ish None null {{ x }} {% if %}")

SCHEMA_TOOL = {"type": "function", "function": {
    "name": "configure", "description": "Nested schema with numbers: floats 0.1, 1e-7, 2.0; big int 12345678901234.",
    "parameters": {"type": "object", "properties": {
        "ratio": {"type": "number", "minimum": 0.1, "maximum": 2.0, "default": 1e-07},
        "count": {"type": "integer", "default": 12345678901234},
        "flags": {"type": "array", "items": {"type": "boolean"}, "default": [True, False]},
        "meta": {"type": "object", "properties": {}, "additionalProperties": True},
        "empty": {"type": "array", "items": {}},
        "nullable": {"type": ["string", "null"], "default": None},
        "label": {"type": "string", "description": "Ünïcödé — “quoted” 東京 \\ \" ' \n"}},
        "required": ["ratio"]}}}


def cases():
    sys_ = {"role": "system", "content": "You are a helpful assistant."}
    u = lambda t: {"role": "user", "content": t}  # noqa: E731
    a = lambda t, **k: {"role": "assistant", "content": t, **k}  # noqa: E731
    call_d = {"id": "call12345", "type": "function",
              "function": {"name": "tool_0_get_weather", "arguments": {"query": "Paris", "unit": "celsius"}}}
    call_s = {"id": "call67890", "type": "function",
              "function": {"name": "tool_1_search_web", "arguments": json.dumps({"query": "toks", "limit": 3})}}
    tool_msg = lambda cid, name, c: {"role": "tool", "tool_call_id": cid, "name": name, "content": c}  # noqa: E731
    C = {}
    C["short"] = ([sys_, u("What is the capital of France?")], None, {}, True)
    C["nosys"] = ([u("Hello there.")], None, {}, True)
    C["multi_end_asst"] = ([sys_, u("Hi"), a("Hello! How can I help?"), u("Tell me a joke."),
                            a("Why did the tokenizer cross the road? To split the difference.")], None, {}, False)
    C["long"] = ([sys_] + [m for t in range(6) for m in (u(prose(400, 2 * t)), a(prose(400, 2 * t + 1)))]
                 + [u("Summarize.")], None, {}, True)
    C["tools_dict_args"] = ([sys_, u("Weather in Paris?"), a("", tool_calls=[call_d]),
                             tool_msg("call12345", "tool_0_get_weather", '{"temp": 18}'),
                             a("It is 18°C."), u("Thanks!")], TOOLS[:3], {}, True)
    C["tools_str_args"] = ([u("Search for toks."), a(None, tool_calls=[call_s]),
                            tool_msg("call67890", "tool_1_search_web", "3 results: a, b, c")], TOOLS[:3], {}, True)
    C["tools_two_calls"] = ([u("Weather and search."), a("", tool_calls=[call_d, call_s]),
                             tool_msg("call12345", "tool_0_get_weather", "18C"),
                             tool_msg("call67890", "tool_1_search_web", "nothing")], TOOLS, {}, True)
    C["tools_only_defs"] = ([sys_, u("What tools do you have?")], [SCHEMA_TOOL] + TOOLS[:2], {}, True)
    C["reasoning_hist"] = ([u("2+2?"), a("4", reasoning_content="Two plus two is four."), u("And 3+3?")],
                           None, {}, True)
    C["think_inline_hist"] = ([u("2+2?"), a("<think>\nAdd them.\n</think>\n\n4"), u("3+3?")], None, {}, True)
    C["think_off"] = ([u("Quick: 5*5?")], None, {"enable_thinking": False}, True)
    C["think_on"] = ([u("Quick: 5*5?")], None, {"enable_thinking": True}, True)
    C["parts"] = ([{"role": "system", "content": [{"type": "text", "text": "Be terse."}]},
                   {"role": "user", "content": [{"type": "text", "text": "Part one."},
                                                {"type": "text", "text": "Part two."}]}], None, {}, True)
    C["unicode"] = ([sys_, u(HARD), a(HARD), u(HARD)], None, {}, True)
    C["empty_content"] = ([u(""), a(""), u("again")], None, {}, True)
    C["documents"] = ([u("What do the docs say?")], None,
                      {"documents": [{"title": "Doc A", "text": "Alpha text."},
                                     {"title": "Doc B", "text": "Beta — text."}]}, True)
    C["effort_high"] = ([u("Solve it.")], None, {"reasoning_effort": "high"}, True)
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", default="build/chat/corpus")
    a = ap.parse_args()
    freeze_clock()
    from transformers.utils.chat_template_utils import _compile_jinja_template
    src = Path(a.src)
    if src.is_dir():
        tmpls = {hashlib.sha256(p.read_bytes()).hexdigest(): p.read_text() for p in sorted(src.glob("*.jinja"))}
    else:
        tmpls = {k: v["text"] for k, v in json.load(open(src))["templates"].items()}
    n_ok = n_err = n_comp = 0
    for sha, text in tmpls.items():
        od = Path(a.out) / sha[:12]
        od.mkdir(parents=True, exist_ok=True)
        (od / "template.jinja").write_text(text)
        try:
            tm = _compile_jinja_template(text)
        except Exception as e:  # transformers cannot compile it: every case is a refusal
            tm, cerr = None, f"{type(e).__name__}: {str(e).splitlines()[0][:150] if str(e) else ''}"
            n_comp += 1
        for name, (msgs, tools, extra, gen) in cases().items():
            tvars = {"messages": msgs, "tools": tools, "documents": extra.get("documents"),
                     "add_generation_prompt": gen, **SPECIAL,
                     **{k: v for k, v in extra.items() if k != "documents"}}
            (od / f"{name}.in.json").write_text(json.dumps({"vars": tvars, "now": NOW}, ensure_ascii=False))
            for stale in (od / f"{name}.txt", od / f"{name}.err"):
                if stale.exists():
                    stale.unlink()
            try:
                if tm is None:
                    raise RuntimeError(cerr)
                out = tm.render(**tvars)
                (od / f"{name}.txt").write_text(out)
                n_ok += 1
            except Exception as e:
                (od / f"{name}.err").write_text(f"{type(e).__name__}: {str(e)[:300]}\n")
                n_err += 1
    print(f"{len(tmpls)} templates ({n_comp} not compilable by transformers), {n_ok} renders, {n_err} refusals "
          f"-> {a.out}")


if __name__ == "__main__":
    main()
