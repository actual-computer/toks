# /// script
# requires-python = ">=3.10"
# dependencies = ["tokenizers==0.23.2", "transformers==5.18.0", "jinja2==3.1.6"]
# ///
"""tools/bench/chat_ref.py: the reference for chat templates, transformers' apply_chat_template, timed and recorded.

    HF_HUB_OFFLINE=1 uv run tools/bench/chat_ref.py <model dir>... [--out build/chat/golden] [--secs 0.5]

A model dir holds what AutoTokenizer.from_pretrained reads: tokenizer.json, tokenizer_config.json and, when the
model ships them, special_tokens_map.json and chat_template.jinja. No remote code is run.

For every model x case (CASES below: the same conversations for every model) it times, single thread, median of
reps after a warm-up:
  render  apply_chat_template(..., tokenize=False): the jinja render alone (the compiled template is cached by
          transformers, so this is the per-request cost, not the compile)
  encode  tok.encode(rendered, add_special_tokens=False): the tokenizer alone on the rendered text
  full    apply_chat_template(..., tokenize=True, return_dict=False): what a server calls
and writes the rendered text and the ids to <out>/<model>/<case>.txt and .ids.json: the golden files a toks
implementation is checked against. The ids are hf tokenizers' Tokenizer.encode(rendered, add_special_tokens=False)
over the model's tokenizer.json (toks's exactness contract). transformers' own ids are checked against them and a
difference is reported (DIVERGE): transformers 5.18 rebuilds some tokenizers from their class (phi-4 as
GPT2Tokenizer, Mistral-Small-2501 as LlamaTokenizer) and those ids are not tokenizer.json's. A case the template refuses (raise_exception, a missing field) is recorded
with its error, not timed. Machine-readable REF lines plus a human table."""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

PROSE = ("The quick brown fox jumps over the lazy dog while the committee deliberates on the budget for next year. "
         "Meanwhile, engineers measured latency at the 99th percentile and found the tokenizer was not the bottleneck; "
         "the renderer was. ")
TOOLS = [{"type": "function", "function": {
    "name": f"tool_{i}_{name}", "description": f"{desc} Returns JSON. Ünïcödé: café, naïve, 東京.",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string", "description": "what to look up"},
        "limit": {"type": "integer", "description": "max results", "default": 10},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
        "required": ["query"]}}}
    for i, (name, desc) in enumerate([("get_weather", "Current weather for a city."),
                                      ("search_web", "Search the web."),
                                      ("read_file", "Read a file from the workspace."),
                                      ("write_file", "Write a file to the workspace."),
                                      ("run_shell", "Run a shell command."),
                                      ("list_dir", "List a directory."),
                                      ("http_get", "Fetch a URL."),
                                      ("calc", "Evaluate an arithmetic expression.")])]


def prose(n, seed):
    s = (PROSE * (n // len(PROSE) + 2))
    k = (seed * 37) % len(PROSE)
    return s[k:k + n]


def cases():
    """name -> (messages, tools). Deterministic; no randomness."""
    short = [{"role": "system", "content": "You are a helpful assistant."},
             {"role": "user", "content": "What is the capital of France? Answer in one word."}]
    multi = [{"role": "system", "content": "You are a helpful assistant."}]
    for t in range(10):
        multi.append({"role": "user", "content": prose(500, 2 * t)})
        multi.append({"role": "assistant", "content": prose(500, 2 * t + 1)})
    multi.append({"role": "user", "content": "Summarize the conversation so far."})
    call = {"id": "call12345", "type": "function",
            "function": {"name": "tool_0_get_weather", "arguments": {"query": "Paris", "unit": "celsius"}}}
    agent = [{"role": "system", "content": "You are an agent. Use tools when helpful."},
             {"role": "user", "content": "What's the weather in Paris, and should I bring an umbrella?"},
             {"role": "assistant", "content": "", "reasoning_content": "The user wants weather. Call the tool.",
              "tool_calls": [call]},
             {"role": "tool", "tool_call_id": "call12345", "name": "tool_0_get_weather",
              "content": json.dumps({"temp": 18, "rain_chance": 0.7, "summary": "Showers — bring a coat"})},
             {"role": "assistant", "content": "It's 18°C with a 70% chance of rain: bring an umbrella.",
              "reasoning_content": "70% rain means yes."},
             {"role": "user", "content": "Thanks! And in Tokyo (東京)?"}]
    return {"short": (short, None), "multi": (multi, None), "agent": (agent, TOOLS)}


NOW = 1768478400  # 2026-01-15 12:00:00 UTC: strftime_now's clock, frozen so renders are reproducible


def freeze_clock():
    """transformers' strftime_now calls datetime.now() (local time) through its module global; pin it to NOW in UTC.
    A toks render is given the same instant (toks_chat_opts.now), so dates in templates (Llama 3's "Today Date")
    compare byte for byte."""
    import datetime as dt
    import transformers.utils.chat_template_utils as ctu

    class Frozen(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return dt.datetime.fromtimestamp(NOW, dt.timezone.utc).replace(tzinfo=None)
    ctu.datetime = Frozen


def best_time(fn, secs):
    for _ in range(5):
        fn()
    t0 = time.perf_counter()
    n = 0
    while time.perf_counter() - t0 < secs / 4:
        fn()
        n += 1
    batch = max(1, n // 10)
    samples = []
    t_end = time.perf_counter() + secs
    while time.perf_counter() < t_end or len(samples) < 5:
        a = time.perf_counter_ns()
        for _ in range(batch):
            fn()
        samples.append((time.perf_counter_ns() - a) / batch / 1e3)
    return statistics.median(samples)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--out", default="build/chat/golden")
    ap.add_argument("--secs", type=float, default=0.5)
    a = ap.parse_args()
    from importlib.metadata import version
    from transformers import AutoTokenizer
    freeze_clock()
    print(f"# transformers {version('transformers')} jinja2 {version('jinja2')} tokenizers {version('tokenizers')} "
          f"python {sys.version.split()[0]}", flush=True)
    print(f"{'model':44s} {'case':6s} {'chars':>7s} {'ids':>6s} {'render us':>10s} {'encode us':>10s} {'full us':>10s}")
    for m in a.models:
        name = Path(m).name
        tok = AutoTokenizer.from_pretrained(m)
        od = Path(a.out) / name
        od.mkdir(parents=True, exist_ok=True)
        (od / "template.jinja").write_text(tok.get_chat_template(None, None))  # the template transformers picks
        for cname, (msgs, tools) in cases().items():
            kw = dict(tools=tools, add_generation_prompt=True)
            try:
                text = tok.apply_chat_template(msgs, tokenize=False, **kw)
                ids = tok.apply_chat_template(msgs, tokenize=True, return_dict=False, **kw)
            except Exception as e:  # the template refused this conversation
                err = f"{type(e).__name__}: {str(e).splitlines()[0][:120]}"
                (od / f"{cname}.err").write_text(err + "\n")
                print(f"{name:44s} {cname:6s} raises {err}")
                print("REF " + json.dumps({"model": name, "case": cname, "error": err}), file=sys.stderr)
                continue
            assert ids == tok.encode(text, add_special_tokens=False)
            from tokenizers import Tokenizer
            tids = Tokenizer.from_file(str(Path(m) / "tokenizer.json")).encode(text, add_special_tokens=False).ids
            if tids != ids:
                print(f"{name:44s} {cname:6s} DIVERGE transformers ids != tokenizer.json ids "
                      f"({len(ids)} vs {len(tids)}); golden = tokenizer.json's")
                (od / f"{cname}.transformers_ids.json").write_text(json.dumps(ids))
            ids = tids
            (od / f"{cname}.txt").write_text(text)
            (od / f"{cname}.ids.json").write_text(json.dumps(ids))
            # every variable the template sees, as transformers 5.18 passes them (render_jinja_template):
            # messages, tools, documents, add_generation_prompt, then the special tokens map (kwargs win)
            tvars = {"messages": msgs, "tools": tools, "documents": None, "add_generation_prompt": True,
                     **tok.special_tokens_map}
            (od / f"{cname}.in.json").write_text(json.dumps({"vars": tvars, "now": NOW}, ensure_ascii=False,
                                                            default=str))
            r = best_time(lambda: tok.apply_chat_template(msgs, tokenize=False, **kw), a.secs)
            e = best_time(lambda: tok.encode(text, add_special_tokens=False), a.secs)
            f = best_time(lambda: tok.apply_chat_template(msgs, tokenize=True, return_dict=False, **kw), a.secs)
            print(f"{name:44s} {cname:6s} {len(text):7d} {len(ids):6d} {r:10.1f} {e:10.1f} {f:10.1f}", flush=True)
            print("REF " + json.dumps({"model": name, "case": cname, "chars": len(text), "ids": len(ids),
                                       "render_us": round(r, 2), "encode_us": round(e, 2), "full_us": round(f, 2)}),
                  file=sys.stderr)


if __name__ == "__main__":
    main()
