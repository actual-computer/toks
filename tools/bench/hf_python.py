"""Python list output, fresh stream and immediate replay. See hf_python.sh."""
import gc
import json
import sys
from pathlib import Path
from time import perf_counter_ns

import tokenizers as hf
import toks

from e2e_ref import chunks_of, digest


def run(path, files):
    if hf.__version__ != "1.0.0":
        raise ValueError(hf.__version__)
    hf.set_max_threads(1)
    data = b"".join(Path(f).read_bytes() for f in files)
    batch = Path(path).name.startswith("wp-")
    if batch:
        data = data[:65536]
        data = data[:data.rindex(b"\n") + 1]
    result = dict(hf=hf.__version__, toks=toks.__version__, threads=hf.get_max_threads(),
                  size=len(data), batch=batch, ns=[])
    gc.disable()
    expected = None
    for rep in range(4):
        times = {}
        for name in (("hf", "toks") if rep % 2 else ("toks", "hf")):
            # Decode independently: Python strings can cache the UTF-8 representation.
            texts = chunks_of(data, 128 if batch else 4096)
            if name == "hf":
                tok = hf.Tokenizer.from_file(path).compile()
                encode = tok.encode_batch if batch else tok.encode
            else:
                tok = toks.Tokenizer.from_file(path)
                encode = tok.encode_batch if batch else tok.encode
            times[name] = []
            for _ in range(2):
                start = perf_counter_ns()
                if batch:
                    ids = [e.ids for e in encode(texts)] if name == "hf" else encode(texts)
                elif name == "hf":
                    ids = [encode(s).ids for s in texts]
                else:
                    ids = [encode(s) for s in texts]
                times[name].append(perf_counter_ns() - start)
                if expected is None:
                    expected = ids
                elif ids != expected:
                    raise ValueError(f"id mismatch: {name}, round {rep}")
                del ids
            del encode, tok, texts
        result["ns"].append(times)
    result["ids"], result["sha256"] = digest(expected)
    result["texts"] = len(expected)
    print(json.dumps(result))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:])
