"""python/tests/test_threads.py: one Tokenizer shared by many threads (toks.h: a context is read-only and
shared; the package gives every concurrent call its own scratch slot). Texts of 2 KiB or more run without
the GIL, so their core calls overlap; the results must equal the serial ones exactly."""
import pickle
import random
import threading

import pytest

import toks
from conftest import tok_path

THREADS = 8


def corpus():
    rng = random.Random(3)
    words = ["the", "quick", "brown", "fox", "\u00e9t\u00e9", "\u65e5\u672c\u8a9e", "\U0001F600", "<|endoftext|>",
             "1234567", "  ", "\n\n", "don't", "x" * 40]
    texts = []
    for n in (1, 5, 30, 300, 1500, 4000):                    # short (GIL held) and long (GIL released)
        for _ in range(6):
            texts.append(" ".join(rng.choice(words) for _ in range(n)))
    return texts


@pytest.mark.parametrize("name", ["gpt2", "llama3"])
def test_shared_tokenizer(name):
    t = toks.Tokenizer.from_file(tok_path(name))
    texts = corpus()
    want = {(x, m): t.encode(x, added_tokens=m) for x in texts for m in ("all", "none")}
    want_pieces = {x: t.pieces(x) for x in texts}
    want_dec = {x: t.decode(want[(x, "all")]) for x in texts}
    errors = []
    barrier = threading.Barrier(THREADS)

    def worker(k):
        rng = random.Random(k)
        try:
            barrier.wait()
            for _ in range(60):
                x = rng.choice(texts)
                m = rng.choice(("all", "none"))
                op = rng.randrange(5)
                if op == 0:
                    ok = t.encode(x, added_tokens=m) == want[(x, m)]
                elif op == 1:
                    batch = rng.sample(texts, 5)
                    ok = t.encode_batch(batch, added_tokens=m) == [want[(y, m)] for y in batch]
                elif op == 2:
                    ok = t.pieces(x) == want_pieces[x]
                elif op == 3:
                    ok = t.decode(want[(x, "all")]) == want_dec[x]
                else:
                    import array
                    out = array.array("I", bytes(4 * (len(want[(x, m)]) + 1)))
                    ok = t.encode_into(x, out, added_tokens=m) == len(want[(x, m)]) and \
                        out[:len(want[(x, m)])].tolist() == want[(x, m)]
                if not ok:
                    errors.append((k, op, x[:40]))
        except Exception as e:                               # noqa: BLE001 (reported below)
            errors.append((k, "exception", repr(e)))

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(THREADS)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors, errors[:5]


def test_load_unload_in_threads(gpt2_path):
    errors = []

    def worker():
        try:
            for _ in range(5):
                t = toks.Tokenizer.from_file(gpt2_path)
                if t.encode("Hello world " * 500)[:2] != [15496, 995]:
                    errors.append("ids")
                del t
        except Exception as e:                               # noqa: BLE001
            errors.append(repr(e))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors, errors[:3]


# ---- a call on several threads (num_threads): the same results as on one, whatever came before it ------------------

SPECIAL = {"gpt2": "<|endoftext|>", "llama3": "<|eot_id|>", "qwen38": "<|im_end|>", "gemma4": "<turn|>"}
WIDE = ["gpt2", "llama3", "qwen38", "gemma4", "wp-minilm-l6", "uni_bgem3"]


def words(rng, n, special):
    some = ["the", "quick", "brown", "fox", "\u00e9t\u00e9", "\u65e5\u672c\u8a9e", "\U0001F600", special, "1234567", "  ", "\n\n",
            "don't", "x" * 40, "e\u0301", "\n", ", ", "indentation_is_long_here"]
    return " ".join(rng.choice(some) for _ in range(n))


def pair(name):
    """one tokenizer that never uses a second thread, and one that may use eight"""
    path = tok_path(name)
    one, many = toks.Tokenizer.from_file(path), toks.Tokenizer.from_file(path)
    one.num_threads = 1
    return one, many


@pytest.mark.parametrize("name", WIDE)
def test_wide_equals_one_thread(name):
    one, many = pair(name)
    rng = random.Random(11)
    sp = SPECIAL.get(name, "[SEP]")
    long = words(rng, 60000, sp)                                 # ~300 KB
    for rep in range(3):                                         # new, then seen before
        for kw in ({}, {"add_special_tokens": False}, {"added_tokens": "none"}, {"added_tokens": "nonspecial"}):
            assert many.encode(long, **kw) == one.encode(long, **kw), (rep, kw)
        a, b = many.encode_ex(long), one.encode_ex(long)
        assert a.ids == b.ids and a.attention_mask == b.attention_mask and a.type_ids == b.type_ids
    import array
    n = one.encode_into(long, array.array("I"))
    out = array.array("I", bytes(4 * (n + 1)))
    assert many.encode_into(long, out) == n and out[:n].tolist() == one.encode(long)
    for n_docs, n_words in ((1, 9000), (40, 900), (700, 60), (5, 0), (3000, 3)):
        docs = [words(rng, rng.randrange(n_words + 1), sp) for _ in range(n_docs)] + [""]
        docs[0] = docs[-2].encode()                              # bytes and str in one batch, one text twice
        for _ in range(2):
            got, want = many.encode_batch(docs), one.encode_batch(docs)
            assert got == want
            assert [e.ids for e in many.encode_batch_ex(docs)] == [e.ids for e in one.encode_batch_ex(docs)]
    assert all(type(i) is int for ids in got for i in ids)


@pytest.mark.parametrize("name", ["llama3", "qwen38", "gemma4"])
def test_wide_conversation(name):
    """a prompt that grows by a turn: every call holds all of the earlier ones (the memo's case)"""
    one, many = pair(name)
    rng = random.Random(5)
    text = ""
    for turn in range(60):
        text += words(rng, rng.choice((20, 200, 2500)), SPECIAL[name]) + SPECIAL[name] + "\n"
        assert many.encode(text) == one.encode(text), turn
        if turn % 7 == 0:
            assert many.encode_batch([text, text[: len(text) // 2]] * 3) == one.encode_batch([text, text[: len(text) // 2]] * 3)


def test_wide_callers():
    """threads of the program's own on one tokenizer: one call at a time has the pool, the others encode alone"""
    one, many = pair("llama3")
    rng = random.Random(2)
    docs = [words(rng, 3000, "<|eot_id|>") for _ in range(24)]
    want = [one.encode(d) for d in docs]
    bad = []

    def work(k):
        r = random.Random(k)
        for _ in range(12):
            i = r.sample(range(len(docs)), 6)
            if many.encode_batch([docs[j] for j in i]) != [want[j] for j in i] or many.encode(docs[i[0]]) != want[i[0]]:
                bad.append(k)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not bad


def test_no_texts(gpt2_path):
    """an empty batch, on a tokenizer that has encoded nothing yet and on one that has"""
    for n in (None, 1):
        for call in ("encode_batch", "encode_batch_ex"):
            t = toks.Tokenizer.from_file(gpt2_path)
            t.num_threads = n
            assert getattr(t, call)([]) == []
            assert t.encode("Hello world") == [15496, 995]
            assert getattr(t, call)([]) == [] and getattr(t, call)(()) == []
            assert t.encode_batch([""]) == [[]]


@pytest.mark.parametrize("pad_id", [0, 50256, 50257, 100_000_000, 2**32 - 1])
def test_pad_id_beyond_the_vocabulary(gpt2_path, pad_id):
    """a file's pad id can be any number; its ints are ordinary ones, which the lists own"""
    import json
    with open(gpt2_path, encoding="utf-8") as f:
        j = json.load(f)
    j["padding"] = {"strategy": "BatchLongest", "direction": "Right", "pad_to_multiple_of": None, "pad_id": pad_id,
                    "pad_type_id": 0, "pad_token": "[PAD]"}
    t = toks.Tokenizer.from_str(json.dumps(j))
    for docs in (["hi", "hello world and more"], ["hi"] * 30 + ["Hello world, how are you today? " * 3000]):
        got = t.encode_batch(docs)
        n = max(map(len, got))
        for d, ids in zip(docs, got):
            alone = t.encode(d)
            assert ids == alone + [pad_id] * (n - len(alone))
        assert [e.ids for e in t.encode_batch_ex(docs)] == got
        del got


def os_threads():
    """this process's threads as the system counts them, or None where nothing says"""
    import os
    import subprocess
    if os.path.isdir("/proc/self/task"):
        return len(os.listdir("/proc/self/task"))
    r = subprocess.run(["ps", "-M", "-p", str(os.getpid())], capture_output=True, text=True, check=False)
    return r.stdout.count("\n") - 1 if r.returncode == 0 and "PID" in r.stdout else None


def test_num_threads_set_during_a_call(gpt2_path):
    """num_threads = 1 while a call is on the worker threads: they end with that call"""
    before = os_threads()
    if before is None:
        pytest.skip("no way to count threads here")
    big = "Hello world, how are you today? 12 " * 60000
    for wait in (0.0, 0.001, 0.004, 0.02):
        t = toks.Tokenizer.from_file(gpt2_path)
        t.encode(big)
        th = threading.Thread(target=lambda: t.encode_batch([big] * 4))
        th.start()
        threading.Event().wait(wait)
        t.num_threads = 1
        th.join()
        assert t.encode_batch([big] * 2)[0] == t.encode(big)
        assert os_threads() <= before, wait
        del t


def test_pickle_without_num_threads(gpt2_path):
    """what a tokenizer pickles to is what 0.4.2 reads, unless num_threads was set"""
    t = toks.Tokenizer.from_file(gpt2_path)
    assert len(t.__reduce__()[1]) == 5
    t.num_threads = 3
    assert t.__reduce__()[1][5:] == (3,) and pickle.loads(pickle.dumps(t)).num_threads == 3
    t.num_threads = None
    assert len(t.__reduce__()[1]) == 5 and pickle.loads(pickle.dumps(t)).num_threads == 8


def test_num_threads(gpt2_path):
    t = toks.Tokenizer.from_file(gpt2_path)
    assert t.num_threads == 8
    big = "Hello world, how are you today? " * 40000
    want = t.encode(big)
    for n in (1, 2, 3, 64, None, 8):
        t.num_threads = n
        assert t.num_threads == (n or 8)
        assert t.encode(big) == want and t.encode_batch([big[:70000]] * 5) == [t.encode(big[:70000])] * 5
    for bad in (0, -1, 1025):
        with pytest.raises(ValueError):
            t.num_threads = bad
    for bad in ("4", 1.5):
        with pytest.raises(TypeError):
            t.num_threads = bad
    with pytest.raises(AttributeError):
        del t.num_threads
    t.num_threads = 3
    assert pickle.loads(pickle.dumps(t)).num_threads == 3
    t.num_threads = None
    assert pickle.loads(pickle.dumps(t)).num_threads == 8


def test_lists_are_ordinary(gpt2_path):
    """the lists a batch returns, used as any list is: grown, cut, sorted, copied, freed in any order"""
    import gc
    t = toks.Tokenizer.from_file(gpt2_path)
    docs = ["Hello world %d, and some more words to fill the line " % i * 40 for i in range(300)]
    want = [t.encode(d) for d in docs]
    for _ in range(3):
        got = t.encode_batch(docs)
        assert got == want
        got[0].append("x"), got[1].extend(range(1000)), got[2].sort(), got[3].insert(0, None)
        del got[4][10:], got[5]
        got[6] = got[7] * 3
        got[8].clear()
        gc.collect()
        assert got[0][:-1] == want[0] and got[1][: len(want[1])] == want[1] and got[2] == sorted(want[2])
        random.Random(1).shuffle(got)
        while got:
            got.pop()
    assert t.encode_batch([]) == [] and t.encode_batch([""] * 5) == [[]] * 5


def run(code, **env):
    import os
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-X", "faulthandler", "-c", code], env={**os.environ, **env}, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    return r.stdout


def test_debug_allocator(gpt2_path):
    """python's own checks on every block a list hands back to it"""
    run(f"""
import toks
t = toks.Tokenizer.from_file({gpt2_path!r}); docs = ["Hello world, some words " * k for k in range(400)]
a = t.encode_batch(docs); b = t.encode_batch(docs); assert a == b
for x in a: x.append(1)
del a; assert b == t.encode_batch(docs); t.num_threads = 2; assert b == t.encode_batch(docs); del t; assert sum(map(len, b)) > 100
""", PYTHONMALLOC="debug")


@pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="no fork here")
def test_fork(gpt2_path):
    """a forked child has the tokenizer but none of its threads: it encodes on its own, and may make a pool of its own"""
    out = run(f"""
import os, sys, warnings
warnings.simplefilter("ignore")
import toks
t = toks.Tokenizer.from_file({gpt2_path!r}); docs = ["Hello world, some words " * (k % 90) for k in range(900)]
want = t.encode_batch(docs); assert t.encode_batch(docs) == want                       # the parent has a pool now
kids = []
for k in range(4):
    pid = os.fork()
    if pid == 0:
        ok = t.num_threads == 1 and t.encode_batch(docs) == want and t.encode(docs[89] * 60) is not None
        t.num_threads = 4
        ok = ok and t.num_threads == 4 and t.encode_batch(docs) == want and t.encode_batch(docs) == want
        u = t; del t, u
        os._exit(0 if ok else 3)
    kids.append(pid)
assert t.num_threads == 8 and t.encode_batch(docs) == want
print([os.waitstatus_to_exitcode(os.waitpid(p, 0)[1]) for p in kids])
""")
    assert out.strip() == "[0, 0, 0, 0]"


def test_interrupt(gpt2_path):
    """ctrl-c reaches python's sleep although the tokenizer's threads idle beside it"""
    if not hasattr(__import__("signal"), "setitimer"):
        pytest.skip("no setitimer here")
    out = run(f"""
import signal, time, toks
t = toks.Tokenizer.from_file({gpt2_path!r}); t.encode_batch(["Hello world, some words " * 60] * 900); t.encode_batch(["a b c " * 500] * 90)
def ring(*_): raise KeyboardInterrupt
signal.signal(signal.SIGALRM, ring); signal.setitimer(signal.ITIMER_REAL, 0.2); a = time.monotonic()
try: time.sleep(20)
except KeyboardInterrupt: print("ok" if time.monotonic() - a < 5 else "late")
""")
    assert out.strip() == "ok"
