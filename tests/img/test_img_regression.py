"""Exercise the recheck gate without timing noise or private fixtures."""
import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/bench"))
import img_regression as bench


def case(name="images-v2", model=None, kind="decode", change=3):
    return dict(record="case", set=name, image="jpeg/testimgari.jpg", kind=kind, model=model,
                status="ok", change_percent=change, slower_rounds=1)


class RecheckTest(unittest.TestCase):
    def rerun(self, original, batches, *, exit_code=None, truncate=False, exceptions=0, count=None):
        args = SimpleNamespace(base="a", candidate="b", fixtures="images", sets="images-v2,jpeg-public-valid-v1",
                               format="jpeg", groups="upstream-valid", route="decode,stream", gate=2, rounds=9, confirm_rounds=24,
                               recheck=1, min_sample_us=200, stream_config="config", tokenize=True,
                               recheck_processes=len(batches))
        runs = iter(batches)

        def child(cmd, **kwargs):
            self.assertEqual(cmd[cmd.index("--groups") + 1], args.groups)
            rows = next(runs)
            slow = sum(r["status"] == "ok" and r["change_percent"] > 2 for r in rows)
            records = [dict(record="run"), *rows]
            if not truncate:
                records.append(dict(record="complete", cases=len(rows) if count is None else count,
                                    exceptions=exceptions, slower_than_gate=slow))
            Path(cmd[cmd.index("--out") + 1]).write_text("".join(json.dumps(r) + "\n" for r in records))
            code = int(bool(slow or exceptions)) if exit_code is None else exit_code
            return subprocess.CompletedProcess(cmd, code)

        with patch.object(subprocess, "run", child):
            slow = [r for r in original if bench.is_slow(r, args.gate)]
            return bench.recheck(slow, original, args, io.StringIO())

    def test_only_the_same_case_can_confirm_a_slowdown(self):
        rows = [case(), case("jpeg-public-valid-v1"), case(kind="stream"),
                case(model="clip", kind="f32"), case(model="vit", kind="f32"), case(model="vit", kind="bf16")]
        first = [dict(r, change_percent=0) if i in (0, 3) else r for i, r in enumerate(rows)]
        second = [dict(r, change_percent=0) if i in (1, 4) else r for i, r in enumerate(rows)]
        self.assertEqual(self.rerun(rows, [first, second]), [rows[2], rows[5]])

    def test_valid_pass_and_slow_exit(self):
        self.assertEqual(self.rerun([case()], [[case(change=0)]]), [])
        self.assertEqual(self.rerun([case()], [[case()]]), [case()])

    def test_another_model_can_be_slow_without_confirming_the_original(self):
        first = [case(model="clip", kind="f32"), case(model="vit", kind="f32", change=0)]
        repeat = [case(model="clip", kind="f32", change=0), case(model="vit", kind="f32")]
        self.assertEqual(self.rerun(first, [repeat, repeat]), [])

    def test_incomplete_or_failed_reruns_cannot_clear_a_case(self):
        for rows, options in [([case(change=0)], dict(truncate=True)), ([], {}), ([case(), case()], {}),
                              ([case()], dict(count=2)),
                              ([case("jpeg-public-valid-v1")], {}), ([dict(case(), status="refused")], {}),
                              ([dict(case(), status="output-mismatch")], dict(exceptions=1)),
                              ([case(change=0)], dict(exit_code=1)), ([case()], dict(exit_code=0)),
                              ([case()], dict(exit_code=-9))]:
            with self.subTest(rows=rows, options=options), self.assertRaises(ValueError):
                self.rerun([case()], [rows], **options)


if __name__ == "__main__":
    unittest.main()
