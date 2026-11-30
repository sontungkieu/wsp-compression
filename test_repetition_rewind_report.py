"""Check that baseline and rewind score schemas coexist in one campaign."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from repetition_baseline import sha
from repetition_mediation_queue import save
from repetition_rewind_report import report


class RewindReportTests(unittest.TestCase):
    def test_mixed_campaign_keeps_baseline_and_rewind_separate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "jobs").mkdir()
            jobs = {}

            def score_fixture(name, lane, header, windows):
                path = root / "jobs" / f"{name}-score.json"
                raw_pin = "a" * 64
                save(path, {"header": header, "windows": windows, "raw_sha256": raw_pin})
                row = {"stage": "completed", "kind": "cpu", "lane": lane,
                       "output": str(path), "sha256": sha(path)}
                save(path.with_suffix(".receipt.json"), row)
                jobs[name + "-score"] = row
                jobs[name] = {"stage": "completed", "kind": "gpu", "lane": lane,
                              "sha256": raw_pin, "wall_seconds": 360}

            identity = {"dataset": "math500", "split": "eval"}
            score_fixture("base", "baseline-math500", identity | {
                "model_label": "base", "scheme": [["native", 80, 16384]],
            }, {"512": {"arms": {"native": {"n": 1, "answered": 0, "cost": 512}}}})
            rewind = dict.fromkeys(("checkpoint", "runtime", "sampling", "tokenizer_sha256", "panel_sha256"), "pinned")
            score_fixture("replay", "rewind-core", identity | rewind | {
                "profile": "core", "cap": 2048, "source_draw": 80, "canary": False,
                "draw_start": 0, "draws": 1,
            }, {"2048": {"cells": {"full_keep": {"item": [{"correct_eos": True}]}}}})
            status = {"jobs": jobs, "manifest_shas": {}, "state": "active", "host": "fixture",
                      "updated": 1, "access_deadline": 2, "deadline": 3}
            summary = report(root, status)
            self.assertEqual(summary["baseline"]["math500/base/eval/draw80/traincap16384/512/native"]["unanswered"], 1)
            self.assertEqual(summary["rewind"]["results"][0]["windows"]["2048"]["arms"]["full_keep"]["correct_eos"], 1)
            self.assertAlmostEqual(summary["lanes"]["baseline-math500"]["settled_gpu_hours"], 0.1)


if __name__ == "__main__":
    unittest.main()
