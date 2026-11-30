import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from repetition_mediation_queue import digest
from repetition_rewind_campaign import append_rewind, baseline_jobs, stress_jobs


class RewindCampaignTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        self.panel = self.root / "panel.json"
        self.panel.write_text(json.dumps({"panels": {"math500": {"eval": [
            {"row": {"id": f"math500:{n}"}} for n in range(3)]}}}))
        self.raw = self.root / "dev.jsonl"
        self.raw.write_text('"fixture"\n')
        self.spec = {
            "data": "/data",
            "devices": ["gpu1", "gpu2"],
            "models": {"Qwen3.5-0.8B": {"path": "/model"}},
            "panels": [{"dataset": "math500", "label": "Qwen3.5-0.8B", "split": "eval",
                        "path": str(self.panel), "sha256": digest(self.panel), "max_cases": 3, "shard_size": 2,
                        "eta": 1200, "draws": [80, 82], "rewind": True, "consensus": True}],
            "canaries": [{"panel": str(self.panel), "panel_sha256": digest(self.panel), "raw": str(self.raw),
                          "raw_sha256": digest(self.raw), "label": "Qwen3.5-0.8B",
                          "source_draw": 0, "source_worker": "baseline"}],
            "rewind_eta": {"core": 1200, "depth": 1300, "phase": 1000},
        }

    def test_draw_width_and_dependencies(self):
        baselines, parents = baseline_jobs(self.root, self.source, self.spec)
        self.assertEqual(len(parents), 4)
        self.assertEqual([p["count"] for p in parents], [2, 1, 2, 1])
        self.assertEqual([p["draw"] for p in parents], [80, 80, 82, 82])
        rewind = append_rewind(self.root, self.source, self.spec, parents)
        names = {row["id"] for row in baselines + rewind}
        self.assertEqual(len(names), len(baselines) + len(rewind))
        for job in rewind:
            self.assertTrue(set(job["deps"]) <= names)
            if job["id"].startswith("R-core-B") and job["kind"] == "gpu":
                parent, canary = job["deps"]
                self.assertIn("{sha:" + parent + "}", job["argv"])
                self.assertTrue(canary.endswith("-core-score"))

    def test_duplicate_sources_fail_before_admission(self):
        self.spec["panels"] += self.spec["panels"]
        with self.assertRaisesRegex(ValueError, "Repeated source"):
            baseline_jobs(self.root, self.source, self.spec)

    def test_stress_summary_uses_both_checksum_dependencies(self):
        paired = {"max_cases": 2, "shard_size": 2, "eta": 360}
        for condition in ("periodic", "permuted"):
            path = self.root / f"{condition}.json"
            path.write_text(json.dumps({"stress": {"condition": condition, "minimum": 256,
                                                   "source_panel_sha256": "a" * 64},
                                        "panels": {"eval": [0, 1]}}))
            paired[condition] = {"path": str(path), "sha256": digest(path)}
        self.spec["stress"] = [paired]
        jobs = stress_jobs(self.root, self.source, self.spec)
        summary = jobs[-1]
        self.assertEqual(summary["kind"], "cpu")
        self.assertEqual(len(summary["deps"]), 2)
        for score in summary["deps"]:
            self.assertIn("{sha:" + score + "}", summary["argv"])
            evaluator = next(x for x in jobs if x["id"] == score.removesuffix("-score"))
            self.assertEqual(len(evaluator["deps"]), 2)
