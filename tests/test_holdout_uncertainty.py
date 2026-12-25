import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from virobust.holdout_uncertainty import paired_interval, verify_scores


class UncertaintyTests(unittest.TestCase):
    def test_identical_pairs(self):
        result = paired_interval([0., 1., .5], [0., 1., .5], resamples=100)
        self.assertEqual(result, {"mean_delta": 0., "ci95_low": 0., "ci95_high": 0.,
                                  "improved": 0, "tied": 3, "worsened": 0})

    def test_constant_improvement_and_determinism(self):
        candidate = [.25, .75, .5]
        baseline = [0., .5, .25]
        result = paired_interval(candidate, baseline, resamples=100)
        self.assertEqual(result["mean_delta"], .25)
        self.assertEqual(result["ci95_low"], .25)
        self.assertEqual(result["ci95_high"], .25)
        self.assertEqual(result, paired_interval(candidate, baseline, resamples=100))

    def test_mixed_pairs_and_invalid_inputs(self):
        result = paired_interval([1., 0., .5], [0., 1., .5], resamples=100)
        self.assertEqual(result["mean_delta"], 0.)
        self.assertLess(result["ci95_low"], 0.)
        self.assertGreater(result["ci95_high"], 0.)
        self.assertEqual((result["improved"], result["tied"], result["worsened"]), (1, 1, 1))
        for candidate, baseline in [([0.], [0.]), ([0., 1.], [0.]), ([float("nan"), 1.], [0., 1.])]:
            with self.assertRaises(ValueError):
                paired_interval(candidate, baseline)

    def test_reference_quality_mismatch_refused(self):
        rows = [{"variant": "clean", "method": "bm25", "ndcg_5": .5, "recall_20": 1.}]
        values = {("clean", "bm25", "ndcg_5"): [.5, .5],
                  ("clean", "bm25", "recall_20"): [1., 1.]}
        verify_scores(values, rows)
        values["clean", "bm25", "ndcg_5"] = [0., 0.]
        with self.assertRaises(ValueError):
            verify_scores(values, rows)

    def test_cli_fixture_and_missing_external_provenance(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "report.json"
            command = [sys.executable, "-m", "virobust.holdout_uncertainty",
                       "--data", str(root / "data/smoke"), "--output", str(output)]
            bad = subprocess.run(command, cwd=root, capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertFalse(output.exists())
            subprocess.run(command + ["--synthetic"], cwd=root, check=True, capture_output=True)
            report = json.loads(output.read_text())
            self.assertEqual(report["provenance"]["mode"], "authored_fixture_demo")
            self.assertFalse(report["provenance"]["reference_quality_verified"])
            self.assertEqual(len(report["rows"]), 32)
            for row in report["rows"]:
                self.assertEqual(row["improved"] + row["tied"] + row["worsened"], 16)
                self.assertTrue(-1 <= row["ci95_low"] <= row["ci95_high"] <= 1)
                self.assertEqual(set(row), {"variant", "candidate", "baseline", "metric",
                                            "mean_delta", "ci95_low", "ci95_high",
                                            "improved", "tied", "worsened"})


if __name__ == "__main__":
    unittest.main()
