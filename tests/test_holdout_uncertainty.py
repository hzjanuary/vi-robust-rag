import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from virobust.holdout_uncertainty import (
    METRICS, REFERENCE, paired_interval, read_reference, verify_scores,
)
from virobust.noise import VARIANTS
from virobust.robust_lexical import METHODS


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

    @staticmethod
    def complete_reference():
        rows = [{"variant": variant, "method": method,
                 "ndcg_5": .5, "recall_20": 1.}
                for variant in VARIANTS for method in METHODS]
        values = {(row["variant"], row["method"], metric): [row[metric]] * 2
                  for row in rows for metric in METRICS}
        return values, rows

    def test_reference_quality_mismatch_refused(self):
        values, rows = self.complete_reference()
        verify_scores(values, rows, 2)
        values["clean", "bm25", "ndcg_5"] = [0., 0.]
        with self.assertRaises(ValueError):
            verify_scores(values, rows, 2)

    def test_incomplete_or_duplicate_reference_refused(self):
        values, rows = self.complete_reference()
        for malformed in ([], rows[:-1], rows[:-1] + rows[:1], rows + rows[:1]):
            with self.subTest(count=len(malformed)), self.assertRaises(ValueError):
                verify_scores(values, malformed, 2)

    def test_incomplete_replay_rejected(self):
        values, rows = self.complete_reference()
        key = ("clean", "bm25", "ndcg_5")
        for malformed in ([.5], [.5, .5, .5], [float("nan"), .5], [-1., 2.]):
            with self.subTest(sample=malformed), self.assertRaises(ValueError):
                verify_scores({**values, key: malformed}, rows, 2)
        del values[key]
        with self.assertRaises(ValueError):
            verify_scores(values, rows, 2)

    def test_actual_archive_digest_and_matrix(self):
        reference = read_reference()
        rows = reference["rows"]
        units = reference["provenance"]["queries"]
        self.assertEqual(len(rows), 24)
        self.assertEqual(units, 80)
        # Structural and self-consistency check only: these constant vectors
        # are not actual external per-query rankings or a new measured replay.
        values = {(row["variant"], row["method"], metric): [row[metric]] * units
                  for row in rows for metric in METRICS}
        verify_scores(values, rows, units)
        with tempfile.TemporaryDirectory() as tmp:
            changed = Path(tmp) / "summary.json"
            changed.write_bytes(REFERENCE.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "archive has changed"):
                read_reference(changed)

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
