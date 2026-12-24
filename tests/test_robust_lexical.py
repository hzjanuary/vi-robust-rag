import hashlib
import json
import math
from pathlib import Path
import unittest

from virobust.robust_lexical import (
    METHODS, RobustRetriever, RepairBM25, SparseNgram, evaluate, passage_holdout
)
from virobust.noise import fold
from virobust.retrieval import BM25


class RobustLexicalTests(unittest.TestCase):
    def test_oov_repair_and_numbers(self):
        docs = {"a": "thành phố Hà Nội năm 2025", "b": "đường làng và hoa mai", "c": "mã ABC123"}
        pipeline = RobustRetriever(docs)
        self.assertEqual(pipeline.rank("đươnɡ", "folded_bm25"), [])
        self.assertEqual(pipeline.rank("dunog", "repair_bm25"), ["b"])
        self.assertEqual(pipeline.rank("du0ng", "repair_bm25"), ["b"])
        self.assertEqual(pipeline.repair.alternatives("2025"), ["2025"])
        self.assertEqual(pipeline.repair.alternatives("2026"), [])
        self.assertEqual(pipeline.repair.alternatives("abc123"), ["abc123"])
        self.assertEqual(pipeline.repair.alternatives("du0ng"), ["duong"])
        self.assertEqual(pipeline.rank("thành phố", "repair_bm25"),
                         pipeline.rank("thành phố", "folded_bm25"))

    def test_ambiguous_and_short_tokens(self):
        r = RepairBM25({"a": "bi ban hoa", "b": "bl ben"})
        self.assertEqual(r.alternatives("b1"), [])  # short OOV tokens are left alone
        self.assertEqual(r.alternatives("ban"), ["ban"])
        self.assertEqual(r.alternatives("a12345"), [])
        self.assertEqual(r.alternatives("htc123"), [])  # unrecognized digit is not remapped

    def test_sparse_no_unknown_matches(self):
        docs = {"a": "chim sẻ và bồ câu", "b": "cây mai vàng"}
        n = SparseNgram(docs)
        self.assertEqual(n.rank("zzzzzz", 20), [])
        self.assertEqual(n.rank("chanh", 20), ["a"])  # A shared boundary trigram is evidence, not exact matching.
        self.assertEqual(n.rank("chim sẻ", 20)[0], "a")
        self.assertEqual(n.rank("chim se", 20), n.rank("chim sẻ", 20))

    def test_positive_groups_and_duplicates(self):
        docs = {"a": "Alpha text", "b": "B", "c": "ALPHA   text", "d": "D", "e": "E", "f": "F"}
        queries = {"00": ("old", {"a": 1}), "01": ("related", {"c": 1, "b": 1}),
                   "02": ("chain", {"b": 1}), "03": ("OLD", {"d": 1}),
                   "04": ("clean", {"e": 1}), "05": ("clean sibling", {"e": 1}),
                   "06": ("new", {"f": 1, "a": 0})}
        selected, metadata = passage_holdout(docs, queries, count=2, prior_count=1)
        self.assertNotIn("00", selected)
        self.assertTrue(set(selected).isdisjoint({"01", "02", "03"}))
        self.assertEqual(len(set(selected) & {"04", "05"}), 1)
        self.assertIn("06", selected)
        self.assertEqual(metadata["eligible_positive_passage_groups"], 2)
        self.assertEqual(selected, passage_holdout(docs, queries, count=2, prior_count=1)[0])
        with self.assertRaises(ValueError):
            passage_holdout(docs, queries, count=3, prior_count=1)

    def test_checked_in_holdout_aggregate(self):
        root = Path(__file__).resolve().parents[1]
        result = json.loads((root / "results/viequad-passage-holdout-cpu/summary.json").read_text())
        p = result["provenance"]
        self.assertEqual(p["queries"], 80)
        self.assertEqual(p["documents"], 2490)
        self.assertEqual(p["split"]["prior_query_count"], 40)
        self.assertEqual(p["split"]["selected_query_count"], 80)
        self.assertEqual(p["prior_first40_query_fingerprint"],
                         "8302eab423b518cda4fe13dc95139cec82466ee71e54dcbecddcf349b2f75c9c")
        self.assertEqual(p["protocol_source_sha256"], hashlib.sha256(
            (root / "virobust/robust_lexical.py").read_bytes()).hexdigest())
        self.assertEqual(set(p["perturbed_queries"].values()), {0, 80})
        rows = result["rows"]
        self.assertEqual(len(rows), 24)
        self.assertEqual(len({(r["variant"], r["method"]) for r in rows}), 24)
        for r in rows:
            self.assertIn(r["method"], METHODS)
            self.assertTrue(0 <= r["ndcg_5"] <= 1 and 0 <= r["recall_20"] <= 1)
            self.assertTrue(math.isfinite(r["p95_ms"]) and 0 <= r["p50_ms"] <= r["p95_ms"])
            self.assertEqual(set(r), {"variant", "method", "ndcg_5", "recall_20", "p50_ms", "p95_ms"})

    def test_paired_metrics_repeatable(self):
        docs = {"a": "Đường phố Hà Nội", "b": "Ao sen và hoa"}
        rows, changes, build = evaluate(docs, {"q": ("Đường phố", {"a": 1})}, repeats=2)
        self.assertEqual(len(rows), len(METHODS) * 4)
        self.assertEqual(changes["clean"], 0)
        self.assertGreaterEqual(build, 0)
        self.assertTrue(all(0 <= row["ndcg_5"] <= 1 and 0 <= row["recall_20"] <= 1 for row in rows))
        f = {(r["variant"], r["method"]): r for r in rows}
        self.assertEqual(f["clean", "folded_bm25"]["ndcg_5"], f["diacritics", "folded_bm25"]["ndcg_5"])


if __name__ == "__main__":
    unittest.main()
