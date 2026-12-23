import unittest

from virobust.folded_bm25 import LexicalRetriever, METHODS, evaluate
from virobust.retrieval import BM25


class FoldedBM25Tests(unittest.TestCase):
    def test_symmetric_fold_and_baseline(self):
        docs = {"a": "Đường đẹp ở Cần Thơ", "b": "Hoa mai vàng"}
        pipeline = LexicalRetriever(docs)
        self.assertEqual(pipeline.rank("Duong dep", "bm25"), [])
        self.assertEqual(pipeline.rank("Duong dep", "folded_bm25"), ["a"])
        self.assertEqual(pipeline.rank("Duong dep", "folded_bm25"),
                         pipeline.rank("Đường đẹp", "folded_bm25"))
        self.assertEqual(pipeline.rank("Đường đẹp", "bm25"), BM25(docs).rank("Đường đẹp", 20))
        self.assertEqual(pipeline.rank("Duong dep", "lexical_rrf"), ["a"])

    def test_matched_metrics(self):
        rows = evaluate({"a": "Đường đẹp", "b": "Ao sen"}, {"q": ("Đường đẹp", {"a": 1})}, repeats=2)
        self.assertEqual(len(rows), len(METHODS)*4)
        lookup = {(row["variant"], row["method"]): row for row in rows}
        self.assertEqual(lookup["clean", "folded_bm25"]["ndcg_5"],
                         lookup["diacritics", "folded_bm25"]["ndcg_5"])
        self.assertEqual(lookup["diacritics", "folded_bm25"]["recall_20"], 1)
        self.assertEqual(lookup["diacritics", "bm25"]["recall_20"], 0)
