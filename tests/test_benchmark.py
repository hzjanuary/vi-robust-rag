import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from virobust.metrics import score, quantile
from virobust.noise import VARIANTS, fold, perturb
from virobust.retrieval import BM25, DenseNgram, Retriever, METHODS, fuse
from virobust.viquad import convert
from virobust.mteb_viequad import convert as convert_mteb

ROOT = Path(__file__).resolve().parents[1]


class NoiseTests(unittest.TestCase):
    def test_fold_keeps_spaces_and_handles_stroke(self):
        self.assertEqual(fold("Đường đẹp ở Cần Thơ"), "Duong dep o Can Tho")

    def test_variants_repeatable_and_change_forms(self):
        text = "Đường đi đến trường"
        result = {v: perturb(text, v, 7, "q") for v in VARIANTS}
        self.assertEqual(len(set(result.values())), 4)
        self.assertEqual(result, {v: perturb(text, v, 7, "q") for v in VARIANTS})
        self.assertEqual(result["clean"], text)
        self.assertEqual(perturb("123", "typo", 7, "q"), "123")
        with self.assertRaises(ValueError):
            perturb(text, "unsupported", 7, "q")


class MetricTests(unittest.TestCase):
    def test_graded_rank_and_deduplication(self):
        result = score(["wrong", "part", "part", "best"], {"part": 1, "best": 2}, 3)
        self.assertAlmostEqual(result["recall"], 1)
        self.assertAlmostEqual(result["mrr"], .5)
        ratio = ((1 / math.log2(3)) + (3 / math.log2(4))) / (3 + 1 / math.log2(3))
        self.assertAlmostEqual(result["ndcg"], ratio)
        self.assertEqual(score([], {"best": 2}, 3)["ndcg"], 0)
        self.assertEqual(quantile([2, 1, 3], .5), 2)
        with self.assertRaises(ValueError):
            score(["one"], {"one": 0}, 3)


class RetrievalTests(unittest.TestCase):
    docs = {"docs": "Lớp múa mượn trống ngày thứ tư.", "lake": "Ao sen có cá nhỏ."}

    def test_baselines_and_replay(self):
        query = "trống"
        self.assertEqual(BM25(self.docs).rank(query, 1), ["docs"])
        self.assertEqual(DenseNgram(self.docs).rank("trong", 1), ["docs"])
        self.assertEqual(fuse(["b", "a"], ["a", "c"], limit=1), ["a"])
        pipeline = Retriever(self.docs, 2)
        for method in METHODS:
            self.assertEqual(pipeline.rank(query, method, 1), pipeline.rank(query, method, 1))
            self.assertEqual(pipeline.rank(query, method, 1), ["docs"])


class DataTests(unittest.TestCase):
    def test_optional_conversion_dedups_and_keeps_unanswerable_context(self):
        data = [
          {"id":"q1", "context":"A", "title":"A", "question":"Q1", "answers":{"text":["A"]}, "is_impossible":False},
          {"id":"q2", "context":"A", "title":"A", "question":"Q2", "answers":{"text":["A"]}, "is_impossible":False},
          {"id":"q3", "context":"B", "title":"B", "question":"Q3", "answers":{"text":[]}, "is_impossible":True},
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            self.assertEqual(convert(data, output, 1), (2, 1))
            q = json.loads((output / "queries.jsonl").read_text())
            docs = [json.loads(x) for x in (output / "documents.jsonl").read_text().splitlines()]
            self.assertIn(next(iter(q["qrels"])), {d["id"] for d in docs})

    def test_native_qrels_are_not_inferred_from_answer_strings(self):
        corpus = [{"id":"a","title":"Title","text":"A"}, {"id":"b","title":"","text":"B"}]
        queries = [{"id":"q","text":"A query"}, {"id":"u","text":"Unjudged"}]
        qrels = [{"query-id":"q","corpus-id":"b","score":2}]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            self.assertEqual(convert_mteb(corpus, queries, qrels, output), (2,1,1))
            self.assertEqual(json.loads((output / "queries.jsonl").read_text())["qrels"], {"b":2})
            with self.assertRaises(ValueError):
                convert_mteb(corpus, queries, [dict(qrels[0], **{"corpus-id":"missing"})], output)

    def test_cli_emits_machine_readable_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for path, row in (
              ("documents", {"id":"d", "text":"Bể chứa nước mưa đẹp"}),
              ("queries", {"id":"q", "text":"bể mưa", "qrels":{"d":2}}),
            ):
                (output / f"{path}.jsonl").write_text(json.dumps(row) + "\n")
            subprocess.run([sys.executable, "-m", "virobust", "--data", directory,
                            "--output", directory, "--repeats", "1"], cwd=ROOT, check=True)
            data = json.loads((output / "summary.json").read_text())
            self.assertEqual(len(data["rows"]), 16)
            self.assertEqual(data["provenance"]["query_count"], 1)
            self.assertTrue((output / "per_query.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
