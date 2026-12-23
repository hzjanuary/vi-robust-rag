"""Matched lexical retrieval ablation; no model training or qrel-based tuning."""
import argparse
import json
import os
import platform
import random
import statistics
from pathlib import Path
from time import perf_counter_ns

from .__main__ import load
from .metrics import quantile, score
from .noise import VARIANTS, fold, perturb
from .retrieval import BM25, fuse

METHODS = ("bm25", "folded_bm25", "lexical_rrf")


class LexicalRetriever:
    def __init__(self, docs):
        self.original = BM25(docs)
        self.folded = BM25({doc: fold(text) for doc, text in docs.items()})

    def rank(self, query, method, depth=20):
        if method == "bm25":
            return self.original.rank(query, depth)
        if method == "folded_bm25":
            return self.folded.rank(fold(query), depth)
        if method == "lexical_rrf":
            return fuse(self.original.rank(query, depth),
                        self.folded.rank(fold(query), depth), limit=depth, constant=60)
        raise ValueError("Unknown lexical method")


def evaluate(docs, queries, repeats=5, seed=431):
    pipeline = LexicalRetriever(docs)
    cases = [(qid, variant, method, perturb(query, variant, seed, qid), labels)
             for qid, (query, labels) in sorted(queries.items())
             for variant in VARIANTS for method in METHODS]
    for method in METHODS:
        pipeline.rank(cases[0][3], method)
    rankings, times, qualities = {}, {}, {}
    for repeat in range(repeats):
        order = cases.copy()
        random.Random(seed + repeat).shuffle(order)
        for qid, variant, method, query, labels in order:
            key = (qid, variant, method)
            start = perf_counter_ns()
            rank = pipeline.rank(query, method)
            elapsed = (perf_counter_ns() - start) / 1e6
            if key in rankings and rankings[key] != rank:
                raise ValueError("Non-repeatable ranking")
            rankings[key] = rank
            times.setdefault(key, []).append(elapsed)
            qualities[key] = (score(rank, labels, 5)["ndcg"], score(rank, labels, 20)["recall"])
    rows = []
    for variant in VARIANTS:
        for method in METHODS:
            keys = [key for key in qualities if key[1:] == (variant, method)]
            rows.append(dict(variant=variant, method=method,
                             ndcg_5=statistics.mean(qualities[key][0] for key in keys),
                             recall_20=statistics.mean(qualities[key][1] for key in keys),
                             p95_ms=quantile([t for key in keys for t in times[key]], .95)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=431)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 30:
        parser.error("require 1 <= repeats <= 30")
    docs, queries, fingerprints = load(args.data)
    rows = evaluate(docs, queries, args.repeats, args.seed)
    provenance = dict(data_fingerprints=fingerprints, documents=len(docs), queries=len(queries),
                      seed=args.seed, depth=20, rrf_constant=60, repeats=args.repeats,
                      python=platform.python_version(), platform=platform.platform(),
                      logical_cpu_count=os.cpu_count(),
                      latency_scope="warm retrieval at depth 20; excludes index creation and metrics")
    source = args.data / "source.json"
    if source.is_file():
        provenance["source"] = json.loads(source.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(provenance=provenance, rows=rows), indent=2)+"\n")
    print(json.dumps(dict(provenance=provenance, rows=rows), indent=2))


if __name__ == "__main__":
    main()
