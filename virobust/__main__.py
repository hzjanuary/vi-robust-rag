"""Command-line entry point and reproducible result provenance."""

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import statistics
from pathlib import Path
from time import perf_counter_ns

from .metrics import quantile, score
from .noise import VARIANTS, perturb
from .retrieval import METHODS, Retriever

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(folder):
    docs_path, queries_path = folder / "documents.jsonl", folder / "queries.jsonl"
    docs = {}
    for line in docs_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key, body = row["id"], row["text"]
        if not isinstance(key, str) or not key or key in docs or not body.strip():
            raise ValueError("document IDs must be unique and text must not be empty")
        docs[key] = body
    queries = {}
    for line in queries_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key, text, labels = row["id"], row["text"], row["qrels"]
        if (not isinstance(key, str) or not key or key in queries or not text.strip()
                or any(type(g) is not int or not 0 <= g <= 5 or d not in docs for d, g in labels.items())
                or not any(labels.values())):
            raise ValueError("invalid query, missing document, or no positive judgment")
        queries[key] = text, labels
    if not docs or not queries:
        raise ValueError("empty dataset")
    return docs, queries, {name.name: digest(name) for name in (docs_path, queries_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "smoke")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "latest")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--depth", type=int, default=20)
    parser.add_argument("--seed", type=int, default=431)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--e5-model", type=Path, help="Local multilingual-e5-small model snapshot")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if not 1 <= args.k <= args.depth <= 500 or not 1 <= args.repeats <= 30:
        parser.error("require 1 <= k <= depth <= 500 and 1 <= repeats <= 30")
    if args.device != "cpu" and not args.e5_model:
        parser.error("the default n-gram dense model runs on CPU only")
    docs, queries, fingerprints = load(args.data)
    start = perf_counter_ns()
    factory, model = None, {"name": "signed_char_ngram_tfidf", "dimensions": 256}
    if args.e5_model:
        from .e5 import build, provenance
        model = provenance(args.e5_model, args.device)
        factory = lambda docs: build(docs, args.e5_model, args.device)
    pipeline = Retriever(docs, args.depth, dense=factory)
    build_ms = (perf_counter_ns() - start) / 1e6
    cases, changes = [], {variant: 0 for variant in VARIANTS}
    for qid, (clean, judged) in sorted(queries.items()):
        for variant in VARIANTS:
            query = perturb(clean, variant, args.seed, qid)
            if query != clean:
                changes[variant] += 1
            for method in METHODS:
                cases.append((qid, variant, method, query, judged))
    for method in METHODS:
        pipeline.rank(cases[0][3], method, args.k)
    metrics, times, rankings = {}, {}, {}
    for repeat in range(args.repeats):
        order = cases.copy()
        random.Random(args.seed + repeat).shuffle(order)
        for qid, variant, method, query, judged in order:
            start = perf_counter_ns()
            result = pipeline.rank(query, method, args.k)
            elapsed = (perf_counter_ns() - start) / 1e6
            key = (qid, variant, method)
            times.setdefault(key, []).append(elapsed)
            if repeat > 0 and result != rankings[key]:
                raise ValueError("non-repeatable ranking")
            rankings[key] = result
            metrics[key] = score(result, judged, args.k)
    rows = []
    for variant in VARIANTS:
        for method in METHODS:
            keys = [key for key in metrics if key[1:] == (variant, method)]
            m = {name: statistics.mean(metrics[key][name] for key in keys)
                 for name in ("recall", "mrr", "ndcg")}
            sample = [value for key in keys for value in times[key]]
            rows.append({"variant": variant, "method": method, **m,
                         "p50_ms": quantile(sample, .50), "p95_ms": quantile(sample, .95)})
    provenance = {
        "data_fingerprints": fingerprints, "document_count": len(docs), "query_count": len(queries),
        "perturbed_queries": changes, "seed": args.seed, "k": args.k,
        "candidate_depth": args.depth, "repeats": args.repeats, "dense_backend": model,
        "python": platform.python_version(), "platform": platform.platform(),
        "logical_cpu_count": os.cpu_count(), "index_build_ms": build_ms,
        "latency_scope": "warm per-query end-to-end retrieval, including query encoding; excluding index setup and metrics",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps({"provenance": provenance, "rows": rows}, indent=2) + "\n")
    with (args.output / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    with (args.output / "per_query.jsonl").open("w") as file:
        for key in sorted(metrics):
            qid, variant, method = key
            file.write(json.dumps({"query_id": qid, "variant": variant, "method": method,
                                  **metrics[key], "ranked_ids": rankings[key], "latency_ms": times[key]}) + "\n")
    print(f"Evaluated {len(queries)} queries against {len(docs)} passages; {len(rows)} result rows.")
    print(f"Reports: {args.output}")


if __name__ == "__main__":
    main()
