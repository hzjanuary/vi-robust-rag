"""Held-out passage-group experiment for training-free Vietnamese query repair."""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
import os
import platform
from pathlib import Path
import random
import statistics
from time import perf_counter_ns

from .__main__ import load
from .metrics import quantile, score
from .noise import VARIANTS, fold, perturb
from .retrieval import BM25, fuse, ordered, words

METHODS = ("bm25", "folded_bm25", "lexical_rrf", "repair_bm25", "sparse_ngram", "repair_rrf")
DEPTH = 20
PRIOR_COUNT = 40
HOLDOUT_COUNT = 80
SEED = 431
REPAIR_WEIGHT = 0.65
OCR_REVERSE = {"0": "o", "1": "il", "5": "s", "6": "b", "8": "b"}


def stable_key(value, seed):
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def passage_holdout(docs, queries, count=HOLDOUT_COUNT, seed=SEED, prior_count=PRIOR_COUNT):
    """Select one query per connected positive-passage group, disjoint from prior pilot.

    Exact duplicate passages after whitespace and case normalization are grouped.
    Groups sharing any positive passage connect transitively. Ranking still uses the
    full corpus; only the evaluated query groups change.
    """
    if count < 1 or prior_count < 0:
        raise ValueError("invalid holdout size")
    ids = sorted(queries)
    prior = set(ids[:prior_count])
    parent = {qid: qid for qid in ids}

    def find(qid):
        while parent[qid] != qid:
            parent[qid] = parent[parent[qid]]
            qid = parent[qid]
        return qid

    owners = {}
    question_owners = {}
    for qid in ids:
        # Group identical folded question text as another conservative leakage guard.
        question = " ".join(fold(queries[qid][0]).casefold().split())
        parent[find(qid)] = find(question_owners.setdefault(question, qid))
        for doc, grade in sorted(queries[qid][1].items()):
            if not grade:
                continue
            digest = hashlib.sha256(" ".join(docs[doc].casefold().split()).encode()).hexdigest()
            owner = owners.setdefault(digest, qid)
            parent[find(qid)] = find(owner)

    groups = defaultdict(list)
    for qid in ids:
        groups[find(qid)].append(qid)
    excluded = {find(qid) for qid in prior}
    eligible = [min(group, key=lambda q: (stable_key(q, seed), q))
                for key, group in groups.items() if key not in excluded]
    selected = sorted(eligible, key=lambda q: (stable_key(q, seed), q))[:count]
    if len(selected) != count:
        raise ValueError(f"need {count} disjoint passage groups, found {len(selected)}")
    return {qid: queries[qid] for qid in selected}, {
        "prior_query_count": len(prior),
        "prior_positive_passage_groups": len(excluded),
        "eligible_positive_passage_groups": len(eligible),
        "selected_query_count": len(selected),
        "selected_id_sha256": hashlib.sha256("\n".join(sorted(selected)).encode()).hexdigest(),
        "split_seed": seed,
        "split_algorithm": "connected positive passages and identical folded questions, duplicate passage text; one hash-selected query per group",
    }


class RepairBM25(BM25):
    """Conservative in-corpus lexical expansion. No labels, training or query-variant flag."""

    def alternatives(self, term):
        if term in self.postings:
            return [term]
        if len(term) < 3:
            return []
        choices = set()
        if term.isalpha():
            # One adjacent transposition. Do not alter known in-vocabulary terms.
            choices.update(term[:i] + term[i + 1] + term[i] + term[i + 2:]
                           for i in range(len(term) - 1) if term[i] != term[i + 1])
        elif any(c.isalpha() for c in term):
            # Reverse a small set of familiar OCR confusions only in mixed tokens.
            # Real numbers, dates, and existing alphanumeric identifiers stay intact.
            digits = [c for c in term if c.isdigit()]
            if len(digits) <= 3 and all(c in OCR_REVERSE for c in digits):
                choices.update("".join(chars) for chars in itertools.product(
                    *(OCR_REVERSE.get(c, c) for c in term)))
        return sorted(choice for choice in choices if choice in self.postings)

    def rank(self, text, limit):
        n = len(self.length)
        scores = defaultdict(float)
        for term in sorted(set(words(fold(text)))):
            candidates = self.alternatives(term)
            if not candidates:
                continue
            # Average evidence from alternative vocabulary terms to avoid boosting ambiguity.
            weight = 1.0 if term in self.postings else REPAIR_WEIGHT / len(candidates)
            for candidate in candidates:
                postings = self.postings[candidate]
                idf = math.log(1 + (n - len(postings) + .5) / (len(postings) + .5))
                for doc, tf in postings:
                    base = 1.2 * (.25 + .75 * self.length[doc] / self.avg)
                    scores[doc] += weight * idf * tf * 2.2 / (tf + base)
        return ordered(scores, limit)


def token_grams(text):
    counts = Counter()
    for word in words(fold(text)):
        token = "^" + word + "$"
        counts.update(token[i:i + n] for n in (3, 4) for i in range(len(token) - n + 1))
    return counts


class SparseNgram:
    """Exact sparse term-frequency/inverse-document-frequency character cosine."""
    def __init__(self, docs):
        features = {doc: token_grams(text) for doc, text in docs.items()}
        df = Counter(gram for counts in features.values() for gram in counts)
        self.idf = {gram: math.log((len(docs) + 1) / (count + 1)) + 1 for gram, count in df.items()}
        self.postings = defaultdict(list)
        for doc in sorted(features):
            vector = self.vector(features[doc])
            for gram, weight in vector.items():
                self.postings[gram].append((doc, weight))

    def vector(self, counts):
        weights = {gram: (1 + math.log(count)) * self.idf[gram]
                   for gram, count in sorted(counts.items()) if gram in self.idf}
        norm = math.sqrt(sum(weight * weight for weight in weights.values())) or 1
        return {gram: weight / norm for gram, weight in weights.items()}

    def rank(self, text, limit):
        scores = defaultdict(float)
        for gram, weight in self.vector(token_grams(text)).items():
            for doc, dweight in self.postings[gram]:
                scores[doc] += weight * dweight
        return ordered(scores, limit)


class RobustRetriever:
    def __init__(self, docs):
        self.original = BM25(docs)
        folded = {doc: fold(text) for doc, text in docs.items()}
        self.repair = RepairBM25(folded)
        self.folded = BM25(folded)
        self.sparse = SparseNgram(docs)

    def rank(self, text, method, depth=DEPTH):
        if method == "bm25":
            return self.original.rank(text, depth)
        if method == "folded_bm25":
            return self.folded.rank(fold(text), depth)
        if method == "lexical_rrf":
            return fuse(self.original.rank(text, depth), self.folded.rank(fold(text), depth), limit=depth)
        if method == "repair_bm25":
            return self.repair.rank(text, depth)
        if method == "sparse_ngram":
            return self.sparse.rank(text, depth)
        if method == "repair_rrf":
            return fuse(self.repair.rank(text, depth), self.sparse.rank(text, depth), limit=depth)
        raise ValueError("unknown method")


def evaluate(docs, queries, repeats=3, seed=SEED):
    start = perf_counter_ns()
    retriever = RobustRetriever(docs)
    build_ms = (perf_counter_ns() - start) / 1e6
    cases = [(qid, variant, method, perturb(text, variant, seed, qid), labels)
             for qid, (text, labels) in sorted(queries.items())
             for variant in VARIANTS for method in METHODS]
    for method in METHODS:
        retriever.rank(cases[0][3], method)
    rankings, times, metrics = {}, defaultdict(list), {}
    for repeat in range(repeats):
        order = cases.copy()
        random.Random(seed + repeat).shuffle(order)
        for qid, variant, method, text, labels in order:
            key = qid, variant, method
            start = perf_counter_ns()
            ranked = retriever.rank(text, method)
            times[key].append((perf_counter_ns() - start) / 1e6)
            if repeat and ranked != rankings[key]:
                raise ValueError("non-repeatable ranking")
            rankings[key] = ranked
            metrics[key] = (score(ranked, labels, 5)["ndcg"], score(ranked, labels, DEPTH)["recall"])
    rows = []
    for variant in VARIANTS:
        for method in METHODS:
            keys = [key for key in metrics if key[1:] == (variant, method)]
            sample = [t for key in keys for t in times[key]]
            rows.append({"variant": variant, "method": method,
                         "ndcg_5": statistics.mean(metrics[key][0] for key in keys),
                         "recall_20": statistics.mean(metrics[key][1] for key in keys),
                         "p50_ms": quantile(sample, .50), "p95_ms": quantile(sample, .95)})
    changes = {variant: sum(perturb(text, variant, seed, qid) != text
                            for qid, (text, _) in queries.items()) for variant in VARIANTS}
    return rows, changes, build_ms


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--synthetic", action="store_true", help="Evaluate all supplied authored fixture queries; no external split claim.")
    args = p.parse_args()
    if not 1 <= args.repeats <= 30:
        p.error("require 1 <= repeats <= 30")
    docs, all_queries, fingerprints = load(args.data)
    split = {"split_algorithm": "all authored fixture queries; synthetic diagnostic only"}
    if args.synthetic:
        queries = all_queries
    else:
        source_path = args.data / "source.json"
        if not source_path.exists():
            p.error("external evaluation requires pinned full corpus conversion and source.json")
        source = json.loads(source_path.read_text())
        if (source.get("dataset") != "mteb/VieQuADRetrieval" or
                source.get("expected_revision") != "1700b6dc1c2d9415fcb6f0350b9493db825e2337" or
                source.get("documents") != len(docs) or source.get("queries") != len(all_queries) or
                len(docs) != 2490 or len(all_queries) != 2048 or
                fingerprints != {
                    "documents.jsonl": "17c694375a6e939fa49e08ab588563657eb73ef39768809b5703607afa938c54",
                    "queries.jsonl": "db3e6ff8694f0a20e11d0b1e6cd30096b08bd210440b5306c8c6ed4e901f1fb6"} or
                source.get("input_sha256") != {
                    "corpus": "2b26c40f27871d97f78909f1828746abbedde1db1b93edd22b2bc32f3d59848a",
                    "queries": "52ca4bfb6430921bd80f3792f9c446b4daa3f8e34612be3de6644f987126acf4",
                    "qrels": "577151f1bb63872bc5ccedb35da30d1fdc6f078745e0cd8a2648bd23f70478b6"}):
            p.error("expected full pinned VieQuAD validation conversion")
        queries, split = passage_holdout(docs, all_queries)
        split["source"] = source
    rows, changes, build_ms = evaluate(docs, queries, args.repeats)
    cpu = next((line.split(":", 1)[1].strip() for line in
                Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")), "unknown") if Path("/proc/cpuinfo").is_file() else platform.processor()
    provenance = {"data_fingerprints": fingerprints, "split": split, "documents": len(docs),
                  "queries": len(queries), "available_queries": len(all_queries), "seed": SEED,
                  "repeats": args.repeats, "depth": DEPTH, "rrf_constant": 60,
                  "repair_weight": REPAIR_WEIGHT, "perturbed_queries": changes, "cpu": cpu,
                  "python": platform.python_version(), "platform": platform.platform(),
                  "logical_cpu_count": os.cpu_count(),
                  "affinity_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                  "index_build_ms": build_ms,
                  "latency_scope": "warm serial CPU retrieval at depth 20; excludes index construction and metrics"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"provenance": provenance, "rows": rows}, indent=2) + "\n")
    print(f"Evaluated {len(queries)} queries against {len(docs)} passages; {len(rows)} result rows.")


if __name__ == "__main__":
    main()
