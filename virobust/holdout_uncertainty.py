"""Paired, group-level bootstrap reanalysis of the frozen lexical holdout."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

from .__main__ import ROOT, load
from .metrics import quantile, score
from .noise import VARIANTS, perturb
from .robust_lexical import DEPTH, METHODS, SEED, RobustRetriever, passage_holdout

BOOTSTRAP_SEED = 9173
RESAMPLES = 10000
METRICS = ("ndcg_5", "recall_20")
CONTRASTS = (
    ("repair_bm25", "bm25"),
    ("repair_bm25", "folded_bm25"),
    ("repair_bm25", "lexical_rrf"),
    ("repair_rrf", "repair_bm25"),
)
REFERENCE = ROOT / "results/viequad-passage-holdout-cpu/summary.json"
REFERENCE_SHA256 = "7cecfd3c8407427bf904076ae971fd6446d88b2d111cc975afc98582fa9d16ba"


def paired_interval(candidate, baseline, resamples=RESAMPLES, seed=BOOTSTRAP_SEED):
    """Resample the paired differences, never jointly shuffle methods."""
    if len(candidate) != len(baseline) or len(candidate) < 2:
        raise ValueError("at least two matched evaluation units required")
    if resamples < 1 or any(not math.isfinite(x) for x in (*candidate, *baseline)):
        raise ValueError("positive resamples and finite input required")
    differences = [a - b for a, b in zip(candidate, baseline)]
    rng = random.Random(seed)
    n = len(differences)
    draws = [math.fsum(differences[rng.randrange(n)] for _ in range(n)) / n
             for _ in range(resamples)]
    return {
        "mean_delta": statistics.mean(differences),
        "ci95_low": quantile(draws, .025),
        "ci95_high": quantile(draws, .975),
        "improved": sum(x > 0 for x in differences),
        "tied": sum(x == 0 for x in differences),
        "worsened": sum(x < 0 for x in differences),
    }


def collect_scores(docs, queries):
    """Fixed rankings and metrics; no timing samples or externally derived text returned."""
    retriever = RobustRetriever(docs)
    values = {(variant, method, metric): [] for variant in VARIANTS
              for method in METHODS for metric in METRICS}
    for qid, (text, labels) in sorted(queries.items()):
        for variant in VARIANTS:
            query = perturb(text, variant, SEED, qid)
            for method in METHODS:
                ranked = retriever.rank(query, method, DEPTH)
                values[variant, method, "ndcg_5"].append(score(ranked, labels, 5)["ndcg"])
                values[variant, method, "recall_20"].append(score(ranked, labels, DEPTH)["recall"])
    return values


def read_reference(path=REFERENCE):
    """Bind the current reanalysis to the original, unmodified archive bytes."""
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != REFERENCE_SHA256:
        raise ValueError("frozen aggregate archive has changed")
    return json.loads(content)


def verify_reference(data, docs, all_queries, fingerprints):
    reference = read_reference()
    provenance = reference["provenance"]
    source = json.loads((data / "source.json").read_text())
    if (fingerprints != provenance["data_fingerprints"] or
            source != provenance["split"]["source"] or
            len(docs) != provenance["documents"] or
            len(all_queries) != provenance["available_queries"]):
        raise ValueError("expected the exact frozen external conversion")
    protocol = Path(__file__).with_name("robust_lexical.py")
    if hashlib.sha256(protocol.read_bytes()).hexdigest() != provenance["protocol_source_sha256"]:
        raise ValueError("frozen retrieval protocol has changed")
    queries, split = passage_holdout(docs, all_queries)
    split["source"] = source
    if split != provenance["split"]:
        raise ValueError("frozen positive-passage selection has changed")
    return queries, split, reference["rows"]


def verify_scores(values, reference_rows, units):
    """Require every expected cell and paired unit before claiming replay."""
    expected_rows = {(variant, method) for variant in VARIANTS for method in METHODS}
    expected_values = {(variant, method, metric)
                       for variant, method in expected_rows for metric in METRICS}
    row_keys = [(row["variant"], row["method"]) for row in reference_rows]
    if len(row_keys) != len(expected_rows) or set(row_keys) != expected_rows:
        raise ValueError("incomplete or duplicate frozen aggregate cells")
    if units < 2 or set(values) != expected_values:
        raise ValueError("incomplete replay score matrix")
    for row in reference_rows:
        for metric in METRICS:
            sample = values[row["variant"], row["method"], metric]
            target = row[metric]
            if (len(sample) != units or
                    any(not math.isfinite(x) or not 0 <= x <= 1 for x in sample) or
                    not math.isfinite(target) or not 0 <= target <= 1):
                raise ValueError("invalid replay score or paired unit count")
            replay = statistics.mean(sample)
            if not math.isclose(replay, target, abs_tol=1e-12, rel_tol=0):
                raise ValueError("frozen aggregate quality replay differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--synthetic", action="store_true",
                        help="Authored fixture only; no external uncertainty claim.")
    args = parser.parse_args()
    try:
        docs, all_queries, fingerprints = load(args.data)
        if args.synthetic:
            _, _, fixture_hashes = load(ROOT / "data/smoke")
            if fingerprints != fixture_hashes:
                raise ValueError("synthetic mode requires the authored smoke fixture")
            queries = all_queries
            split = {"split_algorithm": "authored fixture only; query-level demonstration"}
            reference_rows = None
        else:
            queries, split, reference_rows = verify_reference(args.data, docs, all_queries, fingerprints)
        values = collect_scores(docs, queries)
        if reference_rows is not None:
            verify_scores(values, reference_rows, len(queries))
        rows = []
        for variant in VARIANTS:
            for candidate, baseline in CONTRASTS:
                for metric in METRICS:
                    rows.append({"variant": variant, "candidate": candidate,
                                 "baseline": baseline, "metric": metric,
                                 **paired_interval(values[variant, candidate, metric],
                                                   values[variant, baseline, metric])})
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    provenance = {
        "data_fingerprints": fingerprints,
        "split": split,
        "units": len(queries),
        "resamples": RESAMPLES,
        "seed": BOOTSTRAP_SEED,
        "mode": "authored_fixture_demo" if args.synthetic else "frozen_external_holdout_reanalysis",
        "unit": "fixture query" if args.synthetic else "one query per connected positive-passage group",
        "reference_quality_verified": reference_rows is not None,
        "interval": "paired percentile bootstrap; descriptive 95% marginal intervals, no multiplicity correction",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"provenance": provenance, "rows": rows}, indent=2) + "\n")
    print(f"Reanalyzed {len(queries)} paired units; {len(rows)} contrasts.")


if __name__ == "__main__":
    main()
