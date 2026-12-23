"""Per-query graded and binary information retrieval metrics."""

import math


def score(ranked: list[str], judgments: dict[str, int], k: int) -> dict[str, float]:
    if k < 1 or not any(grade > 0 for grade in judgments.values()):
        raise ValueError("positive k and at least one positive judgment required")
    ranked = list(dict.fromkeys(ranked))[:k]
    relevance = [judgments.get(doc, 0) for doc in ranked]
    first = next((i for i, grade in enumerate(relevance, 1) if grade > 0), None)

    def dcg(grades):
        return sum((2**g - 1) / math.log2(i + 1) for i, g in enumerate(grades, 1))

    ideal = dcg(sorted(judgments.values(), reverse=True)[:k])
    return {
        "recall": sum(g > 0 for g in relevance) / sum(g > 0 for g in judgments.values()),
        "mrr": 0.0 if first is None else 1.0 / first,
        "ndcg": dcg(relevance) / ideal,
    }


def quantile(values: list[float], percentile: float) -> float:
    if not values or not 0 <= percentile <= 1:
        raise ValueError("nonempty sample and valid percentile required")
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile
    low, high = math.floor(index), math.ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)
