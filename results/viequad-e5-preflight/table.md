# Frozen E5 fixed-candidate experiment: lexical preflight only

This is an actual lexical-only calculation, **not a measured E5 run**.
Predeclared first 10 sorted judged queries from the native VieQuAD 40-query
pilot, all 2,490 passages. Four variants and lexical RRF depth 20 produce
40 fixed candidate lists containing 294 distinct passages in total.
Each condition creates its pool from that condition's perturbed query alone.
The pool and query selection are frozen before scoring with either ranker.

| Condition | Baseline lexical RRF nDCG@5 | Baseline Recall@20 |
| --- | ---: | ---: |
| clean | 0.424 | 0.450 |
| diacritics | 0.362 | 0.450 |
| typo | 0.398 | 0.450 |
| ocr | 0.313 | 0.450 |

An official pinned ONNX graph download timed out during connection (curl exit 28),
so no frozen-model nDCG, latency, or training results are available.
Reranking a fixed list cannot change Recall@20; report it to check membership
invariance. The candidate fingerprint in summary.json enables exact replay
without redistributing external labels or rankings.

See [protocol and replay](../../docs/frozen-e5.md).
