# Held-out VieQuAD lexical comparison (CPU)

Measured 2026-12-25, on one logical CPU pinned with taskset (AMD EPYC 9V45, Python 3.12.16).
Three shuffled warm repeats; 80 previously unevaluated, disjoint positive-passage/query groups against the full 2,490-passage corpus.
38 connected groups containing the old first 40 questions were excluded; 432 groups remained eligible.
All 80 queries changed under each corruption condition. Index construction took 799.7 ms.
The original Parquet hashes and prior first-40 converted fingerprint match the frozen pilot.
Only aggregate metrics/fingerprints are published. See [protocol and limitations](../../docs/robust-lexical-holdout.md).

| Condition | Method | nDCG@5 | Recall@20 | p50 ms | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| clean | bm25 | 0.5079 | 0.5625 | 0.876 | 1.519 |
| clean | folded_bm25 | 0.4713 | 0.5500 | 1.069 | 1.832 |
| clean | lexical_rrf | 0.5074 | 0.5563 | 1.892 | 3.450 |
| clean | repair_bm25 | 0.4713 | 0.5500 | 1.099 | 2.011 |
| clean | sparse_ngram | 0.2818 | 0.5188 | 7.488 | 13.856 |
| clean | repair_rrf | 0.3992 | 0.5875 | 8.522 | 14.992 |
| diacritics | bm25 | 0.1391 | 0.3312 | 0.259 | 0.530 |
| diacritics | folded_bm25 | 0.4713 | 0.5500 | 1.061 | 1.807 |
| diacritics | lexical_rrf | 0.3677 | 0.5625 | 1.335 | 2.359 |
| diacritics | repair_bm25 | 0.4713 | 0.5500 | 1.103 | 2.030 |
| diacritics | sparse_ngram | 0.2818 | 0.5188 | 7.446 | 13.132 |
| diacritics | repair_rrf | 0.3992 | 0.5875 | 8.629 | 15.241 |
| typo | bm25 | 0.4813 | 0.5563 | 0.820 | 1.473 |
| typo | folded_bm25 | 0.4371 | 0.5375 | 1.001 | 1.884 |
| typo | lexical_rrf | 0.4717 | 0.5500 | 1.846 | 3.317 |
| typo | repair_bm25 | 0.4647 | 0.5375 | 1.105 | 1.977 |
| typo | sparse_ngram | 0.2605 | 0.5188 | 7.062 | 13.983 |
| typo | repair_rrf | 0.3934 | 0.5875 | 8.211 | 15.306 |
| ocr | bm25 | 0.4203 | 0.5312 | 0.738 | 1.308 |
| ocr | folded_bm25 | 0.3946 | 0.5000 | 0.976 | 1.681 |
| ocr | lexical_rrf | 0.4308 | 0.5188 | 1.690 | 3.071 |
| ocr | repair_bm25 | 0.4662 | 0.5375 | 1.123 | 1.976 |
| ocr | sparse_ngram | 0.2558 | 0.4688 | 6.751 | 12.662 |
| ocr | repair_rrf | 0.3700 | 0.5687 | 7.900 | 13.800 |

## Interpretation

Conservative query repair raises OCR-like nDCG@5 to **0.4662**, versus 0.3946 for folded BM25 (absolute +0.0716) and 0.4308 for lexical RRF (+0.0354). It also surpasses accent-preserving BM25 (0.4203). OCR Recall@20 is 0.5375 versus 0.5000 folded BM25 and 0.5188 lexical RRF. It is not a universal improvement: clean nDCG@5 is 0.4713 versus 0.5079 for original BM25, and the typo score 0.4647 improves folded BM25 (0.4371) but not original BM25 (0.4813). The clean and accent-loss repair scores equal symmetrical folded BM25 by construction on these queries.

The sparse n-gram method is weak on early ranking in this experiment; repair RRF sacrifices nDCG and latency compared with repair alone but achieves higher Recall@20 (e.g. 0.5687 under OCR-like perturbation, p95 13.800 ms). Repair BM25 p95 under the same condition is 1.976 ms. These timings are workload/host-specific and no formal statistical significance claim is made.

The experiment reuses a known validation corpus but excludes the previously examined query groups. It is not an independent dataset, a real scanned OCR test, a trained model, or a production ranking recommendation. No model parameters were tuned on these groups. The method knows a small family of synthetic OCR confusions and transpositions; generalization to other perturbations remains unmeasured.
