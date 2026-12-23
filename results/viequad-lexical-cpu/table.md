# Native VieQuAD lexical ablation — CPU (2026-12-23)

Actual measured results on the same pinned MTEB VieQuADRetrieval validation
pilot as the [original experiment](../viequad-colab-cpu/table.md): 40 lexicographically
sorted judged queries, all 2,490 passages, four paired variants (seed 431).
Used the unchanged converter at repository base commit
`ce689df5ffc15cd93e707a3314b85a4e6609ad6c` and PyArrow 25.0.1 for conversion
(the prior Colab pilot used 26.0.1). BM25 nDCG@5 matches the original report
to its published precision for every variant. All ranks use top 20.
Five repeats were shuffled; timing uses the cloud CPU rather than Colab and
includes warm retrieval at depth 20 only (not conversion, index build or scoring).
No training, GPU, hosted inference or relevance-score tuning was performed.

| Condition | Method | nDCG@5 | Recall@20 | p95 ms |
| --- | --- | ---: | ---: | ---: |
| clean | bm25 | 0.493 | 0.550 | 2.871 |
| clean | folded_bm25 | 0.478 | 0.525 | 3.476 |
| clean | lexical_rrf | 0.497 | 0.550 | 6.644 |
| diacritics | bm25 | 0.256 | 0.375 | 1.012 |
| diacritics | folded_bm25 | 0.478 | 0.525 | 3.483 |
| diacritics | lexical_rrf | 0.401 | 0.525 | 4.575 |
| typo | bm25 | 0.486 | 0.575 | 2.703 |
| typo | folded_bm25 | 0.435 | 0.525 | 3.635 |
| typo | lexical_rrf | 0.483 | 0.550 | 5.897 |
| ocr | bm25 | 0.404 | 0.525 | 2.488 |
| ocr | folded_bm25 | 0.381 | 0.475 | 3.139 |
| ocr | lexical_rrf | 0.411 | 0.500 | 5.385 |

On accent loss, folded BM25 increases nDCG@5 from 0.256 to 0.478
(+0.222 absolute) and Recall@20 from 0.375 to 0.525 (+0.150). Its clean
nDCG@5 falls from 0.493 to 0.478. Lexical RRF retains near-baseline clean
quality and improves accent-loss nDCG, but ranks the accent-loss queries
less accurately than folded BM25 alone. It uses two indexes per query.
Folded BM25 does not improve typo or simulated OCR scores here. These
results support investigating field-specific query normalization, not
declaring universal superiority. Clean and accent-loss folded performance
match because normalization maps both versions to the same text.

The baseline nDCG matches the previously reported quality, but p95 latency
is not directly comparable with it (different CPU, five repeats versus one,
depth 20 versus depth 5). The sample is not representative, no significance
test was run, and simulated query corruption is not actual OCR performance.
The historical dense reranker achieved 0.353 noisy nDCG@5, but these runs
used different timing protocols. Do not infer a comparative speedup.

Input SHA-256 fingerprints, converted JSONL fingerprints, environment,
and all exact aggregate scores are recorded in [summary.json](summary.json).
See [data attribution](../../docs/data.md) and
[replay instructions](../../docs/lexical-ablation.md). External text,
annotations and per-query rankings are not included. The MTEB wrapper
declares MIT; underlying source terms remain applicable.

Optional pretrained cross-encoder experiment was not run. The
[BAAI/bge-reranker-v2-m3 model card](https://huggingface.co/BAAI/bge-reranker-v2-m3)
declares Apache-2.0, but its [weight file](https://huggingface.co/BAAI/bge-reranker-v2-m3/tree/main)
is 2.27 GB and was not locally cached. A future experiment should
predeclare sorted IDs, freeze the candidate set, and compare on identical
queries without fine-tuning on the evaluation dataset.
