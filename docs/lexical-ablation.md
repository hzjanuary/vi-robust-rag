# Symmetric diacritic folding: lexical ablation

This experiment adds a deterministic, training-free comparison with the existing
accent-preserving BM25. It does not alter the original benchmark defaults.

- **BM25** retains NFC and casefolded Vietnamese terms.
- **Folded BM25** applies the existing NFD diacritic removal and đ/Đ mapping
  symmetrically to passage text and query text, then uses the identical BM25
  implementation and constants.
- **Lexical RRF** fuses each method's top 20, using reciprocal rank fusion with
  constant 60, returning at most 20 results. Ties use existing document-ID ordering.

All methods score nDCG@5 and binary Recall@20 on the same ranked lists, paired
query perturbations (seed 431), queries, passages and qrels. Five shuffled timed
repeats record p95 over all warm-query results for each condition and method.
Latency includes retrieval/fusion, excluding index construction and metrics.
No parameters are fit or selected using relevance judgments. This is a lexical
comparison, not a newly trained model.

Run the original authored fixture:

    python -m virobust.folded_bm25 --data data/smoke --output datasets_local/smoke-folded.json --repeats 5

For the native VieQuAD pilot, follow [the pinned data recipe](data.md), adding
`--max-queries 40` to the converter, then run:

    python -m virobust.folded_bm25 --data datasets_local/mteb/converted --output datasets_local/viequad-folded.json --repeats 5

The external corpus remains evaluation-only; do not commit external texts,
annotations or rankings. Aggregate results and fingerprints are sufficient
to report a run. The original sorted-ID sample is exploratory, not representative.
Accent folding can collide semantically distinct Vietnamese words, so retain
the original accent-preserving method for comparison. Equality between clean
and accent-loss scores for folded BM25 is expected by construction, not evidence
of robust understanding. Do not generalize synthetic errors to real scanned OCR.

Cross-encoder reranking is not part of this ablation; a separate, fixed-candidate
evaluation would require a pretrained model and adequate compute resources.
