# Lexical ablation — authored smoke fixture

Measured on 16 authored Vietnamese queries and 64 passages, CPU only.
Seed 431, five timed repeats, depth 20, RRF constant 60.
This is not an external-dataset result or a trained model.

| Condition | Method | nDCG@5 | Recall@20 | p95 ms |
| --- | --- | ---: | ---: | ---: |
| clean | bm25 | 0.787 | 0.969 | 0.042 |
| clean | folded_bm25 | 0.783 | 0.969 | 0.071 |
| clean | lexical_rrf | 0.796 | 0.969 | 0.276 |
| diacritics | bm25 | 0.303 | 0.531 | 0.048 |
| diacritics | folded_bm25 | 0.783 | 0.969 | 0.084 |
| diacritics | lexical_rrf | 0.656 | 0.938 | 0.140 |
| typo | bm25 | 0.794 | 0.938 | 0.066 |
| typo | folded_bm25 | 0.780 | 0.938 | 0.076 |
| typo | lexical_rrf | 0.798 | 0.938 | 0.220 |
| ocr | bm25 | 0.800 | 0.938 | 0.063 |
| ocr | folded_bm25 | 0.782 | 0.906 | 0.101 |
| ocr | lexical_rrf | 0.796 | 0.906 | 0.190 |

The same lexical folding is used for clean and unaccented queries; the identical
scores are expected, not a sign of semantic understanding. The fixture does not
establish robustness on real OCR, native VieQuAD or production workloads.
See [replay instructions](../../docs/lexical-ablation.md).
