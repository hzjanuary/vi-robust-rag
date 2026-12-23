# Recorded benchmark: Synthetic smoke

16 queries, 64 passages, 3 timed repeats. Macro quality at k=3.
Δ nDCG compares each condition to clean for its own method on the same queries.

| Condition | Method | Recall | MRR | nDCG | Δ nDCG | p50 ms | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | bm25 | 0.625 | 0.812 | 0.751 | +0.000 | 0.09 | 1.30 |
| Clean | dense | 0.594 | 0.740 | 0.638 | +0.000 | 3.79 | 49.18 |
| Clean | hybrid | 0.719 | 0.844 | 0.789 | +0.000 | 4.70 | 122.74 |
| Clean | rerank | 0.688 | 0.844 | 0.785 | +0.000 | 63.80 | 777.58 |
| No diacritics | bm25 | 0.281 | 0.260 | 0.231 | -0.520 | 0.05 | 1.14 |
| No diacritics | dense | 0.594 | 0.740 | 0.638 | +0.000 | 6.49 | 130.70 |
| No diacritics | hybrid | 0.531 | 0.625 | 0.550 | -0.239 | 5.79 | 84.87 |
| No diacritics | rerank | 0.594 | 0.740 | 0.677 | -0.108 | 92.26 | 1190.40 |
| Adjacent typo | bm25 | 0.625 | 0.812 | 0.751 | +0.000 | 0.09 | 7.03 |
| Adjacent typo | dense | 0.562 | 0.740 | 0.632 | -0.006 | 3.36 | 131.25 |
| Adjacent typo | hybrid | 0.719 | 0.833 | 0.784 | -0.005 | 4.81 | 99.69 |
| Adjacent typo | rerank | 0.719 | 0.833 | 0.787 | +0.002 | 81.95 | 1135.30 |
| Simulated OCR | bm25 | 0.656 | 0.812 | 0.757 | +0.006 | 0.07 | 2.82 |
| Simulated OCR | dense | 0.562 | 0.729 | 0.630 | -0.008 | 4.39 | 66.74 |
| Simulated OCR | hybrid | 0.656 | 0.833 | 0.765 | -0.024 | 5.50 | 79.64 |
| Simulated OCR | rerank | 0.656 | 0.833 | 0.769 | -0.015 | 52.33 | 599.25 |

Timed latencies are descriptive for this environment.

No GPU, pretrained encoder, hosted service or external corpus was used in this run.
