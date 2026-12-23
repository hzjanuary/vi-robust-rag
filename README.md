# ViRobustRAG

How does Vietnamese passage retrieval hold up after losing diacritics, swapping a
letter, or introducing OCR-like errors? This benchmark replays the same questions,
passages and relevance judgments with paired query variants. It measures retrieval,
not answer generation.

![Measured nDCG across four query conditions on an authored Vietnamese corpus](results/smoke/chart.svg)

## Replay offline

Python 3.12; the default run needs no packages, downloads, API keys or hosted services.

    python -m virobust --k 3 --repeats 3 --output results/latest
    python -m virobust.report results/latest
    python -m unittest discover -s tests -v

The reports include Recall@k, MRR@k, nDCG@k, paired drops, warm p50/p95 latency,
and raw per-query rankings. See the [actual recorded fixture run](results/smoke/table.md)
on 16 original Vietnamese queries and 64 passages. The default dense baseline is
**non-neural**: cosine over signed character n-gram TF-IDF vectors. Optional local
multilingual E5 uses the same benchmark and supports explicit CPU or CUDA encoding.

| Method | Definition |
| --- | --- |
| BM25 | Accent-preserving NFC and casefolded token baseline |
| Dense | Accent-folded character-vector cosine or optional pretrained E5 |
| Hybrid | Reciprocal rank fusion of BM25 and the dense backend |
| Rerank | Fuzzy normalized token coverage over the hybrid candidate pool |

[Metrics and limitations](docs/method.md) · [Pinned external data/model recipes](docs/data.md) · [Colab notebook](notebooks/paired_vietnamese_retrieval.ipynb)

The synthetic smoke is not itself a public-dataset, pretrained-model, GPU, or actual OCR evaluation. A separate [measured native VieQuAD pilot](results/viequad-colab-cpu/table.md) used 40 validation queries over all 2,490 passages on CPU. BM25 led on clean queries; the hybrid reranker retained more nDCG under accent loss (0.353 versus BM25 0.256), at a latency cost. This is a small sorted-ID subset, not a leaderboard result. MIRACL has no Vietnamese split; the external Vietnamese recipe uses
MTEB VieQuADRetrieval. [MIT](LICENSE) covers this code and the original fixture,
not third-party datasets or weights, none of which are included.

## Lexical folding ablation

A separate [measured native VieQuAD lexical ablation](results/viequad-lexical-cpu/table.md)
compares accent-preserving BM25, symmetric folded BM25, and fusion over the same
40-query pilot. Under accent loss, nDCG@5 was 0.256, 0.478, and 0.401 respectively;
clean performance remained 0.493, 0.478, and 0.497. These are exploratory CPU
results, not a trained model or leaderboard result. See [replay instructions](docs/lexical-ablation.md).
