# Method

The same passage index and relevance judgments support paired clean NFC, Vietnamese
diacritic removal (including đ), one seeded internal adjacent transposition if possible,
and seeded OCR-like character substitutions (such as o→0 and l→1).
Neither corpus nor judgments change. The seed incorporates the variant and query ID;
unchanged cases are counted and stay in the paired evaluation.

BM25 uses k1=1.2 and b=0.75. The default dense baseline L2-normalizes signed
TF-IDF hashes of 2/3/4-grams into 256 float32 coordinates. Optional multilingual E5
uses query/passage prefixes, masked mean pooling and L2 normalization. RRF uses
constant 60; reranking weighs fuzzy token coverage at 80% and reciprocal candidate
position at 20%. Reranking cannot rescue documents absent from its candidates.

Recall@k divides retrieved positives by judged positives. MRR@k uses reciprocal
position of the first positive. nDCG@k uses 2^grade−1 gains. These are query macro
averages, treating unjudged results as zero. The signed nDCG deltas compare the same
queries under each variant with their own clean baseline. Timings include query
encoding and ranking, exclude index setup and metric scoring, and are warm after
one warm-up per method. Seeded randomized evaluation order limits order effects.

This small original fixture provides reproducibility and contrast, not estimates
for real workloads or OCR. Accent folding can conflate Vietnamese words; paired
perturbations can accidentally improve retrieval, particularly on tiny datasets.
The char-based baseline is not learned semantic retrieval; the reranker is not a
cross-encoder. Report repeated seeds, paired uncertainty intervals and real noisy
queries before drawing broader conclusions. Shared-machine latency is noisy.
