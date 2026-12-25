# Passage-group held-out lexical repair

This is a new controlled retrieval experiment, not an extension or retuning of
the exploratory 40-query pilot. It uses the full pinned MTEB VieQuADRetrieval
validation corpus (2,490 passages, 2,048 eligible questions). The original pilot
selected the first 40 sorted IDs. All questions connected to that pilot through
positive passage IDs, exact duplicate passage text (case and whitespace
normalized), or identical folded question text are excluded from eligibility.
Connections are transitive. One question is chosen per remaining connected
component, then 80 components are selected by a fixed SHA-256 ordering with seed
431. Only query selection changes; all 2,490 passages remain candidates. The
result is **disjoint positive-passage groups**, not a disjoint Wikipedia
article/domain corpus, and not an independent external dataset.

## Fixed comparison

Six methods are run on identical queries, candidate corpus, qrels, and the same
paired synthetic query perturbations as the frozen pilot. No relevance
judgments are used to fit retrieval models, thresholds, or weights.

- Accent-preserving BM25, symmetric folded BM25, and the previous lexical RRF
  use the existing implementation and parameters.
- **Repair BM25** starts from the folded corpus and preserves exact
  in-vocabulary matches. Unknown alphabetic tokens of length >=3 propose one
  adjacent transposition. Unknown mixed letter-digit tokens of length >=3
  propose inversions of 0/o, 1/i/l, 5/s, 6/b, and 8/b, at most three digit
  positions. Candidates must actually occur in the corpus vocabulary.
  Pure numeric tokens are never transformed; existing alphanumeric identifiers
  are preserved. Repaired alternatives receive a fixed total weight 0.65
  divided among all alternatives; a known term retains weight 1. This is
  vocabulary-constrained expansion, not a learned OCR system.
- **Sparse n-gram cosine** uses explicit word-boundary character trigrams and
  four-grams, log TF, smoothed IDF, and unit L2 normalization. It folds Vietnamese
  diacritics symmetrically. Unseen n-grams do not contribute. Unlike the
  original signed-hash dense baseline, there are no projection collisions.
- **Repair RRF** fuses the top-20 Repair BM25 and sparse n-gram lists,
  with constant 60, then limits to 20.

All methods take the query string alone; the noise condition is never passed
to a retriever. Fixed rules reflect the known synthetic transposition/digit
noise family rather than learning from benchmark labels. They need not help
with other typos, deletions, word splits, real OCR, or domain-specific
identifiers. Folding also conflates distinct Vietnamese words. The preserved
BM25 and lexical fusion controls quantify these tradeoffs.

Report nDCG@5, Recall@20, and warm p50/p95 retrieval latency at depth 20,
with one warmup per method and three shuffled repeats. Timing includes query
processing, scoring and fusion but excludes index construction and metric
calculation. The same result must repeat exactly across timed passes.
Shared-VM latency is descriptive rather than a hardware-independent speed claim.
The output stores only aggregate scores and input/selection fingerprints,
not upstream query strings, qrels, or per-query rankings.

## Reproduction

Follow the full pinned Parquet recipe in [data.md](data.md), **without**
`--max-queries`. The CLI rejects altered Parquet source manifests or converted
file fingerprints, the earlier 40-query subset, and insufficient group counts.

    python -m virobust.mteb_viequad \
      --corpus datasets_local/mteb/files/corpus.parquet \
      --queries datasets_local/mteb/files/queries.parquet \
      --qrels datasets_local/mteb/files/qrels.parquet \
      --output datasets_local/mteb/full
    python -m virobust.robust_lexical --data datasets_local/mteb/full \
      --repeats 3 --output datasets_local/mteb/robust-summary.json

Offline authored-fixture check (no dataset downloads or claims of external
evaluation):

    python -m virobust.robust_lexical --data data/smoke --synthetic \
      --repeats 1 --output /tmp/robust-smoke.json
    python -m unittest discover -s tests -v

The existing dataset attribution and downstream terms still apply; downloaded
Parquets and converted content remain local and are not redistributed.

## Optional descriptive uncertainty replay

The original point estimates do not establish that a difference generalizes
beyond these 80 queries. A separate, dependency-free reanalysis computes
paired percentile bootstrap intervals for nDCG@5 and Recall@20 differences
(10,000 resamples, seed 9173). It samples one unit per selected positive-passage
group with replacement; repeated latency observations are **not** samples.
For each query variant, the fixed contrasts are repair BM25 minus original
BM25, folded BM25, and lexical RRF, and repair RRF minus repair BM25.

    python -m virobust.holdout_uncertainty --data datasets_local/mteb/full \
      --output datasets_local/mteb/holdout-uncertainty.json

This replays the already disclosed 80 groups, not a new holdout. It refuses
a different input fingerprint, source manifest, group selection, changed
retrieval protocol, or any quality mean that differs from the checked-in
reference by more than 1e-12. It exports aggregate paired differences,
marginal percentile intervals and counts of improved/tied/worsened units;
no question text, group identities or per-query metric values are exported.
The intervals are descriptive, condition on this fixed candidate corpus, and
are not adjusted for multiple comparisons. Shared corpus topics and
unjudged relevance can still limit independence and external validity.
No weights/defaults should be selected based on these intervals.

The authored smoke fixture can confirm execution and deterministic statistical
logic without any external downloads:

    python -m virobust.holdout_uncertainty --data data/smoke --synthetic \
      --output /tmp/holdout-uncertainty-smoke.json

This fixture demonstration does not establish uncertainty on external data.
The external reanalysis remains unmeasured until the exact pinned data can
be replayed; no confidence interval results on VieQuAD are claimed here.
