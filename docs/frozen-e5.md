# Frozen multilingual E5 fixed-candidate comparison

**Status: lexical preflight measured; neural inference not yet run.**
The [preflight table](../results/viequad-e5-preflight/table.md) records actual
baseline quality and provenance. A bounded graph download failed before any
model bytes were received. There are no E5 performance claims.

## Protocol

Predeclared first 10 sorted judged query IDs from the original 40-query pilot,
all four variants and the same 2,490-passage corpus. The seed remains 431.
For each query variant independently, use lexical RRF (two BM25 indexes,
constant 60, depth 20) to build the frozen candidate pool. Rank the exact
same pool with RRF and with frozen multilingual E5 cosine similarity. No
clean-query candidates are injected into noisy conditions. The encoder receives
query text and passage text, not relevance labels. No retraining or selection of
hyperparameters on validation judgments occurs.

The official model uses query/passage prefixes, attention-mask mean pooling and
unit normalization, as described by its [model card](https://huggingface.co/intfloat/multilingual-e5-small).
Here the official 384-dimensional ONNX encoder uses max length 512, passage
batch size 8 and CPU execution (two intra-op threads, one inter-op thread).
Passage embeddings for the union of candidate pools are cached once. Query
encoding plus reordering is timed once per case after warmup; p95 is a descriptive
statistic over 10 queries, not a capacity estimate. Candidate embedding time is
reported separately. Lexical baseline timing is not collected by this CLI.
Recall@20 should remain unchanged by reordering a fixed candidate set. This is
an exploratory fixed-pool study rather than full-corpus retrieval. It is not a
held-out training evaluation; the pre-existing model's possible overlap with
public training text cannot be excluded.

## Replay

The [notebook](../notebooks/frozen_e5_fixed_candidates.ipynb) defaults to
preflight only; it runs against a checked-out repository. Use the same pinned
VieQuAD recipe in [data.md](data.md), selecting 40 queries. Run from the repo:

    python -m virobust.frozen_e5 --data datasets_local/mteb/converted --output datasets_local/frozen-preflight.json

For an optional full-precision encoder run, install the pinned CPU runtime
dependencies and fetch the official graph (470 MB) and tokenizer (17.1 MB):

    python -m pip install -r requirements-frozen-e5.txt
    mkdir -p models_local/e5-onnx
    root=https://huggingface.co/intfloat/multilingual-e5-small/resolve/fd1525a9fd15316a2d503bf26ab031a61d056e98/onnx
    curl --fail --location --proto '=https' --proto-redir '=https' --connect-timeout 15 --max-time 180 --max-filesize 500000000 "$root/model.onnx" -o models_local/e5-onnx/model.onnx
    curl --fail --location --proto '=https' --proto-redir '=https' --connect-timeout 15 --max-time 90 --max-filesize 20000000 "$root/tokenizer.json" -o models_local/e5-onnx/tokenizer.json
    timeout 300 python -m virobust.frozen_e5 --data datasets_local/mteb/converted --model models_local/e5-onnx --output datasets_local/frozen-e5.json

Model and tokenizer SHA-256 must match the exact official Xet pointer metadata
([graph](https://huggingface.co/intfloat/multilingual-e5-small/blob/fd1525a9fd15316a2d503bf26ab031a61d056e98/onnx/model.onnx),
[tokenizer](https://huggingface.co/intfloat/multilingual-e5-small/blob/fd1525a9fd15316a2d503bf26ab031a61d056e98/onnx/tokenizer.json)).
The CLI verifies both before loading the local model. No GPU or hosted inference
is used. Model card declares MIT; benchmark wrapper declares MIT independently;
see underlying corpus licensing and attribution in [data.md](data.md). Keep
raw external data, models, and rankings out of version control.

### Smaller model alternative, not yet evaluated

The same official model repository later added a 118 MB quantized ONNX graph
at [verified commit 6a0d452](https://huggingface.co/intfloat/multilingual-e5-small/commit/6a0d452a575215f80b8f66276dd4ee5d504942c6):
`onnx/model_qint8_avx512_vnni.onnx`, SHA-256
`dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88`.
It explicitly targets AVX512 VNNI; this development CPU is an AMD EPYC 7763
exposing AVX2 but not AVX512F or AVX512 VNNI. Compatibility was not assumed or
tested. Treat this as a separate quantized experiment on suitable hardware,
not an equivalent replacement for full-precision scores. BGE reranker-v2-m3
remains a separate 2.27 GB cross-encoder, not attempted on this host.
