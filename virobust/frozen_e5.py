"""Fixed-candidate E5 reranking pilot. External validation is evaluation-only."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import statistics
from pathlib import Path
from time import perf_counter_ns

from .__main__ import load
from .folded_bm25 import LexicalRetriever
from .metrics import quantile, score
from .noise import VARIANTS, perturb

MODEL = "intfloat/multilingual-e5-small"
REVISION = "fd1525a9fd15316a2d503bf26ab031a61d056e98"
EXPECTED_SHA256 = {
    "model.onnx": "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
}
LIMIT = 10
DEPTH = 20
SEED = 431
MAX_LENGTH = 512
BATCH = 8


def fixed_cases(docs, query_texts):
    """No annotations accepted; each noisy query creates its own fixed pool."""
    pipeline = LexicalRetriever(docs)
    return [
        (qid, variant, query, pipeline.rank(query, "lexical_rrf", DEPTH))
        for qid in sorted(query_texts)[:LIMIT]
        for variant in VARIANTS
        for query in [perturb(query_texts[qid], variant, SEED, qid)]
    ]


def aggregate(cases, labels, encoder=None, docs=None):
    """Compare candidate order with frozen E5 cosine scores, not retrieval."""
    unique_docs = sorted({did for _, _, _, candidates in cases for did in candidates})
    index_ms = None
    vectors = {}
    if encoder is not None:
        start = perf_counter_ns()
        for offset in range(0, len(unique_docs), BATCH):
            ids = unique_docs[offset:offset+BATCH]
            embeddings = encoder.encode(["passage: " + docs[did] for did in ids])
            vectors.update(zip(ids, embeddings, strict=True))
        index_ms = (perf_counter_ns() - start) / 1e6
        encoder.encode(["query: " + cases[0][2]])  # warm single-query setup
    results = {}
    for qid, variant, query, baseline in cases:
        rankings = [("lexical_rrf", baseline, None)]
        if encoder is not None:
            start = perf_counter_ns()
            query_vector, = encoder.encode(["query: " + query])
            ranked = sorted(baseline, key=lambda did: (
                -sum(float(a)*float(b) for a, b in zip(query_vector, vectors[did], strict=True)), did))
            elapsed = (perf_counter_ns() - start) / 1e6
            if set(ranked) != set(baseline):
                raise RuntimeError("candidate pool changed")
            rankings.append(("frozen_e5", ranked, elapsed))
        for method, rank, elapsed in rankings:
            metrics = dict(ndcg_5=score(rank, labels[qid], 5)["ndcg"],
                           recall_20=score(rank, labels[qid], 20)["recall"],
                           rerank_ms=elapsed)
            results.setdefault((variant, method), []).append(metrics)
    rows = []
    for (variant, method), group in results.items():
        durations = [x["rerank_ms"] for x in group if x["rerank_ms"] is not None]
        rows.append(dict(variant=variant, method=method,
                         ndcg_5=statistics.mean(x["ndcg_5"] for x in group),
                         recall_20=statistics.mean(x["recall_20"] for x in group),
                         rerank_p95_ms=quantile(durations, .95) if durations else None))
    return rows, len(unique_docs), index_ms


class LocalOnnxE5:
    def __init__(self, folder):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.np = np
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(folder / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        pad_token = next((s for s in ("<pad>", "[PAD]") if self.tokenizer.token_to_id(s) is not None), None)
        if pad_token is None:
            raise ValueError("missing tokenizer padding token")
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id(pad_token), pad_token=pad_token)
        self.tokenizer.enable_truncation(max_length=MAX_LENGTH)
        self.inputs = {x.name for x in self.session.get_inputs()}
        if not {"input_ids", "attention_mask"} <= self.inputs <= {"input_ids", "attention_mask", "token_type_ids"}:
            raise ValueError(f"unexpected ONNX graph inputs: {self.inputs}")
        if "last_hidden_state" not in {x.name for x in self.session.get_outputs()}:
            raise ValueError("missing last_hidden_state output")

    def encode(self, texts):
        items = self.tokenizer.encode_batch(texts)
        np = self.np
        tensors = {
            "input_ids": np.asarray([x.ids for x in items], dtype=np.int64),
            "attention_mask": np.asarray([x.attention_mask for x in items], dtype=np.int64),
            "token_type_ids": np.asarray([x.type_ids for x in items], dtype=np.int64),
        }
        hidden, = self.session.run(["last_hidden_state"], {k: tensors[k] for k in self.inputs})
        if hidden.ndim != 3 or hidden.shape[-1] != 384:
            raise ValueError("unexpected E5 hidden dimension")
        mask = tensors["attention_mask"][:, :, None]
        means = (hidden * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)
        return means / np.linalg.norm(means, axis=1, keepdims=True).clip(min=1e-12)


def model_fingerprints(folder):
    fingerprint = {}
    for name, expected in EXPECTED_SHA256.items():
        with (folder / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"pinned source SHA-256 mismatch: {name}")
        fingerprint[name] = actual
    return fingerprint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--model", type=Path, help="official local ONNX graph and tokenizer only")
    args = p.parse_args()
    docs, queries, fingerprints = load(args.data)
    # Queries and judgments separated before retrieval/candidate selection.
    cases = fixed_cases(docs, {qid: q for qid, (q, _) in queries.items()})
    encoder, model = None, None
    if args.model is not None:
        model = dict(id=MODEL, expected_revision=REVISION,
                     sha256=model_fingerprints(args.model),
                     packages={name: importlib.metadata.version(name) for name in ("onnxruntime", "tokenizers", "numpy")},
                     device="cpu", threads=2, max_tokens=MAX_LENGTH, batch=BATCH)
        encoder = LocalOnnxE5(args.model)
    rows, unique_docs, index_ms = aggregate(cases, {qid: labels for qid, (_, labels) in queries.items()},
                                           encoder, docs)
    provenance = dict(model=model, data_fingerprints=fingerprints, query_count=len({c[0] for c in cases}),
                      corpus_count=len(docs), cases=len(cases), unique_candidates=unique_docs,
                      candidate_fingerprint=hashlib.sha256(json.dumps([(q,v,c) for q,v,_,c in cases], separators=(",", ":")).encode()).hexdigest(),
                      candidate_depth=DEPTH, candidate_method="lexical_rrf", rrf_constant=60,
                      seed=SEED, selection="first 10 sorted judged query IDs", python=platform.python_version(),
                      platform=platform.platform(), candidate_embedding_ms=index_ms,
                      status="measured_frozen_e5" if encoder is not None else "lexical_preflight_only",
                      latency_scope="one warm query encoding and reranking; excludes lexical retrieval and candidate embedding")
    source = args.data / "source.json"
    if source.is_file():
        provenance["source"] = json.loads(source.read_text())
    report = dict(provenance=provenance, rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
