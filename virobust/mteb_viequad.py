"""Convert local pinned MTEB VieQuADRetrieval validation Parquet files."""

import argparse
import hashlib
import json
from pathlib import Path

REVISION = "1700b6dc1c2d9415fcb6f0350b9493db825e2337"
DATASET = "mteb/VieQuADRetrieval"


def convert(corpus, queries, qrels, output: Path, maximum: int | None = None):
    docs = {}
    questions = {}
    for row in corpus:
        doc_id = row["id"]
        text = " ".join(x for x in (row["title"], row["text"]) if x).strip()
        if not doc_id or doc_id in docs or not text:
            raise ValueError("empty or duplicate corpus row")
        docs[doc_id] = text
    for row in queries:
        qid, question = row["id"], row["text"]
        if not qid or qid in questions or not question.strip():
            raise ValueError("empty or duplicate query")
        questions[qid] = {"id": qid, "text": question, "qrels": {}}
    for row in qrels:
        qid, doc, grade = row["query-id"], row["corpus-id"], row["score"]
        if (qid not in questions or doc not in docs or doc in questions[qid]["qrels"]
                or type(grade) is not int or not 0 <= grade <= 5):
            raise ValueError("invalid qrel or mismatched corpus/query IDs")
        questions[qid]["qrels"][doc] = grade
    eligible = sorted(qid for qid in questions if any(questions[qid]["qrels"].values()))
    if not docs or not eligible:
        raise ValueError("empty corpus or no judged query")
    selected = eligible[:maximum]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "documents.jsonl").open("w", encoding="utf-8") as f:
        for did in sorted(docs):
            print(json.dumps({"id": did, "text": docs[did]}, ensure_ascii=False), file=f)
    with (output / "queries.jsonl").open("w", encoding="utf-8") as f:
        for qid in selected:
            print(json.dumps(questions[qid], ensure_ascii=False), file=f)
    return len(docs), len(selected), len(questions)-len(eligible)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("corpus", "queries", "qrels", "output"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--max-queries", type=int)
    a = p.parse_args()
    if a.max_queries is not None and a.max_queries < 1:
        p.error("max-queries must be positive")
    import pyarrow.parquet
    paths = {kind: getattr(a, kind) for kind in ("corpus", "queries", "qrels")}
    digest, tables = {}, {}
    for kind, path in paths.items():
        with path.open("rb") as f:
            digest[kind] = hashlib.file_digest(f, "sha256").hexdigest()
        tables[kind] = pyarrow.parquet.read_table(path).to_pylist()
    docs, queries, no_positive = convert(**tables, output=a.output, maximum=a.max_queries)
    (a.output / "source.json").write_text(json.dumps({"dataset":DATASET, "expected_revision": REVISION,
        "input_sha256":digest, "documents":docs,"queries":queries,"excluded_unjudged":no_positive}, indent=2) + "\n")
    print(f"Converted {docs} corpus rows, {queries} queries; {no_positive} lacked positive qrels.")


if __name__ == "__main__":
    main()
