"""Convert a locally obtained UIT-ViQuAD2.0 validation split to proxy retrieval judgments."""

import argparse
import hashlib
import json
from pathlib import Path
import unicodedata

REVISION = "7e5d713f3e1a34b07db2e811db27774c376d10ce"


def convert(rows, output: Path, limit: int | None = None) -> tuple[int, int]:
    documents = {}
    queries = {}
    for row in rows:
        title = unicodedata.normalize("NFC", row["title"].strip())
        context = unicodedata.normalize("NFC", row["context"].strip())
        if not context:
            raise ValueError("empty source passage")
        doc = hashlib.sha256((title + "\n" + context).encode()).hexdigest()
        documents[doc] = (title + "\n" + context).strip()
        if row["is_impossible"]:
            continue
        qid = str(row["id"])
        question = row["question"].strip()
        answers = row["answers"]["text"]
        if not qid or qid in queries or not question or not any(str(a).strip() for a in answers):
            raise ValueError("invalid or duplicate answerable row")
        queries[qid] = {"id": qid, "text": question, "qrels": {doc: 1}}
    if not queries:
        raise ValueError("no answerable questions")
    selected = sorted(queries)[:limit]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "documents.jsonl").open("w", encoding="utf-8") as stream:
        for key, value in sorted(documents.items()):
            print(json.dumps({"id": key, "text": value}, ensure_ascii=False), file=stream)
    with (output / "queries.jsonl").open("w", encoding="utf-8") as stream:
        for key in selected:
            print(json.dumps(queries[key], ensure_ascii=False), file=stream)
    return len(documents), len(selected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-queries", type=int)
    a = p.parse_args()
    if a.max_queries is not None and a.max_queries < 1:
        p.error("max-queries must be positive")
    import pyarrow.parquet
    columns = ["id", "title", "context", "question", "answers", "is_impossible"]
    table = pyarrow.parquet.read_table(a.input, columns=columns)
    docs, queries = convert(table.to_pylist(), a.output, a.max_queries)
    with a.input.open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = {"mirror": "taidng/UIT-ViQuAD2.0", "expected_revision": REVISION,
                "input_sha256": fingerprint, "documents": docs, "answerable_queries": queries}
    (a.output / "source.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Converted {docs} unique passages and {queries} answerable queries.")


if __name__ == "__main__":
    main()
