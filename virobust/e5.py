"""Optional local E5 encoder; no model downloads or remote executable code here."""

import hashlib
import importlib.metadata
from pathlib import Path

MODEL_ID = "intfloat/multilingual-e5-small"
REVISION = "fd1525a9fd15316a2d503bf26ab031a61d056e98"
FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "sentencepiece.bpe.model")


def provenance(path: Path, device: str) -> dict:
    digest = {}
    for name in FILES:
        file = path / name
        if file.is_file():
            with file.open("rb") as stream:
                digest[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    if not {"config.json", "model.safetensors", "tokenizer.json"} <= digest.keys():
        raise ValueError("a local tokenizer, config, and safetensors model snapshot are required")
    return {"name": MODEL_ID, "expected_revision": REVISION, "local_file_sha256": digest,
            "encoder_device": device, "scoring_device": "cpu", "max_tokens": 512,
            "batch": 16, "packages": {p: importlib.metadata.version(p) for p in ("torch", "transformers")}}


def build(docs: dict[str, str], path: Path, device: str):
    import torch
    from transformers import AutoModel, AutoTokenizer

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no CPU fallback")
    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                      use_safetensors=True).eval().to(device)
    ids = sorted(docs)

    def encode(texts):
        tokens = tokenizer(texts, max_length=512, truncation=True, padding=True, return_tensors="pt")
        tokens = {name: values.to(device) for name, values in tokens.items()}
        with torch.inference_mode():
            hidden = model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            means = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            return torch.nn.functional.normalize(means, p=2, dim=1).cpu()

    vectors = torch.empty((len(ids), model.config.hidden_size), dtype=torch.float32)
    for offset in range(0, len(ids), 16):
        selected = ids[offset:offset+16]
        vectors[offset:offset+len(selected)] = encode(["passage: " + docs[i] for i in selected])

    class DenseE5:
        def rank(self, text: str, limit: int) -> list[str]:
            query = encode(["query: " + text])[0]
            scores = vectors.mv(query)
            ordering = torch.argsort(scores, descending=True, stable=True)[:limit]
            return [ids[i] for i in ordering.tolist()]
    return DenseE5()
