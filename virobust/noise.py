"""Query-only, reproducible Vietnamese text perturbations."""

import hashlib
import random
import re
import unicodedata

VARIANTS = ("clean", "diacritics", "typo", "ocr")
_WORDS = re.compile(r"[^\W\d_]+")
_OCR = {"o": "0", "ô": "0", "ơ": "0", "O": "0", "l": "1", "I": "1",
        "i": "1", "S": "5", "s": "5", "B": "8", "b": "6", "đ": "d", "Đ": "D"}


def fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.translate(str.maketrans("đĐ", "dD")))
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def perturb(text: str, kind: str, seed: int, query_id: str) -> str:
    text = unicodedata.normalize("NFC", text)
    raw = hashlib.sha256(f"{seed}:{kind}:{query_id}".encode()).digest()  # stable experiment seed
    rng = random.Random(int.from_bytes(raw[:8], "big"))
    if kind == "clean":
        return text
    if kind == "diacritics":
        return fold(text)
    if kind == "typo":
        positions = [
            i for token in _WORDS.finditer(text)
            if len(token.group()) >= 3
            for i in range(token.start() + 1, token.end() - 1) if text[i] != text[i + 1]
        ]
        if positions:
            i = rng.choice(positions)
            return text[:i] + text[i + 1] + text[i] + text[i + 2:]
        return text
    if kind == "ocr":
        positions = [i for i, c in enumerate(text) if c in _OCR]
        if not positions:
            return text
        count = max(1, min(len(positions), round(len(positions) / 3)))
        chosen = set(rng.sample(positions, count))
        return "".join(_OCR[c] if i in chosen else c for i, c in enumerate(text))
    raise ValueError(f"unknown query variant: {kind}")
