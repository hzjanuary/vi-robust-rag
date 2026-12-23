"""BM25, dense n-gram projection, reciprocal rank fusion and fuzzy reranking."""

from array import array
from collections import Counter, defaultdict
from collections.abc import Callable
from difflib import SequenceMatcher
import math
import re
import unicodedata
import zlib

from .noise import fold

METHODS = ("bm25", "dense", "hybrid", "rerank")
TOKEN = re.compile(r"[^\W_]+")


def words(text: str) -> list[str]:
    return TOKEN.findall(unicodedata.normalize("NFC", text).casefold())


def char_features(text: str) -> Counter:
    text = "^" + " ".join(words(fold(text))) + "$"
    return Counter(text[i:i + n] for n in (2, 3, 4) for i in range(len(text) - n + 1))


def ordered(scores: dict, limit: int) -> list[str]:
    return [d for d, _ in sorted(scores.items(), key=lambda row: (-row[1], row[0]))[:limit]]


class BM25:
    def __init__(self, docs: dict[str, str]):
        self.postings = defaultdict(list)
        self.length = {}
        for doc, text in docs.items():
            counts = Counter(words(text))
            self.length[doc] = sum(counts.values())
            for term, count in counts.items():
                self.postings[term].append((doc, count))
        self.avg = sum(self.length.values()) / len(docs) or 1.0

    def rank(self, text: str, limit: int) -> list[str]:
        n = len(self.length)
        scores = defaultdict(float)
        for term in sorted(set(words(text))):
            postings = self.postings.get(term, ())
            idf = math.log(1 + (n - len(postings) + 0.5) / (len(postings) + 0.5))
            for doc, tf in postings:
                base = 1.2 * (0.25 + 0.75 * self.length[doc] / self.avg)
                scores[doc] += idf * tf * 2.2 / (tf + base)
        return ordered(scores, limit)


class DenseNgram:
    """Signed hashing of char n-gram TF-IDF into a dense float vector; not neural."""
    def __init__(self, docs: dict[str, str], dimensions: int = 256):
        self.dimensions = dimensions
        df = Counter()
        features = {}
        for doc, text in docs.items():
            features[doc] = char_features(text)
            df.update(features[doc].keys())
        self.idf = {g: math.log((len(docs) + 1) / (n + 1)) + 1 for g, n in df.items()}
        self.vectors = {doc: self.vector(x) for doc, x in features.items()}

    def vector(self, features: Counter) -> array:
        vector = [0.0] * self.dimensions
        for text, count in sorted(features.items()):
            if text not in self.idf:
                continue
            h = zlib.crc32(text.encode())
            vector[h % self.dimensions] += ((-1) ** (h >> 31)) * (1 + math.log(count)) * self.idf[text]
        norm = math.sqrt(sum(v*v for v in vector)) or 1.0
        return array("f", (v / norm for v in vector))

    def rank(self, text: str, limit: int) -> list[str]:
        q = self.vector(char_features(text))
        if not any(q):
            return []
        scores = {doc: sum(x*y for x, y in zip(q, row)) for doc, row in self.vectors.items()}
        return ordered({doc: s for doc, s in scores.items() if s > 0}, limit)


def fuse(*rankings: list[str], limit: int, constant: int = 60) -> list[str]:
    scores = defaultdict(float)
    for rankings_list in rankings:
        for i, doc in enumerate(rankings_list, 1):
            scores[doc] += 1 / (constant + i)
    return ordered(scores, limit)


class Retriever:
    def __init__(self, docs: dict[str, str], depth: int, dense: Callable | None = None):
        self.depth = depth
        self.bm25 = BM25(docs)
        self.dense = (dense or DenseNgram)(docs)
        self.folded = {doc: sorted(set(words(fold(text)))) for doc, text in docs.items()}

    def rank(self, text: str, method: str, k: int) -> list[str]:
        if method == "bm25":
            return self.bm25.rank(text, k)
        if method == "dense":
            return self.dense.rank(text, k)
        if method not in ("hybrid", "rerank"):
            raise ValueError(f"unknown retrieval method: {method}")
        candidates = fuse(self.bm25.rank(text, self.depth), self.dense.rank(text, self.depth),
                          limit=self.depth)
        if method == "hybrid":
            return candidates[:k]
        q = sorted(set(words(fold(text))))
        def term_score(word, tokens):
            if word in tokens:
                return 1.0
            eligible = (t for t in tokens if min(len(t), len(word)) >= 3 and abs(len(t)-len(word)) <= 2)
            return max((SequenceMatcher(None, word, t, autojunk=False).ratio()
                        for t in eligible), default=0.0)
        scored = []
        for i, doc in enumerate(candidates):
            coverage = sum(term_score(term, self.folded[doc]) for term in q) / max(1, len(q))
            scored.append(((0.8 * coverage) + (0.2 / (i+1)), i, doc))
        return [doc for _, _, doc in sorted(scored, key=lambda row: (-row[0], row[1], row[2]))[:k]]
