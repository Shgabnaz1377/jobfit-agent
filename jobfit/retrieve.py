"""Hybrid retrieval over CV chunks: BM25 (exact words) + vectors (similar words).

The vector side uses a local hashed character-n-gram embedder, so it runs
offline and in CI with no API key. The Embedder protocol lets a hosted
embedding model drop in later; the retrieval eval then shows whether it helps.

Scores from both sides are min-max normalised and mixed with weight `alpha`.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Protocol

import numpy as np

from .schemas import Chunk, Evidence
from .skills import aliases, find_skills

TOKEN = re.compile(r"[a-z0-9][a-z0-9.+#/-]*")


def stem(word: str) -> str:
    """Tiny suffix stripper: deploys/deployment/deploying -> deploy. Crude on purpose;
    the char-n-gram vectors cover what it misses."""
    for suffix in ("ments", "ment", "ings", "ing", "ions", "ion", "ers", "er", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in TOKEN.findall(text.lower())]


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Character 3- to 5-grams hashed into a fixed vector, L2-normalised.
    Catches near-misses like 'containerized' vs 'containers'."""

    def __init__(self, dim: int = 2048) -> None:
        self.dim = dim

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for word in tokenize(text):
            padded = f" {word} "
            for n in (3, 4, 5):
                for i in range(len(padded) - n + 1):
                    h = int.from_bytes(hashlib.blake2b(padded[i:i + n].encode(), digest_size=4).digest(), "little")
                    vec[h % self.dim] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vector(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1, self.b = k1, b
        self.avg_len = sum(map(len, docs)) / max(len(docs), 1)
        df: Counter[str] = Counter()
        for doc in docs:
            df.update(set(doc))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(doc) for doc in docs]

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.docs), dtype=np.float32)
        for i, tf in enumerate(self.tf):
            length = len(self.docs[i])
            for term in query:
                if term not in tf:
                    continue
                f = tf[term]
                denom = f + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                out[i] += self.idf.get(term, 0.0) * f * (self.k1 + 1) / denom
        return out


def _minmax(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None, alpha: float = 0.6) -> None:
        self.chunks = chunks
        self.alpha = alpha
        self.embedder = embedder or HashingEmbedder()
        # Contextual chunks: the section heading is indexed with the text, so a
        # bullet under "Languages" or "Freelance ... Trainer" can be found by it.
        docs = [f"{c.section}. {c.text}" for c in chunks]
        self.bm25 = BM25([tokenize(d) for d in docs])
        self.matrix = self.embedder.embed(docs)

    def search(self, query: str, k: int = 5, expand: bool = True) -> list[Evidence]:
        """`query` is a skill name or free text. With expand=True every known
        skill in it is widened to its aliases ('continuous integration' ->
        'ci/cd', 'github actions', ...)."""
        text = query
        if expand:
            extra = [a for skill in ([query] + list(find_skills(query))) for a in aliases(skill)]
            text = " ".join([query] + extra)
        lexical = _minmax(self.bm25.scores(tokenize(text)))
        qvec = self.embedder.embed([text])[0]
        semantic = _minmax(self.matrix @ qvec)
        mixed = self.alpha * lexical + (1 - self.alpha) * semantic
        order = np.argsort(-mixed)[:k]
        return [Evidence(chunk_id=self.chunks[i].id, text=self.chunks[i].text, score=round(float(mixed[i]), 4))
                for i in order if mixed[i] > 0]
