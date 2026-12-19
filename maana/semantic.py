"""Semantic search: embeddings + cosine similarity.

Every FAQ is turned into a vector once. At query time we embed the query and
return the FAQs whose vectors are closest to it (the "meaning fingerprint").
"""

import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np

from .data import FAQ

DEFAULT_MODEL = "intfloat/multilingual-e5-small"
CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"


class Embedder(Protocol):
    name: str

    def embed_queries(self, texts: list[str]) -> np.ndarray: ...

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Wraps any sentence-transformers model.

    E5 models expect "query: " and "passage: " prefixes, so we add them
    automatically when the model name contains "e5".
    """

    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name)
        self._e5 = "e5" in model_name.lower()

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"query: {t}" if self._e5 else t for t in texts])

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"passage: {t}" if self._e5 else t for t in texts])


def _normalize_rows(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.clip(norms, 1e-12, None)


class SemanticIndex:
    def __init__(self, faqs: list[FAQ], embedder: Embedder, use_cache: bool = True):
        self.faqs = faqs
        self.embedder = embedder
        self.vectors = self._load_or_build(use_cache)

    def _load_or_build(self, use_cache: bool) -> np.ndarray:
        texts = [f.text for f in self.faqs]
        key = hashlib.sha1((self.embedder.name + "\n".join(texts)).encode("utf-8")).hexdigest()[:16]
        path = CACHE_DIR / f"faq_vectors_{key}.npy"
        if use_cache and path.exists():
            return np.load(path)
        vectors = _normalize_rows(np.asarray(self.embedder.embed_documents(texts), dtype=np.float32))
        if use_cache:
            CACHE_DIR.mkdir(exist_ok=True)
            np.save(path, vectors)
        return vectors

    def search(self, query: str, k: int = 5) -> list[tuple[FAQ, float]]:
        if not query.strip():
            return []
        q = _normalize_rows(np.asarray(self.embedder.embed_queries([query]), dtype=np.float32))[0]
        scores = self.vectors @ q  # cosine similarity, since all vectors have length 1
        top = np.argsort(-scores)[:k]
        return [(self.faqs[i], float(scores[i])) for i in top]
