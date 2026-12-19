"""One entry point for the three search modes: keyword, semantic and hybrid."""

from enum import Enum

from .data import FAQ, load_faqs
from .keyword import KeywordIndex
from .semantic import Embedder, SemanticIndex, SentenceTransformerEmbedder


class Mode(str, Enum):
    keyword = "keyword"
    semantic = "semantic"
    hybrid = "hybrid"


def reciprocal_rank_fusion(rankings: list[list[FAQ]], k: int = 60) -> list[tuple[FAQ, float]]:
    """Merge several ranked lists. An FAQ ranked high in any list rises to the top."""
    scores: dict[int, float] = {}
    by_id: dict[int, FAQ] = {}
    for ranking in rankings:
        for rank, faq in enumerate(ranking):
            scores[faq.id] = scores.get(faq.id, 0.0) + 1.0 / (k + rank + 1)
            by_id[faq.id] = faq
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [(by_id[i], scores[i]) for i in ordered]


class SearchEngine:
    def __init__(self, faqs: list[FAQ] | None = None, embedder: Embedder | None = None,
                 use_cache: bool = True):
        self.faqs = faqs or load_faqs()
        self.embedder = embedder or SentenceTransformerEmbedder()
        self.keyword = KeywordIndex(self.faqs)
        self.semantic = SemanticIndex(self.faqs, self.embedder, use_cache=use_cache)

    def search(self, query: str, mode: Mode = Mode.semantic, k: int = 5) -> list[tuple[FAQ, float]]:
        if mode == Mode.keyword:
            return self.keyword.search(query, k)
        if mode == Mode.semantic:
            return self.semantic.search(query, k)
        pool = max(k * 4, 20)
        fused = reciprocal_rank_fusion([
            [f for f, _ in self.semantic.search(query, pool)],
            [f for f, _ in self.keyword.search(query, pool)],
        ])
        return fused[:k]
