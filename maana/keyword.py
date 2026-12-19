"""Keyword search baseline: BM25 over normalized Arabic tokens."""

from rank_bm25 import BM25Okapi

from .data import FAQ
from .normalize import tokenize


class KeywordIndex:
    def __init__(self, faqs: list[FAQ]):
        self.faqs = faqs
        self.bm25 = BM25Okapi([tokenize(f.text) for f in faqs])

    def search(self, query: str, k: int = 5) -> list[tuple[FAQ, float]]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        # A score of 0 means not a single shared word: keyword search found nothing.
        return [(self.faqs[i], float(scores[i])) for i in ranked[:k] if scores[i] > 0]
