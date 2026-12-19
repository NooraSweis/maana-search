"""Fast tests that run without downloading a model.

We use a tiny fake embedder (bag of normalized words hashed into a vector) so
CI checks the whole pipeline in seconds.
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from maana import api
from maana.data import load_eval_queries, load_faqs
from maana.engine import Mode, SearchEngine, reciprocal_rank_fusion
from maana.normalize import normalize, tokenize


class FakeEmbedder:
    name = "fake"
    dim = 256

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in tokenize(text):
            v[hash(tok) % self.dim] += 1.0
        return v

    def embed_queries(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_documents(self, texts):
        return np.stack([self._vec(t) for t in texts])


@pytest.fixture(scope="module")
def engine():
    return SearchEngine(load_faqs(), FakeEmbedder(), use_cache=False)


def test_normalize_unifies_letter_forms():
    assert normalize("أَرْجِعُ المَبْلَغ") == "ارجع المبلغ"
    assert normalize("مُستشفى") == "مستشفي"
    assert normalize("سياسةـــ") == "سياسه"


def test_tokenize_strips_article_and_stopwords():
    assert tokenize("ما هي سياسة الاسترداد؟") == ["هي", "سياسه", "استرداد"]


def test_data_files_are_consistent():
    faqs = load_faqs()
    ids = {f.id for f in faqs}
    assert len(ids) == len(faqs)
    for q in load_eval_queries():
        assert set(q["relevant"]) <= ids, q


@pytest.mark.parametrize("mode", list(Mode))
def test_each_mode_returns_ranked_results(engine, mode):
    results = engine.search("ما هي تكلفة الشحن", mode, k=3)
    assert results and results[0][0].id == 6
    assert len(results) <= 3


def test_keyword_search_finds_nothing_without_shared_words(engine):
    assert engine.search("بدي ازززز", Mode.keyword) == []


def test_rrf_rewards_items_ranked_high_in_both_lists():
    faqs = load_faqs()[:3]
    a, b, c = faqs
    fused = reciprocal_rank_fusion([[a, b, c], [b, a, c]])
    assert {fused[0][0].id, fused[1][0].id} == {a.id, b.id}
    assert fused[-1][0].id == c.id


def test_api(engine, monkeypatch):
    monkeypatch.setattr(api, "get_engine", lambda: engine)
    client = TestClient(api.app)
    assert client.get("/health").json()["status"] == "ok"
    r = client.get("/api/search", params={"q": "كيف ألغي طلبي", "mode": "hybrid", "k": 2})
    assert r.status_code == 200
    assert r.json()["results"][0]["id"] == 18
    r = client.get("/api/compare", params={"q": "كوبون الخصم"})
    assert set(r.json()) == {"query", "keyword", "semantic", "hybrid"}
    assert client.get("/api/search", params={"q": ""}).status_code == 422
    assert "معنى" in client.get("/").text
