"""FastAPI backend.

Run locally:  uvicorn maana.api:app --reload
Then open:    http://127.0.0.1:8000
"""

import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import __version__
from .engine import Mode, SearchEngine
from .semantic import DEFAULT_MODEL, SentenceTransformerEmbedder

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Ma'na — Arabic Semantic Search",
    description="Search by meaning, not by words. Compares keyword, semantic and hybrid search.",
    version=__version__,
)


class Hit(BaseModel):
    id: int
    category: str
    question: str
    answer: str
    score: float


class SearchResponse(BaseModel):
    query: str
    mode: Mode
    results: list[Hit]


class CompareResponse(BaseModel):
    query: str
    keyword: list[Hit]
    semantic: list[Hit]
    hybrid: list[Hit]


@lru_cache(maxsize=1)
def get_engine() -> SearchEngine:
    model = os.getenv("MAANA_MODEL", DEFAULT_MODEL)
    return SearchEngine(embedder=SentenceTransformerEmbedder(model))


def _hits(pairs) -> list[Hit]:
    return [Hit(id=f.id, category=f.category, question=f.question, answer=f.answer,
                score=round(s, 4)) for f, s in pairs]


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.get("/api/search", response_model=SearchResponse)
def search(q: str = Query(..., min_length=1, max_length=300),
           mode: Mode = Mode.semantic,
           k: int = Query(5, ge=1, le=20)):
    return SearchResponse(query=q, mode=mode, results=_hits(get_engine().search(q, mode, k)))


@app.get("/api/compare", response_model=CompareResponse)
def compare(q: str = Query(..., min_length=1, max_length=300), k: int = Query(3, ge=1, le=10)):
    engine = get_engine()
    return CompareResponse(
        query=q,
        keyword=_hits(engine.search(q, Mode.keyword, k)),
        semantic=_hits(engine.search(q, Mode.semantic, k)),
        hybrid=_hits(engine.search(q, Mode.hybrid, k)),
    )


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")
