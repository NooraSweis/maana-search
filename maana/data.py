"""Loading the FAQ knowledge base and the evaluation queries."""

import json
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class FAQ:
    id: int
    category: str
    question: str
    answer: str

    @property
    def text(self) -> str:
        """The text we index: question and answer together."""
        return f"{self.question} {self.answer}"


def load_faqs(path: Path | str | None = None) -> list[FAQ]:
    path = Path(path) if path else DATA_DIR / "faq.json"
    with open(path, encoding="utf-8") as f:
        return [FAQ(**row) for row in json.load(f)]


def load_eval_queries(path: Path | str | None = None) -> list[dict]:
    path = Path(path) if path else DATA_DIR / "eval_queries.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)
