"""Compare keyword, semantic and hybrid search on Palestinian-dialect queries.

The FAQ is written in Modern Standard Arabic and every test query is written in
Palestinian Arabic, so this measures how well each method bridges the dialect gap.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from maana.data import load_eval_queries, load_faqs  # noqa: E402
from maana.engine import Mode, SearchEngine  # noqa: E402
from maana.semantic import DEFAULT_MODEL, SentenceTransformerEmbedder  # noqa: E402


def evaluate(engine: SearchEngine, queries: list[dict], ks=(1, 3, 5)) -> dict[str, dict[str, float]]:
    report = {}
    for mode in Mode:
        hits_at = {k: 0 for k in ks}
        rr_total = 0.0
        for item in queries:
            relevant = set(item["relevant"])
            ranked = [f.id for f, _ in engine.search(item["query"], mode, k=max(ks))]
            for k in ks:
                hits_at[k] += any(i in relevant for i in ranked[:k])
            rr_total += next((1 / (r + 1) for r, i in enumerate(ranked) if i in relevant), 0.0)
        n = len(queries)
        report[mode.value] = {**{f"Recall@{k}": hits_at[k] / n for k in ks}, "MRR": rr_total / n}
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    queries = load_eval_queries()
    engine = SearchEngine(load_faqs(), SentenceTransformerEmbedder(args.model))
    report = evaluate(engine, queries)

    cols = list(next(iter(report.values())).keys())
    print(f"\nModel: {args.model}   |   {len(queries)} Palestinian-dialect queries\n")
    print("| Method | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * len(cols))
    for mode, scores in report.items():
        print(f"| {mode} | " + " | ".join(f"{scores[c]:.2f}" for c in cols) + " |")


if __name__ == "__main__":
    main()
