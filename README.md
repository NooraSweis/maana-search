# Ma'na (معنى) — Arabic Semantic Search That Understands Palestinian Dialect

[![CI](https://github.com/NooraSweis/maana-search/actions/workflows/ci.yml/badge.svg)](https://github.com/NooraSweis/maana-search/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

> Search by meaning, not by words. Ask "بدي أرجّع المصاري" and get "سياسة استرداد المبلغ".

<!-- After you run the app, add a screenshot: save it as docs/screenshot.png and uncomment the next line -->
<!-- ![Ma'na demo](docs/screenshot.png) -->

## 1. Introduction

The continuous growth of online services has made the search box the first place people go for help. In Palestine, more stores and service providers now answer customer questions through a website FAQ. However, these FAQs are written in Modern Standard Arabic (MSA), while people ask in the way they speak every day, in Palestinian Arabic.

For example, a customer may type "بدي أرجّع المصاري" ("I want my money back"). The answer exists on the site under "ما هي سياسة استرداد المبلغ؟", but the two sentences share no words. A normal keyword search returns nothing, and the customer leaves or calls customer service. There is no simple open-source example in our community that shows how to close this gap between dialect questions and MSA answers.

In this project we built Ma'na, a small and complete search application that finds answers by meaning. We also measured how much meaning-based search helps compared with keyword search on real Palestinian-dialect questions.

## 2. Objectives

1. To build a search service that returns the right MSA answer for a question written in Palestinian Arabic.
2. To compare three methods side by side: keyword search, semantic search and hybrid search.
3. To measure the difference with standard retrieval metrics on a labeled set of dialect queries.
4. To provide a clean, tested and containerized backend that anyone can run or extend with their own FAQ.

## 3. How It Works

In this section we explain the three search methods that Ma'na compares.

**Keyword search (BM25).** BM25 is a ranking function that scores a document by how many query words it contains, giving more weight to rare words [1]. We use it as our baseline after light Arabic normalization (removing diacritics, unifying "أ/إ/آ" to "ا", removing "ال"). For example, "قديش أجرة التوصيل" matches the delivery-cost answer because both contain "التوصيل".

**Semantic search (embeddings).** An embedding model turns any text into a list of numbers (a vector) that represents its meaning [2]. Texts with close meanings get close vectors, and texts with different meanings get distant vectors. We use the multilingual E5 model [3] to embed every FAQ once. At search time we embed the question and return the FAQs with the highest cosine similarity. This is how "بدي أرجّع المصاري" finds "سياسة استرداد المبلغ" without any shared word.

**Hybrid search (Reciprocal Rank Fusion).** Reciprocal Rank Fusion (RRF) merges several ranked lists by giving each item a score of 1/(60 + rank) in every list [4]. We use it to combine the keyword and semantic rankings, so an answer that ranks high in either list rises to the top.

```
question ──► normalize ──► BM25 ───────────────┐
    │                                          ├──► RRF ──► top answers
    └──────► E5 embedding ──► cosine search ───┘
```

## 4. Dataset

1. **Knowledge base** (`data/faq.json`): 40 FAQ entries in MSA for an online store that delivers across the West Bank (returns, delivery, payment, orders, account, offers, products and customer service).
2. **Evaluation set** (`data/eval_queries.json`): 50 questions written in Palestinian Arabic, each labeled with the FAQ id(s) that answer it. We wrote them the way people really type: "قديش", "بدي", "مش زابط", "الشوفير", "ابلكيشن".

## 5. Results

We ran `python scripts/evaluate.py` on the 50 dialect queries. Recall@k is the share of queries whose correct answer appears in the top k results. MRR is the mean reciprocal rank of the first correct answer.

| Method | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| Keyword (BM25) | 0.22 | 0.30 | 0.30 | 0.26 |
| Semantic (multilingual-e5-small) | _run eval_ | _run eval_ | _run eval_ | _run eval_ |
| Hybrid (RRF) | _run eval_ | _run eval_ | _run eval_ | _run eval_ |

Keyword search returns no result at all for 28 of the 50 dialect questions (56%), because they share no words with the MSA answers, and it misses the right answer in the top 5 for 70% of them. This is the gap that semantic search is built to close.

## 6. Running the Project

### Option A: with Python (Windows, macOS or Linux)

```bash
git clone https://github.com/NooraSweis/maana-search.git
cd maana-search
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS:    source .venv/bin/activate
pip install -r requirements.txt
uvicorn maana.api:app --reload
```

Then open <http://127.0.0.1:8000>. The first start downloads the model (about 470 MB) and embeds the FAQ. Later starts use the cached vectors in `.cache/`.

### Option B: with Docker

```bash
docker build -t maana-search .
docker run -p 8000:8000 maana-search
```

### Run the evaluation and the tests

```bash
python scripts/evaluate.py
python scripts/evaluate.py --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
pip install -r requirements-dev.txt && pytest
```

The tests use a small fake embedder, so they run in under a second with no model download. GitHub Actions runs them on every push.

## 7. API

| Endpoint | Description |
|---|---|
| `GET /api/search?q=...&mode=semantic&k=5` | Search with one method: `keyword`, `semantic` or `hybrid` |
| `GET /api/compare?q=...&k=3` | Return the results of all three methods together |
| `GET /health` | Health check |
| `GET /docs` | Interactive API documentation (Swagger) |

Example:

```bash
curl "http://127.0.0.1:8000/api/search?q=بدي%20أرجّع%20المصاري&mode=semantic&k=1"
```

## 8. Project Structure

```
maana/
  normalize.py   Arabic normalization and tokenization
  keyword.py     BM25 baseline
  semantic.py    Embedding model wrapper and vector index (with on-disk cache)
  engine.py      Keyword, semantic and hybrid modes + RRF
  api.py         FastAPI backend
  static/        Web page (RTL) that shows the three methods side by side
data/            FAQ knowledge base and dialect evaluation set
scripts/         Evaluation script
tests/           Unit and API tests
```

To use your own FAQ, replace `data/faq.json` with entries in the same format (`id`, `category`, `question`, `answer`). The vectors are rebuilt automatically when the data changes.

## 9. Future Work

1. To add more Palestinian Arabic queries and other dialects (Levantine, Gulf, Egyptian) to the evaluation set.
2. To fine-tune the embedding model on dialect–MSA question pairs.
3. To add a re-ranking step with a cross-encoder for the top results.
4. To store vectors in a vector database (such as pgvector) for large knowledge bases.

## 10. Conclusion

Ma'na shows that people do not need to change the way they speak to find an answer. By searching by meaning instead of by words, a Palestinian customer can ask in their own dialect and still reach the right answer, which saves their time and saves the business many repeated support calls.

## References

[1] S. Robertson and H. Zaragoza, "The probabilistic relevance framework: BM25 and beyond," *Foundations and Trends in Information Retrieval*, vol. 3, no. 4, pp. 333–389, 2009, doi: 10.1561/1500000019.

[2] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in *Proc. EMNLP-IJCNLP*, 2019, pp. 3982–3992, doi: 10.18653/v1/D19-1410.

[3] L. Wang, N. Yang, X. Huang, L. Yang, R. Majumder, and F. Wei, "Multilingual E5 text embeddings: A technical report," arXiv:2402.05672, 2024, doi: 10.48550/arXiv.2402.05672.

[4] G. V. Cormack, C. L. A. Clarke, and S. Buettcher, "Reciprocal rank fusion outperforms Condorcet and individual rank learning methods," in *Proc. 32nd ACM SIGIR*, 2009, pp. 758–759, doi: 10.1145/1571941.1572114.

## License

MIT © 2026 Noora Sweis
