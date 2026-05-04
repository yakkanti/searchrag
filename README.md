# SearchRAG 🔍

> Hybrid product search with LLM reranking and RAG — built in 2 days.

Combines BM25 keyword retrieval, dense vector search (ChromaDB), Reciprocal Rank Fusion, Claude LLM reranking, and RAG response generation into a single end-to-end pipeline.

Built to demonstrate production AI search engineering patterns used at Nike ($8B eCommerce, $150M revenue impact from AI search).

---

## Architecture

```
User Query
    │
    ├──► BM25 (keyword)  ─────────────────┐
    │                                     ▼
    └──► Vector (ChromaDB) ──► Reciprocal Rank Fusion
         (OpenAI embeddings)              │
                                          ▼
                                 LLM Reranker (Claude)
                                          │
                                          ▼
                                 RAG Answer (Claude)
```

## Benchmark

| Method                  | NDCG@5 | NDCG@10 | MRR   |
|-------------------------|--------|---------|-------|
| BM25 only               | —      | —       | —     |
| Vector only             | —      | —       | —     |
| Hybrid (RRF)            | —      | —       | —     |
| Hybrid + LLM Reranker   | —      | —       | —     |

*Run `python eval/ndcg.py` to populate this table.*

---

## Quickstart

```bash
# 1. Install
pip install -r requirements.txt

# 2. Set API keys
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."

# 3. Build vector index (one-time, ~$0.001)
python setup.py

# 4. Test pipeline in terminal
python pipeline.py "lightweight marathon shoe"

# 5. Launch UI
streamlit run app.py
```

## Run eval

```bash
python eval/ndcg.py
```
| Method                | NDCG@5 | NDCG@10 | MRR   |
|-----------------------|--------|---------|-------|
| BM25 only             | 0.336  | 0.516   | 0.562 |
| Vector only           | 0.235  | 0.418   | 0.583 |
| Hybrid (RRF)          | 0.659  | 0.729   | 1.000 |
| Hybrid + LLM Reranker | 0.515  | 0.593   | 0.625 |

Hybrid RRF delivers the strongest results — nearly 2x NDCG@5 vs BM25 alone and perfect MRR (first result is always relevant).
LLM reranking underperforms on this small dataset; expected to improve with larger product catalogs and richer reranker context.

## Stack

| Component     | Tool                          |
|---------------|-------------------------------|
| Embeddings    | OpenAI text-embedding-3-small |
| Vector store  | ChromaDB (local)              |
| Keyword       | BM25 (rank-bm25)              |
| Fusion        | Reciprocal Rank Fusion (RRF)  |
| Reranker      | Claude Sonnet                 |
| RAG           | Claude Sonnet                 |
| UI            | Streamlit                     |

## Project structure

```
searchrag/
├── data.py          50 sample products (swap for real data)
├── setup.py         One-time vector index builder
├── pipeline.py      CLI — run the full pipeline in terminal
├── app.py           Streamlit UI
├── search/
│   ├── bm25.py      BM25 keyword retrieval
│   ├── vector.py    Dense vector retrieval (ChromaDB)
│   ├── fusion.py    Reciprocal Rank Fusion
│   └── reranker.py  LLM reranking (Claude)
├── rag/
│   └── generator.py RAG response generation
└── eval/
    └── ndcg.py      NDCG@5, NDCG@10, MRR benchmark
```

---

*Built by Reddy Yakkanti — AI Search Engineer. Previously shipped hybrid search at Nike ($8B eCommerce).*
