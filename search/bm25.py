"""search/bm25.py — BM25 keyword retrieval"""

from rank_bm25 import BM25Okapi
from data import PRODUCTS


class BM25Retriever:
    def __init__(self):
        corpus = [f"{p['title']} {p['category']} {p['text']}".lower().split()
                  for p in PRODUCTS]
        self.bm25 = BM25Okapi(corpus)

    def retrieve(self, query: str, top_k: int = 20) -> list[dict]:
        scores = self.bm25.get_scores(query.lower().split())
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        results = []
        for rank, idx in enumerate(ranked):
            doc = PRODUCTS[idx].copy()
            doc["bm25_score"] = round(float(scores[idx]), 4)
            doc["bm25_rank"]  = rank + 1
            results.append(doc)
        return results
