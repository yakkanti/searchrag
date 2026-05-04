"""
eval/ndcg.py — Compare all 4 retrieval strategies with NDCG@5 and MRR

Hand-labeled relevance judgments for 8 test queries over the 50 sample products.
Run this to generate the benchmark table for your README.

Usage:
  python eval/ndcg.py
"""

import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from search.bm25     import BM25Retriever
from search.vector   import VectorRetriever
from search.fusion   import reciprocal_rank_fusion
from search.reranker import llm_rerank

# Hand-labeled: for each query, which product IDs are truly relevant?
EVAL_SET = [
    {"query": "no sweat socks",         "relevant": {"B0055X6DAS","B0743DR9KN","B0743DR9KN"}},
    {"query": "men t-shirts",         "relevant": {"B00KBZOTKG","B0BKN3J5XW","B07NHW8Z3N"}},
#    {"query": "dress pants",                  "relevant": {"p016","p017","p021"}},
#   {"query": "lounge weat",               "relevant": {"p024","p027","p028"}},
#    {"query": "compression socks for long flights",       "relevant": {"p029","p030","p031"}},
]


def dcg(relevances):
    return sum(r / math.log2(i + 2) for i, r in enumerate(relevances))

def ndcg_at_k(ids, relevant, k):
    rels   = [1.0 if i in relevant else 0.0 for i in ids[:k]]
    ideal  = [1.0] * min(len(relevant), k)
    return dcg(rels) / dcg(ideal) if ideal else 0.0

def mrr(ids, relevant):
    for i, doc_id in enumerate(ids, 1):
        if doc_id in relevant:
            return 1.0 / i
    return 0.0


def run():
    print("Loading retrievers...")
    bm25   = BM25Retriever()
    vector = VectorRetriever()

    results = {
        "BM25":                  {"n5": [], "n10": [], "mrr": []},
        "Vector":                {"n5": [], "n10": [], "mrr": []},
        "Hybrid (RRF)":          {"n5": [], "n10": [], "mrr": []},
        "Hybrid + LLM Reranker": {"n5": [], "n10": [], "mrr": []},
    }

    for item in EVAL_SET:
        q, rel = item["query"], item["relevant"]
        print(f"  Evaluating: {q}")

        b  = bm25.retrieve(q, top_k=10)
        v  = vector.retrieve(q, top_k=10)
        h  = reciprocal_rank_fusion([b, v], top_k=10)
        lr = llm_rerank(q, h[:10], top_k=10)

        for name, res in [("BM25",b),("Vector",v),("Hybrid (RRF)",h),("Hybrid + LLM Reranker",lr)]:
            ids = [r["id"] for r in res]
            results[name]["n5"].append(ndcg_at_k(ids, rel, 5))
            results[name]["n10"].append(ndcg_at_k(ids, rel, 10))
            results[name]["mrr"].append(mrr(ids, rel))

    def avg(lst): return round(sum(lst)/len(lst), 3) if lst else 0

    print(f"\n{'='*58}")
    print(f"{'Method':<28} {'NDCG@5':>8} {'NDCG@10':>8} {'MRR':>8}")
    print(f"{'-'*58}")
    for name, m in results.items():
        print(f"{name:<28} {avg(m['n5']):>8.3f} {avg(m['n10']):>8.3f} {avg(m['mrr']):>8.3f}")
    print(f"{'='*58}")
    print("\nPaste this table into your README!")


if __name__ == "__main__":
    run()
