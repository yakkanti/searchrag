"""
pipeline.py — Run the full SearchRAG pipeline from the terminal.
End of Day 1 target: this script works end to end.

Usage:
  python pipeline.py "lightweight marathon shoe"
  python pipeline.py "yoga mat non-slip thick" --pipeline bm25
  python pipeline.py "protein powder under 30 dollars" --no-rerank --no-rag
"""

import sys
import os
import time
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from search.bm25     import BM25Retriever
from search.vector   import VectorRetriever
from search.fusion   import reciprocal_rank_fusion
from search.reranker import llm_rerank
from rag.generator   import generate_response


def run(query: str, pipeline: str = "hybrid", rerank: bool = True, rag: bool = True, top_k: int = 5):
    print(f"\n{'='*60}")
    print(f"Query:    {query}")
    print(f"Pipeline: {pipeline} | rerank={rerank} | rag={rag}")
    print(f"{'='*60}")

    # ── Stage 1: Retrieval ────────────────────────────────────────────────
    t0 = time.time()
    bm25   = BM25Retriever()
    vector = VectorRetriever()

    if pipeline == "bm25":
        candidates = bm25.retrieve(query, top_k=20)
    elif pipeline == "vector":
        candidates = vector.retrieve(query, top_k=20)
    else:
        bm25_results   = bm25.retrieve(query, top_k=20)
        vector_results = vector.retrieve(query, top_k=20)
        candidates     = reciprocal_rank_fusion([bm25_results, vector_results], top_k=20)

    retrieval_ms = round((time.time() - t0) * 1000)
    print(f"\n[1] Retrieved {len(candidates)} candidates ({retrieval_ms}ms)")
    for d in candidates[:5]:
        score = d.get("rrf_score") or d.get("vector_score") or d.get("bm25_score") or 0
        print(f"    {d['id']}  score={score:.4f}  ${d['price']}  {d['title']}")

    # ── Stage 2: LLM Reranking ────────────────────────────────────────────
    if rerank:
        t1 = time.time()
        candidates = llm_rerank(query, candidates[:12], top_k=top_k)
        rerank_ms  = round((time.time() - t1) * 1000)
        print(f"\n[2] LLM reranked → top {len(candidates)} ({rerank_ms}ms)")
        for d in candidates:
            print(f"    #{d['llm_rank']}  ${d['price']}  {d['title']}")
    else:
        candidates = candidates[:top_k]
        print(f"\n[2] Reranker skipped")

    # ── Stage 3: RAG Generation ───────────────────────────────────────────
    if rag:
        t2 = time.time()
        answer   = generate_response(query, candidates)
        rag_ms   = round((time.time() - t2) * 1000)
        total_ms = round((time.time() - t0) * 1000)
        print(f"\n[3] RAG answer ({rag_ms}ms, total={total_ms}ms):")
        print(f"\n    {answer}\n")
    else:
        print("\n[3] RAG skipped\n")

    return candidates


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query",       nargs="?", default="lightweight marathon running shoe")
    parser.add_argument("--pipeline",  default="hybrid", choices=["hybrid", "bm25", "vector"])
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--no-rag",    action="store_true")
    parser.add_argument("--top-k",     type=int, default=5)
    args = parser.parse_args()

    run(args.query, pipeline=args.pipeline,
        rerank=not args.no_rerank, rag=not args.no_rag, top_k=args.top_k)
