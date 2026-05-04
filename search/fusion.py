"""search/fusion.py — Reciprocal Rank Fusion"""


def reciprocal_rank_fusion(result_lists: list[list[dict]], k: int = 60, top_k: int = 10) -> list[dict]:
    """Merge ranked lists using RRF. Scale-invariant — works across BM25 and vector scores."""
    scores: dict[str, float] = {}
    docs:   dict[str, dict]  = {}

    for result_list in result_lists:
        for rank, doc in enumerate(result_list, start=1):
            doc_id = doc["id"]
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            if doc_id not in docs:
                docs[doc_id] = doc

    ranked = sorted(scores, key=lambda i: scores[i], reverse=True)[:top_k]
    results = []
    for rank, doc_id in enumerate(ranked, start=1):
        doc = docs[doc_id].copy()
        doc["rrf_score"] = round(scores[doc_id], 6)
        doc["rrf_rank"]  = rank
        results.append(doc)
    return results
