"""search/reranker.py — LLM reranking with Claude"""

import os
import json
import anthropic

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

PROMPT = """You are a product search relevance expert.

User searched for: "{query}"

Rerank these {n} products from most to least relevant for this exact query.
Consider: semantic match, user intent, specific attributes mentioned (price, width, weight, use case).

Products:
{products}

Return ONLY a JSON array of IDs, most relevant first. Example: ["p003","p001","p002"]
No explanation. Just the JSON array."""


def llm_rerank(query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
    if not candidates:
        return []

    id_to_doc = {d["id"]: d for d in candidates}
    products_text = "\n".join([
        f'- id:{d["id"]} | {d["title"]} | ${d["price"]} | {d["category"]} | rating:{d["rating"]}'
        for d in candidates
    ])

    try:
        resp = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=256,
            messages=[{"role": "user", "content": PROMPT.format(
                query=query, n=len(candidates), products=products_text
            )}],
        )
        reranked_ids = json.loads(resp.content[0].text.strip())
    except Exception as e:
        print(f"  Reranker fallback ({e})")
        return candidates[:top_k]

    results = []
    for rank, doc_id in enumerate(reranked_ids[:top_k], start=1):
        if doc_id in id_to_doc:
            doc = id_to_doc[doc_id].copy()
            doc["llm_rank"] = rank
            results.append(doc)
    return results
