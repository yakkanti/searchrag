"""rag/generator.py — RAG response generation with Claude"""

import os
import anthropic

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

SYSTEM = "You are a concise, helpful product search assistant. Answer based only on the products provided. Don't make up specs or prices."

PROMPT = """User searched for: "{query}"

Top matching products:
{context}

Give a 2-3 sentence helpful response: which product(s) best match and why. Be specific about features relevant to the query."""


def generate_response(query: str, results: list[dict]) -> str:
    if not results:
        return "No matching products found. Try different search terms."

    context = "\n".join([
        f"{i+1}. {d['title']} — ${d['price']} — Rating: {d['rating']}/5\n   {d.get('text','')[:200]}"
        for i, d in enumerate(results[:5])
    ])

    resp = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=512,
        system=SYSTEM,
        messages=[{"role": "user", "content": PROMPT.format(query=query, context=context)}],
    )
    return resp.content[0].text.strip()
