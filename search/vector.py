"""
search/vector.py — Dense vector retrieval via ChromaDB (local, no account needed)

ChromaDB runs in-memory or persists to disk. Zero setup — just pip install.
Embeddings generated via OpenAI text-embedding-3-small.
"""

import os
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from data import PRODUCTS

CHROMA_PATH  = "./storage/chroma"
COLLECTION   = "products"
EMBED_MODEL  = "text-embedding-3-small"


class VectorRetriever:
    def __init__(self):
        ef = OpenAIEmbeddingFunction(
            api_key=os.environ["OPENAI_API_KEY"],
            model_name=EMBED_MODEL,
        )
        self.client = chromadb.PersistentClient(path=CHROMA_PATH)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION,
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )

    def build_index(self, force: bool = False):
        """Embed and index all products. Skip if already indexed."""
        existing = self.collection.count()
        if existing >= len(PRODUCTS) and not force:
            print(f"  Vector index already has {existing} products — skipping.")
            return

        print(f"  Embedding {len(PRODUCTS)} products via OpenAI...")
        self.collection.upsert(
            ids=[p["id"] for p in PRODUCTS],
            documents=[f"{p['title']} {p['category']} {p['text']}" for p in PRODUCTS],
            metadatas=[{
                "title":    p["title"],
                "category": p["category"],
                "price":    p["price"],
                "rating":   p["rating"],
            } for p in PRODUCTS],
        )
        print(f"  Indexed {len(PRODUCTS)} products.")

    def retrieve(self, query: str, top_k: int = 20) -> list[dict]:
        results = self.collection.query(query_texts=[query], n_results=min(top_k, len(PRODUCTS)))
        docs = []
        for rank, (doc_id, doc_text, meta, dist) in enumerate(zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )):
            # ChromaDB cosine distance: 0=identical, 2=opposite → convert to similarity
            score = round(1 - dist, 4)
            docs.append({
                "id":           doc_id,
                "title":        meta["title"],
                "category":     meta["category"],
                "price":        meta["price"],
                "rating":       meta["rating"],
                "text":         doc_text,
                "vector_score": score,
                "vector_rank":  rank + 1,
            })
        return docs
