"""
Hybrid retriever: vector search + BM25.
Merges and deduplicates results, returns top 10 candidate chunks.
"""

from typing import Any

import chromadb
from chromadb.config import Settings

from config import (
    CHROMA_COLLECTION_NAME,
    VECTOR_DB_PATH,
    TOP_K_HYBRID,
    TOP_K_VECTOR,
    TOP_K_BM25,
    DEBUG_RETRIEVAL,
)
from embeddings import ArabicEmbedder
from bm25_search import BM25Index
from utils.debug_utils import safe_print

VECTOR_WEIGHT = 0.6
BM25_WEIGHT = 0.4


class HybridRetriever:
    """Combines ChromaDB vector search and BM25 keyword search."""

    def __init__(
        self,
        embedder: ArabicEmbedder,
        bm25_index: BM25Index,
        top_k_hybrid: int = TOP_K_HYBRID,
    ):
        self.embedder = embedder
        self.bm25_index = bm25_index
        self.top_k_hybrid = top_k_hybrid
        self.chroma_client = chromadb.PersistentClient(path=str(VECTOR_DB_PATH))
        self.collection = self.chroma_client.get_collection(CHROMA_COLLECTION_NAME)

    def _normalize_scores(self, results: list[tuple[dict, float]]) -> list[tuple[dict, float]]:
        """Min-max normalize scores to [0, 1] for fusion."""
        if not results:
            return []
        scores = [r[1] for r in results]
        lo, hi = min(scores), max(scores)
        if hi - lo == 0:
            return [(r[0], 1.0) for r in results]
        return [(r[0], (r[1] - lo) / (hi - lo)) for r in results]

    def retrieve(self, query: str) -> list[dict[str, Any]]:
        """
        Hybrid retrieval: vector + BM25, merge, deduplicate, return top_k.
        """
        vector_chunks = []
        # Vector search
        q_emb = self.embedder.encode_query(query)
        vector_results = self.collection.query(
            query_embeddings=[q_emb.tolist()],
            n_results=TOP_K_VECTOR,
            include=["documents", "metadatas", "distances"],
        )
        if vector_results["documents"] and vector_results["documents"][0]:
            for i, doc in enumerate(vector_results["documents"][0]):
                dist = vector_results["distances"][0][i] if vector_results["distances"] else 0
                # Chroma uses L2; convert to similarity (lower dist = higher sim)
                score = 1.0 / (1.0 + dist)
                meta = vector_results["metadatas"][0][i] if vector_results["metadatas"] else {}
                vector_chunks.append(({"text": doc, "metadata": meta}, score))

        vector_chunks = self._normalize_scores(vector_chunks)
        if DEBUG_RETRIEVAL:
            print("\n========== DEBUG: VECTOR SEARCH ==========")
            print(f"Vector results: {len(vector_chunks)}")
            for i, (chunk, score) in enumerate(vector_chunks[:3]):
                print(f"\n--- Result {i+1} ---")
                safe_print(chunk["text"])

        # BM25 search
        bm25_results = self.bm25_index.search(query, top_k=TOP_K_BM25)
        bm25_normalized = self._normalize_scores(bm25_results)
        if DEBUG_RETRIEVAL:
            print("\n========== DEBUG: BM25 SEARCH ==========")
            for i, (chunk, score) in enumerate(bm25_normalized[:5]):
                print(f"\n--- BM25 {i+1} --- Score: {score}")
                safe_print(chunk["text"])
        # Weighted rank fusion
        seen = {}
        for rank, (chunk, _) in enumerate(vector_chunks, start=1):
            key = str(chunk["metadata"].get("article_number")) + chunk["metadata"].get("law", "")
            if key not in seen:
                seen[key] = {"chunk": chunk, "score": 0.0}
            seen[key]["score"] += VECTOR_WEIGHT * (1.0 / rank)

        for rank, (chunk, _) in enumerate(bm25_normalized, start=1):
            key = str(chunk["metadata"].get("article_number")) + chunk["metadata"].get("law", "")
            if key not in seen:
                seen[key] = {"chunk": chunk, "score": 0.0}
            seen[key]["score"] += BM25_WEIGHT * (1.0 / rank)
        # Sort by fused score, take top_k
        sorted_items = sorted(seen.values(), key=lambda x: x["score"], reverse=True)
        if DEBUG_RETRIEVAL:
            print("\n========== DEBUG: FINAL RETRIEVAL ==========")
            print(f"Final results: {len(sorted_items)}")
            for i, item in enumerate(sorted_items[:5]):
                print(f"\n--- Final {i+1} --- Score: {item['score']}")
                safe_print(item["chunk"]["text"])
        return [item["chunk"] for item in sorted_items[: self.top_k_hybrid]]
