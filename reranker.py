"""
Reranker using BGE reranker.
Reranks candidate chunks and returns top relevant articles.
"""

from typing import Any

from FlagEmbedding import FlagReranker

from config import TOP_K_RERANK

THRESHOLD = 0.15


class LegalReranker:
    """BGE reranker for legal relevance."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base", top_k: int = TOP_K_RERANK):
        self.model = FlagReranker(model_name, use_fp16=True)
        self.top_k = top_k

    def rerank(
        self,
        query: str,
        chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Rerank chunks by relevance to query.
        Returns top_k most relevant articles.
        """
        if not chunks:
            return []

        pairs = [[query, c["text"]] for c in chunks]
        scores = self.model.compute_score(pairs)
        if isinstance(scores, (int, float)):
            scores = [float(scores)]

        ranked = list(zip(scores, chunks))
        ranked.sort(key=lambda x: x[0], reverse=True)
        ranked = [(score, chunk) for score, chunk in ranked if score > THRESHOLD]

        for score, chunk in ranked[:5]:
            print(f"Score: {score}, Article: {chunk['metadata'].get('article_number')}")

        return [c for _, c in ranked[: self.top_k]]
