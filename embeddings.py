"""
Embeddings for Arabic legal passages and queries.
Uses SentenceTransformers with multilingual-e5-large.
"""

from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL


class ArabicEmbedder:
    """Embedder for Arabic legal text with E5 prefix convention."""

    PASSAGE_PREFIX = "passage: "
    QUERY_PREFIX = "query: "

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.model = SentenceTransformer(model_name)

    def encode_passages(self, texts: list[str], batch_size: int = 32, show_progress: bool = True):
        """Encode passages with 'passage:' prefix."""
        prefixed = [self.PASSAGE_PREFIX + t for t in texts]
        return self.model.encode(prefixed, batch_size=batch_size, show_progress_bar=show_progress)

    def encode_query(self, query: str):
        """Encode a single query with 'query:' prefix."""
        prefixed = self.QUERY_PREFIX + query
        return self.model.encode([prefixed])[0]
