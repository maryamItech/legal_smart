"""
Configuration for the Arabic Legal RAG system.
"""

import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
VECTOR_DB_PATH = BASE_DIR / "vector_db"
PDF_PATH = DATA_DIR / "civil_law.pdf"

# Embedding model
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
EMBEDDING_DIM = 1024  # multilingual-e5-large dimension

# Reranker model
RERANKER_MODEL = "BAAI/bge-reranker-base"

# ChromaDB
CHROMA_COLLECTION_NAME = "syrian_civil_law"

# OpenRouter - base URL (OpenAI-compatible, client appends /chat/completions)
# Direct endpoint: https://openrouter.ai/api/v1/chat/completions
OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct")
# Retrieval
TOP_K_VECTOR = int(os.getenv("TOP_K_VECTOR", "12"))
TOP_K_BM25 = int(os.getenv("TOP_K_BM25", "12"))
TOP_K_HYBRID = int(os.getenv("TOP_K_HYBRID", "12"))
TOP_K_RERANK = int(os.getenv("TOP_K_RERANK", "3"))

# Debug flags
DEBUG = True
DEBUG_RETRIEVAL = True
DEBUG_INGEST = True

# Legal article pattern
ARTICLE_PATTERN = r"(المادة\s+\d+)"
