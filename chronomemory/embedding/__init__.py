"""Embedding backends for ChronoMemory.

Auto-selects a ``sentence-transformers`` model when available, otherwise
falls back to a dependency-free deterministic hash embedder.
"""
from chronomemory.embedding.embedder import (
    BaseEmbedder,
    HashEmbedder,
    SentenceTransformerEmbedder,
    build_embedder,
)

__all__ = [
    "BaseEmbedder",
    "HashEmbedder",
    "SentenceTransformerEmbedder",
    "build_embedder",
]
