"""Semantic-vector retrieval channel (FAISS)."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from chronomemory.core.models import RetrievalHit
from chronomemory.core.types import rrf_score
from chronomemory.embedding import BaseEmbedder
from chronomemory.storage import FAISSStore


class SemanticRetriever:
    CHANNEL = "semantic"

    def __init__(self, index: FAISSStore, embedder: BaseEmbedder) -> None:
        self.index = index
        self.embedder = embedder

    def search(self, query: str, k: int = 10) -> list[RetrievalHit]:
        if self.index.size == 0:
            return []
        vec = self.embedder.embed(query)
        results = self.index.search(vec, k=k)
        hits: list[RetrievalHit] = []
        for rank, (mid, score) in enumerate(results):
            if not mid:
                continue
            hits.append(
                RetrievalHit(
                    memory_id=mid,
                    layer="",  # filled in by the dispatcher
                    content="",
                    score=float(score),
                    channel=self.CHANNEL,
                    rank=rank,
                    rrf_score=rrf_score(rank),
                )
            )
        return hits
