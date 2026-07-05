"""BM25 full-text retrieval channel (SQLite FTS5)."""
from __future__ import annotations

from chronomemory.core.models import RetrievalHit
from chronomemory.core.types import rrf_score
from chronomemory.storage import SQLiteStore


class BM25Retriever:
    CHANNEL = "bm25"

    def __init__(self, store: SQLiteStore) -> None:
        self.store = store

    def search(self, query: str, k: int = 10) -> list[RetrievalHit]:
        if not query.strip():
            return []
        hits: list[RetrievalHit] = []
        for source, layer, results in (
            ("episodic", "L1", self.store.bm25_search(query, k=k)),
            ("semantic", "L2", self.store.semantic_bm25(query, k=k)),
        ):
            for rank, (mid, score) in enumerate(results):
                hits.append(
                    RetrievalHit(
                        memory_id=mid,
                        layer=layer,
                        content="",
                        score=float(score),
                        channel=self.CHANNEL,
                        rank=rank,
                        rrf_score=rrf_score(rank),
                        metadata={"source_table": source},
                    )
                )
        return hits
