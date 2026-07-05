"""L3 — Lifetime Memory.

Compressed monthly snapshots of L2 knowledge. Not part of the daily
retrieval path; only loaded into L2 on demand (e.g. when a concept the
user is asking about hasn't been seen for a long time).
"""
from __future__ import annotations

import time
from typing import Sequence

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.core.models import LifetimeSnapshot, SemanticMemory
from chronomemory.core.types import now
from chronomemory.embedding import BaseEmbedder
from chronomemory.storage import FAISSStore, SQLiteStore


class L3LifetimeMemory:
    """Lifetime memory layer (L3)."""

    def __init__(
        self,
        config: ChronoMemoryConfig,
        sqlite: SQLiteStore,
        faiss: FAISSStore,
        embedder: BaseEmbedder,
    ) -> None:
        self.config = config
        self.sqlite = sqlite
        self.faiss = faiss
        self.embedder = embedder

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def archive_month(
        self,
        period_start: float,
        period_end: float,
        semantic_memories: Sequence[SemanticMemory],
        summary: str = "",
    ) -> LifetimeSnapshot:
        """Compress a month's worth of L2 knowledge into a snapshot."""
        if not summary:
            summary = self._auto_summary(semantic_memories)
        snap = LifetimeSnapshot(
            period_start=period_start,
            period_end=period_end,
            summary=summary,
            concept_count=len({m.concept for m in semantic_memories}),
            memory_ids=[m.memory_id for m in semantic_memories],
        )
        self.sqlite.add_lifetime(snap)
        return snap

    def list_snapshots(self) -> list[LifetimeSnapshot]:
        return self.sqlite.list_lifetimes()

    def recall_into_l2(self, snapshot: LifetimeSnapshot) -> list[str]:
        """Load a snapshot's memories back into the searchable FAISS index.

        Returns the list of memory_ids re-loaded.  Use this when an L2
        query misses but a user might be asking about an old concept.
        """
        reloaded: list[str] = []
        for mid in snapshot.memory_ids:
            mem = self.sqlite.get_semantic(mid)
            if not mem:
                continue
            # add to FAISS if missing
            try:
                self.faiss.add(self.embedder.embed(mem.content), mem.memory_id)
                reloaded.append(mid)
            except Exception:
                continue
        return reloaded

    # ------------------------------------------------------------------
    @staticmethod
    def _auto_summary(memories: Sequence[SemanticMemory]) -> str:
        if not memories:
            return "(empty snapshot)"
        concepts = sorted({m.concept for m in memories})[:20]
        return f"Concepts: {', '.join(concepts)}"
