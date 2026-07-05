"""L1 — Episodic Memory.

Stores the last 7-30 days of interactions with per-record emotional
labels, importance, retrieval count, and the Ebbinghaus stability
coefficient used by the decay engine.  Each record is also indexed in
SQLite FTS5 (for BM25) and FAISS (for semantic search).
"""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.core.models import (
    EpisodicMemory,
    EmotionTag,
    MemoryStatus,
)
from chronomemory.core.types import now
from chronomemory.embedding import BaseEmbedder
from chronomemory.ner import BaseEntityExtractor
from chronomemory.storage import FAISSStore, SQLiteStore


class L1EpisodicMemory:
    """Episodic memory layer (L1)."""

    def __init__(
        self,
        config: ChronoMemoryConfig,
        sqlite: SQLiteStore,
        faiss: FAISSStore,
        embedder: BaseEmbedder,
        extractor: BaseEntityExtractor,
    ) -> None:
        self.config = config
        self.sqlite = sqlite
        self.faiss = faiss
        self.embedder = embedder
        self.extractor = extractor

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def add(
        self,
        content: str,
        session_id: str,
        emotion: str = EmotionTag.NEUTRAL.value,
        importance: float = 0.5,
        entities: list[str] | None = None,
        metadata: dict | None = None,
        project_id: str | None = None,
        window_title: str | None = None,
        file_path: str | None = None,
    ) -> EpisodicMemory:
        # BUG FIX: previously used `entities or self.extractor.extract(content)`,
        # which meant an empty list (e.g. ``entities=[]``) — the *explicit*
        # "no entities" signal from the caller — still triggered a jieba load.
        # Switch to ``is None`` so empty list is preserved as-is.
        if entities is None:
            entities = self.extractor.extract(content)
        # BUG FIX: tolerate None importance
        if importance is None or not isinstance(importance, (int, float)):
            importance = 0.5
        mem = EpisodicMemory(
            content=content,
            session_id=session_id,
            timestamp=now(),
            last_retrieved_at=now(),
            emotion=emotion,
            importance=max(0.0, min(1.0, float(importance))),
            entity_refs=entities,
            metadata=metadata or {},
            stability=self.config.l1_initial_stability,
            status=MemoryStatus.ACTIVE.value,
            # BUG FIX: previously the project_id / window_title / file_path
            # from engine.remember() were silently dropped — the
            # EpisodicMemory defaults left them None. The predictive
            # engine's rhythm learning then had no way to recover them
            # from the stored episode. Pass them through here.
            project_id=project_id,
            window_title=window_title,
            file_path=file_path,
        )
        # persist
        self.sqlite.add_episodic(mem)
        # embed & index
        vec = self.embedder.embed(content)
        self.faiss.add(vec, mem.memory_id)
        return mem

    def get(self, memory_id: str) -> EpisodicMemory | None:
        return self.sqlite.get_episodic(memory_id)

    def update_status(self, memory_ids: Sequence[str], status: str) -> None:
        self.sqlite.update_episodic_status(memory_ids, status)
        if status in (MemoryStatus.ARCHIVED.value, MemoryStatus.DECAYED.value):
            for mid in memory_ids:
                self.faiss.remove(mid)

    def all_active(self, limit: int | None = None) -> list[EpisodicMemory]:
        return self.sqlite.all_episodic(status=MemoryStatus.ACTIVE.value, limit=limit)

    def count_active(self) -> int:
        return len(self.all_active())

    def record_retrieval(self, memory_id: str, new_stability: float) -> None:
        self.sqlite.update_episodic_retrieval(memory_id, new_stability)
