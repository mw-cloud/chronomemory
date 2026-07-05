"""L2 — Semantic Memory.

Permanent knowledge graph built from L1 replay. Each semantic record
carries a ``version`` and ``parent_version_id`` so the system can
track semantic drift over time.
"""
from __future__ import annotations

from typing import Sequence

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.core.models import SemanticMemory
from chronomemory.embedding import BaseEmbedder
from chronomemory.storage import FAISSStore, GraphStore, SQLiteStore


class L2SemanticMemory:
    """Semantic memory layer (L2)."""

    def __init__(
        self,
        config: ChronoMemoryConfig,
        sqlite: SQLiteStore,
        faiss: FAISSStore,
        graph: GraphStore,
        embedder: BaseEmbedder,
    ) -> None:
        self.config = config
        self.sqlite = sqlite
        self.faiss = faiss
        self.graph = graph
        self.embedder = embedder

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def add(self, mem: SemanticMemory, persist: bool = True) -> SemanticMemory:
        # Avoid duplicating an identical concept+content at the same version
        latest = self.sqlite.latest_semantic_for_concept(mem.concept)
        if (
            latest is not None
            and latest.content.strip() == mem.content.strip()
            and latest.version == mem.version
        ):
            return latest
        # BUG FIX: when the caller doesn't supply an explicit
        # ``parent_version_id`` and there is already a latest
        # version of the concept, auto-increment the version and
        # chain it — otherwise the demo's "v1 → v2 → v3" semantic
        # version chain would all end up at version=1.
        if latest is not None and mem.parent_version_id is None:
            mem.version = latest.version + 1
            mem.parent_version_id = latest.memory_id
        self.sqlite.add_semantic(mem)
        # FAISS index
        self.faiss.add(self.embedder.embed(mem.content), mem.memory_id)
        # Graph nodes/edges
        self._attach_to_graph(mem)
        # BUG FIX: graph.persist() is O(graph_size); calling it on
        # every L2 add makes the loop O(N²) — measured at 44s for
        # 5000 L2 entries.  When called in a batch (replay, import),
        # pass ``persist=False`` and call ``self.commit_graph()`` once
        # at the end.
        if persist:
            self.graph.persist()
        return mem

    def add_batch(self, mems: list[SemanticMemory]) -> list[SemanticMemory]:
        """Add many L2 entries and persist the graph exactly once.

        Returns the resulting list (any deduped items are returned
        instead of the input duplicates).
        """
        # BUG FIX: critical perf path. Previously each ``l2.add``
        # called graph.persist() independently, which is O(N) per
        # call and O(N²) for the whole batch. This wrapper amortises
        # the cost to a single persist at the end.
        results: list[SemanticMemory] = []
        for m in mems:
            results.append(self.add(m, persist=False))
        self.graph.persist()
        return results

    def commit_graph(self) -> None:
        """Persist the graph explicitly (e.g. after a batch of L2 adds)."""
        self.graph.persist()

    def _attach_to_graph(self, mem: SemanticMemory) -> None:
        self.graph.add_node(mem.concept, type="concept", memory_id=mem.memory_id)
        for ent in mem.entities:
            self.graph.add_node(ent, type="entity")
            self.graph.add_edge(mem.concept, "mentions", ent, source=mem.memory_id)
        for rel in mem.relations:
            if not isinstance(rel, dict):
                continue
            s = rel.get("subject")
            p = rel.get("predicate")
            o = rel.get("object")
            if not (s and p and o):
                continue
            self.graph.add_edge(s, p, o, source=mem.memory_id)

    def get(self, memory_id: str) -> SemanticMemory | None:
        return self.sqlite.get_semantic(memory_id)

    def all(self, concept: str | None = None) -> list[SemanticMemory]:
        return self.sqlite.all_semantic(concept=concept)

    def latest(self, concept: str) -> SemanticMemory | None:
        return self.sqlite.latest_semantic_for_concept(concept)

    def count(self) -> int:
        return len(self.all())

    def versions(self, concept: str) -> list[SemanticMemory]:
        return self.sqlite.all_semantic(concept=concept)
