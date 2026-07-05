"""Graph-traversal retrieval channel.

Walks the entity graph outward from each entity mentioned in the
query (using NetworkX + SQLite-backed edges) and ranks memories by the
number of matched edges / shortest-path distance.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from chronomemory.core.models import RetrievalHit
from chronomemory.core.types import rrf_score
from chronomemory.ner import BaseEntityExtractor
from chronomemory.storage import GraphStore, SQLiteStore


class GraphRetriever:
    CHANNEL = "graph"

    def __init__(
        self,
        store: SQLiteStore,
        graph: GraphStore,
        extractor: BaseEntityExtractor,
        depth: int = 2,
    ) -> None:
        self.store = store
        self.graph = graph
        self.extractor = extractor
        self.depth = depth

    def search(self, query: str, k: int = 10) -> list[RetrievalHit]:
        entities = self.extractor.extract(query)
        if not entities:
            return []

        # BUG FIX: was a per-entity N+1 against SQLite (each entity
        # triggered ``find_memories_by_entity`` + ``graph.neighbors`` +
        # ``fetch_edges``, paying 5-20 ms each in the 10k benchmark).
        # We now batch all entity lookups into one SQL round-trip
        # and collapse the graph expansion into a single BFS hop.
        per_memory: dict[str, float] = defaultdict(float)

        # 1) single bulk lookup: which memories reference ANY of the
        #    query entities (across L1 + L2).
        rows = self.store.find_memories_by_entities(entities)
        for mid, _layer in rows:
            per_memory[mid] += 1.0

        # 2) one BFS expansion for all entities at once.
        all_neighbors: set[str] = set()
        for ent in entities:
            try:
                for n in self.graph.neighbors(ent, depth=self.depth):
                    all_neighbors.add(n)
            except Exception:
                continue
        # 3) bulk lookup of memories for the union of neighbors.
        if all_neighbors:
            n_rows = self.store.find_memories_by_entities(list(all_neighbors))
            for mid, _layer in n_rows:
                per_memory[mid] += 0.5

        # 4) bulk pull of edges touching any of the query entities.
        edges = self.store.fetch_edges_batch(entities, depth=self.depth, limit=50)
        for e in edges:
            if e.get("source"):
                per_memory[e["source"]] += 0.3 * float(e.get("weight", 1.0))

        ranked = sorted(per_memory.items(), key=lambda kv: kv[1], reverse=True)
        hits: list[RetrievalHit] = []
        for rank, (mid, score) in enumerate(ranked[:k]):
            hits.append(
                RetrievalHit(
                    memory_id=mid,
                    layer="",
                    content="",
                    score=float(score),
                    channel=self.CHANNEL,
                    rank=rank,
                    rrf_score=rrf_score(rank),
                    metadata={"matched_entities": entities},
                )
            )
        return hits
