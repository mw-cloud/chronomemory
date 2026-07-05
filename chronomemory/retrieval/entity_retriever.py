"""Entity-link retrieval channel.

Resolves entities from the query, looks up the memories that mention
them, and ranks them by the number of matching entities.
"""
from __future__ import annotations

from collections import defaultdict

from chronomemory.core.models import RetrievalHit
from chronomemory.core.types import rrf_score
from chronomemory.ner import BaseEntityExtractor
from chronomemory.storage import SQLiteStore


class EntityRetriever:
    CHANNEL = "entity"

    def __init__(self, store: SQLiteStore, extractor: BaseEntityExtractor) -> None:
        self.store = store
        self.extractor = extractor

    def search(self, query: str, k: int = 10) -> list[RetrievalHit]:
        entities = self.extractor.extract(query)
        if not entities:
            return []
        # BUG FIX: query SQLite ONCE for the whole set of entities
        # instead of N+1 times. Previously the loop below re-issued
        # ``memories_for_entities([ent])`` per entity, which gave
        # this channel a 60 ms tail in the 10k-recall benchmark.
        rows = self.store.memories_for_entities(entities)
        if not rows:
            return []
        # Group rows by memory_id, counting which entities matched.
        per_memory: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        # rows is a list of (memory_id, layer, entity) tuples; some
        # store implementations return just (memory_id, layer) — we
        # handle both.  Use a separate pass to count entity hits.
        mid_to_layer: dict[str, str] = {}
        for row in rows:
            mid, layer = row[0], row[1]
            mid_to_layer[mid] = layer
            # +1 per row is the right count (each row corresponds to
            # one (memory, entity) match), since a single memory can
            # match the same entity multiple times across L1 / L2.
            per_memory[mid][layer] += 1
        ranked = sorted(per_memory.items(), key=lambda kv: sum(kv[1].values()), reverse=True)
        hits: list[RetrievalHit] = []
        for rank, (mid, layer_counts) in enumerate(ranked[:k]):
            layer = max(layer_counts, key=layer_counts.get) if layer_counts else mid_to_layer.get(mid, "")
            hits.append(
                RetrievalHit(
                    memory_id=mid,
                    layer=layer,
                    content="",
                    score=float(sum(layer_counts.values())),
                    channel=self.CHANNEL,
                    rank=rank,
                    rrf_score=rrf_score(rank),
                    metadata={"matched_entities": list(layer_counts.keys())},
                )
            )
        return hits
