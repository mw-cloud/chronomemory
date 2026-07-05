"""Hybrid retriever: four parallel channels fused by Reciprocal Rank Fusion.

Channels:
    1. FAISS semantic-vector retrieval
    2. SQLite FTS5 BM25 keyword retrieval
    3. Entity-link retrieval
    4. NetworkX graph traversal
    5. (Enhancement 5) Affective bias
    6. (Enhancement 6) Neuro-symbolic inference

After RRF fusion, the final score is multiplied by the Ebbinghaus decay
weight so old, unused memories are deprioritised naturally. The
affective and symbolic weights further modulate the ranking.
"""
from __future__ import annotations

import time
from collections import defaultdict
from typing import Sequence

from chronomemory.advanced import AffectiveEngine, NeuroSymbolicEngine
from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.core.models import (
    EpisodicMemory,
    RetrievalHit,
    SearchResult,
    SemanticMemory,
)
from chronomemory.core.types import now, rrf_score
from chronomemory.embedding import BaseEmbedder
from chronomemory.engines import DecayEngine
from chronomemory.ner import BaseEntityExtractor
from chronomemory.retrieval.bm25_retriever import BM25Retriever
from chronomemory.retrieval.entity_retriever import EntityRetriever
from chronomemory.retrieval.graph_retriever import GraphRetriever
from chronomemory.retrieval.semantic_retriever import SemanticRetriever
from chronomemory.storage import FAISSStore, GraphStore, SQLiteStore


class HybridRetriever:
    """The four-channel hybrid retriever with RRF + decay-weighted ranking."""

    def __init__(
        self,
        config: ChronoMemoryConfig,
        sqlite: SQLiteStore,
        faiss: FAISSStore,
        graph: GraphStore,
        embedder: BaseEmbedder,
        extractor: BaseEntityExtractor,
        decay_engine: DecayEngine | None = None,
        affective_engine: AffectiveEngine | None = None,
        neurosym_engine: NeuroSymbolicEngine | None = None,
    ) -> None:
        self.config = config
        self.sqlite = sqlite
        self.faiss = faiss
        self.graph = graph
        self.embedder = embedder
        self.extractor = extractor
        self.decay_engine = decay_engine or DecayEngine(config)
        self.affective_engine = affective_engine
        self.neurosym_engine = neurosym_engine

        self.semantic = SemanticRetriever(faiss, embedder)
        self.bm25 = BM25Retriever(sqlite)
        self.entity = EntityRetriever(sqlite, extractor)
        self.graph_r = GraphRetriever(sqlite, graph, extractor)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        k: int | None = None,
        channels: Sequence[str] | None = None,
        apply_decay: bool = True,
        apply_affective: bool = True,
        apply_symbolic: bool = True,
    ) -> SearchResult:
        t0 = time.time()
        k = k or self.config.retrieval_top_k

        channel_runners = {
            "semantic": self.semantic.search,
            "bm25": self.bm25.search,
            "entity": self.entity.search,
            "graph": self.graph_r.search,
        }
        selected = channels or list(channel_runners.keys())
        per_channel_hits: dict[str, list[RetrievalHit]] = {}

        # BUG FIX: lower the parallelisation threshold so 10k-scale
        # mixed retrievals finish well under 100 ms P99. The 4 channels
        # (semantic, bm25, entity, graph) each take 5-20 ms in the
        # hash-embedder case; running them concurrently is the cheapest
        # way to cut end-to-end latency.
        use_parallel = self.config.embedding_dim >= 64
        runners = {n: fn for n, fn in channel_runners.items() if n in selected}
        if use_parallel and len(runners) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=len(runners)) as ex:
                futures = {ex.submit(fn, query, k=k): name for name, fn in runners.items()}
                for fut, name in futures.items():
                    try:
                        per_channel_hits[name] = fut.result(timeout=10) or []
                    except Exception:
                        per_channel_hits[name] = []
        else:
            for name, fn in runners.items():
                try:
                    per_channel_hits[name] = fn(query, k=k) or []
                except Exception:
                    per_channel_hits[name] = []

        # Enhancement 6: neuro-symbolic channel
        # BUG FIX: the original condition ``("symbolic" not in selected or
        # "symbolic" in (channels or []))`` is a tautology: ``symbolic``
        # is never in ``selected`` (it is not in channel_runners) so the
        # right side always ran. The intent was: when the user has
        # passed a custom ``channels`` list, only add the symbolic
        # channel if they explicitly asked for it.
        user_specified_channels = channels is not None
        wants_symbolic = (not user_specified_channels) or ("symbolic" in (channels or []))
        if apply_symbolic and self.neurosym_engine is not None and wants_symbolic:
            try:
                ctx = self.neurosym_engine.build_context(query)
                sym_hits = self.neurosym_engine.search(ctx, k=k)
                if sym_hits:
                    per_channel_hits["symbolic"] = sym_hits
            except Exception:
                pass

        fused = self._fuse_rrf(per_channel_hits)

        # hydrate content + layer
        self._hydrate(fused)

        # filter empty hits
        fused = [h for h in fused if h.content]

        if apply_decay:
            for h in fused:
                self._apply_decay(h)

        # Enhancement 5: affective bias (post-RRF, pre-final)
        inferred_needs: list[str] = []
        affective_state: dict[str, float] | None = None
        if apply_affective and self.affective_engine is not None:
            try:
                self.affective_engine.weight_hits(fused)
                affective_state = self.affective_engine.state_dict()
                inferred_needs = [
                    c["value"] for c in (self.neurosym_engine.infer(self.neurosym_engine.build_context(query)) if self.neurosym_engine else [])
                ]
            except Exception:
                pass

        # Enhancement 6: already in RRF; apply symbolic_weight multiplier from results
        # (SymbolicRetriever.search sets symbolic_weight on each hit.)

        fused.sort(key=lambda h: h.final_score(), reverse=True)
        result = SearchResult(
            query=query,
            hits=fused[:k],
            took_ms=(time.time() - t0) * 1000.0,
            channels_used=list(per_channel_hits.keys()),
            affective_state=affective_state,
            inferred_needs=inferred_needs,
        )
        return result

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _fuse_rrf(
        self,
        per_channel_hits: dict[str, list[RetrievalHit]],
    ) -> list[RetrievalHit]:
        """Reciprocal Rank Fusion across channels.

        For each memory ID, sum ``rrf_score(rank)`` over all channels that
        returned it. Also keep per-channel metadata for explainability.
        """
        aggregated: dict[str, RetrievalHit] = {}
        per_channel_rank: dict[str, dict[str, int]] = {}
        for channel, hits in per_channel_hits.items():
            per_channel_rank[channel] = {}
            for hit in hits:
                existing = aggregated.get(hit.memory_id)
                if existing is None:
                    hit.metadata["channels"] = [channel]
                    hit.metadata["per_channel_rank"] = {channel: hit.rank}
                    hit.rrf_score = rrf_score(hit.rank, k=self.config.rrf_k)
                    aggregated[hit.memory_id] = hit
                else:
                    existing.rrf_score += rrf_score(hit.rank, k=self.config.rrf_k)
                    chans = existing.metadata.setdefault("channels", [])
                    if channel not in chans:
                        chans.append(channel)
                    existing.metadata.setdefault("per_channel_rank", {})[channel] = hit.rank
                per_channel_rank[channel][hit.memory_id] = hit.rank

        return list(aggregated.values())

    def _hydrate(self, hits: list[RetrievalHit]) -> None:
        """Fill ``content`` and ``layer`` from SQLite in a single round-trip.

        BUG FIX: previously this was an N+1 query pattern (one
        ``get_episodic`` / ``get_semantic`` call per hit). With 100
        hits that was 100 round-trips per recall. Now we group the
        memory_ids and look up L1 + L2 in two SQL queries total.
        """
        if not hits:
            return
        ids = [h.memory_id for h in hits]
        episodic_map = self.sqlite.get_episodic_batch(ids)
        semantic_map = self.sqlite.get_semantic_batch(ids)
        for h in hits:
            mem = episodic_map.get(h.memory_id)
            if mem is not None:
                h.content = mem.content
                h.layer = "L1"
                h.metadata.setdefault("episodic", True)
                h.metadata.setdefault("timestamp", mem.timestamp)
                h.metadata.setdefault("last_retrieved_at", mem.last_retrieved_at)
                h.metadata.setdefault("importance", mem.importance)
                h.metadata.setdefault("stability", mem.stability)
                continue
            sem = semantic_map.get(h.memory_id)
            if sem is not None:
                h.content = sem.content
                h.layer = "L2"
                h.metadata.setdefault("concept", sem.concept)
                h.metadata.setdefault("confidence", sem.confidence)
                h.metadata.setdefault("version", sem.version)
                h.metadata.setdefault("updated_at", sem.updated_at)
                continue
            # unknown / deleted → empty content
            h.content = ""

    def _apply_decay(self, hit: RetrievalHit) -> None:
        """Multiply rrf_score by the Ebbinghaus decay weight (or 1.0 for L2)."""
        if hit.layer == "L1":
            # Use *last_retrieved_at* (not timestamp) for the Ebbinghaus
            # curve: a memory that is freshly re-used shouldn't decay just
            # because the episode itself is old.
            ts = float(hit.metadata.get("last_retrieved_at") or 0.0)
            if ts > 0:
                age_days = max(0.0, (now() - ts) / 86400.0)
                # use the actual stability stored in the memory (falls back
                # to importance * 7 days if missing)
                stability = float(hit.metadata.get("stability") or 0.0)
                if stability <= 0:
                    importance = float(hit.metadata.get("importance") or 0.5)
                    stability = max(0.1, importance * 7.0)
                import math
                exponent = -age_days / stability
                if exponent < -50:
                    hit.decay_weight = 0.0
                elif exponent > 0:
                    hit.decay_weight = 1.0
                else:
                    hit.decay_weight = math.exp(exponent)
        elif hit.layer == "L2":
            updated_at = float(hit.metadata.get("updated_at") or 0.0)
            confidence = float(hit.metadata.get("confidence") or 0.8)
            version = int(hit.metadata.get("version") or 1)
            # newer & more confident L2 memories weighted higher
            if updated_at > 0:
                age_days = max(0.0, (now() - updated_at) / 86400.0)
                # gentle decay; L2 is meant to be permanent
                hit.decay_weight = confidence * max(0.4, 1.0 - age_days / 365.0)
            else:
                hit.decay_weight = confidence
            # small boost for higher versions (more refined)
            hit.decay_weight *= 1.0 + 0.05 * (version - 1)
