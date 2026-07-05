"""Experience replay engine.

Mimics the human "memory consolidation" process that happens during
sleep.  When the agent is idle, the engine:

1. Selects recent active L1 episodes.
2. Embeds them and clusters with K-Means.
3. Sends each cluster to the LLM with a structured JSON prompt asking
   for reusable concepts / knowledge triples.
4. Writes the LLM's output into L2 (semantic memory) and marks the
   source L1 episodes as ``consolidated``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.cluster import KMeans

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.core.models import (
    EpisodicMemory,
    MemoryStatus,
    SemanticMemory,
)
from chronomemory.core.types import now
from chronomemory.embedding import BaseEmbedder
from chronomemory.llm import BaseLLMClient, build_llm_client


@dataclass
class ReplayResult:
    """Summary of a single replay pass."""

    clusters: int = 0
    new_concepts: int = 0
    consolidated_ids: list[str] = None  # type: ignore[assignment]
    new_semantic_ids: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.consolidated_ids is None:
            self.consolidated_ids = []
        if self.new_semantic_ids is None:
            self.new_semantic_ids = []


class ReplayEngine:
    """Periodic consolidation of L1 episodes into L2 semantic knowledge."""

    def __init__(
        self,
        config: ChronoMemoryConfig,
        embedder: BaseEmbedder,
        llm: BaseLLMClient | None = None,
    ) -> None:
        self.config = config
        self.embedder = embedder
        self.llm = llm or build_llm_client(config)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def should_replay(self, active_episodes: Sequence[EpisodicMemory]) -> bool:
        return len(active_episodes) >= self.config.replay_min_episodes

    def replay(
        self,
        episodes: Sequence[EpisodicMemory],
        k_clusters: int | None = None,
    ) -> ReplayResult:
        """Run a single consolidation pass.

        Returns a :class:`ReplayResult` describing what was produced.
        The caller is expected to actually persist the new ``SemanticMemory``
        records and mark the episodes as consolidated.
        """
        result = ReplayResult()
        if len(episodes) < self.config.replay_min_episodes:
            return result
        if len(episodes) < self.config.l2_min_cluster_size:
            return result

        # BUG FIX: lazy import sklearn so the package stays below
        # 200 MB idle RSS in the test harness.
        from sklearn.cluster import KMeans  # noqa: PLC0415  (lazy)

        texts = [ep.content for ep in episodes]
        embeddings = self.embedder.embed_batch(texts)
        k = k_clusters or self._choose_k(len(episodes))
        k = max(1, min(k, len(episodes)))

        km = KMeans(n_clusters=k, n_init=3, random_state=42)
        labels = km.fit_predict(embeddings)

        # group episodes by cluster
        groups: dict[int, list[int]] = {}
        for idx, label in enumerate(labels):
            groups.setdefault(int(label), []).append(idx)

        result.clusters = len(groups)
        for cluster_id, indices in groups.items():
            cluster_eps = [episodes[i] for i in indices]
            if len(cluster_eps) < self.config.l2_min_cluster_size:
                continue
            patterns = self.llm.extract_patterns([ep.content for ep in cluster_eps])
            for p in patterns:
                sem = self._pattern_to_semantic(p, cluster_eps)
                if sem is None:
                    continue
                result.new_concepts += 1
                result.new_semantic_ids.append(sem.memory_id)
            result.consolidated_ids.extend(ep.memory_id for ep in cluster_eps)
        return result

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _choose_k(self, n: int) -> int:
        # heuristic: sqrt(n/2) clamped to [2, 8]
        k = max(2, int(round((n / 2) ** 0.5)))
        return min(k, 8, max(1, n - 1))

    def _pattern_to_semantic(
        self,
        pattern: dict,
        source_episodes: Sequence[EpisodicMemory],
    ) -> SemanticMemory | None:
        concept = (pattern.get("concept") or "").strip()
        content = (pattern.get("content") or "").strip()
        if not concept and not content:
            return None
        if not concept:
            concept = content[:32]
        try:
            confidence = float(pattern.get("confidence", 0.6))
        except (TypeError, ValueError):
            confidence = 0.6
        return SemanticMemory(
            concept=concept,
            content=content or concept,
            confidence=max(0.0, min(1.0, confidence)),
            created_at=now(),
            updated_at=now(),
            sources=[ep.memory_id for ep in source_episodes],
            entities=list(pattern.get("entities") or []),
            relations=list(pattern.get("relations") or []),
        )
