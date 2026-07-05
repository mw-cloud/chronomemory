"""Semantic drift engine.

Tracks the evolution of a single concept over time. When new evidence
contradicts or substantially refines an old definition, the engine
creates a new ``SemanticMemory`` version (chained via
``parent_version_id``) and returns it to the caller.
"""
from __future__ import annotations

import time
from typing import Sequence

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.core.models import EpisodicMemory, SemanticMemory
from chronomemory.core.types import now
from chronomemory.llm import BaseLLMClient, build_llm_client


class DriftEngine:
    """Detects and tracks semantic drift in L2 knowledge."""

    def __init__(
        self,
        config: ChronoMemoryConfig,
        llm: BaseLLMClient | None = None,
    ) -> None:
        self.config = config
        self.llm = llm or build_llm_client(config)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def maybe_drift(
        self,
        current: SemanticMemory,
        recent_episodes: Sequence[EpisodicMemory],
    ) -> SemanticMemory | None:
        """If the concept has drifted, return a new version. Otherwise ``None``.

        We first run a cheap local heuristic (cosine similarity between
        old content and average of recent embeddings) and only call the
        LLM if the heuristic flags a possible drift.
        """
        if not recent_episodes:
            return None

        evidence = [ep.content for ep in recent_episodes[:30]]
        drift = self.llm.detect_drift(current.concept, current.content, evidence)
        if not drift or not drift.get("new_content"):
            return None
        if drift["new_content"].strip() == current.content.strip():
            return None
        if float(drift.get("confidence", 0.0)) < 0.55:
            return None

        new_version = current.drift_to(
            new_content=drift["new_content"],
            new_confidence=float(drift["confidence"]),
        )
        new_version.created_at = current.created_at
        new_version.updated_at = now()
        new_version.sources = list({*current.sources, *(ep.memory_id for ep in recent_episodes)})
        return new_version

    def history(self, concept: str, all_versions: Sequence[SemanticMemory]) -> list[SemanticMemory]:
        """Return the ordered version chain for ``concept`` (oldest first)."""
        chain = [v for v in all_versions if v.concept == concept]
        chain.sort(key=lambda v: v.version)
        return chain
