"""Memory decay engine (Ebbinghaus forgetting curve).

R(t) = exp(-t / S)
    t = days since the memory was last retrieved
    S = stability coefficient (boosted on each successful retrieval)

A memory whose recall probability drops below ``decay_archive_threshold``
is archived (moved to L3).  The engine is intentionally lightweight and
operates on already-loaded memory records; the actual archive I/O is the
caller's responsibility.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Iterable

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.core.models import EpisodicMemory, MemoryStatus
from chronomemory.core.types import now


@dataclass
class DecayReport:
    """A summary of one decay-evaluation pass."""

    evaluated: int = 0
    to_archive: list[str] = None  # type: ignore[assignment]
    decayed: list[str] = None     # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.to_archive is None:
            self.to_archive = []
        if self.decayed is None:
            self.decayed = []


class DecayEngine:
    """Pure functions for evaluating and updating memory stability."""

    def __init__(self, config: ChronoMemoryConfig) -> None:
        self.config = config

    # ------------------------------------------------------------------
    # Core math
    # ------------------------------------------------------------------

    def recall_probability(self, mem: EpisodicMemory, at: float | None = None) -> float:
        """Ebbinghaus recall probability."""
        if at is None:
            at = now()
        t_days = max(0.0, (at - mem.last_retrieved_at) / 86400.0)
        exponent = -t_days / max(mem.stability, 1e-3)
        if exponent < -50:
            return 0.0
        if exponent > 0:
            return 1.0
        return math.exp(exponent)

    def is_archived(self, mem: EpisodicMemory, at: float | None = None) -> bool:
        return self.recall_probability(mem, at) < self.config.decay_archive_threshold

    # ------------------------------------------------------------------
    # Boosting (on successful retrieval)
    # ------------------------------------------------------------------

    def boost(self, mem: EpisodicMemory) -> EpisodicMemory:
        """Increase the memory's stability and reset the retrieval clock."""
        mem.stability = mem.stability * self.config.l1_stability_boost_on_retrieval
        mem.last_retrieved_at = now()
        mem.retrieval_count += 1
        return mem

    # ------------------------------------------------------------------
    # Batch evaluation
    # ------------------------------------------------------------------

    def evaluate(self, memories: Iterable[EpisodicMemory]) -> DecayReport:
        """Return a ``DecayReport`` describing which memories should be archived.

        The caller is expected to actually perform the I/O (mark status,
        move to L3, etc.) — the engine is pure.
        """
        report = DecayReport()
        for mem in memories:
            if mem.status != MemoryStatus.ACTIVE.value:
                continue
            report.evaluated += 1
            prob = self.recall_probability(mem)
            if prob < self.config.decay_archive_threshold:
                report.to_archive.append(mem.memory_id)
            elif prob < 0.3:
                report.decayed.append(mem.memory_id)
        return report

    # ------------------------------------------------------------------
    # Half-life helpers (for diagnostics)
    # ------------------------------------------------------------------

    @staticmethod
    def half_life_days(stability: float) -> float:
        """Days until recall probability drops to 0.5."""
        # 0.5 = exp(-t / S)  =>  t = S * ln(2)
        return float(stability) * math.log(2)
