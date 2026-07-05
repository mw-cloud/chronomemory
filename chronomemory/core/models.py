"""Core data models (dataclasses) for ChronoMemory."""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field, asdict


def _norm(s: str) -> str:
    """Lowercase + whitespace-normalise for string comparisons."""
    if not isinstance(s, str):
        return s
    return s.lower().strip()
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class MemoryLayer(str, Enum):
    L0_WORKING = "L0"
    L1_EPISODIC = "L1"
    L2_SEMANTIC = "L2"
    L3_LIFETIME = "L3"


class MemoryStatus(str, Enum):
    ACTIVE = "active"
    CONSOLIDATED = "consolidated"
    ARCHIVED = "archived"
    DECAYED = "decayed"
    CORRECTED = "corrected"  # down-weighted by user after a conflict


class EmotionTag(str, Enum):
    NEUTRAL = "neutral"
    POSITIVE = "positive"
    NEGATIVE = "negative"
    CURIOSITY = "curiosity"
    CONCERN = "concern"
    JOY = "joy"
    SADNESS = "sadness"


class ConflictStatus(str, Enum):
    PENDING = "pending"
    CONFIRMED_A = "confirmed_a"
    CONFIRMED_B = "confirmed_b"
    BOTH_WRONG = "both_wrong"
    AUTO_RESOLVED = "auto_resolved"


# ---------------------------------------------------------------------------
# Working Memory (L0)
# ---------------------------------------------------------------------------

@dataclass
class WorkingMemoryItem:
    """A single item in the L0 working memory buffer.

    Working memory is the agent's "attention focus": it lives only for the
    current session, is always injected into the system prompt, and is
    capacity-bounded by ``l0_max_tokens``.
    """

    content: str
    importance: float = 0.5
    entity_refs: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    item_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    expires_at: float | None = None  # session-end if None
    source: str = "user"   # 'user' | 'predictive_preload' | 'replay'
    project_id: str | None = None  # for predictive preloading

    def estimate_tokens(self) -> int:
        """Rough token estimate: ``len(content) / 2`` for CJK, /4 for ASCII."""
        cjk = sum(1 for c in self.content if "一" <= c <= "鿿")
        ascii_ = len(self.content) - cjk
        return max(1, int(cjk / 1.5 + ascii_ / 4))


# ---------------------------------------------------------------------------
# Episodic Memory (L1)
# ---------------------------------------------------------------------------

@dataclass
class EpisodicMemory:
    """A time-stamped "movie clip" of an interaction.

    Carries emotion, importance, retrieval count and the Ebbinghaus
    stability coefficient used by the decay engine.
    """

    content: str
    session_id: str
    timestamp: float = field(default_factory=time.time)
    last_retrieved_at: float = field(default_factory=time.time)
    emotion: str = EmotionTag.NEUTRAL.value
    importance: float = 0.5
    retrieval_count: int = 0
    stability: float = 1.0      # S in R(t) = exp(-t / S)
    entity_refs: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    memory_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: str = MemoryStatus.ACTIVE.value
    # Adversarial Verification extensions
    correction_count: int = 0
    last_correction_at: float | None = None
    # Predictive / contextual
    project_id: str | None = None
    window_title: str | None = None
    file_path: str | None = None

    def recall_probability(self, now: float | None = None) -> float:
        """Ebbinghaus-style recall probability: ``R(t) = exp(-t / S)``.

        ``t`` is in days, ``S`` is the stability coefficient.
        """
        if now is None:
            now = time.time()
        t_days = max(0.0, (now - self.last_retrieved_at) / 86400.0)
        # numerical stability
        exponent = -t_days / max(self.stability, 1e-3)
        if exponent < -50:
            return 0.0
        if exponent > 0:
            return 1.0
        import math
        return math.exp(exponent)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EpisodicMemory":
        # tolerate older payloads missing new fields
        defaults = {
            "correction_count": 0,
            "last_correction_at": None,
            "project_id": None,
            "window_title": None,
            "file_path": None,
        }
        for k, v in defaults.items():
            data.setdefault(k, v)
        return cls(**data)


# ---------------------------------------------------------------------------
# Semantic Memory (L2)
# ---------------------------------------------------------------------------

@dataclass
class SemanticMemory:
    """A knowledge node in the L2 semantic graph.

    Each ``SemanticMemory`` represents an abstracted fact / pattern /
    rule derived from replaying L1 episodes. It carries a concept
    version pointer so the system can detect semantic drift over time.
    """

    content: str
    concept: str
    confidence: float = 0.8
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    version: int = 1
    parent_version_id: str | None = None
    sources: list[str] = field(default_factory=list)   # L1 memory_ids
    entities: list[str] = field(default_factory=list)
    relations: list[dict[str, str]] = field(default_factory=list)  # e.g. [{"subject":..,"predicate":..,"object":..}]
    memory_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    # Adversarial Verification
    correction_count: int = 0
    last_correction_at: float | None = None
    # Memory Transfer Learning
    source_pack: str | None = None   # name of the .memorypack it came from
    # Multimodal
    modality: str = "text"           # 'text' | 'code' | 'image' | 'audio'

    def drift_to(self, new_content: str, new_confidence: float) -> "SemanticMemory":
        """Return a new version that supersedes this one."""
        return SemanticMemory(
            content=new_content,
            concept=self.concept,
            confidence=new_confidence,
            parent_version_id=self.memory_id,
            version=self.version + 1,
            sources=self.sources,
            entities=self.entities,
            relations=self.relations,
            source_pack=self.source_pack,
            modality=self.modality,
        )


# ---------------------------------------------------------------------------
# Lifetime Memory (L3)
# ---------------------------------------------------------------------------

@dataclass
class LifetimeSnapshot:
    """A compressed monthly snapshot of L2 knowledge."""

    period_start: float
    period_end: float
    summary: str
    concept_count: int
    memory_ids: list[str] = field(default_factory=list)
    snapshot_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: float = field(default_factory=time.time)

    @property
    def period_label(self) -> str:
        import datetime as _dt
        a = _dt.datetime.fromtimestamp(self.period_start).strftime("%Y-%m")
        b = _dt.datetime.fromtimestamp(self.period_end).strftime("%Y-%m")
        return f"{a} ~ {b}"


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

@dataclass
class RetrievalHit:
    """A single retrieval hit, annotated with the channel that produced it."""

    memory_id: str
    layer: str
    content: str
    score: float
    channel: str            # 'semantic' | 'bm25' | 'entity' | 'graph' | 'symbolic' | 'affective'
    rank: int = 0
    decay_weight: float = 1.0
    rrf_score: float = 0.0
    affective_weight: float = 1.0   # enhancement 5
    symbolic_weight: float = 1.0    # enhancement 6
    metadata: dict[str, Any] = field(default_factory=dict)

    def final_score(self) -> float:
        return self.rrf_score * self.decay_weight * self.affective_weight * self.symbolic_weight


@dataclass
class SearchResult:
    """Top-level search result returned by the hybrid retriever."""

    query: str
    hits: list[RetrievalHit] = field(default_factory=list)
    took_ms: float = 0.0
    channels_used: list[str] = field(default_factory=list)
    affective_state: dict[str, float] | None = None
    inferred_needs: list[str] = field(default_factory=list)

    def top(self, k: int = 5) -> list[RetrievalHit]:
        return self.hits[:k]

    def __len__(self) -> int:
        return len(self.hits)


# ---------------------------------------------------------------------------
# Enhancement 1: Adversarial Verification
# ---------------------------------------------------------------------------

@dataclass
class ConflictRecord:
    """A detected semantic conflict between two memories.

    The user (or an auto-resolver) is expected to set ``status`` to one
    of the :class:`ConflictStatus` values, after which the losing
    memory is demoted (its ``importance`` is set to 0.1) and a
    ``correction_count`` is bumped on both records.
    """

    memory_a_id: str
    memory_b_id: str
    conflict_type: str = "semantic_contradiction"
    reason: str = ""
    confidence: float = 0.0  # 0.0–1.0 LLM-judged confidence
    status: str = ConflictStatus.PENDING.value
    conflict_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    detected_at: float = field(default_factory=time.time)
    resolved_at: float | None = None


# ---------------------------------------------------------------------------
# Enhancement 6: Neuro-Symbolic Rule
# ---------------------------------------------------------------------------

@dataclass
class SymbolicRule:
    """A simple IF-THEN rule mined from the L2 knowledge graph.

    ``conditions`` is a list of ``{"key": str, "op": str, "value": Any}``
    where ``op`` is one of ``==``, ``!=``, ``in``, ``contains``,
    ``regex``, ``gt``, ``lt``. ``conclusion`` is a single
    ``{"key": str, "value": Any}`` representing the inferred
    *user_need*. ``confidence`` is Bayesian-ish: each verification
    updates it as ``(hits + 1) / (hits + misses + 2)``.
    """

    description: str
    conditions: list[dict[str, Any]]
    conclusion: dict[str, Any]
    confidence: float = 0.5
    hit_count: int = 0
    miss_count: int = 0
    rule_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def evaluate(self, context: dict[str, Any]) -> bool:
        """Return True iff every condition is satisfied by ``context``."""
        for cond in self.conditions:
            key, op, value = cond.get("key"), cond.get("op"), cond.get("value")
            actual = context.get(key)
            if not self._match(actual, op, value):
                return False
        return True

    @staticmethod
    def _match(actual: Any, op: str, expected: Any) -> bool:
        # BUG FIX: normalise to lowercase strings when both sides
        # are strings, so "写 API" matches "写 api" and vice versa.
        if op == "==":
            return _norm(actual) == _norm(expected) if isinstance(actual, str) and isinstance(expected, str) else actual == expected
        if op == "!=":
            return _norm(actual) != _norm(expected) if isinstance(actual, str) and isinstance(expected, str) else actual != expected
        if op == "in":
            try:
                return actual in expected
            except TypeError:
                return False
        if op == "contains":
            try:
                a = _norm(actual) if isinstance(actual, str) else actual
                e = _norm(expected) if isinstance(expected, str) else expected
                return e in (a or "")
            except TypeError:
                return False
        if op == "regex":
            import re
            try:
                return bool(re.search(str(expected), str(actual or "")))
            except re.error:
                return False
        if op == "gt":
            try:
                return float(actual) > float(expected)
            except (TypeError, ValueError):
                return False
        if op == "lt":
            try:
                return float(actual) < float(expected)
            except (TypeError, ValueError):
                return False
        return False

    def update_confidence(self, hit: bool, learning_rate: float = 0.1) -> None:
        """Adjust ``confidence`` after a verification and update counters."""
        if hit:
            self.hit_count += 1
            self.confidence = min(1.0, self.confidence + learning_rate * (1.0 - self.confidence))
        else:
            self.miss_count += 1
            self.confidence = max(0.0, self.confidence - learning_rate * self.confidence)
        self.updated_at = time.time()


# ---------------------------------------------------------------------------
# Enhancement 5: Affective state
# ---------------------------------------------------------------------------

@dataclass
class AffectiveState:
    """A snapshot of the user's six-dimensional emotional state."""

    valence: float = 0.5        # pleasant / unpleasant
    arousal: float = 0.5        # excited / calm
    dominance: float = 0.5      # in control / overwhelmed
    focus: float = 0.5          # focused / distracted
    social: float = 0.5         # social / alone
    achievement: float = 0.5    # accomplished / frustrated
    recorded_at: float = field(default_factory=time.time)

    def as_dict(self) -> dict[str, float]:
        return {
            "valence": self.valence,
            "arousal": self.arousal,
            "dominance": self.dominance,
            "focus": self.focus,
            "social": self.social,
            "achievement": self.achievement,
        }

