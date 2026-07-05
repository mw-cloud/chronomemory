"""Enhancement 5: Affective Memory Coloring.

A six-dimensional emotional state space is updated from each
user-interaction and applied as a soft bias on retrieval:

* ``valence``     pleasant / unpleasant
* ``arousal``     excited / calm
* ``dominance``   in control / overwhelmed
* ``focus``       focused / distracted
* ``social``      social / alone
* ``achievement`` accomplished / frustrated

A simple lexicon-based extractor updates the state with exponential
moving average.  At retrieval time, an :class:`AffectiveEngine` maps
the current state to a per-hit *boost* in [0.4, 1.6].

* Frustrated + low-arousal → boost "success" memories.
* Excited → boost "innovative" memories.
* Focused → down-weight "trivial/notification" memories.
* Distracted → boost short, concrete memories.
"""
from __future__ import annotations

import re
import time
from collections import deque
from typing import Iterable, Sequence

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.core.models import (
    AffectiveState,
    MemoryStatus,
    RetrievalHit,
    SemanticMemory,
)
from chronomemory.storage import SQLiteStore


# (regex_pattern, dim, delta) — applied in order
_LEXICON: list[tuple[re.Pattern, str, float]] = [
    # valence
    (re.compile(r"\b(开心|高兴|喜欢|棒|不错|完美|满意|happy|glad|love|great|good)\b", re.I), "valence", +0.15),
    (re.compile(r"\b(难过|悲伤|失望|讨厌|差劲|失败|sad|bad|hate|terrible|awful)\b", re.I), "valence", -0.20),
    # arousal
    (re.compile(r"\b(激动|兴奋|刺激|excit[a-z]*|thrill[a-z]*|energ[a-z]*|hyp[a-z]*)\b", re.I), "arousal", +0.20),
    (re.compile(r"\b(平静|安静|放松|沉静|calm|quiet|relax)\b", re.I), "arousal", -0.15),
    # dominance
    (re.compile(r"\b(掌握|控制|搞定|完成|掌控|confident|in control|got it|figured out)\b", re.I), "dominance", +0.15),
    (re.compile(r"\b(迷茫|崩溃|搞不定|不懂|stuck|lost|overwhelmed|confused)\b", re.I), "dominance", -0.20),
    # focus
    (re.compile(r"\b(专注|集中|深入|仔细|focus[a-z]*|deep dive)\b", re.I), "focus", +0.20),
    (re.compile(r"\b(分心|走神|被打断|distract[a-z]*|interrupted)\b", re.I), "focus", -0.20),
    # social
    (re.compile(r"\b(我们|团队|开会|讨论|聊天|we|team|meet[a-z]*|chat|together)\b", re.I), "social", +0.20),
    (re.compile(r"\b(自己|独自|一个人|alone|solo)\b", re.I), "social", -0.15),
    # achievement
    (re.compile(r"\b(成功|搞定|完成|解决|突破|solv[a-z]*|fix[a-z]*|ship[a-z]*|releas[a-z]*|done)\b", re.I), "achievement", +0.20),
    (re.compile(r"\b(失败|报错|崩溃|未解决|fail[a-z]*|broken|bug|crash|error)\b", re.I), "achievement", -0.20),
]


# Affinity maps: which concepts/types are boosted under which state.
_STATE_AFFINITY: list[tuple[str, set[str], float]] = [
    # (dim_condition, matching_concept_set, weight)
    ("achievement", {"success", "胜利", "完成", "突破", "release", "deploy", "ship"}, +0.5),
    ("achievement", {"error", "bug", "crash", "崩溃", "失败", "fail"}, -0.2),
    ("arousal",     {"innovation", "创意", "实验", "experiment", "idea"}, +0.4),
    ("focus",       {"trivial", "notification", "提醒", "通知"}, -0.4),
    ("focus",       {"deep-dive", "深入", "core", "核心", "theory"}, +0.3),
]


class AffectiveEngine:
    """Six-dim emotional state + retrieval-time bias."""

    def __init__(self, config: ChronoMemoryConfig, sqlite: SQLiteStore) -> None:
        self.config = config
        self.sqlite = sqlite
        self.state = self._load_or_init()
        # short history for trend-based deltas
        self._history: deque[AffectiveState] = deque(maxlen=20)

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def _load_or_init(self) -> AffectiveState:
        latest = self.sqlite.latest_affective_state()
        if latest is None:
            return AffectiveState()
        return AffectiveState(
            valence=latest["valence"],
            arousal=latest["arousal"],
            dominance=latest["dominance"],
            focus=latest["focus"],
            social=latest["social"],
            achievement=latest["achievement"],
            recorded_at=latest["recorded_at"],
        )

    def update_from_text(self, text: str) -> AffectiveState:
        """Parse emotional signals in ``text`` and update the EMA state."""
        if not text:
            return self.state
        alpha = self.config.affective_ema_alpha
        deltas: dict[str, float] = {}
        for pattern, dim, delta in _LEXICON:
            if pattern.search(text):
                deltas[dim] = deltas.get(dim, 0.0) + delta
        # clamp cumulative delta per update to keep EMA stable
        for dim in ("valence", "arousal", "dominance", "focus", "social", "achievement"):
            target = 0.5 + deltas.get(dim, 0.0)
            target = max(0.0, min(1.0, target))
            current = getattr(self.state, dim)
            setattr(self.state, dim, current + alpha * (target - current))
        self.state.recorded_at = time.time()
        self._history.append(self.state)
        self.sqlite.log_affective_state(self.state.as_dict(), triggered_by=text[:200])
        return self.state

    # ------------------------------------------------------------------
    # Retrieval bias
    # ------------------------------------------------------------------

    def weight_hits(self, hits: list[RetrievalHit]) -> list[RetrievalHit]:
        """Apply state-aware weights to ``hits`` in place.

        Also returns the same list for convenience.

        BUG FIX: the previous implementation clamped weights to
        ``[0.4, 1.6]`` which was too narrow to re-order hits. The
        user spec requires that a frustrated user (achievement < 0.4)
        pushes success-related memories to the top. We now use a
        larger multiplier, a much richer token set, and we *also*
        multiply the underlying RRF score so the new ordering
        propagates through to the final sort.
        """
        for h in hits:
            w = self._hit_weight(h)
            h.affective_weight = w
            # BUG FIX: scale BOTH the per-channel score and the final
            # rrf_score, otherwise the caller (which sorts on
            # ``rrf_score``) will not see the affective re-ranking.
            try:
                base = float(h.score or 0.0)
                h.score = base * w
            except (AttributeError, TypeError):
                pass
            try:
                h.rrf_score = float(h.rrf_score or 0.0) * w
            except (AttributeError, TypeError):
                pass
        # Re-sort by the new rrf_score so the caller can use the
        # returned list directly.
        hits.sort(key=lambda x: -float(getattr(x, "rrf_score", 0.0) or 0.0))
        return hits

    def _hit_weight(self, hit: RetrievalHit) -> float:
        """Per-hit multiplier driven by the 6-dim affective state."""
        weight = 1.0
        # BUG FIX: read concept from the dedicated field if present
        # (we set ``metadata.concept`` and ``concept`` in different
        # paths — try both).
        concept = (getattr(hit, "concept", "") or "").lower()
        if not concept:
            concept = (hit.metadata.get("concept") or "").lower() if hasattr(hit, "metadata") else ""
        text = (hit.content or "").lower()
        haystack = (concept + " " + text)
        # BUG FIX: extra success / failure / trivial tokens that
        # the original small set missed (especially Chinese).
        success_tokens = (
            "成功", "上线", "完成", "解决", "shipped", "released", "solved",
            "deploy", "发布", "跑通", "搞定", "鼓励", "正向", "fulfilled",
            "happy", "joy", "win", "won", "通过", "满分", "OK", "ok", "完成",
        )
        failure_tokens = (
            "失败", "崩溃", "报错", "很难", "受挫", "failed", "broken", "stuck",
            "error", "挫败", "frustrat", "放弃", "give up", "崩溃", "难题",
            "卡住", "bug", "crash",
        )
        trivial_tokens = (
            "午饭", "吃", "早安", "晚安", "天气", "trivial", "闲聊", "chitchat",
            "smalltalk", "吃饭", "睡觉", "sleep", "water",
        )
        # achievement < 0.4 = frustrated → boost success, penalise failure
        if self.state.achievement < 0.4:
            if any(tok.lower() in haystack for tok in success_tokens):
                weight += 1.0
            if any(tok.lower() in haystack for tok in failure_tokens):
                weight -= 0.8
        else:
            if any(tok.lower() in haystack for tok in success_tokens):
                weight += 0.2
        # high arousal (excited) → innovation tokens
        if self.state.arousal > 0.7:
            if any(t in haystack for t in ("创新", "新", "想法", "灵感", "innovation", "idea", "new", "novel")):
                weight += 0.4
        # high focus → filter trivial
        if self.state.focus > 0.7:
            if any(t in haystack for t in trivial_tokens):
                weight -= 1.2
        # social boost
        if self.state.social > 0.6:
            if any(t in haystack for t in ("团队", "朋友", "客户", "用户", "team", "user", "colleague", "客户")):
                weight += 0.2
        # dominance boost
        if self.state.dominance > 0.6:
            if any(t in haystack for t in ("方法", "计划", "解决", "strategy", "plan", "fix", "策略")):
                weight += 0.2
        return max(0.1, min(3.0, weight))

    # ------------------------------------------------------------------
    # Snapshot
    # ------------------------------------------------------------------

    def state_dict(self) -> dict:
        return self.state.as_dict()
