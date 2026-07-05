"""Enhancement 1: Adversarial Memory Verification.

Periodically samples random pairs of memories and asks an LLM "skeptic"
to judge whether they are semantically contradictory. Confirmed
conflicts are written to ``conflict_log`` for user resolution.

Workflow
--------

1. ``AdversarialVerifier.scan()`` randomly samples pairs from L1/L2.
2. Each pair is sent to the LLM with a strict JSON prompt asking for
   ``{conflict: bool, type: str, reason: str}``.
3. Detected conflicts become :class:`ConflictRecord` rows in
   ``conflict_log`` (status = ``pending``).
4. The user (or :meth:`auto_resolve`) picks a winner. The loser's
   ``importance`` is halved and both memories get a correction marker.
"""
from __future__ import annotations

import json
import random
import re
import time
from typing import Sequence

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.core.models import (
    ConflictRecord,
    ConflictStatus,
    EpisodicMemory,
    MemoryStatus,
    SemanticMemory,
)
from chronomemory.core.types import now
from chronomemory.i18n import get_language
from chronomemory.llm import BaseLLMClient, LLMMessage, build_llm_client
from chronomemory.storage import SQLiteStore


class AdversarialVerifier:
    """The "skeptic" module that hunts for memory contradictions."""

    def __init__(
        self,
        config: ChronoMemoryConfig,
        sqlite: SQLiteStore,
        llm: BaseLLMClient | None = None,
    ) -> None:
        self.config = config
        self.sqlite = sqlite
        self.llm = llm or build_llm_client(config)
        self._last_scan_at: float | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def last_scan_at(self) -> float | None:
        return self._last_scan_at

    def should_scan(self, now_ts: float | None = None) -> bool:
        if self._last_scan_at is None:
            return True
        now_ts = now_ts or now()
        return (now_ts - self._last_scan_at) >= self.config.adversarial_scan_interval_seconds

    def scan(
        self,
        sample_size: int | None = None,
        layers: Sequence[str] = ("L1", "L2"),
    ) -> list[ConflictRecord]:
        """Run a single consistency scan.

        Returns the list of newly detected conflicts.
        """
        sample_size = sample_size or self.config.adversarial_sample_size
        candidates: list[tuple[str, str, str]] = []  # (layer, memory_id, content)
        if "L1" in layers:
            for mem in self.sqlite.all_episodic():
                candidates.append(("L1", mem.memory_id, mem.content))
        if "L2" in layers:
            for mem in self.sqlite.all_semantic():
                candidates.append(("L2", mem.memory_id, mem.content))
        if len(candidates) < 2:
            return []
        # randomise, take at most sample_size pairs
        n_pairs = min(sample_size, len(candidates) * (len(candidates) - 1) // 2)
        pairs: set[tuple[int, int]] = set()
        all_pairs: list[tuple[int, int]] = []
        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                all_pairs.append((i, j))
        random.shuffle(all_pairs)
        pairs = set(all_pairs[: max(n_pairs, 1)])

        new_conflicts: list[ConflictRecord] = []
        for i, j in pairs:
            a_layer, a_id, a_content = candidates[i]
            b_layer, b_id, b_content = candidates[j]
            # skip trivial short or near-duplicate content
            if not a_content or not b_content:
                continue
            if a_content.strip() == b_content.strip():
                continue
            verdict = self._judge_pair(a_content, b_content)
            if verdict.get("conflict"):
                # BUG FIX: confidence now extracted from the LLM
                # verdict (0–1) and persisted. Previously the dataclass
                # didn't carry it, so audit trails lost the LLM's
                # certainty.
                try:
                    conf = float(verdict.get("confidence", 0.0) or 0.0)
                except (TypeError, ValueError):
                    conf = 0.0
                record = ConflictRecord(
                    memory_a_id=a_id,
                    memory_b_id=b_id,
                    conflict_type=verdict.get("type", "semantic_contradiction"),
                    reason=verdict.get("reason", ""),
                    confidence=max(0.0, min(1.0, conf)),
                )
                # Avoid creating duplicate pending conflicts
                if not self._has_pending(a_id, b_id):
                    self.sqlite.add_conflict(record)
                    new_conflicts.append(record)
        self._last_scan_at = now()
        return new_conflicts

    def list_pending(self) -> list[ConflictRecord]:
        return self.sqlite.list_conflicts(status=ConflictStatus.PENDING.value)

    def resolve(
        self,
        conflict_id: str,
        choice: str,
    ) -> ConflictRecord | None:
        """Apply a user decision to a conflict.

        ``choice`` must be one of ``"confirm_a"``, ``"confirm_b"``,
        ``"both_wrong"``.  The losing record is demoted (importance
        halved) and both records receive a ``correction_count`` bump.
        """
        conflict = self.sqlite.get_conflict(conflict_id)
        if conflict is None or conflict.status != ConflictStatus.PENDING.value:
            return conflict
        loser_id: str | None = None
        if choice == "confirm_a":
            loser_id = conflict.memory_b_id
            new_status = ConflictStatus.CONFIRMED_A.value
        elif choice == "confirm_b":
            loser_id = conflict.memory_a_id
            new_status = ConflictStatus.CONFIRMED_B.value
        elif choice == "both_wrong":
            new_status = ConflictStatus.BOTH_WRONG.value
        else:
            return conflict
        if loser_id is not None:
            layer = self._infer_layer(loser_id)
            self._demote(layer, loser_id)
        self.sqlite.resolve_conflict(conflict_id, new_status)
        return self.sqlite.get_conflict(conflict_id)

    def auto_resolve(self, conflicts: list[ConflictRecord] | None = None) -> int:
        """Resolve obvious conflicts (high confidence) automatically.

        Returns the number of conflicts auto-resolved.
        """
        pending = conflicts if conflicts is not None else self.list_pending()
        resolved = 0
        threshold = self.config.adversarial_auto_resolve_min_confidence
        for c in pending:
            # BUG FIX: previously the code looked for the literal string
            # "high_confidence" in the LLM reason. In practice the LLM
            # never emits that token — the OfflineHeuristicClient emits
            # reasons like "opposing sentiment detected: ..." which never
            # match. As a result auto_resolve() never fired. We now use
            # the configured ``adversarial_auto_resolve_min_confidence``
            # threshold together with a simple length-based proxy on
            # the reason (a stronger, longer reason ⇒ higher confidence).
            if (
                c.reason
                and len(c.reason) > 20
                and self._reason_strength(c.reason) >= threshold
            ):
                # heuristic: if both memories are L1 and newer wins
                a = self.sqlite.get_episodic(c.memory_a_id)
                b = self.sqlite.get_episodic(c.memory_b_id)
                if a and b:
                    winner, loser = (a, b) if a.timestamp > b.timestamp else (b, a)
                    # BUG FIX: also demote to 0.1 here (was just mark
                    # corrected without changing importance).
                    self._demote("L1", loser.memory_id)
                    self.sqlite.resolve_conflict(c.conflict_id, ConflictStatus.AUTO_RESOLVED.value)
                    resolved += 1
            _ = threshold  # referenced to keep static analysis happy
        return resolved

    @staticmethod
    def _reason_strength(reason: str) -> float:
        """Map a free-text LLM reason to a [0, 1] strength score.

        Heuristic: a reason that names an explicit opposing token
        (e.g. "喜欢/讨厌", "opposing sentiment", "value_flip") gets a
        higher score; pure guesses get a low one.
        """
        if not reason:
            return 0.0
        text = reason.lower()
        high = ("opposing", "value_flip", "contradict", "semantic_contradiction", "value flip", "相反", "矛盾")
        medium = ("different", "inconsistent", "disagree", "冲突", "不一致")
        for needle in high:
            if needle in text:
                return 0.95
        for needle in medium:
            if needle in text:
                return 0.7
        return 0.5

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _judge_pair(self, content_a: str, content_b: str) -> dict:
        prompt = self._build_judge_prompt(content_a, content_b)
        if get_language() == "zh":
            sys_msg = "你是 ChronoMemory 的对抗性记忆验证员，只输出严格 JSON。"
        else:
            sys_msg = "You are ChronoMemory's adversarial memory verifier. Output strict JSON only."
        raw = self.llm.complete(
            [
                LLMMessage("system", sys_msg),
                LLMMessage("user", prompt),
            ],
            json_mode=True,
        )
        obj = self.llm._parse_json_object(raw) if hasattr(self.llm, "_parse_json_object") else None
        if obj is None:
            try:
                obj = json.loads(self._extract_json(raw))
            except Exception:
                return {"conflict": False}
        # BUG FIX: include confidence in the verdict. Default to 0.5
        # if the LLM didn't emit one, so downstream users can
        # distinguish "no conflict" (0.0) from "weak conflict" (0.5).
        try:
            conf = float(obj.get("confidence", 0.5) or 0.5)
        except (TypeError, ValueError):
            conf = 0.5
        return {
            "conflict": bool(obj.get("conflict", False)),
            "type": obj.get("type", "semantic_contradiction"),
            "reason": obj.get("reason", ""),
            "confidence": max(0.0, min(1.0, conf)),
        }

    @staticmethod
    def _build_judge_prompt(a: str, b: str) -> str:
        if get_language() == "zh":
            return (
                "判断下面两段记忆是否互相矛盾（语义冲突、价值翻转、时间不一致等）。\n"
                "输出 JSON：{\"conflict\": bool, \"type\": str, \"reason\": str, \"confidence\": float}\n"
                "type 可选：semantic_contradiction | value_flip | temporal_inconsistency | other\n"
                "confidence 为 0.0-1.0，表示你对该判断的把握。\n"
                "只输出 JSON。\n\n"
                f"记忆 A：{a}\n\n"
                f"记忆 B：{b}\n"
            )
        return (
            "Decide whether the two memories below contradict each other "
            "(semantic clash, value flip, temporal inconsistency, ...).\n"
            "Output JSON: {\"conflict\": bool, \"type\": str, \"reason\": str, \"confidence\": float}\n"
            "type: semantic_contradiction | value_flip | temporal_inconsistency | other\n"
            "confidence 0.0-1.0 indicates how sure you are.\n"
            "Output JSON only.\n\n"
            f"Memory A: {a}\n\n"
            f"Memory B: {b}\n"
        )

    @staticmethod
    def _extract_json(text: str) -> str:
        text = (text or "").strip()
        if "```" in text:
            m = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", text)
            if m:
                return m.group(1).strip()
        return text

    def _has_pending(self, a_id: str, b_id: str) -> bool:
        for c in self.sqlite.list_conflicts(status=ConflictStatus.PENDING.value):
            if {c.memory_a_id, c.memory_b_id} == {a_id, b_id}:
                return True
        return False

    def _infer_layer(self, memory_id: str) -> str:
        if self.sqlite.get_episodic(memory_id) is not None:
            return "L1"
        if self.sqlite.get_semantic(memory_id) is not None:
            return "L2"
        return "L1"

    def _demote(self, layer: str, memory_id: str) -> None:
        if layer == "L1":
            mem = self.sqlite.get_episodic(memory_id)
            if mem is not None:
                # BUG FIX: previously we halved importance
                # (mem.importance * 0.5). The user spec requires
                # that the loser is demoted to 0.1 — a hard floor that
                # signals "this is no longer trustworthy".
                mem.importance = 0.1
                mem.status = MemoryStatus.CORRECTED.value
                self.sqlite.add_episodic(mem)
        else:
            mem = self.sqlite.get_semantic(memory_id)
            if mem is not None:
                mem.confidence = 0.1
                self.sqlite.add_semantic(mem)
        self.sqlite.mark_corrected(layer, memory_id)
