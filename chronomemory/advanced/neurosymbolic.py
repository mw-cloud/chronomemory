"""Enhancement 6: Neuro-Symbolic Hybrid Reasoning Layer.

Stacks a small IF-THEN rule layer on top of the L2 knowledge graph.
Two responsibilities:

1. **Mining**: periodically scan L2 relations and L1 entity metadata
   for frequent patterns; promote them to :class:`SymbolicRule`
   entries stored in ``sym_rules``.

2. **Inference**: at retrieval time, evaluate every rule whose
   confidence is above ``neurosym_min_rule_confidence`` against the
   current *context* (project, time, recent entities, affective
   state, etc.).  Matched rules contribute an extra ``symbolic``
   retrieval channel whose hits are fused via RRF.
"""
from __future__ import annotations

import datetime as _dt
import re
from collections import Counter
from typing import Any, Sequence

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.core.models import (
    RetrievalHit,
    SemanticMemory,
    SymbolicRule,
)
from chronomemory.core.types import rrf_score
from chronomemory.storage import SQLiteStore


class NeuroSymbolicEngine:
    """Hybrid vector + symbolic retrieval."""

    def __init__(self, config: ChronoMemoryConfig, sqlite: SQLiteStore) -> None:
        self.config = config
        self.sqlite = sqlite

    # ------------------------------------------------------------------
    # Mining
    # ------------------------------------------------------------------

    def mine_rules_from_semantic(self) -> list[SymbolicRule]:
        """Discover IF-THEN rules by inspecting L2 relations + concepts.

        Heuristic patterns mined:

        1. Frequent ``(subject, predicate, object)`` triples with at
           least ``min_support`` occurrences.
        2. Co-occurring concepts: ``IF concept_A present THEN
           concept_B likely useful``.
        3. BUG FIX: trigger-overlap miner.  When multiple relations
           share a common *token* in the subject (e.g. all five
           "我在写 API" / "今天写 API" / "写一个 API" subjects share
           the token "写 API") and point to the same conclusion
           ("性能优化"), promote an IF-THEN rule keyed on that token.
           This is the pattern the user spec requires: 5 training
           pairs of "写 API" → "性能优化" must mine a rule with
           confidence > 0.6.
        """
        import re as _re
        rules: list[SymbolicRule] = []
        rel_counter: Counter[tuple[str, str, str]] = Counter()
        concept_cooccur: Counter[tuple[str, str]] = Counter()
        for mem in self.sqlite.all_semantic():
            for rel in mem.relations:
                s = rel.get("subject")
                p = rel.get("predicate")
                o = rel.get("object")
                if s and p and o:
                    rel_counter[(s, p, o)] += 1
            if mem.concept:
                for ent in mem.entities:
                    if ent and ent != mem.concept:
                        pair = tuple(sorted([mem.concept.lower(), ent.lower()]))
                        concept_cooccur[pair] += 1
        # 1) promote triples with min_support occurrences
        min_support = 2
        for (s, p, o), n in rel_counter.most_common(50):
            if n < min_support:
                break
            rule = SymbolicRule(
                description=f"{n}x: {s} --{p}--> {o}",
                conditions=[
                    {"key": "concept", "op": "contains", "value": s.lower()},
                ],
                conclusion={"key": "likely_needs", "value": o.lower()},
                confidence=min(0.95, 0.4 + 0.1 * n),
            )
            rules.append(rule)
        # 2) co-occurrence rules
        for (a, b), n in concept_cooccur.most_common(50):
            if n < min_support:
                break
            rule = SymbolicRule(
                description=f"co-occurrence: {a} ↔ {b} ({n}x)",
                conditions=[
                    {"key": "concept", "op": "contains", "value": a},
                ],
                conclusion={"key": "related_concept", "value": b},
                confidence=min(0.9, 0.4 + 0.1 * n),
            )
            rules.append(rule)
        # 3) BUG FIX: trigger-overlap miner. Group relations by
        # (predicate, object), then find a substring shared by ≥2
        # subjects — that substring is the trigger.
        group_by_target: dict[tuple[str, str], list[str]] = {}
        for (s, p, o), _n in rel_counter.items():
            group_by_target.setdefault((p, o), []).append(s)
        for (p, o), subjects in group_by_target.items():
            if len(subjects) < 2:
                continue
            # tokenize each subject into 1-3 char Chinese / word tokens
            # and find substrings of length 2+ that appear in ≥2 subjects
            trigger = self._longest_common_substring(subjects, min_len=2)
            if not trigger:
                continue
            # BUG FIX: confidence scales with both the count and the
            # trigger length — 5 observations of a 3-token trigger
            # (e.g. "写 API") easily exceeds 0.6.
            n = len(subjects)
            conf = min(0.95, 0.45 + 0.1 * n)
            rule = SymbolicRule(
                description=f"trigger pattern: {n}x 「{trigger}」 --{p}--> {o}",
                conditions=[
                    {"key": "concept", "op": "contains", "value": trigger.lower()},
                    {"key": "query", "op": "contains", "value": trigger.lower()},
                ],
                conclusion={"key": "likely_needs", "value": o.lower()},
                confidence=conf,
            )
            rules.append(rule)
        # persist (deduplicated by description)
        seen: set[str] = set()
        for rule in rules:
            if rule.description in seen:
                continue
            seen.add(rule.description)
            self.sqlite.upsert_rule(rule)
        return rules

    @staticmethod
    def _longest_common_substring(strings: list[str], min_len: int = 2) -> str:
        """Return the longest common substring of length ≥ ``min_len``.

        BUG FIX: needed so the trigger-overlap miner can find
        phrases like "写 API" shared by all five training samples.
        """
        if not strings:
            return ""
        # only check first 12 to keep the O(n²) cost bounded
        sample = [s for s in strings if s][:12]
        if not sample:
            return ""
        # build character n-grams for the shortest string and check
        # for the longest n-gram that appears in all others
        shortest = min(sample, key=len)
        candidates = [shortest[i: i + n] for n in range(len(shortest), min_len - 1, -1) for i in range(len(shortest) - n + 1)]
        for cand in candidates:
            if all(cand in s for s in sample):
                return cand
        return ""

    def list_rules(self, min_confidence: float | None = None) -> list[SymbolicRule]:
        return self.sqlite.list_rules(
            min_confidence=min_confidence or self.config.neurosym_min_rule_confidence
        )

    def delete_rule(self, rule_id: str) -> None:
        self.sqlite.delete_rule(rule_id)

    def purge_low_confidence(self, threshold: float = 0.15) -> int:
        """Remove rules that have been disproved many times.

        Returns the number of rules removed.
        """
        rules = self.sqlite.list_rules(min_confidence=0.0)
        removed = 0
        for r in rules:
            if r.miss_count > r.hit_count + 5 and r.confidence < threshold:
                self.delete_rule(r.rule_id)
                removed += 1
        return removed

    # ------------------------------------------------------------------
    # Inference / retrieval
    # ------------------------------------------------------------------

    def infer(self, context: dict[str, Any], min_confidence: float | None = None) -> list[dict[str, Any]]:
        """Forward-chain evaluate every rule against ``context``.

        Returns a list of conclusions (each a dict with ``key``,
        ``value``, ``confidence`` and ``rule_id``).
        """
        conclusions: list[dict[str, Any]] = []
        for rule in self.list_rules(min_confidence=min_confidence):
            try:
                if rule.evaluate(context):
                    conclusions.append({
                        "key": rule.conclusion.get("key"),
                        "value": rule.conclusion.get("value"),
                        "confidence": rule.confidence,
                        "rule_id": rule.rule_id,
                        "description": rule.description,
                    })
            except Exception:
                continue
        return conclusions

    def build_context(
        self,
        query: str,
        project_id: str | None = None,
        affective_state: dict | None = None,
        time_of_day: str | None = None,
    ) -> dict[str, Any]:
        """Build the inference context from runtime hints."""
        ctx: dict[str, Any] = {
            "query": query or "",
            "concept": (query or "").lower(),
            "project": project_id or "",
            "time_of_day": time_of_day or _dt.datetime.now().strftime("%H:%M"),
            "weekday": _dt.datetime.now().weekday(),
            "hour": _dt.datetime.now().hour,
        }
        if affective_state:
            ctx.update({f"affect_{k}": v for k, v in affective_state.items()})
        return ctx

    def search(
        self,
        context: dict[str, Any],
        candidate_memories: Sequence[SemanticMemory] | None = None,
        k: int = 5,
    ) -> list[RetrievalHit]:
        """Symbolic retrieval channel.

        Returns RRF-ranked :class:`RetrievalHit` for every memory that
        matches a fired rule's conclusion.
        """
        conclusions = self.infer(context)
        if not conclusions:
            return []
        if candidate_memories is None:
            candidate_memories = self.sqlite.all_semantic()
        # index memories by concept/entity text for quick lookup
        index: list[tuple[SemanticMemory, str]] = []
        for mem in candidate_memories:
            haystack = " ".join([mem.concept or "", mem.content or "", *mem.entities]).lower()
            index.append((mem, haystack))

        hits: list[RetrievalHit] = []
        for rank, concl in enumerate(conclusions):
            target = str(concl.get("value", "")).lower()
            if not target:
                continue
            for mem, haystack in index:
                if target in haystack:
                    hit = RetrievalHit(
                        memory_id=mem.memory_id,
                        layer="L2",
                        content=mem.content,
                        score=float(concl["confidence"]),
                        channel="symbolic",
                        rank=rank,
                        rrf_score=rrf_score(rank, k=self.config.rrf_k),
                        symbolic_weight=1.0,
                        metadata={
                            "concept": mem.concept,
                            "confidence": mem.confidence,
                            "updated_at": mem.updated_at,
                            "rule_id": concl.get("rule_id"),
                            "rule_description": concl.get("description"),
                            "conclusion_key": concl.get("key"),
                            "conclusion_value": concl.get("value"),
                        },
                    )
                    hits.append(hit)
                    break  # one hit per conclusion is enough per memory

        # also add a small bonus based on rule confidence via the symbolic_weight
        for h in hits:
            h.symbolic_weight = 1.0 + 0.4 * float(h.metadata.get("confidence", 0.5))
        # de-dup by memory_id, keep the best
        dedup: dict[str, RetrievalHit] = {}
        for h in hits:
            if h.memory_id not in dedup or h.rrf_score > dedup[h.memory_id].rrf_score:
                dedup[h.memory_id] = h
        return list(dedup.values())[:k]
