"""Tests for the semantic-drift engine."""
from __future__ import annotations

import pytest

from chronomemory.core.models import EpisodicMemory, SemanticMemory
from chronomemory.core.types import now
from chronomemory.engines import DriftEngine


class _AlwaysDriftLLM:
    def detect_drift(self, concept, old_content, new_episodes):
        return {
            "new_content": f"updated {concept}: " + (new_episodes[0] if new_episodes else ""),
            "confidence": 0.9,
            "reason": "force drift for test",
        }

    def extract_patterns(self, episodes):
        return []


def test_drift_creates_new_version_when_changed():
    cfg = type("C", (), {})()
    eng = DriftEngine(config=cfg, llm=_AlwaysDriftLLM())
    cur = SemanticMemory(
        concept="工作",
        content="前端开发",
        confidence=0.8,
        created_at=now() - 86400 * 30,
        updated_at=now() - 86400 * 30,
    )
    new = eng.maybe_drift(cur, [
        EpisodicMemory(content="升职为技术负责人", session_id="s")
    ])
    assert new is not None
    assert new.version == cur.version + 1
    assert new.parent_version_id == cur.memory_id
    assert "技术负责人" in new.content


def test_drift_returns_none_when_no_drift():
    cfg = type("C", (), {})()
    eng = DriftEngine(
        config=cfg,
        llm=type("L", (), {
            "detect_drift": staticmethod(lambda *a, **kw: None),
            "extract_patterns": staticmethod(lambda *a, **kw: []),
        })(),
    )
    cur = SemanticMemory(concept="工作", content="前端开发")
    new = eng.maybe_drift(cur, [EpisodicMemory(content="随便聊聊", session_id="s")])
    assert new is None


def test_history_returns_ordered_chain():
    eng = DriftEngine(config=type("C", (), {})(), llm=_AlwaysDriftLLM())
    versions = [
        SemanticMemory(concept="c", content="v1", version=2, memory_id="b"),
        SemanticMemory(concept="c", content="v0", version=1, memory_id="a"),
        SemanticMemory(concept="other", content="x", version=1, memory_id="z"),
    ]
    history = eng.history("c", versions)
    assert [v.memory_id for v in history] == ["a", "b"]
