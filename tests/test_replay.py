"""Tests for the experience-replay engine."""
from __future__ import annotations

from chronomemory.core.models import MemoryStatus


def _seed_cluster(engine, prefix: str, n: int):
    for i in range(n):
        engine.remember(
            f"{prefix} 项目记录 {i}：使用 Python 与 FAISS 完成向量检索。",
            session_id="replay", importance=0.7,
        )


def test_replay_consolidates_episodes(engine):
    _seed_cluster(engine, "RAG", 6)
    _seed_cluster(engine, "MCP", 6)
    before = engine.l1.count_active()
    out = engine.run_replay()
    assert out["new_concepts"] > 0, "expected new L2 concepts"
    assert out["clusters"] >= 1
    # Some L1 episodes should now be marked consolidated
    consolidated = engine.sqlite.all_episodic(status=MemoryStatus.CONSOLIDATED.value)
    assert consolidated, "expected at least one consolidated L1 record"
    assert engine.l2.count() >= out["new_concepts"]


def test_replay_noop_below_threshold(engine):
    _seed_cluster(engine, "tiny", 2)
    out = engine.run_replay()
    assert out["new_concepts"] == 0
    assert out["clusters"] == 0
    assert engine.l2.count() == 0
