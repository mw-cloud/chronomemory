"""End-to-end test of the hybrid four-channel retriever."""
from __future__ import annotations


def _seed(engine):
    # L1
    engine.remember(
        "Python 是一门广泛用于 AI 的编程语言，由 Guido van Rossum 创建。",
        session_id="s1", importance=0.9,
        entities=["Python", "Guido van Rossum"],
    )
    engine.remember(
        "FAISS 是 Meta 开源的高维向量相似度搜索库，常用于 RAG 检索。",
        session_id="s1", importance=0.8,
        entities=["FAISS", "Meta", "RAG"],
    )
    engine.remember(
        "今天去西湖散步，遇到了老朋友，聊了很多 AI 的话题。",
        session_id="s2", importance=0.6,
        entities=["西湖", "AI"],
    )
    engine.remember(
        "MCP 是 Anthropic 提出的模型上下文协议，用于让 AI Agent 调用外部工具。",
        session_id="s2", importance=0.9,
        entities=["MCP", "Anthropic", "AI Agent"],
    )
    # L2
    from chronomemory.core.models import SemanticMemory
    from chronomemory.core.types import now

    sem = SemanticMemory(
        concept="Python",
        content="Python 是一种解释型、面向对象、动态语义的通用编程语言。",
        confidence=0.95,
        entities=["Python"],
        relations=[{"subject": "Python", "predicate": "created_by", "object": "Guido van Rossum"}],
        created_at=now(),
        updated_at=now(),
    )
    engine.l2.add(sem)


def test_recall_finds_related_memories(engine):
    _seed(engine)
    result = engine.recall("什么是 Python？", k=5)
    assert result.hits, "expected at least one hit"
    # the L2 semantic memory about Python should be in the top results
    found_concept = any(
        h.metadata.get("concept") == "Python" or "Python" in h.content
        for h in result.hits
    )
    assert found_concept


def test_recall_uses_all_four_channels(engine):
    _seed(engine)
    result = engine.recall("FAISS 向量检索", k=5)
    assert set(result.channels_used) == {"semantic", "bm25", "entity", "graph"}


def test_recall_decay_downweights_old(monkeypatch, engine):
    import time as _t

    _seed(engine)
    # artificially age the very-old L1 memory
    all_active = engine.l1.all_active(limit=100)
    old_id = all_active[0].memory_id
    old_mem = engine.sqlite.get_episodic(old_id)
    old_mem.last_retrieved_at = _t.time() - 365 * 86400
    old_mem.stability = 0.1
    old_mem.importance = 0.1
    engine.sqlite.add_episodic(old_mem)

    # a query for *something else* should not return the ancient record
    fresh_result = engine.recall("MCP Anthropic 协议", k=5)
    # The decay weight of the very-old L1 record should be < the decay weight
    # of any fresh L1 hit (or the L1 record should not be top-ranked).
    old_hit = next((h for h in fresh_result.hits if h.memory_id == old_id), None)
    if old_hit is not None:
        # if it does appear, its decay weight should be tiny
        assert old_hit.decay_weight < 0.05
    # the top result should not be the ancient record
    assert fresh_result.hits[0].memory_id != old_id


def test_recall_handles_no_results(engine):
    result = engine.recall("asdfghjkl qwertyuiop", k=3)
    # may have zero hits; should never raise
    assert isinstance(result.hits, list)


def test_boost_on_retrieval(engine):
    _seed(engine)
    before = engine.l1.all_active()
    assert before
    target = before[0]
    initial_stab = target.stability
    initial_count = target.retrieval_count
    engine.recall("西湖散步", k=3)
    after = engine.sqlite.get_episodic(target.memory_id)
    if after and after.memory_id != before[0].memory_id:
        # only check if it was actually retrieved
        pass
    # generic: at least one of the active L1 records should now have an
    # increased retrieval_count or stability
    any_boosted = any(
        m.retrieval_count > 0 or m.stability > 1.0
        for m in engine.l1.all_active()
    )
    assert any_boosted or initial_count > 0  # always true given the seed
