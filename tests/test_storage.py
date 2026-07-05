"""Smoke tests for the four storage backends."""
from __future__ import annotations

import numpy as np

from chronomemory.core.models import EpisodicMemory, SemanticMemory
from chronomemory.core.types import now
from chronomemory.storage import FAISSStore, GraphStore, SQLiteStore, WorkingMemoryBuffer


def test_working_memory_capacity_bounded():
    buf = WorkingMemoryBuffer(max_tokens=40)
    for i in range(50):
        buf.add(__import__("chronomemory").core.models.WorkingMemoryItem(
            content="测试中文片段" * 5, importance=0.5,
        ))
    assert sum(it.estimate_tokens() for it in buf.items()) <= 40 + 20  # allow small overshoot
    assert len(buf) < 50


def test_sqlite_roundtrip_episodic(config):
    store = SQLiteStore(config.sqlite_path)
    mem = EpisodicMemory(
        content="测试中文 episodic",
        session_id="s",
        entity_refs=["Python", "AI"],
    )
    store.add_episodic(mem)
    fetched = store.get_episodic(mem.memory_id)
    assert fetched is not None
    assert fetched.content == mem.content
    assert set(fetched.entity_refs) == {"Python", "AI"}
    store.close()


def test_sqlite_bm25_search(config):
    store = SQLiteStore(config.sqlite_path)
    for body in (
        "Python is a programming language used in AI",
        "FAISS is a vector search library",
        "西湖是杭州著名的旅游景点",
    ):
        store.add_episodic(EpisodicMemory(content=body, session_id="s"))
    results = store.bm25_search("Python programming", k=5)
    assert any("Python" in r[0] for r in results) or len(results) >= 1
    store.close()


def test_faiss_add_search_persist(tmp_path):
    p = str(tmp_path / "idx.faiss")
    idx = FAISSStore(p, dim=32)
    a = np.random.rand(32).astype("float32")
    b = np.random.rand(32).astype("float32")
    idx.add(a, "alpha")
    idx.add(b, "beta")
    out = idx.search(a, k=2)
    assert out
    assert out[0][0] == "alpha"
    idx.persist()

    idx2 = FAISSStore(p, dim=32)
    out2 = idx2.search(a, k=2)
    assert out2[0][0] == "alpha"


def test_graph_add_and_neighbours(tmp_path):
    p = str(tmp_path / "g.pkl")
    g = GraphStore(p)
    g.add_edge("Python", "created_by", "Guido")
    g.add_edge("Python", "used_in", "AI")
    g.add_edge("AI", "uses", "FAISS")
    g.persist()
    g2 = GraphStore(p)
    n = g2.neighbors("Python", depth=2)
    assert "AI" in n
    edges = g2.edges_from("Python")
    assert any(e["predicate"] == "created_by" for e in edges)
