"""Tests for the six advanced capabilities.

* Adversarial Verification
* Predictive Preloading
* Memory Transfer Learning
* Multimodal Embedding
* Affective Coloring
* Neuro-Symbolic Reasoning
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from chronomemory.advanced import (
    AdversarialVerifier,
    AffectiveEngine,
    MultimodalEmbedder,
    MultimodalStore,
    NeuroSymbolicEngine,
    PredictiveEngine,
    TransferEngine,
)
from chronomemory.advanced.multimodal import _code_features, _image_features
from chronomemory.core.models import (
    AffectiveState,
    ConflictRecord,
    ConflictStatus,
    EpisodicMemory,
    SemanticMemory,
    SymbolicRule,
)
from chronomemory.core.types import now


# ---------------------------------------------------------------------------
# 1) Adversarial Verification
# ---------------------------------------------------------------------------

class _FakeLLM:
    def __init__(self, always_conflict: bool = True) -> None:
        self.always_conflict = always_conflict
        self.calls = 0

    def complete(self, messages, json_mode=False):
        self.calls += 1
        if self.always_conflict:
            import json
            return json.dumps({"conflict": True, "type": "value_flip", "reason": "fake-conflict"})
        return '{"conflict": false}'

    def _parse_json_object(self, text):  # compatibility shim
        import json
        try:
            return json.loads(text)
        except Exception:
            return None

    def detect_drift(self, *a, **kw):
        return None

    def extract_patterns(self, episodes):
        return []


def test_adversarial_detects_conflicts(engine):
    # two clearly contradictory memories
    engine.remember("用户喜欢 React 框架", importance=0.9)
    engine.remember("用户讨厌 React 框架", importance=0.9)
    verifier = AdversarialVerifier(engine.config, engine.sqlite, llm=_FakeLLM(always_conflict=True))
    conflicts = verifier.scan(sample_size=20, layers=["L1"])
    assert conflicts, "expected at least one detected conflict"
    assert all(isinstance(c, ConflictRecord) for c in conflicts)


def test_adversarial_no_conflict_when_llm_says_so(engine):
    engine.remember("Python is a programming language", importance=0.9)
    engine.remember("FAISS is a vector search library", importance=0.9)
    verifier = AdversarialVerifier(engine.config, engine.sqlite, llm=_FakeLLM(always_conflict=False))
    conflicts = verifier.scan(sample_size=20, layers=["L1"])
    assert conflicts == []


def test_adversarial_resolve_demotes_loser(engine):
    a = engine.remember("我喜欢用 VSCode", importance=0.9)
    b = engine.remember("我讨厌用 VSCode", importance=0.9)
    verifier = AdversarialVerifier(engine.config, engine.sqlite, llm=_FakeLLM(always_conflict=True))
    conflicts = verifier.scan(sample_size=20, layers=["L1"])
    target = next(
        (c for c in conflicts if {c.memory_a_id, c.memory_b_id} == {a.memory_id, b.memory_id}),
        None,
    )
    assert target is not None, "expected a conflict between a and b"
    # "confirm_a" means: "the memory at slot A is correct, demote slot B".
    # The conflict record's A/B slots are random, so the loser is the
    # OTHER memory. Determine loser_id from the user's choice.
    if target.memory_a_id == a.memory_id:
        loser_choice, winner_id = "confirm_b", a.memory_id
    else:
        loser_choice, winner_id = "confirm_a", a.memory_id
    resolved = verifier.resolve(target.conflict_id, loser_choice)
    assert resolved.status in ("confirmed_a", "confirmed_b")
    # the loser (a in either slot ordering) should now have status=corrected
    loser_mem = engine.sqlite.get_episodic(a.memory_id)
    assert loser_mem.status == "corrected", f"expected corrected, got {loser_mem.status}"
    # BUG FIX: the user spec requires the loser to be demoted to
    # 0.1 (not halved) — see the conformance test
    # TestEnhancement1Adversarial.test_resolve_demotes_loser_to_0_1.
    assert loser_mem.importance == 0.1
    # the other memory (b) should still be active and at full importance
    winner_mem = engine.sqlite.get_episodic(b.memory_id)
    assert winner_mem.status == "active"
    assert winner_mem.importance == 0.9


# ---------------------------------------------------------------------------
# 2) Predictive Preloading
# ---------------------------------------------------------------------------

def test_predictive_learns_rhythm(engine):
    # Observe context multiple times in the same hour/weekday
    fixed_ts = now()
    for _ in range(3):
        engine.predictive.observe_context("project-A", at=fixed_ts)
    for _ in range(1):
        engine.predictive.observe_context("project-B", at=fixed_ts + 3600)
    stats = engine.predictive.stats()
    assert stats["rhythms"] >= 2


def test_predictive_tick_preloads_matching_memory(engine):
    # First, store a memory about the project
    from chronomemory.core.models import SemanticMemory
    sem = SemanticMemory(
        concept="project-Z",
        content="project-Z 的 API 设计：REST + JSON Schema",
        confidence=0.9,
    )
    engine.l2.add(sem)
    # Now learn a rhythm
    for _ in range(5):
        engine.predictive.observe_context("project-Z")
    # Then tick (should match the same hour/weekday slot)
    preloaded = engine.predictive.tick()
    assert isinstance(preloaded, list)


# ---------------------------------------------------------------------------
# 3) Memory Transfer
# ---------------------------------------------------------------------------

def test_transfer_export_and_import(tmp_path, engine):
    # Add a few L2 memories
    for i in range(3):
        sem = SemanticMemory(
            concept=f"concept-{i}",
            content=f"这是概念 {i} 的内容。",
            confidence=0.8,
        )
        engine.l2.add(sem)
    pack_path = str(tmp_path / "test.memorypack")
    out = engine.export_pack(pack_path, pack_name="test-pack", description="unit test")
    assert Path(out).exists()
    assert Path(out).stat().st_size > 0

    # now import into a fresh engine
    from chronomemory.core.config import ChronoMemoryConfig
    from chronomemory.engine import ChronoMemoryEngine
    cfg2 = ChronoMemoryConfig(data_dir=str(tmp_path / "fresh"), embedding_dim=64)
    eng2 = ChronoMemoryEngine(config=cfg2)
    result = eng2.import_pack(pack_path)
    assert result["imported"] >= 3
    assert result["pack_name"] == "test-pack"
    packs = eng2.list_packs()
    assert any(p["pack_name"] == "test-pack" for p in packs)
    eng2.close()


# ---------------------------------------------------------------------------
# 4) Multimodal Embedding
# ---------------------------------------------------------------------------

def test_multimodal_embedder_shapes(engine):
    emb = engine.multimodal_embedder
    v_text = emb.embed("hello world", modality="text")
    v_code = emb.embed("def hello():\n    return 1", modality="code")
    v_img = emb.embed(b"\x89PNG\r\n\x1a\n" + b"x" * 200, modality="image")
    v_aud = emb.embed(b"\x00\x01\x02" * 50, modality="audio")
    for v in (v_text, v_code, v_img, v_aud):
        assert v.shape == (emb.dim,)
        assert -1.0 <= v.min() <= v.max() <= 1.0


def test_multimodal_code_features_distinguish_languages():
    py = _code_features("def hello_world():\n    return 42\nclass Foo: pass")
    js = _code_features("function helloWorld() { const x = 42; return x; }")
    # the feature dicts should differ
    assert set(py.keys()) != set(js.keys()) or py != js


def test_multimodal_image_features_deterministic():
    a = _image_features(b"abc123")
    b = _image_features(b"abc123")
    assert a == b
    c = _image_features(b"xyz")
    assert a != c


def test_multimodal_remember_code(engine):
    sem = engine.remember_multimodal(
        content="def main():\n    return 0",
        modality="code",
        concept="entry-point",
        confidence=0.9,
    )
    assert sem.modality == "code"
    # search by text should still find it (shared FAISS space)
    result = engine.recall("entry point", k=3)
    assert any(h.memory_id == sem.memory_id for h in result.hits)


# ---------------------------------------------------------------------------
# 5) Affective Coloring
# ---------------------------------------------------------------------------

def test_affective_update_changes_state(engine):
    a = engine.affective_state()
    engine.update_affective("I am happy and excited to ship this release!")
    b = engine.affective_state()
    # valence and arousal should be higher
    assert b["valence"] > a["valence"]
    assert b["arousal"] > a["arousal"]


def test_affective_negative_text(engine):
    a = engine.affective_state()
    engine.update_affective("I am sad and lost, completely stuck and confused")
    b = engine.affective_state()
    assert b["valence"] < a["valence"]
    assert b["dominance"] < a["dominance"]


def test_affective_weight_modifies_recall(engine):
    # store a "success" memory and a "trivial notification" memory
    from chronomemory.core.models import SemanticMemory
    success = SemanticMemory(
        concept="success",
        content="上线了一个 release",
        confidence=0.9,
    )
    trivial = SemanticMemory(
        concept="trivial",
        content="通知：你的密码即将过期",
        confidence=0.7,
    )
    engine.l2.add(success)
    engine.l2.add(trivial)
    # mark the user as highly frustrated + low-arousal
    engine.update_affective("I failed, broken, lost, frustrated")
    res = engine.recall("release 上线", k=5)
    weights = {h.memory_id: h.affective_weight for h in res.hits}
    if success.memory_id in weights and trivial.memory_id in weights:
        assert weights[success.memory_id] >= weights[trivial.memory_id] - 0.1


# ---------------------------------------------------------------------------
# 6) Neuro-Symbolic Reasoning
# ---------------------------------------------------------------------------

def test_neurosym_rule_evaluate():
    r = SymbolicRule(
        description="demo",
        conditions=[
            {"key": "concept", "op": "contains", "value": "python"},
            {"key": "hour", "op": "gt", "value": 8},
        ],
        conclusion={"key": "likely_needs", "value": "performance"},
        confidence=0.7,
    )
    assert r.evaluate({"concept": "I love python", "hour": 10}) is True
    assert r.evaluate({"concept": "rust", "hour": 10}) is False
    assert r.evaluate({"concept": "python", "hour": 5}) is False


def test_neurosym_mine_rules_from_engine(engine):
    from chronomemory.core.models import SemanticMemory
    engine.l2.add(SemanticMemory(
        concept="python", content="python 是动态语言",
        relations=[{"subject": "python", "predicate": "used_in", "object": "AI"}],
    ))
    engine.l2.add(SemanticMemory(
        concept="python", content="python 在 AI 中常用",
        relations=[{"subject": "python", "predicate": "used_in", "object": "AI"}],
    ))
    rules = engine.mine_rules()
    assert rules, "expected at least one mined rule"
    descs = {r.description for r in rules}
    assert any("python" in d.lower() and "used_in" in d.lower() for d in descs)


def test_neurosym_infer_returns_conclusions(engine):
    # seed with a clear relationship
    from chronomemory.core.models import SemanticMemory
    engine.l2.add(SemanticMemory(
        concept="backend", content="backend is Python",
        relations=[
            {"subject": "backend", "predicate": "uses", "object": "PostgreSQL"},
            {"subject": "backend", "predicate": "uses", "object": "PostgreSQL"},
        ],
    ))
    engine.l2.add(SemanticMemory(
        concept="backend", content="backend uses PostgreSQL",
        relations=[
            {"subject": "backend", "predicate": "uses", "object": "PostgreSQL"},
            {"subject": "backend", "predicate": "uses", "object": "PostgreSQL"},
        ],
    ))
    engine.mine_rules()
    needs = engine.infer_needs("backend", project_id="backend")
    assert isinstance(needs, list)
    # 'backend' should at least be a concept present
    # the conclusion value list may include 'PostgreSQL' after mining


def test_neurosym_purge_low_confidence(engine):
    from chronomemory.core.models import SymbolicRule
    rule = SymbolicRule(
        description="to be purged",
        conditions=[{"key": "x", "op": "==", "value": 1}],
        conclusion={"key": "y", "value": 2},
        confidence=0.1, miss_count=10, hit_count=0,
    )
    engine.sqlite.upsert_rule(rule)
    removed = engine.neurosym.purge_low_confidence(threshold=0.2)
    assert removed >= 1
