"""Tests for the Ebbinghaus decay engine."""
from __future__ import annotations

import math
import time

import pytest

from chronomemory.core.models import EpisodicMemory, MemoryStatus
from chronomemory.engines import DecayEngine, DecayReport


def _make(stability: float, last_retrieved_at: float, importance: float = 0.5) -> EpisodicMemory:
    return EpisodicMemory(
        content="x",
        session_id="s",
        stability=stability,
        last_retrieved_at=last_retrieved_at,
        importance=importance,
    )


def test_recall_probability_at_t_zero_is_one():
    now = 1_000_000.0
    e = _make(stability=2.0, last_retrieved_at=now)
    eng = DecayEngine.__new__(DecayEngine)  # bypass config
    # bypass by using direct call
    assert abs(eng.recall_probability(e, at=now) - 1.0) < 1e-9


def test_recall_probability_decays_exponentially():
    eng = DecayEngine.__new__(DecayEngine)
    now = 1_000_000.0
    s = 1.0
    e = _make(stability=s, last_retrieved_at=now)
    # 1 day later
    p1 = eng.recall_probability(e, at=now + 86400)
    # 2 days later
    p2 = eng.recall_probability(e, at=now + 86400 * 2)
    assert p1 < 1.0 < p2 == pytest.approx(0) or p2 < p1
    assert abs(p1 - math.exp(-1.0)) < 1e-9
    assert abs(p2 - math.exp(-2.0)) < 1e-9


def test_boost_increases_stability_and_resets_clock():
    eng = DecayEngine.__new__(DecayEngine)
    eng.config = type("C", (), {"l1_stability_boost_on_retrieval": 2.0})()
    e = _make(stability=1.0, last_retrieved_at=time.time() - 10 * 86400)
    original_clock = e.last_retrieved_at
    boosted = eng.boost(e)
    assert boosted.stability == 2.0
    assert boosted.last_retrieved_at >= original_clock
    # the boost should pull the clock forward to ~now
    assert boosted.last_retrieved_at > original_clock + 10 * 86400 - 1
    assert boosted.retrieval_count == 1


def test_evaluate_classifies_archive_and_decayed(monkeypatch):
    cfg = type(
        "C",
        (),
        {
            "decay_archive_threshold": 0.1,
            "l1_stability_boost_on_retrieval": 1.5,
        },
    )()
    eng = DecayEngine(config=cfg)
    now = time.time()
    very_old = _make(stability=0.1, last_retrieved_at=now - 30 * 86400)
    somewhat_old = _make(stability=0.3, last_retrieved_at=now - 2 * 86400)
    fresh = _make(stability=2.0, last_retrieved_at=now)
    already_archived = _make(stability=0.1, last_retrieved_at=now - 100 * 86400)
    already_archived.status = MemoryStatus.ARCHIVED.value
    report = eng.evaluate([very_old, somewhat_old, fresh, already_archived])
    assert very_old.memory_id in report.to_archive
    assert fresh.memory_id not in report.to_archive
    assert fresh.memory_id not in report.decayed
    assert already_archived.memory_id not in report.to_archive
    assert isinstance(report, DecayReport)


def test_half_life_days():
    assert abs(DecayEngine.half_life_days(1.0) - math.log(2)) < 1e-9
    assert abs(DecayEngine.half_life_days(2.0) - 2 * math.log(2)) < 1e-9
