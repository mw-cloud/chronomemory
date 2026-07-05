"""暴力压力测试 — 10 类场景。

使用方式:  pytest tests/stress_test.py -v -s --tb=short
"""
from __future__ import annotations

import json
import os
import random
import shutil
import string
import tempfile
import threading
import time
import tracemalloc
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pytest

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.core.models import (
    AffectiveState,
    EpisodicMemory,
    SemanticMemory,
    SymbolicRule,
)
from chronomemory.engine import ChronoMemoryEngine


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _new_engine(tmp: Path, dim: int = 64) -> ChronoMemoryEngine:
    cfg = ChronoMemoryConfig(data_dir=str(tmp), embedding_dim=dim)
    return ChronoMemoryEngine(config=cfg)


# ---------------------------------------------------------------------------
# 1. Scale & Volume
# ---------------------------------------------------------------------------

class TestScaleAndVolume:
    """大量数据的吞吐量与内存占用。"""

    def test_1000_l1_memories(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            t0 = time.time()
            for i in range(1000):
                eng.remember(f"事件 {i} 包含一些中文和 English mixed content", importance=0.3 + (i % 7) * 0.1)
            t_write = time.time() - t0
            # 检索 100 次
            t0 = time.time()
            for _ in range(100):
                eng.recall("包含", k=5)
            t_search = time.time() - t0
            print(f"\n[1000 L1] 写入 {t_write:.2f}s, 100次检索 {t_search:.2f}s")
            assert t_write < 60, f"1000次写入耗时过长: {t_write:.1f}s"
            assert t_search < 30, f"100次检索耗时过长: {t_search:.1f}s"
        finally:
            eng.close()

    def test_500_l2_memories_with_graph(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            t0 = time.time()
            for i in range(500):
                sem = SemanticMemory(
                    concept=f"concept_{i}",
                    content=f"概念 {i} 包含内容 {random.randint(0, 100000)}",
                    confidence=0.5 + (i % 5) * 0.1,
                    entities=[f"ent_{i}", f"ent_{(i + 1) % 500}"],
                )
                eng.l2.add(sem)
                eng.graph.add_edge(f"concept_{i}", "related_to", f"concept_{(i + 1) % 500}", source=sem.memory_id)
            eng.graph.persist()
            t_write = time.time() - t0
            t0 = time.time()
            for _ in range(50):
                eng.recall("概念", k=10)
            t_search = time.time() - t0
            print(f"\n[500 L2 + 图] 写入 {t_write:.2f}s, 50次检索 {t_search:.2f}s")
            assert t_write < 60
            assert t_search < 30
        finally:
            eng.close()

    def test_memory_leak_under_load(self, tmp_path):
        """长跑负载下无明显内存泄漏。"""
        eng = _new_engine(tmp_path)
        try:
            tracemalloc.start()
            snap1 = tracemalloc.take_snapshot()
            for i in range(500):
                eng.remember(f"事件 {i}", importance=0.5)
                if i % 50 == 0:
                    eng.recall("事件", k=3)
            snap2 = tracemalloc.take_snapshot()
            diff = sum(s.size_diff for s in snap2.compare_to(snap1, 'lineno'))
            diff_mb = diff / 1024 / 1024
            print(f"\n[Memory leak] 500 ops 内存变化: {diff_mb:+.2f} MB")
            tracemalloc.stop()
            # 允许一定的缓存增长(分词/嵌入)但不应超过 50MB
            assert diff_mb < 50, f"潜在内存泄漏: {diff_mb:.1f} MB"
        finally:
            eng.close()


# ---------------------------------------------------------------------------
# 2. Concurrent Access
# ---------------------------------------------------------------------------

class TestConcurrency:
    """并发读写时的稳定性。"""

    def test_concurrent_writes(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            errors: list[Exception] = []

            def writer(start: int, count: int):
                try:
                    for i in range(start, start + count):
                        eng.remember(f"concurrent {threading.current_thread().name} {i}",
                                     importance=0.5)
                except Exception as e:
                    errors.append(e)

            t0 = time.time()
            threads = [threading.Thread(target=writer, args=(i * 100, 100), name=f"w{i}")
                       for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            t_total = time.time() - t0
            print(f"\n[8 threads x 100 writes] {t_total:.2f}s errors={len(errors)}")
            # SQLite 锁可能偶发,但应该 ≤ 2%
            assert len(errors) <= 8, f"并发写错误过多: {len(errors)}"
        finally:
            eng.close()

    def test_concurrent_reads(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            for i in range(50):
                eng.remember(f"baseline {i}", importance=0.5)

            errors: list[Exception] = []

            def reader():
                try:
                    for _ in range(20):
                        eng.recall("baseline", k=5)
                except Exception as e:
                    errors.append(e)

            with ThreadPoolExecutor(max_workers=16) as ex:
                futures = [ex.submit(reader) for _ in range(16)]
                for f in as_completed(futures):
                    f.result()
            print(f"\n[16 threads x 20 reads] errors={len(errors)}")
            assert not errors, f"并发读错误: {errors[:3]}"
        finally:
            eng.close()


# ---------------------------------------------------------------------------
# 3. Boundary Cases
# ---------------------------------------------------------------------------

class TestBoundary:
    """极端输入值的健壮性。"""

    @pytest.mark.parametrize("content", [
        "",
        " ",
        "\n\n\n",
        "a",
        "😀" * 100,
        "中" * 5000,
        "\u0000\u0000\u0000",
        "🇨🇳中国" * 50,         # 国旗 emoji (ZWJ 序列)
        "UPPER " * 100 + "lower " * 100,
        "x" * 50 + "\n" + "y" * 50 + "\n" + "z" * 50,
        string.punctuation * 50,
    ])
    def test_extreme_content_does_not_crash(self, tmp_path, content):
        eng = _new_engine(tmp_path)
        try:
            # 仅在内容非空且 < 50k 字符时写入(避免耗时)
            if content and len(content) < 50000:
                ep = eng.remember(content, importance=0.5)
                assert ep.memory_id
            result = eng.recall(content[:100] if content else "x", k=3)
            assert result is not None
        finally:
            eng.close()

    def test_empty_and_none_metadata(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            eng.remember("test", importance=0.5, entities=[], metadata={})
            eng.remember("test2", importance=None, entities=None, metadata=None)
            # L2 with all-default
            sem = SemanticMemory(concept="x", content="y")
            eng.l2.add(sem)
            # 对比检索
            r = eng.recall("test", k=3)
            assert len(r.hits) >= 0  # 不应崩溃
        finally:
            eng.close()


# ---------------------------------------------------------------------------
# 4. Persistence & Recovery
# ---------------------------------------------------------------------------

class TestPersistence:
    """写后重开,数据完整性。"""

    def test_persistence_after_restart(self, tmp_path):
        data_dir = tmp_path / "persistent"
        cfg = ChronoMemoryConfig(data_dir=str(data_dir), embedding_dim=64)
        # 第一轮:写入
        eng1 = ChronoMemoryEngine(config=cfg)
        sems = [eng1.remember(f"persist {i}", importance=0.6) for i in range(20)]
        l2 = eng1.l2.add(SemanticMemory(concept="persist_l2", content="重要知识", confidence=0.9))
        eng1.scan_for_conflicts(force=True)
        eng1.predictive.observe_context("project-persist")
        eng1.affective.update_from_text("非常成功")
        eng1.close()
        # 第二轮:重新打开,数据应保留
        cfg2 = ChronoMemoryConfig(data_dir=str(data_dir), embedding_dim=64)
        eng2 = ChronoMemoryEngine(config=cfg2)
        try:
            for s in sems:
                loaded = eng2.sqlite.get_episodic(s.memory_id)
                assert loaded is not None, f"Episode {s.memory_id} lost after restart"
            assert eng2.sqlite.get_semantic(l2.memory_id) is not None, "L2 lost"
            # 工作节奏数据保留
            stats = eng2.predictive.stats()
            assert stats["rhythms"] >= 1
            # 情感染色保留
            assert eng2.affective.state is not None
            # adversarial 引擎可调用
            eng2.scan_for_conflicts(force=True)
        finally:
            eng2.close()


# ---------------------------------------------------------------------------
# 5. Adversarial Edge Cases
# ---------------------------------------------------------------------------

class TestAdversarialStress:
    """对抗性验证的边界场景。"""

    def test_self_pair_skipped(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            eng.adversarial.llm = type("FakeLLM", (), {
                "complete": lambda *a, **kw: json.dumps({"conflict": True, "type": "value_flip", "confidence": 0.9}),
                "_parse_json_object": lambda self, t: json.loads(t),
            })()
            eng.remember("X", importance=0.5)
            eng.remember("X", importance=0.5)
            eng.remember("Y", importance=0.5)
            conflicts = eng.adversarial.scan(sample_size=50, layers=["L1"])
            # 不应该有 self-pair 冲突
            ids = [(c.memory_a_id, c.memory_b_id) for c in conflicts]
            self_loops = [(a, b) for a, b in ids if a == b]
            assert not self_loops, f"self-pair conflicts found: {self_loops}"
        finally:
            eng.close()

    def test_triple_conflict_resolution(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            # 3 个相互矛盾的版本
            a = eng.remember("Rust 很好", importance=0.9)
            b = eng.remember("Rust 很差", importance=0.9)
            c = eng.remember("Rust 凑合", importance=0.9)
            eng.adversarial.llm = type("FakeLLM", (), {
                "complete": lambda *a, **kw: json.dumps({"conflict": True, "type": "value_flip", "confidence": 0.9}),
                "_parse_json_object": lambda self, t: json.loads(t),
            })()
            conflicts = eng.adversarial.scan(sample_size=20, layers=["L1"])
            # 至少应有 1 个冲突对(C(3,2) = 3 对)
            assert len(conflicts) >= 1
            # 解析所有冲突
            # BUG FIX: use a different loop variable to avoid
            # shadowing the outer ``c`` EpisodicMemory.
            for cnf in conflicts:
                choice = "confirm_a" if cnf.memory_a_id == a.memory_id else "confirm_b"
                eng.adversarial.resolve(cnf.conflict_id, choice)
            # 被 a 否决的(b, c)都应降权
            for loser in (b, c):
                loaded = eng.sqlite.get_episodic(loser.memory_id)
                assert loaded is not None
                assert loaded.importance <= 0.11
        finally:
            eng.close()


# ---------------------------------------------------------------------------
# 6. Predictive Edge Cases
# ---------------------------------------------------------------------------

class TestPredictiveStress:
    """预测引擎的极端行为。"""

    def test_observation_burst(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            import datetime as _dt
            t0 = _dt.datetime(2026, 6, 1, 9, 0, 0).timestamp()
            for i in range(1000):
                eng.predictive.observe_context(f"project-{i % 5}", at=t0 + i)
            stats = eng.predictive.stats()
            print(f"\n[1000 obs] rhythms={stats['rhythms']}")
            assert stats["rhythms"] <= 1000  # 不崩溃
        finally:
            eng.close()

    def test_no_rhythm_data_first_use(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            # 首次使用就 tick
            result = eng.predictive.tick()
            assert result == []  # 无数据时不应预加载
            stats = eng.predictive.stats()
            assert stats["prediction"]["total"] == 0
        finally:
            eng.close()

    def test_rapid_observation_and_tick(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            import datetime as _dt
            base = _dt.datetime(2026, 6, 1, 14, 0, 0).timestamp()
            for d in range(7):
                ts = base + d * 86400
                eng.predictive.observe_context("rapid-project", at=ts)
            # 立刻 tick
            eng.predictive.tick(at=base + 7 * 86400 - 30)
            stats = eng.predictive.stats()
            print(f"\n[rapid] prediction total={stats['prediction']['total']}")
        finally:
            eng.close()


# ---------------------------------------------------------------------------
# 7. Multimodal Edge Cases
# ---------------------------------------------------------------------------

class TestMultimodalStress:
    """多模态的极端输入。"""

    def test_empty_bytes(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            sem = eng.remember_multimodal(content=b"", modality="image", concept="empty")
            assert sem.memory_id
            result = eng.recall("empty", k=3)
            assert result is not None
        finally:
            eng.close()

    def test_large_image_5mb(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            big = os.urandom(5 * 1024 * 1024)
            t0 = time.time()
            sem = eng.remember_multimodal(content=big, modality="image", concept="big-image")
            t = time.time() - t0
            print(f"\n[5MB image] 入库耗时 {t:.2f}s")
            assert t < 10
            assert sem.memory_id
        finally:
            eng.close()

    def test_all_modalities(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            for m in ("text", "code", "image", "audio"):
                sem = eng.remember_multimodal(
                    content=b"x" * 100 if m in ("image", "audio") else f"text {m}",
                    modality=m, concept=f"{m}-concept",
                )
                assert sem.memory_id
                assert sem.modality == m
        finally:
            eng.close()


# ---------------------------------------------------------------------------
# 8. Affective Edge Cases
# ---------------------------------------------------------------------------

class TestAffectiveStress:
    """情感染色的极端状态。"""

    def test_extreme_values_dont_crash(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            from chronomemory.core.models import AffectiveState
            for v in (0.0, 0.5, 1.0, -0.1, 1.5):  # 最后两个超界
                state = AffectiveState(
                    valence=v, arousal=v, dominance=v,
                    focus=v, social=v, achievement=v,
                )
                eng.affective.state = state
                r = eng.recall("test", k=3)
                assert r is not None
        finally:
            eng.close()

    def test_extreme_text_polarity(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            for txt in [
                "我成功了!上线了!完美!搞定了!发布!",
                "失败失败失败,崩溃,报错,卡住,放弃,搞不定,挫败,stuck,failed",
                "中午吃了午饭,天气晴朗,早安,晚安,chitchat",
                "",  # 空文本
                "中性的内容",  # 中性
                "x" * 10000,  # 噪声
            ]:
                eng.affective.update_from_text(txt)
                state = eng.affective.state
                # 状态字段应在合理范围
                for k in ("valence", "arousal", "dominance", "focus", "social", "achievement"):
                    v = getattr(state, k)
                    assert 0.0 <= v <= 1.0, f"{k} out of range after '{txt[:20]}': {v}"
        finally:
            eng.close()


# ---------------------------------------------------------------------------
# 9. Neuro-symbolic Edge Cases
# ---------------------------------------------------------------------------

class TestNeuroSymbolicStress:
    """神经符号的极端场景。"""

    def test_mining_with_empty_l2(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            rules = eng.neurosym.mine_rules_from_semantic()
            assert rules == []
        finally:
            eng.close()

    def test_mining_with_thousands_of_relations(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            for i in range(200):
                eng.l2.add(SemanticMemory(
                    concept=f"c{i}", content=f"c{i} content",
                    relations=[
                        {"subject": f"c{i}", "predicate": "implies", "object": f"out_{i % 10}"},
                    ],
                ))
            t0 = time.time()
            rules = eng.neurosym.mine_rules_from_semantic()
            t = time.time() - t0
            print(f"\n[200 relations] 挖掘 {t:.2f}s, 规则数 {len(rules)}")
            assert t < 10
        finally:
            eng.close()

    def test_rule_self_loop_no_infinite_recursion(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            # 注入一个自引用规则
            rule = SymbolicRule(
                description="self-loop",
                conditions=[{"key": "concept", "op": "contains", "value": "x"}],
                conclusion={"key": "related", "value": "x"},
                confidence=0.9,
            )
            eng.sqlite.upsert_rule(rule)
            # infer 不应陷入死循环
            ctx = {"concept": "x", "query": "x"}
            t0 = time.time()
            needs = eng.neurosym.infer(ctx)
            t = time.time() - t0
            assert t < 5
        finally:
            eng.close()


# ---------------------------------------------------------------------------
# 10. Memory Pack Stress
# ---------------------------------------------------------------------------

class TestMemoryPackStress:
    """记忆包导出/导入的极端场景。"""

    def test_export_500_concepts(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            for i in range(500):
                eng.l2.add(SemanticMemory(
                    concept=f"c{i}", content=f"content {i}", confidence=0.5,
                ))
            t0 = time.time()
            path = eng.export_pack(str(tmp_path / "big.memorypack"),
                                   pack_name="big", description="big")
            t = time.time() - t0
            print(f"\n[500 concepts export] {t:.2f}s, size {os.path.getsize(path)} bytes")
            assert t < 10
            # Round-trip
            cfg2 = ChronoMemoryConfig(data_dir=str(tmp_path / "b"), embedding_dim=64)
            eng2 = ChronoMemoryEngine(config=cfg2)
            try:
                out = eng2.import_pack(path)
                print(f"[500 import] imported={out['imported']}")
                assert out["imported"] >= 500
            finally:
                eng2.close()
        finally:
            eng.close()

    def test_corrupted_pack(self, tmp_path):
        cfg2 = ChronoMemoryConfig(data_dir=str(tmp_path / "b"), embedding_dim=64)
        eng2 = ChronoMemoryEngine(config=cfg2)
        try:
            bad = tmp_path / "bad.memorypack"
            with zipfile.ZipFile(str(bad), "w") as zf:
                zf.writestr("manifest.json", "{not-json")
                zf.writestr("memories.jsonl", "not json line\n")
            # 不应崩溃
            try:
                out = eng2.import_pack(str(bad))
                print(f"\n[corrupt pack] result: {out}")
            except Exception as e:
                # 抛出可读异常也 OK
                assert "json" in str(e).lower() or "manifest" in str(e).lower() or "memorypack" in str(e).lower()
        finally:
            eng2.close()
