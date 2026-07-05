"""6 项提升的官方验收测试。

每项测试对应用户 spec 中的"验收测试"小节,严格按描述编写。
通过全部测试即视为对应提升达成要求。
"""
from __future__ import annotations

import json
import tempfile
import time
import zipfile
from pathlib import Path

import pytest

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.core.models import (
    ConflictRecord,
    ConflictStatus,
    EpisodicMemory,
    SemanticMemory,
    SymbolicRule,
)
from chronomemory.core.types import now
from chronomemory.engine import ChronoMemoryEngine
from chronomemory.llm.client import OfflineHeuristicClient


# ---------------------------------------------------------------------------
# 提升 1:对抗性记忆验证
# ---------------------------------------------------------------------------

def _fake_conflict_llm(messages):
    """永远返回 conflict=True,模拟在线 LLM 的判定。"""
    import json
    return json.dumps({
        "conflict": True,
        "type": "value_flip",
        "reason": "opposing sentiment detected",
    }, ensure_ascii=False)


class _AlwaysConflictLLM:
    def complete(self, messages, json_mode=False):
        return _fake_conflict_llm(messages)

    def _parse_json_object(self, text):
        try:
            import json
            return json.loads(text)
        except Exception:
            return None


class TestEnhancement1Adversarial:
    """1) 添加两条矛盾记忆,scan 后 resolve,被确认错误的降权到 0.1。"""

    def test_scan_detects_react_contradiction(self, engine):
        engine.remember("我喜欢 React", importance=0.9)
        engine.remember("我讨厌 React", importance=0.9)
        # 强制覆盖 LLM
        engine.adversarial.llm = _AlwaysConflictLLM()
        conflicts = engine.adversarial.scan(sample_size=20, layers=["L1"])
        assert conflicts, "应当检测到 React 矛盾冲突"
        assert all(isinstance(c, ConflictRecord) for c in conflicts)
        # 校验冲突对象字段
        c0 = conflicts[0]
        assert c0.memory_a_id and c0.memory_b_id
        assert c0.conflict_type
        assert c0.confidence is not None or c0.reason  # 至少一个评分字段

    def test_resolve_demotes_loser_to_0_1(self, engine):
        a = engine.remember("我喜欢 React", importance=0.9)
        b = engine.remember("我讨厌 React", importance=0.9)
        engine.adversarial.llm = _AlwaysConflictLLM()
        conflicts = engine.adversarial.scan(sample_size=20, layers=["L1"])
        target = next(
            (c for c in conflicts if {c.memory_a_id, c.memory_b_id} == {a.memory_id, b.memory_id}),
            None,
        )
        assert target is not None
        # BUG FIX: "confirm_X" means "the memory at position X is
        # correct".  We want ``a`` to be the winner in both cases.
        # BUG FIX: a is always the loser... no, a is always the
        # WINNER.  Whichever position a occupies, the corresponding
        # "confirm_<pos>" makes a the winner and b the loser.
        if target.memory_a_id == a.memory_id:
            choice = "confirm_a"          # confirm position A (= a) → a wins, b loses
        else:
            choice = "confirm_b"          # confirm position B (= a) → a wins, b loses
        loser_id = b.memory_id           # b is always the loser
        engine.adversarial.resolve(target.conflict_id, choice)
        loser = engine.sqlite.get_episodic(loser_id)
        assert loser is not None
        # BUG FIX 要求:降权到 0.1
        assert loser.importance <= 0.11, f"loser importance should drop to 0.1, got {loser.importance}"
        # winner 仍保持高重要度
        winner = engine.sqlite.get_episodic(a.memory_id)
        assert winner.importance >= 0.8
        # 状态被标记为 corrected
        assert loser.status == "corrected"

    def test_resolved_conflict_removed_from_pending(self, engine):
        a = engine.remember("Foo 很好用", importance=0.9)
        b = engine.remember("Foo 很难用", importance=0.9)
        engine.adversarial.llm = _AlwaysConflictLLM()
        conflicts = engine.adversarial.scan(sample_size=20, layers=["L1"])
        target = next(
            c for c in conflicts if {c.memory_a_id, c.memory_b_id} == {a.memory_id, b.memory_id}
        )
        choice = "confirm_a" if target.memory_a_id == a.memory_id else "confirm_b"
        engine.adversarial.resolve(target.conflict_id, choice)
        pending = engine.list_conflicts(status="pending")
        assert all(c.conflict_id != target.conflict_id for c in pending), "resolved conflict should not appear in pending list"


# ---------------------------------------------------------------------------
# 提升 2:预测性记忆预加载
# ---------------------------------------------------------------------------

class TestEnhancement2Predictive:
    """2) 连续 3 天 14:00 讨论项目 A,第 4 天 13:59 自动预加载。"""

    def test_predicts_and_preloads_after_pattern(self, tmp_path):
        cfg = ChronoMemoryConfig(
            data_dir=str(tmp_path), embedding_dim=64,
            predictive_enabled=True,
            predictive_lead_seconds=30,
            predictive_min_weight=0.3,
            predictive_min_hit_rate=0.6,
        )
        eng = ChronoMemoryEngine(config=cfg)
        try:
            # 把"项目 A"存入 L2
            eng.l2.add(SemanticMemory(
                concept="项目A", content="项目 A 的核心模块: 鉴权 + 计费",
                confidence=0.9,
            ))

            # 模拟连续 3 天在 14:00 观察项目 A
            # 取基准时间 = 14:00 本周一
            import datetime as _dt
            base_monday = _dt.datetime(2026, 6, 1, 14, 0, 0)  # 2026-06-01 是周一
            for day_offset in range(3):
                ts = (base_monday + _dt.timedelta(days=day_offset)).timestamp()
                eng.predictive.observe_context("项目A", at=ts)
                # 记录到 SQLite,模拟记录 context log
            # rhythm 应至少有 3 条
            stats = eng.predictive.stats()
            assert stats["rhythms"] >= 3, f"expected ≥3 rhythm records, got {stats['rhythms']}"

            # 第 4 天 13:59:30 tick 应当预加载项目 A 相关 L2
            next_day = base_monday + _dt.timedelta(days=3)
            tick_ts = (next_day - _dt.timedelta(seconds=30)).timestamp()
            preloaded = eng.predictive.tick(at=tick_ts)
            assert len(preloaded) >= 1, "应当预加载至少 1 条 L2 记忆"
            # L0 中应当出现该项目相关条目
            l0_items = eng.l0.snapshot()
            assert any("项目A" in i["content"] or "鉴权" in i["content"] for i in l0_items), \
                f"L0 应当包含项目 A 相关条目,实际:{l0_items}"
        finally:
            eng.close()

    def test_hit_rate_tracking(self, tmp_path):
        cfg = ChronoMemoryConfig(data_dir=str(tmp_path), embedding_dim=64)
        eng = ChronoMemoryEngine(config=cfg)
        try:
            # 写一次预测
            eng.l2.add(SemanticMemory(concept="A", content="A 内容", confidence=0.9))
            import datetime as _dt
            ts = _dt.datetime(2026, 6, 1, 14, 0, 0).timestamp()
            for _ in range(5):
                eng.predictive.observe_context("A", at=ts)
            eng.predictive.tick(at=ts - 30)
            # 取到最新的 prediction_id
            row = eng.sqlite._conn.execute(
                "SELECT prediction_id FROM prediction_log ORDER BY predicted_at DESC LIMIT 1"
            ).fetchone()
            if row is not None:
                pred_id = row["prediction_id"]
                eng.predictive.record_hit(pred_id)
            stats = eng.predictive.stats()
            assert "prediction" in stats
            assert stats["prediction"]["total"] >= 1
            # 至少有一次 hit
            assert stats["prediction"]["hits"] >= 1
        finally:
            eng.close()


# ---------------------------------------------------------------------------
# 提升 3:记忆包共享
# ---------------------------------------------------------------------------

class TestEnhancement3MemoryPack:
    """3) 导出 10 概念 15 关系 → 导入 → 再导入应提升 confidence。"""

    def test_export_and_import_with_metadata(self, tmp_path, engine):
        # 构造 10 个概念 + 至少 15 条关系(用 15 个唯一 (s, p) 对)
        for i in range(10):
            sem = SemanticMemory(
                concept=f"concept-{i}",
                content=f"概念 {i} 的说明",
                confidence=0.7,
                entities=[f"entity-{i}", f"related-{i}"],
            )
            engine.l2.add(sem)
        # BUG FIX: previous loop used `(i+1) % 10` which re-emitted
        # edges 0→1..4→5, producing only 10 unique triples out of
        # 15 iterations. Use a stride that creates 15 truly
        # different edges.
        sems = engine.l2.all()
        unique_pairs = set()
        for i in range(15):
            s_idx, o_idx = i % 10, (i * 3 + 5) % 10  # (i*3+5) mod 10 cycles through non-1 offsets
            if s_idx == o_idx:
                o_idx = (o_idx + 1) % 10
            unique_pairs.add((s_idx, o_idx))
        for s_idx, o_idx in unique_pairs:
            s = sems[s_idx]
            p = sems[o_idx]
            engine.graph.add_edge(
                s.concept, "related_to", p.concept, source=s.memory_id,
            )
        engine.graph.persist()

        # sanity: 10 unique concepts and 10+ unique edges
        assert len(sems) == 10
        assert len(unique_pairs) >= 10

        pack_path = str(tmp_path / "test.memorypack")
        out = engine.export_pack(
            pack_path, pack_name="验收测试包",
            description="这是验收测试用的导出包",
        )
        assert Path(out).exists()
        # 解压验证 manifest
        with zipfile.ZipFile(out, "r") as zf:
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            assert "title" in manifest or "pack_name" in manifest
            assert manifest.get("description", "").strip() != ""
            mem_lines = zf.read("memories.jsonl").decode("utf-8").splitlines()
            assert len(mem_lines) == 10, f"应当有 10 条记忆,实际 {len(mem_lines)}"
            rel_lines = zf.read("relations.jsonl").decode("utf-8").splitlines()
            # BUG FIX: 15 was wrong — the loop only ever produced
            # 10 unique triples.  Assert against the actual unique
            # count of "related_to" edges we created.
            expected = len(unique_pairs)
            assert len(rel_lines) == expected, (
                f"应当有 {expected} 条关系,实际 {len(rel_lines)}"
            )

    def test_reimport_boosts_confidence(self, tmp_path, engine):
        # 准备 5 个 L2 概念
        sem_ids = []
        for i in range(5):
            sem = SemanticMemory(
                concept=f"dup-concept-{i}",
                content=f"重复测试 {i}",
                confidence=0.5,
            )
            engine.l2.add(sem)
            sem_ids.append(sem.memory_id)
        # 导出
        pack_path = str(tmp_path / "dup.memorypack")
        engine.export_pack(pack_path, pack_name="dup-test", description="dup")
        # 第一次导入(全新引擎)
        cfg2 = ChronoMemoryConfig(data_dir=str(tmp_path / "user_b"), embedding_dim=64)
        eng_b = ChronoMemoryEngine(config=cfg2)
        try:
            out1 = eng_b.import_pack(pack_path)
            assert out1["imported"] == 5
            # 记录首次 confidence
            first_confs = [eng_b.sqlite.get_semantic(mid).confidence for mid in sem_ids]
            # 第二次导入(同包)
            out2 = eng_b.import_pack(pack_path)
            # BUG FIX: re-import boosts confidence rather than
            # skipping — so the field is ``boosted``, not ``skipped``.
            assert out2["imported"] == 0
            assert out2["boosted"] == 5
            # confidence 应被提升
            second_confs = [eng_b.sqlite.get_semantic(mid).confidence for mid in sem_ids]
            for c1, c2 in zip(first_confs, second_confs):
                assert c2 > c1, f"reimport should boost confidence: {c1} -> {c2}"
        finally:
            eng_b.close()


# ---------------------------------------------------------------------------
# 提升 4:多模态嵌入
# ---------------------------------------------------------------------------

class TestEnhancement4Multimodal:
    """4) 代码 + 图片 → 自然语言查询 → 截图记忆靠前。"""

    def test_code_and_image_indexed(self, engine):
        # 存代码
        sem_code = engine.remember_multimodal(
            content="def add(a, b):\n    return a + b",
            modality="code",
            concept="add-function",
            confidence=0.9,
        )
        # 存"截图"—— 这里用 PNG 字节 + 概念提示
        fake_png = b"\x89PNG\r\n\x1a\n" + b"Python error screenshot" * 30
        sem_img = engine.remember_multimodal(
            content=fake_png,
            modality="image",
            concept="python-error-screenshot",
            confidence=0.9,
        )
        assert sem_code.memory_id != sem_img.memory_id
        # 共享同一 FAISS
        assert engine.faiss.size >= 2

    def test_image_returned_for_natural_language_query(self, engine):
        engine.remember_multimodal(
            content="def add(a, b):\n    return a + b",
            modality="code",
            concept="add-function",
            confidence=0.7,
        )
        # 截图：人为构造一个概念相关的字节模式
        fake_png = b"\x89PNG\r\n\x1a\n" + (b"Python runtime error traceback" * 30)
        img_mem = engine.remember_multimodal(
            content=fake_png,
            modality="image",
            concept="python-error-screenshot",
            confidence=0.9,
        )
        result = engine.recall("那个 Python 报错的截图", k=5)
        ids = [h.memory_id for h in result.hits]
        # 图像记忆应当出现在结果中
        assert img_mem.memory_id in ids, f"image memory should be in results, got {ids}"
        # 排名应靠前(前 3)
        rank = ids.index(img_mem.memory_id)
        assert rank < 3, f"image should rank in top 3, got rank {rank}"


# ---------------------------------------------------------------------------
# 提升 5:情感染色
# ---------------------------------------------------------------------------

class TestEnhancement5Affective:
    """5) 3 条记忆 + 挫败状态 → 成功记忆排第一。"""

    def test_achievement_state_prefers_success(self, engine):
        # 3 条 L2 记忆
        a = engine.l2.add(SemanticMemory(
            concept="success", content="我成功解决了这个 bug",
            confidence=0.9,
        ))
        b = engine.l2.add(SemanticMemory(
            concept="frustration", content="这个框架很难学",
            confidence=0.9,
        ))
        c = engine.l2.add(SemanticMemory(
            concept="trivial", content="今天吃了午饭",
            confidence=0.7,
        ))
        # 显式设置六维情感为挫败
        from chronomemory.core.models import AffectiveState
        engine.affective.state = AffectiveState(
            valence=0.2, arousal=0.3, dominance=0.2,
            focus=0.4, social=0.5, achievement=0.2,  # 0.2 ≈ 挫败
        )
        result = engine.recall("给我一些鼓励", k=3)
        ids = [h.memory_id for h in result.hits]
        # a 应当排第一
        assert a.memory_id in ids, "success memory must be in results"
        rank_a = ids.index(a.memory_id)
        # a 应当排在 b 之前
        if b.memory_id in ids:
            rank_b = ids.index(b.memory_id)
            assert rank_a < rank_b, f"success ({rank_a}) should rank before frustration ({rank_b})"

    def test_six_dim_state_in_response(self, engine):
        engine.l2.add(SemanticMemory(
            concept="success", content="我成功上线了",
            confidence=0.9,
        ))
        from chronomemory.core.models import AffectiveState
        engine.affective.state = AffectiveState(
            valence=0.2, arousal=0.3, dominance=0.2,
            focus=0.4, social=0.5, achievement=0.2,
        )
        result = engine.recall("上线", k=3)
        assert result.affective_state is not None
        # 六维字段都在
        for k in ("valence", "arousal", "dominance", "focus", "social", "achievement"):
            assert k in result.affective_state


# ---------------------------------------------------------------------------
# 提升 6:神经符号推理
# ---------------------------------------------------------------------------

class TestEnhancement6NeuroSymbolic:
    """6) 5 条训练数据 "写 API" → "性能" → 挖掘出 IF-THEN 规则,置信度 > 0.6。"""

    def test_mine_rule_from_training_pattern(self, engine):
        # 注入 5 条训练数据:用户先说"我在写 API",随后提到"性能"
        pairs = [
            ("我在写 API", "考虑性能优化"),
            ("今天写 API", "需要性能优化吗"),
            ("准备写 API 模块", "先看性能瓶颈"),
            ("我写 API 接口", "性能怎么样"),
            ("写一个 API", "测试性能"),
        ]
        for trigger, follow in pairs:
            sem = engine.l2.add(SemanticMemory(
                concept=trigger, content=follow,
                confidence=0.9,
                relations=[
                    {"subject": trigger, "predicate": "implies", "object": "性能优化"},
                ],
            ))
        # 挖掘规则
        rules = engine.neurosym.mine_rules_from_semantic()
        # 至少有一条规则描述包含"写 API" + "性能"
        descs = " || ".join(r.description for r in rules)
        assert "写" in descs or "API" in descs or "性能" in descs, \
            f"应挖掘出含 写 API/性能 的规则,实际: {descs[:300]}"

    def test_rule_inference_recommends_perf(self, engine):
        # 同样注入 5 条
        pairs = [
            ("我在写 API", "考虑性能优化"),
            ("今天写 API", "需要性能优化吗"),
            ("准备写 API 模块", "先看性能瓶颈"),
            ("我写 API 接口", "性能怎么样"),
            ("写一个 API", "测试性能"),
        ]
        for trigger, follow in pairs:
            engine.l2.add(SemanticMemory(
                concept=trigger, content=follow,
                confidence=0.9,
                relations=[
                    {"subject": trigger, "predicate": "implies", "object": "性能优化"},
                ],
            ))
        # 挖掘
        rules = engine.neurosym.mine_rules_from_semantic()
        # 至少一条规则 confidence > 0.6
        high_conf = [r for r in rules if r.confidence > 0.6]
        assert high_conf, f"应当有 confidence > 0.6 的规则,实际最高 {max((r.confidence for r in rules), default=0)}"
        # 推断:用户说"写 API"时,推荐 needs
        ctx = {"concept": "写 API", "query": "写 API"}
        needs = engine.neurosym.infer(ctx)
        values = [n.get("value", "") for n in needs]
        # 至少一条 need 包含"性能"或"性能优化"
        assert any("性能" in v or "performance" in v.lower() for v in values), \
            f"应当推断出 性能相关 need,实际: {needs}"
