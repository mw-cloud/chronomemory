"""End-to-end demo of the six advanced capabilities.

Run with:
    python examples/advanced_usage.py            # English
    python examples/advanced_usage.py --zh       # Chinese
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.engine import ChronoMemoryEngine
from chronomemory.i18n import get_language, set_language


_LABELS = {
    "en": {
        "data_dir": "📁 data dir",
        "s1": "[1] Remembering memories with project context …",
        "affective_after": "   affective state after fail input:",
        "s2": "[2] Adversarial scan: looking for contradictions …",
        "s2_detected": "   detected {n} conflict(s)",
        "s2_conflict": "   - {t}: {r}",
        "s3": "[3] Predictive preloading for project-rag …",
        "s3_preloaded": "   preloaded {n} memory ids into L0",
        "s3_stats": "   predictive stats: {s}",
        "s4": "[4] Multimodal: storing a code memory …",
        "s4_stored": "   stored {mid} modality={m}",
        "s5": "[5] Affective recall: frustrated user looking for success …",
        "s5_hit": "   [{c}] decay={d:.2f} affect={a:.2f} | {content}",
        "s6": "[6] Mining IF-THEN rules …",
        "s6_mined": "   mined {n} rules",
        "s6_needs": "   inferred needs for 'project-rag': {n}",
        "s7": "[7] Exporting .memorypack …",
        "s7_path": "   exported → {p}",
        "s8": "[8] Re-importing into a fresh engine …",
        "s8_imported": "   imported={i} skipped={s}",
        "s8_packs": "   packs: {p}",
        "s9": "[9] Final stats:",
        "s9_l0": "   L0 items: {n}",
        "s9_l2": "   L2 concepts: {n}",
        "s9_conflicts": "   conflict log: {n}",
        "done": "✅ done.",
        "aff_text": "I failed again, frustrated and lost",
    },
    "zh": {
        "data_dir": "📁 数据目录",
        "s1": "[1] 用项目上下文记录记忆 …",
        "affective_after": "   '失败' 输入后的情感状态:",
        "s2": "[2] 对抗扫描: 寻找矛盾 …",
        "s2_detected": "   发现 {n} 个冲突",
        "s2_conflict": "   - {t}: {r}",
        "s3": "[3] 为 project-rag 预测性预加载 …",
        "s3_preloaded": "   已预加载 {n} 条记忆到 L0",
        "s3_stats": "   预测统计: {s}",
        "s4": "[4] 多模态: 存储一条代码记忆 …",
        "s4_stored": "   已存 {mid} 模态={m}",
        "s5": "[5] 情感检索: 挫败用户找成功经验 …",
        "s5_hit": "   [{c}] decay={d:.2f} affect={a:.2f} | {content}",
        "s6": "[6] 挖 IF-THEN 规则 …",
        "s6_mined": "   挖出 {n} 条规则",
        "s6_needs": "   为 'project-rag' 推断的需求: {n}",
        "s7": "[7] 导出 .memorypack …",
        "s7_path": "   已导出 → {p}",
        "s8": "[8] 重新导入到新引擎 …",
        "s8_imported": "   imported={i} skipped={s}",
        "s8_packs": "   记忆包: {p}",
        "s9": "[9] 最终统计:",
        "s9_l0": "   L0 条数: {n}",
        "s9_l2": "   L2 概念: {n}",
        "s9_conflicts": "   冲突日志: {n}",
        "done": "✅ 完成。",
        "aff_text": "我又失败了,挫败又迷茫",
    },
}


def L(key: str, **kw) -> str:
    lang = get_language()
    msg = _LABELS.get(lang, _LABELS["en"]).get(key, key)
    try:
        return msg.format(**kw)
    except (KeyError, IndexError):
        return msg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zh", action="store_true")
    args = parser.parse_args()
    if args.zh:
        set_language("zh")

    tmp = Path(tempfile.mkdtemp(prefix="chronomemory_adv_"))
    cfg = ChronoMemoryConfig(
        data_dir=str(tmp),
        embedding_dim=128,
        replay_min_episodes=3,
        l2_min_cluster_size=2,
        language="zh" if args.zh else "en",
    )
    print(f"{L('data_dir')}: {tmp}\n")

    engine = ChronoMemoryEngine(config=cfg)

    # ---- remember with project context (predictive rhythm learning) ----
    print(L("s1"))
    if args.zh:
        samples = [
            ("RAG 用 FAISS 做向量检索", "project-rag", 0.9),
            ("MCP 让 Agent 调用外部工具", "project-agent", 0.9),
            ("成功上线 release v1.0", "project-rag", 0.8),
            ("失败:unit test 报错", "project-rag", 0.5),
        ]
    else:
        samples = [
            ("RAG uses FAISS for vector search", "project-rag", 0.9),
            ("MCP lets the Agent call external tools", "project-agent", 0.9),
            ("Released v1.0 successfully", "project-rag", 0.8),
            ("Failure: unit test errored", "project-rag", 0.5),
        ]
    for content, project, importance in samples:
        engine.remember(
            content,
            session_id=project,
            importance=importance,
            project_id=project,
        )
    print(L("affective_after"))
    print("   ", engine.affective_state())

    # ---- 1) adversarial scan -----------------------------------------
    print("\n" + L("s2"))
    conflicts = engine.scan_for_conflicts(force=True)
    print(L("s2_detected", n=len(conflicts)))
    for c in conflicts[:3]:
        print(L("s2_conflict", t=c.conflict_type, r=c.reason))

    # ---- 2) predictive preloading -------------------------------------
    print("\n" + L("s3"))
    preloaded = engine.preload_for_context(project_id="project-rag")
    print(L("s3_preloaded", n=len(preloaded)))
    print(L("s3_stats", s=engine.predictive_stats()))

    # ---- 4) multimodal memory ---------------------------------------
    print("\n" + L("s4"))
    code = """
    def merge_ranker(hits, weights):
        return sorted(zip(hits, weights), key=lambda x: -x[1])
    """
    sem = engine.remember_multimodal(
        content=code, modality="code", concept="reranker",
        confidence=0.9, entities=["merge", "ranker", "weight"],
    )
    print(L("s4_stored", mid=sem.memory_id[:8], m=sem.modality))

    # ---- 5) affective state-aware recall -----------------------------
    print("\n" + L("s5"))
    engine.update_affective(L("aff_text"))
    q = "release" if not args.zh else "上线"
    res = engine.recall(q, k=3)
    for h in res.hits:
        print(L("s5_hit", c=h.channel, d=h.decay_weight,
                  a=h.affective_weight, content=h.content[:40]))

    # ---- 6) neuro-symbolic rule mining -------------------------------
    print("\n" + L("s6"))
    rules = engine.mine_rules()
    print(L("s6_mined", n=len(rules)))
    needs = engine.infer_needs("project-rag", project_id="project-rag")
    print(L("s6_needs", n=len(needs)))

    # ---- 3) transfer ------------------------------------------------
    print("\n" + L("s7"))
    pack = str(tmp / "community.memorypack")
    engine.export_pack(pack, pack_name="rag-best-practices",
                       description="Shared knowledge for RAG projects" if not args.zh
                                   else "RAG 项目共享知识")
    print(L("s7_path", p=pack))

    print("\n" + L("s8"))
    cfg2 = ChronoMemoryConfig(data_dir=str(tmp / "fresh"), embedding_dim=128,
                              language="zh" if args.zh else "en")
    fresh = ChronoMemoryEngine(config=cfg2)
    out = fresh.import_pack(pack)
    print(L("s8_imported", i=out["imported"], s=out["skipped"]))
    print(L("s8_packs", p=fresh.list_packs()))
    fresh.close()

    # ---- final stats -----------------------------------------------
    print("\n" + L("s9"))
    print(f"   {engine.sqlite.stats()}")
    print(L("s9_l0", n=len(engine.l0)))
    print(L("s9_l2", n=engine.l2.count()))
    print(L("s9_conflicts", n=len(engine.list_conflicts())))

    engine.close()
    shutil.rmtree(tmp, ignore_errors=True)
    print("\n" + L("done"))


if __name__ == "__main__":
    main()
