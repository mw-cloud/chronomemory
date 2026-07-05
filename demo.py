"""ChronoMemory interactive demo — run it and see the effect.

Usage:
    python demo.py            # default (English) — press Enter to step
    python demo.py --zh       # Chinese
    DEMO_AUTO=1 python demo.py    # auto-run, no pauses

This script walks through 10 capabilities end-to-end and prints human-
readable output. The language is controlled either by the
``--zh``/``--en`` flag or by ``ChronoMemoryConfig.language``.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.engine import ChronoMemoryEngine
from chronomemory.i18n import set_language, t


# ---- demo i18n strings (extra strings only used by the demo) -----------
_DEMO_EXTRA: dict[str, dict[str, str]] = {
    "en": {
        "demo.workdir": "work dir",
        "demo.stored_n": "  stored {n} memories",
        "demo.recall_query": "recall '{query}' → top {k}",
        "demo.took": "took {ms:.2f} ms via {channels}",
        "demo.stability_before": "  initial: stability={s:.4f}  retrieval_count={c}",
        "demo.stability_after": "  after 5 recalls: stability={s:.4f}  retrieval_count={c}",
        "demo.stability_grew": "  stability grew from {a:.3f} to {b:.3f} (more use ⇒ more stable)",
        "demo.affective_state": "  current affective state:",
        "demo.affective_recall": "recall '{q}' (after frustration weighting), order:",
        "demo.affective_tag_ok": "✓ success",
        "demo.affective_tag_fail": "✗ failure",
        "demo.contradictions_stored": "  stored {n} pairs of contradicting memories",
        "demo.scan_found": "scan: found {n} conflicts:",
        "demo.consolidate_console": "first write a lot of similar L1 memories, then trigger consolidation...",
        "demo.consolidate_result": "consolidation: {clusters} clusters → {new} new L2 concepts",
        "demo.predict_setup": "simulate user opening 'project alpha' every day at 9am...",
        "demo.predict_predicted": "system predicted: {n} memories likely needed",
        "demo.versions_header": "'{concept}' full version chain (total {n} versions):",
        "demo.version_line": "    v{v}: {content} (confidence {c:.2f})",
        "demo.pack_exported": "  exported: {name} ({size} bytes)",
        "demo.pack_imported": "  imported into fresh engine: {n} memories",
        "demo.pack_verify": "  verify: fresh engine L2 count = {n}",
        "demo.multimodal_stored": "  stored code + image memories",
        "demo.multimodal_hit": "text query '{q}' → cross-modal hits:",
        "demo.l1_before": "  L1 before: {n}",
        "demo.l2_count": "  L2 concept count: {n}",
        "demo.l2_sample": "    • {concept}: {content}",
        "demo.rule_setup": "establish a pattern: 'when opening project X, we always need doc Y'",
        "demo.rule_mined": "  mined {n} rules:",
        "demo.rule_line": "    IF concept contains '{cond}' → THEN likely_needs='{concl}'  (confidence={c:.2f})  ({desc})",
        "demo.end_title": "demo finished",
        "demo.end_summary": (
            "  you have seen every core capability of ChronoMemory:\n"
            "    [1] remember / recall\n"
            "    [2] Ebbinghaus decay\n"
            "    [3] affective-aware recall\n"
            "    [4] adversarial self-check\n"
            "    [5] experience-replay consolidation\n"
            "    [6] predictive preloading\n"
            "    [7] concept version evolution\n"
            "    [8] memory pack sharing\n"
            "    [9] multimodal unified recall\n"
            "    [10] neuro-symbolic reasoning\n"
            "\n"
            "  data is kept at: {path}\n"
            "  feel free to inspect the SQLite / FAISS / NetworkX files\n"
        ),
    },
    "zh": {
        "demo.workdir": "工作目录",
        "demo.stored_n": "  已写入 {n} 条记忆",
        "demo.recall_query": "检索 '{query}' → top {k}",
        "demo.took": "耗时 {ms:.2f} ms, 通道: {channels}",
        "demo.stability_before": "  初始: stability={s:.4f}  retrieval_count={c}",
        "demo.stability_after": "  5 次检索后: stability={s:.4f}  retrieval_count={c}",
        "demo.stability_grew": "  稳定性从 {a:.3f} 升到 {b:.3f} (用得越多越稳)",
        "demo.affective_state": "  当前情感状态:",
        "demo.affective_recall": "检索 '任务' (挫败态加权后), 排序:",
        "demo.affective_tag_ok": "✓ 成功",
        "demo.affective_tag_fail": "✗ 失败",
        "demo.contradictions_stored": "  已写入 {n} 对矛盾记忆",
        "demo.scan_found": "扫描结果: 发现 {n} 个冲突:",
        "demo.consolidate_console": "先大量写相似的 L1 记忆, 然后触发巩固...",
        "demo.consolidate_result": "巩固结果: {clusters} 个聚类 → {new} 个新 L2 概念",
        "demo.predict_setup": "模拟用户每天上午 9 点都打开 '项目 alpha'...",
        "demo.predict_predicted": "系统预测: 用户接下来需要 {n} 条记忆",
        "demo.versions_header": "'{concept}' 概念的完整演化链 (共 {n} 版):",
        "demo.version_line": "    v{v}: {content} (置信度 {c:.2f})",
        "demo.pack_exported": "  已导出: {name} ({size} bytes)",
        "demo.pack_imported": "  已导入到新引擎: {n} 条记忆",
        "demo.pack_verify": "  验证: 新引擎 L2 概念数 = {n}",
        "demo.multimodal_stored": "  已存代码和图片记忆",
        "demo.multimodal_hit": "文本查询 '{q}' → 跨模态命中:",
        "demo.l1_before": "  L1 写入前: {n}",
        "demo.l2_count": "  L2 现有概念数: {n}",
        "demo.l2_sample": "    • {concept}: {content}",
        "demo.rule_setup": "先建立规律: '打开 X 项目时, 总需要看 Y 类文档'",
        "demo.rule_mined": "  挖出 {n} 条规则:",
        "demo.rule_line": "    IF 概念含 '{cond}' → THEN likely_needs='{concl}'  (confidence={c:.2f})  ({desc})",
        "demo.end_title": "演示结束",
        "demo.end_summary": (
            "  你已经看到了 ChronoMemory 的所有核心能力:\n"
            "    [1] 写入/检索\n"
            "    [2] 艾宾浩斯衰减\n"
            "    [3] 情感感知\n"
            "    [4] 对抗性自检\n"
            "    [5] 经验回放巩固\n"
            "    [6] 预测性预加载\n"
            "    [7] 概念版本演化\n"
            "    [8] 记忆包共享\n"
            "    [9] 多模态统一\n"
            "    [10] 神经符号推理\n"
            "\n"
            "  数据保留在: {path}\n"
            "  你可以打开它看看 SQLite / FAISS / NetworkX 文件\n"
        ),
    },
}


def td(key: str, **kwargs) -> str:
    """Translate a demo-local string, falling back to i18n.t() if absent."""
    from chronomemory.i18n import get_language
    lang = get_language()
    msg = _DEMO_EXTRA.get(lang, {}).get(key)
    if msg is None:
        msg = _DEMO_EXTRA["en"].get(key, key)
    if kwargs:
        try:
            return msg.format(**kwargs)
        except (KeyError, IndexError):
            return msg
    return msg


def hr(title: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def pause() -> None:
    if not sys.stdin.isatty() or os.environ.get("DEMO_AUTO") == "1":
        return
    input("\n>>> " + t("demo.pause").split("(", 1)[0].strip() + "...")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="ChronoMemory interactive demo")
    parser.add_argument("--zh", action="store_true", help="use Chinese output")
    parser.add_argument("--en", action="store_true", help="use English output (default)")
    args = parser.parse_args(argv)

    if args.zh:
        set_language("zh")
    elif args.en:
        set_language("en")

    work = Path(tempfile.mkdtemp(prefix="chronomemory_demo_"))
    print(f"\n[{td('demo.workdir')}] {work}")

    cfg = ChronoMemoryConfig(data_dir=str(work), embedding_dim=64,
                             language="zh" if args.zh else "en")
    eng = ChronoMemoryEngine(config=cfg)

    # ---------------------------------------------------------------- [1]
    hr(t("demo.step1.title"))
    eng.remember(
        t("examples.basic.title")  # placeholder, real content below
        if False else
        "我住在上海" if args.zh else "I live in Shanghai",
        session_id="profile", importance=0.8,
    )
    eng.remember(
        "我喜欢吃面条和火锅" if args.zh else "I love noodles and hot pot",
        session_id="profile", importance=0.6,
    )
    eng.remember(
        "我是一名 Python 后端工程师" if args.zh else "I am a Python backend engineer",
        session_id="work", importance=0.9,
    )
    eng.remember(
        "FAISS 是 Facebook 开发的向量检索库" if args.zh
        else "FAISS is a vector search library by Facebook",
        session_id="tech", importance=0.7,
    )
    eng.remember(
        "我养了一只叫小黑的猫" if args.zh else "I have a cat named Mochi",
        session_id="life", importance=0.5,
    )
    print(td("demo.stored_n", n=5))
    pause()

    res = eng.recall("向量检索" if args.zh else "vector search", k=3)
    print(f"\n  {td('demo.recall_query', query='向量检索' if args.zh else 'vector search', k=3)}")
    for i, h in enumerate(res.hits, 1):
        print(f"    {i}. [{h.layer}] score={h.rrf_score:.4f}  {h.content}")
    print(f"\n  {td('demo.took', ms=res.took_ms, channels=res.channels_used)}")
    pause()

    # ---------------------------------------------------------------- [2]
    hr(t("demo.step2.title"))
    print("  " + ("反复检索同一条记忆, 观察 stability 上升:" if args.zh
                   else "recall the same memory repeatedly, watch stability grow:"))
    eng.remember(
        "重要的项目 deadline 是 2026-08-01" if args.zh
        else "Important project deadline is 2026-08-01",
        session_id="work", importance=0.9,
    )
    res = eng.recall("deadline", k=1)
    mid = res.hits[0].memory_id
    before = eng.sqlite.get_episodic(mid)
    print(td("demo.stability_before", s=before.stability, c=before.retrieval_count))
    for _ in range(5):
        eng.recall("deadline", k=1)
    after = eng.sqlite.get_episodic(mid)
    print(td("demo.stability_after", s=after.stability, c=after.retrieval_count))
    print(td("demo.stability_grew", a=before.stability, b=after.stability))
    pause()

    # ---------------------------------------------------------------- [3]
    hr(t("demo.step3.title"))
    print("  " + ("场景: 用户最近遇到很多失败, 系统应优先返回'成功'记忆鼓励他"
                   if args.zh else
                   "Scenario: user is failing a lot lately, system should surface 'success' memories"))
    fail_text = "失败 崩溃 挫败 受挫 很难" if args.zh else "failed broken stuck error crash"
    ok_text = "成功 解决 已完成 验证通过 released" if args.zh else "solved released shipped done"
    item_prefix = "任务" if args.zh else "task"
    for i in range(5):
        eng.remember(
            f"{item_prefix} {i} {fail_text}", session_id="aff",
            importance=0.5, add_to_working=False, entities=[],
        )
    for i in range(5):
        eng.remember(
            f"{item_prefix} {i} {ok_text}", session_id="aff",
            importance=0.5, add_to_working=False, entities=[],
        )
    eng.affective.update_from_text(fail_text)
    print(td("demo.affective_state"))
    for k, v in eng.affective.state_dict().items():
        print(f"    {k}: {v:.2f}")
    recall_q = "task" if not args.zh else "任务"
    res = eng.recall(recall_q, k=10)
    print(f"\n  {td('demo.affective_recall', q=recall_q)}")
    ok_label = td("demo.affective_tag_ok")
    fail_label = td("demo.affective_tag_fail")
    # detect success/failure based on language
    if args.zh:
        ok_marker = "成功"
    else:
        ok_marker = "solved"  # english: any of the OK words below
    for i, h in enumerate(res.hits[:5], 1):
        if args.zh:
            tag = ok_label if "成功" in h.content else fail_label
        else:
            tag = ok_label if any(w in h.content.lower() for w in ("solved", "released", "shipped", "done")) else fail_label
        print(f"    {i}. {tag}  rrf={h.rrf_score:.4f}  {h.content[:30]}")
    pause()

    # ---------------------------------------------------------------- [4]
    hr(t("demo.step4.title"))
    if args.zh:
        pairs = [
            ("Python 是解释型语言", "Python 是编译型语言"),
            ("RAG 需要向量库", "RAG 不需要向量库"),
            ("Git 是分布式版本控制", "Git 是中心式版本控制"),
        ]
    else:
        pairs = [
            ("Python is interpreted", "Python is compiled"),
            ("RAG needs a vector DB", "RAG does not need a vector DB"),
            ("Git is distributed VCS", "Git is centralized VCS"),
        ]
    for a, b in pairs:
        eng.remember(a, session_id="tech", importance=0.7)
        eng.remember(b, session_id="tech", importance=0.7)
    print(td("demo.contradictions_stored", n=len(pairs)))
    conflicts = eng.adversarial.scan(sample_size=100)
    print(f"\n  {td('demo.scan_found', n=len(conflicts))}")
    for i, c in enumerate(conflicts[:5], 1):
        a = eng.sqlite.get_episodic(c.memory_a_id)
        b = eng.sqlite.get_episodic(c.memory_b_id)
        ca = a.content if a else "?"
        cb = b.content if b else "?"
        print(f"    {i}. [{c.conflict_type}] {c.confidence:.2f}")
        print(f"       A: {ca}")
        print(f"       B: {cb}")
    pause()

    # ---------------------------------------------------------------- [5]
    hr(t("demo.step5.title"))
    print("  " + td("demo.consolidate_console"))
    for i in range(20):
        eng.remember(
            ("Python 的第 {} 个最佳实践: 用 with 管理资源" if args.zh
             else "Python best practice #{}: use 'with' to manage resources").format(i),
            session_id="tips", importance=0.6,
        )
    for i in range(20):
        eng.remember(
            ("Python 的第 {} 个陷阱: 默认可变参数" if args.zh
             else "Python pitfall #{}: default mutable argument").format(i),
            session_id="tips", importance=0.6,
        )
    print(td("demo.l1_before", n=len(eng.l1.all_active())))
    result = eng.run_replay(k_clusters=4, auto_drift_check=False)
    print("  " + td("demo.consolidate_result",
                    clusters=result.get("clusters", 0),
                    new=result.get("new_concepts", 0)))
    print(td("demo.l2_count", n=len(eng.l2.all())))
    for sem in eng.l2.all()[:3]:
        print(td("demo.l2_sample", concept=sem.concept, content=sem.content[:60]))
    pause()

    # ---------------------------------------------------------------- [6]
    hr(t("demo.step6.title"))
    print("  " + td("demo.predict_setup"))
    for _ in range(7):
        eng.predictive.observe_context(
            project_id="proj-alpha",
            window_title="学习项目 alpha" if args.zh else "study project alpha",
            file_path="src/main.py",
        )
    pred_ids = eng.predictive.tick()
    print("  " + td("demo.predict_predicted", n=len(pred_ids)))
    for p in pred_ids[:3]:
        print(f"    • {p}")
    pause()

    # ---------------------------------------------------------------- [7]
    hr(t("demo.step7.title"))
    from chronomemory.core.models import SemanticMemory
    concept_word = "工作" if args.zh else "role"
    sem1 = SemanticMemory(concept=concept_word,
                          content="前端开发" if args.zh else "frontend dev",
                          confidence=0.8)
    eng.l2.add(sem1)
    sem2 = SemanticMemory(concept=concept_word,
                          content="技术负责人" if args.zh else "tech lead",
                          confidence=0.85)
    eng.l2.add(sem2)
    sem3 = SemanticMemory(concept=concept_word,
                          content="CTO" if args.zh else "CTO",
                          confidence=0.9)
    eng.l2.add(sem3)
    history = eng.l2.versions(concept_word)
    print("  " + td("demo.versions_header", concept=concept_word, n=len(history)))
    for h in sorted(history, key=lambda x: x.version):
        print(td("demo.version_line", v=h.version, content=h.content, c=h.confidence))
    pause()

    # ---------------------------------------------------------------- [8]
    hr(t("demo.step8.title"))
    for i in range(5):
        eng.l2.add(SemanticMemory(
            concept=(f"打包概念 {i}" if args.zh else f"pack-concept-{i}"),
            content=(f"这是第 {i} 个待打包的专家知识" if args.zh
                     else f"expert knowledge # {i} to be packed"),
            confidence=0.8,
            entities=[f"ent-{i}"],
        ))
    pack = work / "my_knowledge.memorypack"
    eng.transfer.export(
        str(pack), scope="all",
        pack_name="我的知识包" if args.zh else "my-knowledge-pack",
        description="导出的全部 L2 知识" if args.zh else "all L2 knowledge",
    )
    print(td("demo.pack_exported", name=pack.name, size=pack.stat().st_size))
    new_dir = Path(tempfile.mkdtemp())
    eng2 = ChronoMemoryEngine(config=ChronoMemoryConfig(
        data_dir=str(new_dir), embedding_dim=64,
        language="zh" if args.zh else "en",
    ))
    imp = eng2.transfer.import_pack(str(pack))
    print(td("demo.pack_imported", n=imp.get("imported", 0)))
    print(td("demo.pack_verify", n=len(eng2.l2.all())))
    eng2.close()
    pause()

    # ---------------------------------------------------------------- [9]
    hr(t("demo.step9.title"))
    code = """
def fibonacci(n):
    if n < 2:
        return n
    return fibonacci(n-1) + fibonacci(n-2)
"""
    eng.remember_multimodal(code, modality="code",
                            concept="斐波那契递归" if args.zh else "fibonacci recursion",
                            entities=["fibonacci", "递归" if args.zh else "recursion"])
    eng.remember_multimodal(
        b"\\x89PNG\\r\\n\\x1a\\n fake image data",
        modality="image",
        concept="测试图片" if args.zh else "test image",
        entities=["图片" if args.zh else "image"],
    )
    print("  " + td("demo.multimodal_stored"))
    res = eng.recall("递归" if args.zh else "recursion", k=3)
    print(f"\n  {td('demo.multimodal_hit', q='递归' if args.zh else 'recursion')}")
    for h in res.hits[:3]:
        mod = h.metadata.get("modality", "text")
        print(f"    [{mod}] {h.content[:50]}")
    pause()

    # ---------------------------------------------------------------- [10]
    hr(t("demo.step10.title"))
    print("  " + td("demo.rule_setup"))
    for _ in range(10):
        eng.predictive.observe_context(
            project_id="docs-X",
            window_title="X 项目文档" if args.zh else "X project docs",
            file_path="docs/x.md",
        )
    eng.predictive.observe_context(
        "docs-X",
        "X 项目文档" if args.zh else "X project docs",
        "docs/x.md",
    )
    rules = eng.neurosym.mine_rules_from_semantic()
    print(td("demo.rule_mined", n=len(rules)))
    for r in rules[:5]:
        cond = r.conditions[0]["value"] if r.conditions else "?"
        concl = r.conclusion.get("value", "?") if r.conclusion else "?"
        print(td("demo.rule_line", cond=cond, concl=concl,
                  c=r.confidence, desc=r.description))
    pause()

    # ---------------------------------------------------------------- END
    hr("🎉 " + td("demo.end_title"))
    print(td("demo.end_summary", path=work))

    eng.close()


if __name__ == "__main__":
    main()
