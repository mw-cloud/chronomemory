"""End-to-end example: build a small ChronoMemory system from scratch.

Run with:
    python examples/basic_usage.py            # English
    python examples/basic_usage.py --zh       # Chinese

The output is human-readable in both languages.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.engine import ChronoMemoryEngine
from chronomemory.i18n import set_language, t


# Quick bilingual labels for the basic example
_LABELS = {
    "en": {
        "data_dir": "📁 data dir",
        "section1": "[1] Recording episodes …",
        "stored": "  • stored {mid} ({sess})",
        "section2": "[2] Hybrid recall: '{q}'",
        "section3": "[3] Running experience replay …",
        "replay_result": "   clusters={c}  new_concepts={n}",
        "section4": "[4] Looking up concept versions for '{c}' …",
        "version_line": "   v{v}: {content}",
        "section5": "[5] Taking monthly L3 snapshot …",
        "snapshot_id": "   snapshot_id = {sid}",
        "section6": "[6] Composed system prompt for query '{q}':",
        "section7": "[7] Final stats:",
        "done": "✅ done.",
    },
    "zh": {
        "data_dir": "📁 数据目录",
        "section1": "[1] 记录情景 …",
        "stored": "  • 已存储 {mid} ({sess})",
        "section2": "[2] 混合检索: '{q}'",
        "section3": "[3] 运行经验回放 …",
        "replay_result": "   聚类={c}  新概念={n}",
        "section4": "[4] 查询概念 '{c}' 的版本 …",
        "version_line": "   v{v}: {content}",
        "section5": "[5] 月度 L3 快照 …",
        "snapshot_id": "   snapshot_id = {sid}",
        "section6": "[6] 为 query='{q}' 拼装 system prompt:",
        "section7": "[7] 最终统计:",
        "done": "✅ 完成。",
    },
}


def L(key: str, **kw) -> str:
    """Localised label."""
    lang = "zh" if t("demo.lang") in ("zh",) or t("engine.created", data_dir="x").startswith("ChronoMemory 已") else "en"
    # Simpler: rely on get_language directly
    from chronomemory.i18n import get_language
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

    tmp = Path(tempfile.mkdtemp(prefix="chronomemory_demo_"))
    cfg = ChronoMemoryConfig(
        data_dir=str(tmp),
        embedding_dim=128,
        replay_min_episodes=3,
        l2_min_cluster_size=2,
        language="zh" if args.zh else "en",
    )
    print(f"{L('data_dir')}: {tmp}")

    engine = ChronoMemoryEngine(config=cfg)

    # ---- 1. remember a few episodes -----------------------------------
    print("\n" + L("section1"))
    samples = (
        [
            ("RAG 是用检索增强生成的模式,结合了向量检索与 LLM 生成。", "rag-101", 0.9),
            ("FAISS 是 Meta 出品的近似最近邻搜索库。", "rag-101", 0.7),
            ("MCP 是 Anthropic 提出的模型上下文协议。", "agent-101", 0.9),
            ("今天去西湖散步,遇到老朋友,聊起 AI Agent 发展。", "life", 0.4),
            ("MCP 让 AI Agent 能调用本地工具,安全且标准化。", "agent-101", 0.8),
            ("使用 Chroma 或 FAISS 都可以做 RAG 的向量库。", "rag-101", 0.7),
        ] if args.zh else
        [
            ("RAG is retrieval-augmented generation: vectors + LLM.", "rag-101", 0.9),
            ("FAISS is Meta's approximate nearest neighbour library.", "rag-101", 0.7),
            ("MCP is Anthropic's model context protocol.", "agent-101", 0.9),
            ("Walked West Lake today, met an old friend, talked about AI agents.", "life", 0.4),
            ("MCP lets AI agents call local tools safely and standardised.", "agent-101", 0.8),
            ("Both Chroma and FAISS can serve as a RAG vector store.", "rag-101", 0.7),
        ]
    )
    for content, session, importance in samples:
        m = engine.remember(content, session_id=session, importance=importance)
        print(L("stored", mid=m.memory_id[:8], sess=session))

    # ---- 2. recall (hybrid search) ------------------------------------
    q = "推荐一些 AI Agent 的工具" if args.zh else "recommend some AI agent tools"
    print("\n" + L("section2", q=q))
    res = engine.recall(q, k=5)
    for i, h in enumerate(res.hits, 1):
        print(
            f"  {i}. [L{h.layer[-1]} | {h.channel:8s} | "
            f"rrf={h.rrf_score:.3f} | decay={h.decay_weight:.3f}] "
            f"{h.content}"
        )

    # ---- 3. experience replay -----------------------------------------
    print("\n" + L("section3"))
    rep = engine.run_replay()
    print(L("replay_result", c=rep["clusters"], n=rep["new_concepts"]))
    print(f"   {'consolidated L1 ids:' if not args.zh else '已巩固 L1 ids:'} {len(rep['consolidated_ids'])}")

    # ---- 4. semantic drift --------------------------------------------
    concept = "RAG"
    print("\n" + L("section4", c=concept))
    versions = engine.l2.versions(concept)
    for v in versions:
        print(L("version_line", v=v.version, content=v.content))

    # ---- 5. monthly snapshot to L3 ------------------------------------
    summary = "RAG & MCP month" if not args.zh else "RAG & MCP 月度"
    print("\n" + L("section5"))
    sid = engine.monthly_snapshot(summary=summary)
    print(L("snapshot_id", sid=sid))

    # ---- 6. system prompt composition --------------------------------
    q2 = "如何用 FAISS 做 RAG?" if args.zh else "How to use FAISS for RAG?"
    print("\n" + L("section6", q=q2))
    prompt = engine.compose_system_prompt(query=q2, k=4)
    print(prompt)

    # ---- 7. final stats -----------------------------------------------
    print("\n" + L("section7"))
    print(f"   {engine.sqlite.stats()}")
    print(f"   {'FAISS vectors' if not args.zh else 'FAISS 向量数'}: {engine.faiss.size}")

    engine.close()
    shutil.rmtree(tmp, ignore_errors=True)
    print("\n" + L("done"))


if __name__ == "__main__":
    main()
