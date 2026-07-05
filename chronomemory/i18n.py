"""Internationalisation (i18n) for ChronoMemory.

Two languages are supported out of the box: ``"en"`` (default) and ``"zh"``.

Design choices
--------------
* **Single source of truth.** Every user-facing string lives in the
  :class:`Messages` dictionary below. Code never hard-codes
  English/Chinese text — it always calls :func:`t` (or the short alias
  :func:`tr`).
* **No external dependencies.** No gettext, no .po/.mo, no Babel. Just a
  plain dict + thread-safe current-language slot.
* **Configurable.** The current language is set via
  :func:`set_language` (called automatically by
  :class:`chronomemory.engine.ChronoMemoryEngine` from
  ``ChronoMemoryConfig.language``).
* **Fallback.** Unknown languages fall back to English. Unknown keys
  fall back to the key itself so nothing crashes.
* **Format-string friendly.** :func:`t` supports ``.format(**kwargs)``
  via :func:`tf`.

Usage
-----
>>> from chronomemory.i18n import t, set_language
>>> set_language("zh")
>>> t("engine.created", data_dir="./mem")
'已创建 ChronoMemory (data dir=./mem)'
>>> set_language("en")
>>> t("engine.created", data_dir="./mem")
'ChronoMemory created (data dir=./mem)'
"""
from __future__ import annotations

import os
import threading
from typing import Any

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

#: Default language used when nothing is set.
DEFAULT_LANGUAGE: str = "en"

#: Languages we ship dictionaries for.
SUPPORTED_LANGUAGES: tuple[str, ...] = ("en", "zh")

# Thread-local because the engine is used from worker threads too.
_state = threading.local()


def get_language() -> str:
    """Return the current process-wide language code (``"en"`` / ``"zh"``)."""
    lang = getattr(_state, "language", None)
    if lang is None:
        # Honour the environment variable once.
        env_lang = os.environ.get("CHRONOMEMORY_LANG", "").lower()
        if env_lang in SUPPORTED_LANGUAGES:
            lang = env_lang
        else:
            lang = DEFAULT_LANGUAGE
        _state.language = lang
    return lang


def set_language(lang: str) -> None:
    """Set the current process-wide language. Unknown codes → English."""
    if lang in SUPPORTED_LANGUAGES:
        _state.language = lang
    else:
        _state.language = DEFAULT_LANGUAGE


def t(key: str, /, **kwargs: Any) -> str:
    """Translate a message key in the current language.

    Supports ``.format(**kwargs)`` style placeholders. Returns the key
    itself if missing, so a typo never breaks the program.
    """
    lang = get_language()
    msg = _MESSAGES.get(lang, {}).get(key)
    if msg is None:
        # Fall back to English, then to the key.
        msg = _MESSAGES.get(DEFAULT_LANGUAGE, {}).get(key, key)
    if kwargs:
        try:
            return msg.format(**kwargs)
        except (KeyError, IndexError):
            return msg
    return msg


# Short alias.
tr = t


def tf(key: str, **kwargs: Any) -> str:
    """Alias for :func:`t` with mandatory formatting kwargs (kept for
    readability at call sites that always format)."""
    return t(key, **kwargs)


# ---------------------------------------------------------------------------
# The message dictionary.
#
# Conventions:
#   * Keys are dotted:  layer.engine, demo.step1.title, etc.
#   * Keep the same key in every language; the EN copy is authoritative.
#   * Use ``{name}`` placeholders for variable interpolation.
# ---------------------------------------------------------------------------

_MESSAGES: dict[str, dict[str, str]] = {
    # ===========================  English  =================================
    "en": {
        # ---- engine ----
        "engine.created": "ChronoMemory created (data dir={data_dir})",
        "engine.closed": "ChronoMemory closed",
        "engine.remember.stored": "stored {memory_id} (session={session_id}, importance={importance})",
        "engine.remember.empty": "ignored empty content",
        "engine.recall.no_hits": "no hits",
        "engine.recall.header": "recall '{query}' (k={k})",
        "engine.replay.done": "replay done: clusters={clusters} new_concepts={new_concepts} consolidated={consolidated}",
        "engine.snapshot.taken": "snapshot {snapshot_id} taken: {summary}",
        "engine.snapshot.empty": "no L2 memories to snapshot",
        "engine.decay.archived": "decay sweep: archived={archived} kept={kept}",
        "engine.transfer.exported": "exported pack '{pack_name}' to {path}",
        "engine.transfer.imported": "imported pack '{pack_name}': {imported} memories",
        "engine.adversarial.scan": "adversarial scan: {scanned} pairs, {conflicts} conflicts",
        "engine.predictive.preload": "preloaded {n} L2 memories for project '{project_id}'",
        "engine.affective.updated": "affective state updated: valence={valence:.2f} arousal={arousal:.2f}",
        "engine.rules.mined": "mined {n} rules from L2 graph",
        "engine.rules.none": "no rules mined (graph too small)",
        # ---- demo steps ----
        "demo.title": "ChronoMemory — interactive demo",
        "demo.lang": "language",
        "demo.pause": "press Enter to continue (DEMO_AUTO=1 to skip)",
        "demo.step1.title": "[1] basic remember / recall",
        "demo.step1.stored": "  • stored {short_id} (session={session})",
        "demo.step1.recall_header": "[1.b] recall: '{query}'",
        "demo.step2.title": "[2] Ebbinghaus decay visualisation",
        "demo.step2.line": "  day {day:>2}  R(t)={r_t:.3f}  (stability S={stability:.2f})",
        "demo.step3.title": "[3] affective-aware recall (6-dim state)",
        "demo.step3.state": "  current state: {state}",
        "demo.step4.title": "[4] adversarial memory verification",
        "demo.step4.found": "  found {n} conflicts",
        "demo.step4.empty": "  no conflicts found",
        "demo.step5.title": "[5] memory consolidation (L1 → L2)",
        "demo.step5.result": "  clusters={clusters}  new_concepts={new_concepts}",
        "demo.step6.title": "[6] predictive preloading",
        "demo.step6.stats": "  predictive stats: {stats}",
        "demo.step7.title": "[7] concept version chain",
        "demo.step7.versions": "  v{version}: {content}",
        "demo.step8.title": "[8] .memorypack transfer",
        "demo.step8.done": "  exported & re-imported {n} memories",
        "demo.step9.title": "[9] multimodal (code / image / audio / text)",
        "demo.step9.done": "  indexed {n} multimodal items",
        "demo.step10.title": "[10] neuro-symbolic IF-THEN rules",
        "demo.step10.mined": "  mined {n} rules",
        "demo.end": "demo finished",
        # ---- storage ----
        "storage.stats": "L1={L1}  L2={L2}  L3={L3}  edges={edges}",
        "storage.opened": "sqlite opened at {path}",
        # ---- retrieval ----
        "retrieval.hit": "  {rank}. [{layer} | {channel:8s} | rrf={rrf:.3f} | decay={decay:.3f}] {content}",
        # ---- examples ----
        "examples.basic.title": "[1] recording episodes",
        "examples.basic.recall_title": "[2] hybrid recall: '{query}'",
        "examples.basic.replay_title": "[3] experience replay",
        "examples.basic.replay_result": "   clusters={clusters}  new_concepts={new_concepts}",
        "examples.basic.versions_title": "[4] concept versions for '{concept}'",
        "examples.basic.snapshot_title": "[5] monthly L3 snapshot",
        "examples.basic.prompt_title": "[6] composed system prompt for query '{query}'",
        "examples.basic.stats_title": "[7] final stats",
        "examples.basic.done": "done",
        # ---- adversarial ----
        "adversarial.conflict.value_flip": "value_flip",
        "adversarial.conflict.temporal": "temporal_change",
        "adversarial.conflict.contradiction": "contradiction",
        "adversarial.no_conflicts": "no conflicts detected",
        # ---- affective ----
        "affective.state_short": "V={v:+.2f} A={a:+.2f} D={d:+.2f} F={f:+.2f} S={s:+.2f} Ac={ac:+.2f}",
        # ---- predictive ----
        "predictive.no_rhythm": "no rhythm learned yet",
        "predictive.hit_rate": "hit_rate={hit_rate:.2f}  total={total}  hits={hits}",
        # ---- transfer ----
        "transfer.corrupt": "pack corrupted, falling back to empty: {error}",
        # ---- general ----
        "general.error": "error: {message}",
        "general.warning": "warning: {message}",
    },
    # ===========================  Chinese  =================================
    "zh": {
        # ---- engine ----
        "engine.created": "ChronoMemory 已创建 (data dir={data_dir})",
        "engine.closed": "ChronoMemory 已关闭",
        "engine.remember.stored": "已存储 {memory_id} (session={session_id}, importance={importance})",
        "engine.remember.empty": "忽略空内容",
        "engine.recall.no_hits": "无匹配结果",
        "engine.recall.header": "recall '{query}' (k={k})",
        "engine.replay.done": "replay 完成: clusters={clusters} new_concepts={new_concepts} consolidated={consolidated}",
        "engine.snapshot.taken": "快照 {snapshot_id} 已生成: {summary}",
        "engine.snapshot.empty": "L2 无记忆,跳过快照",
        "engine.decay.archived": "衰减扫描: 已归档={archived} 保留={kept}",
        "engine.transfer.exported": "已导出记忆包 '{pack_name}' 到 {path}",
        "engine.transfer.imported": "已导入记忆包 '{pack_name}': {imported} 条",
        "engine.adversarial.scan": "对抗扫描: 检查 {scanned} 对,发现 {conflicts} 个冲突",
        "engine.predictive.preload": "已为项目 '{project_id}' 预加载 {n} 条 L2 记忆",
        "engine.affective.updated": "情感状态已更新: valence={valence:.2f} arousal={arousal:.2f}",
        "engine.rules.mined": "已从 L2 图中挖出 {n} 条规则",
        "engine.rules.none": "未挖出规则(图过小)",
        # ---- demo steps ----
        "demo.title": "ChronoMemory — 交互式演示",
        "demo.lang": "语言",
        "demo.pause": "按 Enter 继续 (设 DEMO_AUTO=1 跳过)",
        "demo.step1.title": "[1] 基本记忆写入/检索",
        "demo.step1.stored": "  • 已存储 {short_id} (session={session})",
        "demo.step1.recall_header": "[1.b] recall: '{query}'",
        "demo.step2.title": "[2] 艾宾浩斯衰减可视化",
        "demo.step2.line": "  第 {day:>2} 天  R(t)={r_t:.3f}  (稳定性 S={stability:.2f})",
        "demo.step3.title": "[3] 情感感知检索 (6 维状态)",
        "demo.step3.state": "  当前状态: {state}",
        "demo.step4.title": "[4] 对抗性记忆验证",
        "demo.step4.found": "  发现 {n} 个冲突",
        "demo.step4.empty": "  未发现冲突",
        "demo.step5.title": "[5] 记忆巩固 (L1 → L2)",
        "demo.step5.result": "  聚类={clusters}  新概念={new_concepts}",
        "demo.step6.title": "[6] 预测性预加载",
        "demo.step6.stats": "  预测统计: {stats}",
        "demo.step7.title": "[7] 概念版本链",
        "demo.step7.versions": "  v{version}: {content}",
        "demo.step8.title": "[8] .memorypack 记忆包",
        "demo.step8.done": "  已导出并重新导入 {n} 条记忆",
        "demo.step9.title": "[9] 多模态 (代码 / 图片 / 音频 / 文本)",
        "demo.step9.done": "  已索引 {n} 条多模态记忆",
        "demo.step10.title": "[10] 神经符号 IF-THEN 规则",
        "demo.step10.mined": "  挖出 {n} 条规则",
        "demo.end": "演示结束",
        # ---- storage ----
        "storage.stats": "L1={L1}  L2={L2}  L3={L3}  边={edges}",
        "storage.opened": "sqlite 已打开: {path}",
        # ---- retrieval ----
        "retrieval.hit": "  {rank}. [{layer} | {channel:8s} | rrf={rrf:.3f} | decay={decay:.3f}] {content}",
        # ---- examples ----
        "examples.basic.title": "[1] 记录情景",
        "examples.basic.recall_title": "[2] 混合检索: '{query}'",
        "examples.basic.replay_title": "[3] 经验回放",
        "examples.basic.replay_result": "   聚类={clusters}  新概念={new_concepts}",
        "examples.basic.versions_title": "[4] 概念 '{concept}' 的版本",
        "examples.basic.snapshot_title": "[5] 月度 L3 快照",
        "examples.basic.prompt_title": "[6] 拼装 query='{query}' 的 system prompt",
        "examples.basic.stats_title": "[7] 最终统计",
        "examples.basic.done": "完成",
        # ---- adversarial ----
        "adversarial.conflict.value_flip": "value_flip",
        "adversarial.conflict.temporal": "temporal_change",
        "adversarial.conflict.contradiction": "contradiction",
        "adversarial.no_conflicts": "未发现冲突",
        # ---- affective ----
        "affective.state_short": "V={v:+.2f} A={a:+.2f} D={d:+.2f} F={f:+.2f} S={s:+.2f} Ac={ac:+.2f}",
        # ---- predictive ----
        "predictive.no_rhythm": "尚未学习到节奏",
        "predictive.hit_rate": "命中率={hit_rate:.2f}  总数={total}  命中={hits}",
        # ---- transfer ----
        "transfer.corrupt": "记忆包损坏,已回退到空: {error}",
        # ---- general ----
        "general.error": "错误: {message}",
        "general.warning": "警告: {message}",
    },
}


__all__ = [
    "DEFAULT_LANGUAGE",
    "SUPPORTED_LANGUAGES",
    "get_language",
    "set_language",
    "t",
    "tr",
    "tf",
]
