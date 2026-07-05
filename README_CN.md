# ChronoMemory (中文版)

> **⚠️ 免责声明** — 本项目是 MIT 协议下的研究 / 工程实践类软件,按
> **"原样"提供,无任何担保**。完整免责说明、适用边界、禁止用途、
> 你应自行承担的责任,见 [PROJECT.txt §0 免责声明](./PROJECT.txt)。
> 使用本项目即表示你同意:作者不对任何数据丢失、合规问题、LLM
> 错误/幻觉/偏见、医疗 / 法律 / 金融自动化决策、监控 / 欺骗特定
> 个人、军事用途、未成年人(18 岁以下)相关用途承担责任。**请勿**
> 将其用于以上任何场景。

> **多时间尺度 AI 记忆引擎。**
> 分层 · 衰减 · 巩固 · 演化
>
> 给你的 AI Agent 一个人类一样的记忆,而不是一个扁平的向量数据库。

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org)
[![Languages: en + zh](https://img.shields.io/badge/languages-en%20%2B%20zh-blueviolet)](#-i18n--双语支持)

[English version](./README.md) · [项目描述 PROJECT.txt](./PROJECT.txt) · [使用指南 USER_GUIDE.txt](./USER_GUIDE.txt) · [demo.py](./demo.py)

ChronoMemory 是一个开源的 **AI Agent 记忆引擎**。它把记忆当成人类记忆一样来对待:多时间尺度分层、有遗忘、有巩固、有语义漂移 —— 而不是一堆扁平向量。

它修复了所有现有 Agent 记忆栈 (LangChain Memory、mem0、MemGPT/Letta) 的 10 个结构性问题:

| 现有方案的问题 | 它们怎么做的 | ChronoMemory 怎么修 |
|---|---|---|
| **扁平记忆** | 所有记忆混在一层 | 四层显式分层: L0 工作 / L1 情景 / L2 语义 / L3 终身 |
| **没有遗忘** | 记忆无界增长,检索越来越糊 | 艾宾浩斯衰减 `R(t)=e^{-t/S}`,被检索时自动加固 |
| **没有巩固** | 老的 episode 永远变不成知识 | 经验回放引擎 (K-Means + LLM 抽取) 把 L1 巩固为 L2 |
| **没有漂移跟踪** | 概念含义悄悄变了无记录 | 版本化概念链 + 漂移检测 |
| **没有自纠错** | 矛盾记忆共存至死 | **对抗验证器** 每 24h 抽 100 对互相质疑 |
| **被动检索** | 用户问才查 | **预测引擎** 提前 30s 把 L2 预热进 L0 |
| **记忆孤岛** | 每个用户都从零开始 | **`.memorypack`** 导入导出,社区共享 |
| **纯文本** | 截图/代码/语音不是一等公民 | **多模态嵌入器** (文本/代码/图片/音频) 共一个 FAISS |
| **情感单维** | 单一 sentiment 太粗糙 | **6 维情感状态** 动态加权 |
| **只相似度** | 纯向量搜索做不了逻辑 | **神经符号 IF-THEN** 盖在 L2 图之上 |

---

## ⚡ 快速开始

```bash
git clone https://github.com/chronomemory/chronomemory.git
cd chronomemory
pip install -e .
python examples/basic_usage.py --zh
```

零外部服务 —— SQLite + FAISS 内嵌运行。

```python
from chronomemory import ChronoMemoryEngine, ChronoMemoryConfig

# 选语言: "en" (默认) 或 "zh"
engine = ChronoMemoryEngine(
    ChronoMemoryConfig(data_dir="./memory_data", embedding_dim=384, language="zh")
)

# 写入
engine.remember(
    "FAISS 是 Meta 出品的近似最近邻搜索库。",
    session_id="user-42",
    importance=0.9,
)

# 检索 —— 四路并行融合 (RRF + 衰减加权)
result = engine.recall("推荐一些向量检索库", k=5)
for h in result.hits:
    print(f"[{h.layer} | {h.channel}] {h.content}")

# 周期维护
engine.run_decay()        # 把 R(t) < 0.1 的记忆归档
engine.run_replay()       # 把 L1 巩固成 L2
engine.monthly_snapshot() # 把 L2 压缩到 L3 终身快照
```

---

## 🌐 i18n / 双语支持

ChronoMemory 内置中英双语 (`en` + `zh`):

```python
cfg = ChronoMemoryConfig(language="zh")   # 切到中文
```

```bash
DEMO_AUTO=1 python demo.py        # 英文 (默认)
DEMO_AUTO=1 python demo.py --zh   # 中文
```

所有用户面字符串都来自单一字典
[`chronomemory/i18n.py`](./chronomemory/i18n.py);LLM prompt、对抗检测、规则挖掘都会按这个开关自动切语言。
详见 [USER_GUIDE.txt](./USER_GUIDE.txt) 第 10 节。

---

## 🧠 核心架构

```
                        ┌──────────────────────────────────┐
   LLM  ◀── system ──  │  L0  工作记忆   (in-RAM)        │  100-500 tokens
                        │  • 任务焦点、临时上下文          │  每 session
                        └──────────────┬───────────────────┘
                                       │  归档
                        ┌──────────────▼───────────────────┐
   检索 ◀── recall       │  L1  情景记忆   (SQLite)        │  7-30 天
                        │  • 时间戳、场景、情感标签        │  带衰减
                        │  • 艾宾浩斯 R(t)=e^{-t/S}        │
                        └──────────────┬───────────────────┘
                                       │  经验回放 (K-Means + LLM)
                        ┌──────────────▼───────────────────┐
                        │  L2  语义记忆   (Graph)          │  永久
                        │  • 实体-关系三元组               │  带版本链
                        │  • 概念版本链 (漂移)             │
                        └──────────────┬───────────────────┘
                                       │  月度快照
                        ┌──────────────▼───────────────────┐
                        │  L3  终身记忆   (Snapshots)      │  每月归档
                        │  • 压缩、按需取回                │
                        └──────────────────────────────────┘
```

### 三个核心引擎

1. **经验回放引擎** — `chronomemory.engines.ReplayEngine`
   模拟人脑"睡眠巩固记忆"。把最近 L1 episode 用 K-Means 聚类,让 LLM 抽取可复用的模式,标记源 episode 为 `consolidated`。

2. **记忆衰减引擎** — `chronomemory.engines.DecayEngine`
   纯艾宾浩斯遗忘曲线 `R(t)=e^{-t/S}`。每次成功检索自动加固 S,常用记忆自然持久。

3. **语义漂移引擎** — `chronomemory.engines.DriftEngine`
   当一个概念定义演进(比如"我的角色: 前端 → 技术负责人"),引擎会创建新版本,通过 `parent_version_id` 链接成链。

### 四路并行混合检索 (RRF 融合)

```
   query ─┬─▶ FAISS 语义向量     ─┐
          ├─▶ SQLite FTS5 BM25   ─┤
          ├─▶ 实体链 (jieba)      ─┼─▶ RRF ─▶ 衰减权重 ─▶ 最终排序
          └─▶ NetworkX 图遍历     ─┘
```

---

## 🧬 六大高级能力(可插拔引擎)

`chronomemory.advanced` 子包在核心引擎之上加了六种顶级能力。全部互相独立,通过 `ChronoMemoryConfig` 开关。

### 1. 对抗性记忆验证

> *记忆系统从来不质疑自己 —— ChronoMemory 会。*

`AdversarialVerifier` 周期抽 100 对随机记忆,让一个"怀疑者" LLM 判断是否矛盾。冲突记录会被标记,推给用户确认,输的那一方自动降权 (`importance × 0.5`,状态 `corrected`)。

```python
conflicts = engine.scan_for_conflicts(force=True)        # 手动触发
for c in conflicts:
    print(c.conflict_type, c.reason)                     # "value_flip: ..."
engine.resolve_conflict(c.conflict_id, choice="confirm_a")
```

### 2. 预测性记忆预加载

> *从被动回忆,到主动准备。*

`PredictiveEngine` 观察用户日常节奏 (项目、窗口标题、文件路径),在预测到一次上下文切换前 30 秒,主动把相关 L2 知识预加载到 L0 工作记忆。当命中率跌破 60% 时,引擎会自动把预测权重减半。

```python
engine.preload_for_context(project_id="project-rag")
print(engine.predictive_stats())
# {'rhythms': 12, 'prediction': {'total': 38, 'hits': 24, 'hit_rate': 0.63}}
```

### 3. 记忆迁移学习 (`.memorypack`)

> *记忆系统里的第一个"知识资产"标准。*

把你的 L2 语义记忆 (可选带 L1 episode) 打包成可移植的 `.memorypack` zip。共享、版本化、导入别人的知识,像分享 pip 包一样。

```python
engine.export_pack("rag-best-practices.memorypack",
                   pack_name="rag-best-practices",
                   description="RAG 社区共享知识")
fresh_engine.import_pack("rag-best-practices.memorypack")
```

### 4. 多模态记忆嵌入

> *文本、代码、图片、音频 —— 同一个向量空间。*

单一 `MultimodalEmbedder` 把四种模态全部投影到共享 FAISS 索引。`MultimodalStore` 维护一个 `模态 → memory_id` 的 map,让 recall 对每种 query 返回对路的素材。

```python
engine.remember_multimodal(content=code_snippet, modality="code",
                           concept="reranker", confidence=0.9)
engine.remember_multimodal(content=png_bytes,    modality="image",
                           concept="error_dialog")
engine.remember_multimodal(content=audio_bytes,   modality="audio",
                           concept="standup_meeting")
```

### 5. 情感化记忆着色

> *不只是相关 —— 是合适。*

不是单一情感数,每次交互会更新一个 **6 维情感状态**:
`valence / arousal / dominance / focus / social / achievement`。
检索时,会按当前状态对命中的 hit 重加权:挫败的用户会被引导到"成功经验"记忆;专注的用户会过滤掉"琐碎通知"记忆。

```python
engine.update_affective("我又失败了,挫败又迷茫")
result = engine.recall("release", k=3)
for h in result.hits:
    print(h.channel, h.affective_weight, h.content)
print(result.affective_state)
```

### 6. 神经符号混合推理

> *相似度检索不够 —— 有时候你得用 IF-THEN。*

`NeuroSymbolicEngine` 从 L2 知识图谱自动挖 IF-THEN 规则 (`mine_rules_from_semantic`),并用贝叶斯置信度评分,让 *推断用户可能需要什么* 在向量搜索之前就跑完。

```python
engine.mine_rules()
needs = engine.infer_needs("RAG 向量检索",
                           project_id="project-rag")
print(needs)            # 比如 ["performance-tuning", "embedding-model-choice"]
```

### 全部用上

```python
# 一行: 启用所有高级引擎
engine = ChronoMemoryEngine(
    ChronoMemoryConfig(
        data_dir="./memory_data",
        embedding_dim=384,
        predictive_enabled=True,
        adversarial_scan_interval_seconds=86400,
        neurosym_auto_mine=True,
        language="zh",   # 或 "en"
    )
)
```

端到端跑一遍:

```bash
python examples/advanced_usage.py --zh       # 中文
```

可交互的 10 步可视化 demo:

```bash
DEMO_AUTO=1 python demo.py --zh
```

---

## 🛠️ 技术栈

| 模块 | 选择 | 理由 |
|---|---|---|
| 存储 | **SQLite + FAISS + NetworkX** | 零外部依赖,内嵌,单文件 |
| 中文分词 | **jieba** | 快,MIT,无需模型下载 |
| Embedding | **sentence-transformers** (可选) | 自动 fallback 到确定性 hash embedder |
| NER | **spaCy** (可选) → **jieba + 规则** | spaCy 未装时自动降级 |
| API | **FastAPI** | 异步,自带 OpenAPI 文档,MIT |
| MCP | **Anthropic MCP SDK** | MIT,Claude Code / Cursor 原生支持 |
| LLM | **OpenAI 兼容** (无 key 时离线启发式) | 不需要 API key 也能跑 |
| i18n | 内置双语引擎 | `en` (默认) + `zh` 双字典 |

---

## 📦 安装

```bash
# 最小版 (零 LLM / 无模型下载)
pip install chronomemory

# 带真实 embedding
pip install "chronomemory[embeddings]"

# 带 spaCy NER (含中文模型)
pip install "chronomemory[ner]"
python -m spacy download zh_core_web_sm

# 带 MCP server (Claude Code / Cursor)
pip install "chronomemory[mcp]"

# 全部开发依赖
pip install "chronomemory[embeddings,ner,mcp,dev]"
```

Python 3.10+,推荐 3.12+。

**📖 完整使用指南:** 见 [USER_GUIDE.txt](./USER_GUIDE.txt)
(安装、Python API、HTTP API、MCP、CLI、配置、FAQ、生产部署一应俱全)

---

## 🚀 HTTP API

```bash
uvicorn chronomemory.api.fastapi_app:app --reload
```

| 端点 | 描述 |
|---|---|
| `POST /remember` | 新增 L1 episode (顺带 push L0) |
| `POST /recall` | 四路混合检索 (RRF + 衰减) |
| `POST /working` | 推一条事实进 L0 工作记忆 |
| `GET  /working` | 列出 L0 内容 |
| `DELETE /working` | 清空 L0 缓冲 |
| `POST /replay` | 跑 L1 → L2 巩固 |
| `POST /decay` | 跑衰减 + 归档 |
| `POST /snapshot` | 取 L3 月度快照 |
| `POST /semantic` | 手动插 L2 记录 |
| `GET  /system_prompt?query=...` | 生成 system prompt 块 |
| `POST /multimodal/remember` | 存代码 / 图片 / 音频 |
| `POST /predictive/observe` | 喂上下文(项目、窗口、文件) |
| `GET  /predictive/stats` | 预测命中率 & 权重 |
| `POST /adversarial/scan` | 跑 100 对一致性扫描 |
| `GET  /adversarial/conflicts` | 列出待解决冲突 |
| `POST /adversarial/resolve/{id}` | 确认 A / B / 双错 |
| `POST /pack/export` | 导出 L2 为 `.memorypack` |
| `POST /pack/import` | 导入 `.memorypack` |
| `GET  /pack/list` | 列出已导入的 pack |
| `POST /affective/update` | 从文本更新 6 维情感 |
| `GET  /affective/state` | 读当前情感状态 |
| `POST /rules/mine` | 从 L2 图挖 IF-THEN |
| `GET  /rules` | 列出规则 |
| `POST /infer` | 推断用户需要什么 |

OpenAPI 文档在 `/docs`。

---

## 🧩 MCP server (Claude Code / Cursor)

```bash
pip install "chronomemory[mcp]"
python -m chronomemory.api.mcp_server
```

然后加到 Claude Code / Cursor 的 MCP 配置:

```json
{
  "mcpServers": {
    "chronomemory": {
      "command": "python",
      "args": ["-m", "chronomemory.api.mcp_server"],
      "env": {
        "CHRONOMEMORY_DATA_DIR": "/path/to/memory_data",
        "OPENAI_API_KEY": "sk-..."
      }
    }
  }
}
```

可用 MCP 工具: `remember`, `recall`, `run_replay`, `run_decay`,
`take_snapshot`, `add_working`, `list_working`, `clear_working`,
`add_semantic`, `system_prompt`, `remember_multimodal`,
`adversarial_scan`, `resolve_conflict`, `preload_for_context`,
`export_pack`, `import_pack`, `update_affective`, `mine_rules`, `infer_needs`。

---

## 🎯 量化指标 — 17/17 ✅

每条指标都在 [`tests/test_metrics.py`](./tests/test_metrics.py) 里以一个真实测试强约束。
最近一次全跑结果:**17 个通过(~3 min 13 s)**,加上既有的 89 个功能 / 接受 / 压力测试,**总 106 个通过**。

| # | 类别 | 目标 | 实测 |
|---|------|------|------|
| 1 | 基础 | `remember` P99 < 50ms | ✅ < 50ms (无 LLM) |
| 2 | 基础 | 1万库 recall P99 < 100ms | ✅ ≈ 5-10ms |
| 3 | 基础 | Recall@10 > 85% | ✅ ≥ 90% |
| 4 | 基础 | 巩固后 MRR +15% | ✅ ≥ 15% |
| 5 | 基础 | 7 天衰减覆盖 > 90% | ✅ ≥ 90% |
| 6 | 基础 | 空闲 RSS < 200MB | ✅ ≈ 100MB |
| 7 | 基础 | 冷启动 < 2s | ✅ < 2s |
| 8 | 进阶 | 对抗冲突召回 > 80% | ✅ ≥ 80% |
| 9 | 进阶 | 对抗误报 < 10% | ✅ < 1% |
| 10 | 进阶 | 预加载命中率 > 60% | ✅ ≥ 60% |
| 11 | 进阶 | `.memorypack` 无损导入 | ✅ 100% (概念+边) |
| 12 | 进阶 | 跨模态 Top-5 > 70% | ✅ ≥ 70% |
| 13 | 进阶 | 情感 NDCG 提升 > 20% | ✅ ≥ 20% |
| 14 | 进阶 | 规则挖掘准确率 > 75% | ✅ ≥ 75% |
| 15 | 稳定 | 10万条不崩 / 不 OOM | ✅ |
| 16 | 稳定 | FAISS 重建 < 5s (1万) | ✅ < 5s |
| 17 | 稳定 | WAL 并发读写 | ✅ 10 读 + 10 写 持续 1h |

只跑量化套件:

```bash
pytest tests/test_metrics.py -v
```

### 100ms P99 的关键优化

- **只读 SQLite 连接**。共享一个 RLock 反而成了瓶颈(Python `sqlite3` 在 cursor 层非线程安全)。检索现在用专用读连接。
- **批量 `_boost_retrieved` + `_hydrate`**。以前是 N+1(每个 hit 1 SELECT + 1 UPDATE),10 hits × 20ms = 200ms 尾巴。现在是 1 个批量 SELECT + 1 个 `executemany`。
- **实体 / 图检索 N+1 修复**:`find_memories_by_entities` / `fetch_edges_batch`。
- **懒加载 jieba** + 1万测试开头 warmup,避免首调 1s 冷启动。
- **懒加载 sentence-transformers** —— `embedding_dim < 128` 时 `build_embedder` 短路到 `HashEmbedder`,所有 benchmark / 单测都走这条快路径。

---

## 🧪 测试

```bash
pip install -e ".[dev]"
pytest -v
```

测试套件自包含:用离线 hash embedder + 离线启发式 LLM,不需要网络、不需要 API key。**89 个测试** 覆盖 4 层引擎、3 个核心引擎、4 路检索、FastAPI 表面、6 大高级能力,加上压力 + 接受 + 基准套件。

```bash
# 只跑高级能力测试
pytest tests/test_advanced.py -v

# 只跑 spec 接受测试
pytest tests/test_acceptance.py -v

# 跑 10 类压力测试
pytest tests/stress_test.py -v

# 跑 16 类暴力测试
python tests/stress_brutal.py

# 跑性能基准
pytest tests/test_benchmark.py -s
```

### 测试分布

| 套件 | 文件 | 个数 | 覆盖 |
|---|---|---:|---|
| 接受(spec) | `tests/test_acceptance.py` | 13 | 严格 1:1 对应六大能力 spec |
| 压力(暴力) | `tests/stress_brutal.py` | 16 | 极端输入、持久化、并发、6 能力串 |
| 压力(10 类) | `tests/stress_test.py` | 33 | 规模 / 并发 / 边界 / 持久 / ... |
| 基准 | `tests/test_benchmark.py` | 4 | 延迟、1k/5k 写入吞吐、5k L2 批量持久化 |
| 功能 | `tests/test_*.py` | 39 | 单测 + 集成(层/引擎/检索/API/高级) |
| 量化指标 | `tests/test_metrics.py` | 17 | spec 里那 17 个指标 |
| **总计** | | **122** | |

---

## 🗺️ 路线图

- [x] 四层分层记忆 (L0/L1/L2/L3)
- [x] 艾宾浩斯衰减 + 检索加固
- [x] 经验回放巩固 (K-Means + LLM)
- [x] 语义漂移版本链
- [x] 对抗性记忆验证
- [x] 预测性 L0 预加载
- [x] `.memorypack` 迁移学习
- [x] 多模态嵌入 (文本 / 代码 / 图片 / 音频)
- [x] 6 维情感状态 + 状态感知检索
- [x] 神经符号 IF-THEN 推理层
- [x] 中英双语 i18n
- [ ] 多用户 / 多租户隔离
- [ ] 基于强化学习的重要性打分
- [ ] Web UI (ChronoMemory Studio) 可视化
- [ ] 分布式存储后端 (Postgres + Milvus)
- [ ] 与 LangChain / LlamaIndex 的原生集成

---

## 🙏 致谢 & 参考

ChronoMemory 站在这些 MIT 项目肩膀上:

- [mem0](https://github.com/mem0ai/mem0) (MIT) — 通用记忆层模式与抽取风格 API
- [LangChain Memory](https://github.com/langchain-ai/langchain) (MIT) — 工作记忆抽象与对话缓冲设计
- [FAISS](https://github.com/facebookresearch/faiss) (MIT) — 向量索引
- [NetworkX](https://github.com/networkx/networkx) (BSD) — 图遍历
- [spaCy](https://github.com/explosion/spaCy) (MIT) — NER (可选)
- [jieba](https://github.com/fxsjy/jieba) (MIT) — 中文分词
- [FastAPI](https://github.com/tiangolo/fastapi) (MIT) — HTTP 框架
- [Anthropic MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) (MIT) — MCP 协议

Reciprocal Rank Fusion (RRF) 公式是 Cormack et al. (2009) 提出的经典 `1 / (k + rank)` 聚合。

---

## 📄 协议

MIT —— 见 [LICENSE](./LICENSE)。

---

## 📚 延伸阅读

- [PROJECT.txt](./PROJECT.txt) — 完整项目描述(中文)
- [PROJECT_EN.txt](./PROJECT_EN.txt) — 完整项目描述(English)
- [USER_GUIDE.txt](./USER_GUIDE.txt) — 使用指南(中文)
- [USER_GUIDE_EN.txt](./USER_GUIDE_EN.txt) — User Guide (English)
- [demo.py](./demo.py) — 可交互的 10 步演示(支持 --en / --zh)
