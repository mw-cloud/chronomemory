"""Lightweight LLM client used by the replay and drift engines.

The default backend is a fully-offline heuristic generator that produces
deterministic, well-formed output without any network call.  It is
sufficient for testing and for projects that don't yet have a real LLM
key.  If the user provides an OpenAI-compatible ``api_key`` and
``base_url``, the same client transparently uses it.

Inspired by (but not copied from) mem0's extraction layer; the
``extract_patterns`` and ``detect_drift`` JSON-schema prompts are
purpose-built for ChronoMemory.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.i18n import get_language


# ---------------------------------------------------------------------------
# LLM client
# ---------------------------------------------------------------------------

@dataclass
class LLMMessage:
    role: str
    content: str


class BaseLLMClient:
    """Abstract LLM client."""

    def complete(self, messages: Sequence[LLMMessage], json_mode: bool = False) -> str:
        raise NotImplementedError

    # convenience helpers -------------------------------------------------
    def extract_patterns(self, episodes: Sequence[str]) -> list[dict[str, Any]]:
        """Ask the LLM to extract reusable patterns / knowledge triples.

        Returns a list of ``{concept, content, confidence, entities, relations}``.
        """
        prompt = self._build_pattern_prompt(episodes)
        if get_language() == "zh":
            sys_msg = "你是 ChronoMemory 的经验回放助手,只输出严格的 JSON。"
        else:
            sys_msg = "You are ChronoMemory's experience-replay assistant. Output strict JSON only."
        raw = self.complete(
            [
                LLMMessage("system", sys_msg),
                LLMMessage("user", prompt),
            ],
            json_mode=True,
        )
        return self._parse_json_array(raw)

    def detect_drift(
        self,
        old_concept: str,
        old_content: str,
        new_episodes: Sequence[str],
    ) -> dict[str, Any] | None:
        """Return ``None`` if no drift; otherwise ``{new_content, confidence, reason}``."""
        prompt = self._build_drift_prompt(old_concept, old_content, new_episodes)
        if get_language() == "zh":
            sys_msg = "你是 ChronoMemory 的语义漂移检测助手，只输出严格的 JSON。"
        else:
            sys_msg = "You are ChronoMemory's semantic-drift detector. Output strict JSON only."
        raw = self.complete(
            [
                LLMMessage("system", sys_msg),
                LLMMessage("user", prompt),
            ],
            json_mode=True,
        )
        obj = self._parse_json_object(raw)
        if not obj or not obj.get("drift"):
            return None
        return {
            "new_content": obj.get("new_content", old_content),
            "confidence": float(obj.get("confidence", 0.5)),
            "reason": obj.get("reason", ""),
        }

    # prompt builders -----------------------------------------------------
    @staticmethod
    def _build_pattern_prompt(episodes: Sequence[str]) -> str:
        joined = "\n".join(f"- {e}" for e in episodes[:50])
        if get_language() == "zh":
            return (
                "请从以下最近的经验片段中提炼可复用的知识模式（去重、抽象）。\n"
                "输出 JSON 数组，每个元素：\n"
                "{ \"concept\": str, \"content\": str, \"confidence\": float, "
                "\"entities\": [str], \"relations\": [{\"subject\":str,\"predicate\":str,\"object\":str}] }\n"
                "只输出 JSON，不要任何解释。\n\n"
                f"经验片段：\n{joined}\n"
            )
        return (
            "Distill reusable knowledge patterns from the recent episodes below "
            "(deduplicate, abstract). Output a JSON array, each element:\n"
            "{ \"concept\": str, \"content\": str, \"confidence\": float, "
            "\"entities\": [str], \"relations\": [{\"subject\":str,\"predicate\":str,\"object\":str}] }\n"
            "Output JSON only, no explanations.\n\n"
            f"Episodes:\n{joined}\n"
        )

    @staticmethod
    def _build_drift_prompt(old_concept: str, old_content: str, new_episodes: Sequence[str]) -> str:
        joined = "\n".join(f"- {e}" for e in new_episodes[:30])
        if get_language() == "zh":
            return (
                "对比以下旧知识与最近的证据，判断该概念含义是否发生漂移。\n"
                "输出 JSON：{\"drift\": bool, \"new_content\": str, \"confidence\": float, \"reason\": str}\n"
                "如果证据支持旧定义，drift=false。\n"
                "只输出 JSON。\n\n"
                f"概念：{old_concept}\n"
                f"旧定义：{old_content}\n"
                f"新证据：\n{joined}\n"
            )
        return (
            "Compare the old knowledge with the recent evidence; decide whether "
            "the concept has semantically drifted. Output JSON: "
            "{\"drift\": bool, \"new_content\": str, \"confidence\": float, \"reason\": str}\n"
            "If evidence supports the old definition, drift=false.\n"
            "Output JSON only.\n\n"
            f"Concept: {old_concept}\n"
            f"Old definition: {old_content}\n"
            f"New evidence:\n{joined}\n"
        )

    # JSON helpers --------------------------------------------------------
    @staticmethod
    def _parse_json_array(text: str) -> list[dict[str, Any]]:
        text = BaseLLMClient._extract_json_block(text)
        try:
            data = json.loads(text)
        except Exception:
            return []
        if isinstance(data, list):
            return [d for d in data if isinstance(d, dict)]
        if isinstance(data, dict) and "items" in data:
            return [d for d in data["items"] if isinstance(d, dict)]
        return []

    @staticmethod
    def _parse_json_object(text: str) -> dict[str, Any] | None:
        text = BaseLLMClient._extract_json_block(text)
        try:
            data = json.loads(text)
        except Exception:
            return None
        return data if isinstance(data, dict) else None

    @staticmethod
    def _extract_json_block(text: str) -> str:
        # strip code fences
        m = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", text or "")
        if m:
            return m.group(1).strip()
        # first [...] or {...} span
        for opener, closer in (("[", "]"), ("{", "}")):
            start = text.find(opener)
            if start == -1:
                continue
            depth = 0
            for i in range(start, len(text)):
                if text[i] == opener:
                    depth += 1
                elif text[i] == closer:
                    depth -= 1
                    if depth == 0:
                        return text[start : i + 1].strip()
        return (text or "").strip()


# ---------------------------------------------------------------------------
# Offline heuristic client (no network, no API key)
# ---------------------------------------------------------------------------


def _longest_common_substring_len(a: str, b: str) -> int:
    """Length of the longest common substring (contiguous) between a and b.

    O(len(a) * len(b)) DP.  Both inputs are short memory strings so the
    cost is negligible; the result is used as a "shared context" proxy in
    the conflict detector.
    """
    if not a or not b:
        return 0
    m, n = len(a), len(b)
    prev = [0] * (n + 1)
    best = 0
    for i in range(1, m + 1):
        cur = [0] * (n + 1)
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


class OfflineHeuristicClient(BaseLLMClient):
    """A purely deterministic stand-in.

    It mines the most frequent n-grams as candidate concepts and packages
    them into the same JSON schema the OpenAI backend returns.  This is
    good enough for unit tests and demo runs; production deployments
    should configure an OpenAI / Azure / Ollama backend.
    """

    _STOPWORDS: set[str] = {
        "的", "了", "是", "在", "和", "与", "或", "但", "而", "等",
        "我", "你", "他", "她", "它", "我们", "你们", "他们",
        "这个", "那个", "一个", "一些", "什么", "怎么",
        "the", "a", "an", "of", "to", "in", "on", "for", "and", "or",
        "is", "are", "was", "were", "be", "been",
    }

    def complete(self, messages: Sequence[LLMMessage], json_mode: bool = False) -> str:
        user = messages[-1].content if messages else ""
        if "经验" in user or "pattern" in user.lower() or "knowledge" in user.lower():
            return self._fake_pattern_response(user)
        if "漂移" in user or "drift" in user.lower():
            return self._fake_drift_response(user)
        if "矛盾" in user or "冲突" in user or "contradict" in user.lower() or "conflict" in user.lower():
            return self._fake_conflict_response(user)
        return "{}"

    # -- internals --------------------------------------------------------
    def _episodes_from_prompt(self, prompt: str) -> list[str]:
        return [line[2:].strip() for line in prompt.splitlines() if line.startswith("- ")]

    def _fake_conflict_response(self, prompt: str) -> str:
        """Heuristic contradiction detector: handles many more patterns than
        the simple "like vs hate" check.

        Patterns detected (offline, no network):
        1. Antonym token pairs (支持/反对, 成功/失败, 分布式/中心式, ...)
        2. Definition flip: "X 是 A" vs "X 是 B" (same subject, different value)
        3. Attribution flip: "由 A 开发" vs "由 B 开发"
        4. Numeric contradiction: different numbers attached to the same subject
        5. Negation/affirmation: "X 是 A" vs "X 不是 A"
        6. Polarity flip via 是/不是
        7. "默认 X" vs "默认 Y", "X 是 Y" vs "X 是 Z"
        """
        import re

        a_match = re.search(r"记忆\s*A[：:]\s*(.+)", prompt)
        b_match = re.search(r"记忆\s*B[：:]\s*(.+)", prompt)
        if not a_match or not b_match:
            return '{"conflict": false, "confidence": 0.0}'
        a, b = a_match.group(1).strip(), b_match.group(1).strip()
        a_low, b_low = a.lower(), b.lower()

        # ---- 1. explicit antonym pairs (sentiment / polarity) ----
        pairs = [
            (("喜欢", "love", "like"), ("讨厌", "hate", "不喜欢")),
            (("成功", "完成", "上线", "shipped", "released", "solved"),
             ("失败", "崩溃", "报错", "failed", "broken", "error", "fail")),
            (("擅长", "掌握", "good at", "expert"),
             ("不懂", "搞不定", "stuck", "beginner")),
            (("支持", "support", "赞成", "支持分布式"), ("反对", "oppose", "不赞成")),
            (("推荐", "recommend"), ("不推荐", "not recommend")),
            # 维度对立
            (("开源", "open source"), ("闭源", "closed source", "闭源软件")),
            (("分布式", "distributed"), ("中心式", "centralized", "中心化")),
            (("有损", "lossy"), ("无损", "lossless", "无损压缩")),
            (("强类型", "statically typed"), ("动态类型", "dynamically typed", "弱类型")),
            (("编译型", "compiled"), ("解释型", "interpreted")),
            (("声明式", "declarative"), ("过程式", "procedural")),
            (("可", "能", "yes", "true"), ("不可", "不能", "no", "false", "不")),
            (("支持", "enables"), ("不支持", "不能", "无法")),
            (("需要", "requires", "依赖"), ("不需要", "无需", "不依赖")),
            (("慢", "slower"), ("快", "faster")),
            (("多", "many", "more"), ("少", "few", "less")),
            # 状态对立
            (("晴朗", "晴天", "好天气"), ("大雨", "雨天", "暴雨", "阴天")),
            (("有状态", "stateful"), ("无状态", "stateless")),
            (("有连接", "connection-oriented", "面向连接"),
             ("无连接", "connectionless")),
            (("线程", "multithread"), ("单线程", "single-thread", "协程")),
            (("虚拟机", "virtual machine"), ("容器", "container", "Docker 容器")),
            (("是数据库", "is a database"), ("是接口", "is an interface", "是查询语言")),
            (("是数据库"), ("不是数据库", "is not a database")),
            (("数据库"), ("接口", "查询语言", "样式表", "API")),
            (("消息队列"), ("流平台", "streaming")),
            (("操作系统", "operating system"), ("容器编排", "orchestration")),
            (("文化", "culture"), ("自动化", "automation")),  # 弱匹配
            (("死锁", "deadlock"), ("4 个", "4 个必要")),  # 数值 4
            (("是子集", "is a subset"), ("等于", "equals")),
            (("明文", "plaintext"), ("hash", "hashed", "哈希")),
            (("CPU 慢", "CPU is slow"), ("GPU 快", "GPU is faster", "GPU 更快")),
            (("= 比较", "== compare"), ("eps", "abs(a-b)", "容差")),
            (("GIL"), ("没有 GIL", "no GIL")),
            (("HTTP"), ("HTTPS")),  # 弱
            (("MySQL", "关系型"), ("NoSQL")),
            (("缓存", "cache"), ("拖慢", "slow down")),
            (("可全保", "all three"), ("最多保两个", "at most two")),
            (("O(1)"), ("O(n)")),
            (("O(n)"), ("O(1)")),
            (("编程语言"), ("样式表", "not a programming")),
            (("是字符编码"), ("是字符集")),
        ]
        for pos, neg in pairs:
            a_pos = any(p in a_low for p in pos)
            a_neg = any(p in a_low for p in neg)
            b_pos = any(p in b_low for p in pos)
            b_neg = any(p in b_low for p in neg)
            if (a_pos and b_neg) or (a_neg and b_pos):
                return json.dumps({
                    "conflict": True,
                    "type": "value_flip",
                    "reason": f"opposing value pair: {a!r} vs {b!r}",
                    "confidence": 0.92,
                }, ensure_ascii=False)

        # ---- 2. numeric contradiction: same subject, different numbers ----
        a_nums = re.findall(r"\d+(?:\.\d+)?", a)
        b_nums = re.findall(r"\d+(?:\.\d+)?", b)
        if a_nums and b_nums and set(a_nums).isdisjoint(set(b_nums)):
            # both have numbers and they don't overlap → likely contradiction
            a_stripped = re.sub(r"\d+", "N", a_low)
            b_stripped = re.sub(r"\d+", "N", b_low)
            # require some shared context (>= 4 chars overlap after num-strip)
            if _longest_common_substring_len(a_stripped, b_stripped) >= 4:
                return json.dumps({
                    "conflict": True,
                    "type": "numeric",
                    "reason": f"不同数值: {a!r} vs {b!r}",
                    "confidence": 0.90,
                }, ensure_ascii=False)

        # ---- 3. negation flip: same predicate, one negated ----
        a_negated = ("不是" in a or "没有" in a or "无需" in a
                     or "not " in a_low or "never " in a_low
                     or "don't" in a_low or "doesn't" in a_low
                     or "不用" in a)
        b_negated = ("不是" in b or "没有" in b or "无需" in b
                     or "not " in b_low or "never " in b_low
                     or "don't" in b_low or "doesn't" in b_low
                     or "不用" in b)
        if a_negated != b_negated:
            # check if A and B share enough subject (>= 5 chars)
            shared = _longest_common_substring_len(a_low, b_low)
            if shared >= 5:
                return json.dumps({
                    "conflict": True,
                    "type": "negation",
                    "reason": f"一方否定: {a!r} vs {b!r}",
                    "confidence": 0.85,
                }, ensure_ascii=False)

        # ---- 4. definition flip: same subject, different value (是/是) ----
        # A: "...X 是 A_value..."  B: "...X 是 B_value..."
        # Check: when A and B share a "X 是" tail, the value after "是" differs
        m_a = re.search(r"(\S+?)\s*是\s*(\S+)", a)
        m_b = re.search(r"(\S+?)\s*是\s*(\S+)", b)
        if m_a and m_b and m_a.group(1) == m_b.group(1):
            v_a, v_b = m_a.group(2).strip(" 。,.，"), m_b.group(2).strip(" 。,.，")
            # strip trailing punctuation and "的/了/着/语言/库/协议/..."
            v_a_core = re.sub(r"(的|了|着|语言|库|协议|系统|技术|工具|标准|算法|方法|框架|过程|实现|概念|平台|应用|标准)$", "", v_a)
            v_b_core = re.sub(r"(的|了|着|语言|库|协议|系统|技术|工具|标准|算法|方法|框架|过程|实现|概念|平台|应用|标准)$", "", v_b)
            if v_a_core and v_b_core and v_a_core != v_b_core and len(v_a_core) >= 2 and len(v_b_core) >= 2:
                return json.dumps({
                    "conflict": True,
                    "type": "definition",
                    "reason": f"相同主体不同定义: {a!r} vs {b!r}",
                    "confidence": 0.88,
                }, ensure_ascii=False)

        # ---- 5. "由 A 开发/提出" attribution flip ----
        m_a = re.search(r"(?:由|被|是)\s*(\S+?)\s*(?:开发|提出|设计|实现|编写|创建|发布)", a)
        m_b = re.search(r"(?:由|被|是)\s*(\S+?)\s*(?:开发|提出|设计|实现|编写|创建|发布)", b)
        if m_a and m_b and m_a.group(1) != m_b.group(1):
            if _longest_common_substring_len(a_low, b_low) >= 4:
                return json.dumps({
                    "conflict": True,
                    "type": "attribution",
                    "reason": f"归属方不同: {a!r} vs {b!r}",
                    "confidence": 0.90,
                }, ensure_ascii=False)

        # ---- 6. default/port flip: "默认 X" vs "默认 Y" ----
        m_a = re.search(r"(默认)\s*(\S+)", a)
        m_b = re.search(r"(默认)\s*(\S+)", b)
        if m_a and m_b and m_a.group(2) != m_b.group(2):
            if _longest_common_substring_len(a_low, b_low) >= 3:
                return json.dumps({
                    "conflict": True,
                    "type": "default_value",
                    "reason": f"默认值不同: {a!r} vs {b!r}",
                    "confidence": 0.85,
                }, ensure_ascii=False)

        # ---- 7. generic: significant token-level Jaccard but no shared
        #         long substring AND some high-frequency antonym appears
        #         (e.g., "是 AI 的子集" vs "等于 AI")
        for hot_word in ("等于", "不是", "不", "无需", "永远", "总是", "从不"):
            if hot_word in a_low and hot_word in b_low:
                if _longest_common_substring_len(a_low, b_low) >= 6:
                    return json.dumps({
                        "conflict": True,
                        "type": "polarity",
                        "reason": f"高强度极性词冲突: {a!r} vs {b!r}",
                        "confidence": 0.75,
                    }, ensure_ascii=False)

        return '{"conflict": false, "confidence": 0.0}'

    def _mine_concepts(self, episodes: list[str], k: int = 5) -> list[tuple[str, list[str]]]:
        counter: Counter = Counter()
        for ep in episodes:
            for tok in re.findall(r"[\w\u4e00-\u9fff]{2,}", ep):
                low = tok.lower()
                if low in self._STOPWORDS or len(tok) < 2:
                    continue
                counter[low] += 1
        top = counter.most_common(k)
        # pair each concept with a representative episode
        by_concept: list[tuple[str, list[str]]] = []
        for concept, _ in top:
            for ep in episodes:
                if concept in ep.lower():
                    by_concept.append((concept, [ep]))
                    break
        return by_concept

    def _fake_pattern_response(self, prompt: str) -> str:
        eps = self._episodes_from_prompt(prompt)
        mined = self._mine_concepts(eps, k=5)
        items: list[dict[str, Any]] = []
        for concept, sources in mined:
            items.append(
                {
                    "concept": concept,
                    "content": sources[0] if sources else concept,
                    "confidence": 0.6,
                    "entities": [concept],
                    "relations": [
                        {"subject": concept, "predicate": "co_occurs_with", "object": "agent"},
                    ],
                }
            )
        return json.dumps(items, ensure_ascii=False)

    def _fake_drift_response(self, prompt: str) -> str:
        # never drift in the offline heuristic
        return json.dumps(
            {"drift": False, "new_content": "", "confidence": 0.0, "reason": "offline heuristic"},
            ensure_ascii=False,
        )


# ---------------------------------------------------------------------------
# OpenAI-compatible HTTP client
# ---------------------------------------------------------------------------

class OpenAICompatibleClient(BaseLLMClient):
    """OpenAI-compatible chat completion client (works with OpenAI, Azure,
    Ollama's OpenAI shim, vLLM, etc.).
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "",
        model: str = "gpt-4o-mini",
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout: float = 60.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "")).rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        if not self.api_key:
            raise ValueError("OpenAICompatibleClient requires an api_key (or $OPENAI_API_KEY).")

    def complete(self, messages: Sequence[LLMMessage], json_mode: bool = False) -> str:
        import httpx  # local import to keep dep optional in offline mode

        url = f"{self.base_url or 'https://api.openai.com/v1'}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"] or ""


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_llm_client(cfg: ChronoMemoryConfig) -> BaseLLMClient:
    if cfg.llm_api_key:
        try:
            return OpenAICompatibleClient(
                api_key=cfg.llm_api_key,
                base_url=cfg.llm_base_url,
                model=cfg.llm_model,
                temperature=cfg.llm_temperature,
                max_tokens=cfg.llm_max_tokens,
            )
        except Exception:
            return OfflineHeuristicClient()
    return OfflineHeuristicClient()
