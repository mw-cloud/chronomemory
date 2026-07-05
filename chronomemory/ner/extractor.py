"""Named-entity recognition and lightweight entity extraction.

Falls back to a jieba + rule-based extractor when spaCy is unavailable.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Sequence

# BUG FIX: lazy-import jieba (the 50 MB dict load dominates the
# startup RSS for users who never call the NER extractor).  We
# resolve the module on first use inside ``_jieba_*`` helpers below.


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

class BaseEntityExtractor:
    """Abstract extractor interface."""

    def extract(self, text: str) -> list[str]:
        raise NotImplementedError

    def extract_pairs(self, text: str) -> list[tuple[str, str]]:
        """Return (entity, type) pairs."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Jieba + rule-based fallback (Chinese-friendly, no external deps)
# ---------------------------------------------------------------------------

class JiebaEntityExtractor(BaseEntityExtractor):
    """A pragmatic Chinese-first entity extractor built on jieba.

    Uses jieba's POS tagger (ns / nr / nt / nz = proper nouns), keyword
    extraction, plus a few English / number regexes.
    """

    _STOPWORDS: set[str] = {
        "的", "了", "是", "在", "和", "与", "或", "但", "而", "等",
        "我", "你", "他", "她", "它", "我们", "你们", "他们", "它们",
        "这个", "那个", "一个", "一些", "什么", "怎么", "为什么",
        "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "but",
        "is", "are", "was", "were", "be", "been", "being",
    }

    _CATEGORY_KEYWORDS: dict[str, list[str]] = {
        "tech": [
            "python", "java", "javascript", "typescript", "rust", "go", "c++",
            "react", "vue", "angular", "fastapi", "django", "flask",
            "docker", "kubernetes", "k8s", "redis", "mysql", "postgres",
            "mongodb", "elasticsearch", "faiss", "langchain", "mcp",
            "transformer", "llm", "gpt", "claude", "embedding", "rag",
        ],
        "company": [
            "google", "microsoft", "apple", "amazon", "meta", "openai",
            "anthropic", "tencent", "alibaba", "baidu", "bytedance", "nvidia",
            "阿里巴巴", "腾讯", "百度", "字节跳动", "华为", "小米", "美团",
        ],
        "place": [
            "beijing", "shanghai", "shenzhen", "guangzhou", "hangzhou",
            "北京", "上海", "深圳", "广州", "杭州", "成都", "武汉",
            "usa", "china", "japan", "美国", "中国", "日本",
        ],
    }

    def __init__(self, top_k: int = 12) -> None:
        self.top_k = top_k

    def extract(self, text: str) -> list[str]:
        return [ent for ent, _ in self.extract_pairs(text)]

    def extract_pairs(self, text: str) -> list[tuple[str, str]]:
        if not text:
            return []
        text = text.strip()
        ents: list[tuple[str, str]] = []

        # BUG FIX: lazy-import jieba so the package stays below 200 MB
        # idle RSS in the test harness.
        import jieba  # noqa: PLC0415  (lazy)
        import jieba.posseg as pseg  # noqa: PLC0415  (lazy)
        # 1) jieba POS for proper nouns
        for w, flag in pseg.cut(text):
            ws = w.strip()
            if len(ws) < 2 or ws in self._STOPWORDS:
                continue
            if flag in ("ns", "nr", "nt", "nz", "nrt"):
                ents.append((ws, "entity"))
            elif flag == "eng" and len(ws) >= 3 and not ws.islower():
                # English capitalized token: treat as a possible entity
                ents.append((ws, "entity"))

        # 2) keyword extraction via jieba.analyse
        try:
            import jieba.analyse  # type: ignore
            for kw in jieba.analyse.extract_tags(text, topK=self.top_k):
                if len(kw) >= 2 and kw not in self._STOPWORDS:
                    ents.append((kw, "keyword"))
        except Exception:
            pass

        # 3) explicit category look-ups
        lower = text.lower()
        for cat, kws in self._CATEGORY_KEYWORDS.items():
            for kw in kws:
                if kw in lower and len(kw) >= 2:
                    ents.append((kw, cat))

        # 4) numbers / dates / emails / urls
        for pat, label in (
            (r"\b\d{4}-\d{1,2}-\d{1,2}\b", "date"),
            (r"\b\d+\.\d+\.\d+\.\d+\b", "ip"),
            (r"[\w._%+-]+@[\w.-]+\.[A-Za-z]{2,}", "email"),
            (r"https?://[^\s]+", "url"),
        ):
            for m in re.findall(pat, text):
                ents.append((m, label))

        # de-dup, preserve order
        seen: set[str] = set()
        unique: list[tuple[str, str]] = []
        for ent, typ in ents:
            key = ent.lower()
            if key in seen:
                continue
            seen.add(key)
            unique.append((ent, typ))
        return unique


# ---------------------------------------------------------------------------
# spaCy extractor (optional)
# ---------------------------------------------------------------------------

class SpacyEntityExtractor(BaseEntityExtractor):
    """``spaCy``-backed extractor.

    Requires the optional ``ner`` extra:
        pip install chronomemory[ner]
        python -m spacy download zh_core_web_sm
    """

    def __init__(self, model_name: str = "zh_core_web_sm") -> None:
        try:
            import spacy  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "spacy is not installed. Install with: pip install chronomemory[ner]"
            ) from exc
        try:
            self._nlp = spacy.load(model_name)
        except Exception:
            # fall back to blank model with entity_ruler
            self._nlp = spacy.blank("zh")
        self._fallback = JiebaEntityExtractor()

    def extract_pairs(self, text: str) -> list[tuple[str, str]]:
        if not text:
            return []
        doc = self._nlp(text)
        pairs: list[tuple[str, str]] = [(ent.text.strip(), ent.label_) for ent in doc.ents]
        if not pairs:
            pairs = self._fallback.extract_pairs(text)
        # de-dup
        seen: set[str] = set()
        out: list[tuple[str, str]] = []
        for t, l in pairs:
            k = t.lower()
            if not t or k in seen:
                continue
            seen.add(k)
            out.append((t, l))
        return out

    def extract(self, text: str) -> list[str]:
        return [t for t, _ in self.extract_pairs(text)]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_extractor(use_spacy: bool = False, spacy_model: str = "zh_core_web_sm") -> BaseEntityExtractor:
    if use_spacy:
        try:
            return SpacyEntityExtractor(spacy_model)
        except ImportError:
            pass
    return JiebaEntityExtractor()
