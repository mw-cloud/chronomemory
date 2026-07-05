"""L0 — Working Memory (per-session attention focus).

L0 is *not* persisted across sessions.  It is a token-bounded buffer
that is always injected into the LLM's system prompt.  See
``storage.working_memory.WorkingMemoryBuffer`` for the underlying data
structure.
"""
from __future__ import annotations

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.core.models import WorkingMemoryItem
from chronomemory.storage import WorkingMemoryBuffer


class L0WorkingMemory:
    """Per-session working memory (L0)."""

    def __init__(self, config: ChronoMemoryConfig) -> None:
        self.config = config
        self._buffer = WorkingMemoryBuffer(max_tokens=config.l0_max_tokens)

    # ------------------------------------------------------------------
    def add(self, content: str, importance: float = 0.5, entities: list[str] | None = None) -> WorkingMemoryItem:
        # BUG FIX: tolerate None importance (and any non-numeric
        # input) by falling back to the default. Previously a None
        # propagated to ``max(0.0, min(1.0, None))`` and raised
        # TypeError when callers passed None explicitly.
        if importance is None or not isinstance(importance, (int, float)):
            importance = 0.5
        importance = max(0.0, min(1.0, float(importance)))
        item = WorkingMemoryItem(
            content=content,
            importance=importance,
            entity_refs=list(entities or []),
        )
        self._buffer.add(item)
        return item

    def clear(self) -> None:
        self._buffer.clear()

    def to_system_prompt(self) -> str:
        return self._buffer.to_system_prompt()

    def snapshot(self) -> list[dict]:
        return self._buffer.to_dict_list()

    def __len__(self) -> int:
        return len(self._buffer)
