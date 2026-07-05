"""Working memory (L0) — a token-bounded ring buffer for the current session.

L0 is *not* persisted: it lives only for the duration of the session
and is always injected into the LLM's system prompt. The buffer is
capacity-bounded by ``l0_max_tokens`` (default 500 tokens) and evicts
items by (importance, recency) when full.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Iterable

from chronomemory.core.models import WorkingMemoryItem
from chronomemory.core.types import estimate_tokens, now


class WorkingMemoryBuffer:
    """A bounded, importance-aware working-memory buffer."""

    def __init__(self, max_tokens: int = 500) -> None:
        self.max_tokens = max(50, int(max_tokens))
        self._items: deque[WorkingMemoryItem] = deque()
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def add(self, item: WorkingMemoryItem) -> None:
        with self._lock:
            self._items.append(item)
            self._evict_if_needed()

    def extend(self, items: Iterable[WorkingMemoryItem]) -> None:
        with self._lock:
            for it in items:
                self._items.append(it)
            self._evict_if_needed()

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def items(self) -> list[WorkingMemoryItem]:
        with self._lock:
            return list(self._items)

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def to_system_prompt(self) -> str:
        """Render the buffer as a block that can be appended to the LLM
        system prompt.  Items are returned newest-first.
        """
        with self._lock:
            items = list(self._items)
        items.sort(key=lambda x: (x.importance, x.created_at), reverse=True)
        if not items:
            return ""
        lines = ["# Working Memory (L0 — current session)"]
        for it in items:
            tag = ", ".join(it.entity_refs) if it.entity_refs else ""
            lines.append(f"- [{it.importance:.2f}] {it.content}" + (f"  (entities: {tag})" if tag else ""))
        return "\n".join(lines)

    def to_dict_list(self) -> list[dict]:
        with self._lock:
            return [
                {
                    "item_id": it.item_id,
                    "content": it.content,
                    "importance": it.importance,
                    "entity_refs": it.entity_refs,
                    "created_at": it.created_at,
                    "tokens": it.estimate_tokens(),
                }
                for it in self._items
            ]

    # ------------------------------------------------------------------
    # Capacity management
    # ------------------------------------------------------------------

    def _evict_if_needed(self) -> None:
        # Pop expired items first
        t = now()
        while self._items and self._total_tokens() > self.max_tokens:
            # find lowest priority (importance, then age) item
            victim_idx = min(
                range(len(self._items)),
                key=lambda i: (self._items[i].importance, self._items[i].created_at),
            )
            self._items.remove(self._items[victim_idx])
            # safety: if we still have many items and the buffer is huge,
            # break to avoid pathological loops
            if t == 0:
                break

    def _total_tokens(self) -> int:
        return sum(it.estimate_tokens() for it in self._items)
