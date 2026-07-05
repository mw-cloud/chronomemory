"""Common types and helpers."""
from __future__ import annotations

import math
import time
from typing import Iterable

# ---- time helpers -----------------------------------------------------------

def now() -> float:
    return time.time()


def days_between(t1: float, t2: float) -> float:
    return abs(t1 - t2) / 86400.0


# ---- token / size estimation ----------------------------------------------

_CJK_RANGES = ("一" <= "z" <= "鿿")


def is_cjk_char(c: str) -> bool:
    return "一" <= c <= "鿿"


def estimate_tokens(text: str) -> int:
    """A cheap, dependency-free token estimator.

    CJK characters count roughly 1.5 tokens; ASCII roughly 0.25 tokens.
    """
    if not text:
        return 0
    cjk = sum(1 for c in text if is_cjk_char(c))
    ascii_ = len(text) - cjk
    return max(1, int(cjk / 1.5 + ascii_ / 4))


def chunk_text(text: str, max_chars: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks of roughly ``max_chars`` characters."""
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        end = min(i + max_chars, n)
        chunks.append(text[i:end])
        if end == n:
            break
        i = max(end - overlap, i + 1)
    return chunks


# ---- RRF -------------------------------------------------------------------

def rrf_score(rank: int, k: int = 60) -> float:
    """Reciprocal Rank Fusion score."""
    return 1.0 / (k + rank + 1)


# ---- dedupe / batch --------------------------------------------------------

def batched(iterable: Iterable, n: int) -> Iterable[list]:
    """Yield successive ``n``-sized batches from ``iterable``."""
    batch: list = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= n:
            yield batch
            batch = []
    if batch:
        yield batch
