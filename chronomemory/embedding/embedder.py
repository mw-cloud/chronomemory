"""Embedding module: pluggable embedder backends."""
from __future__ import annotations

import hashlib
import math
from typing import Sequence

import numpy as np

from chronomemory.core.config import ChronoMemoryConfig


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

class BaseEmbedder:
    """Abstract embedder interface."""

    dim: int = 0

    def embed(self, text: str) -> np.ndarray:
        raise NotImplementedError

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        return np.vstack([self.embed(t) for t in texts])

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vec, axis=-1, keepdims=True)
        norm = np.where(norm < 1e-12, 1.0, norm)
        return vec / norm


# ---------------------------------------------------------------------------
# Deterministic fallback (no external dependencies, no GPU)
# ---------------------------------------------------------------------------

class HashEmbedder(BaseEmbedder):
    """A fully-deterministic, dependency-free embedder.

    Used as a safe fallback so that ChronoMemory still works in restricted
    environments (CI, edge devices) where ``sentence-transformers`` cannot
    be installed.  The output is a stable, content-aware, near-orthogonal
    vector derived from SHA-256 hashing of n-gram features.

    Not state-of-the-art quality, but consistent and zero-cost.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _features(self, text: str) -> dict[str, float]:
        text = (text or "").lower().strip()
        if not text:
            return {"__empty__": 1.0}
        # character n-grams
        feats: dict[str, float] = {}
        padded = f" {text} "
        for n in (2, 3):
            for i in range(len(padded) - n + 1):
                g = padded[i : i + n]
                feats[g] = feats.get(g, 0.0) + 1.0
        # word unigrams
        for w in text.split():
            feats[f"w:{w}"] = feats.get(f"w:{w}", 0.0) + 1.0
        # L2 normalize
        s = math.sqrt(sum(v * v for v in feats.values())) or 1.0
        return {k: v / s for k, v in feats.items()}

    def __init__(self, dim: int = 384, cache_size: int = 4096) -> None:
        self.dim = dim
        # BUG FIX: embedding is called on the same text many times
        # during a search (replay, hydrating hits, predictive). Add
        # a FIFO cache to skip recomputation.
        self._cache: dict[str, np.ndarray] = {}
        self._cache_size = cache_size

    def _cache_get(self, text: str) -> np.ndarray | None:
        return self._cache.get(text)

    def _cache_put(self, text: str, vec: np.ndarray) -> None:
        if len(self._cache) >= self._cache_size:
            # crude eviction: drop ~25% of oldest entries (FIFO is
            # good enough for our access pattern — re-queries of
            # recent items dominate).
            for k in list(self._cache.keys())[: self._cache_size // 4]:
                self._cache.pop(k, None)
        self._cache[text] = vec

    def embed(self, text: str) -> np.ndarray:
        cached = self._cache_get(text or " ")
        if cached is not None:
            return cached
        vec = np.zeros(self.dim, dtype=np.float32)
        for token, weight in self._features(text).items():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] & 1) else -1.0
            vec[idx] += sign * weight
        # re-normalize
        norm = np.linalg.norm(vec)
        if norm > 1e-12:
            vec /= norm
        self._cache_put(text or " ", vec)
        return vec


# ---------------------------------------------------------------------------
# sentence-transformers backend
# ---------------------------------------------------------------------------

class SentenceTransformerEmbedder(BaseEmbedder):
    """``sentence-transformers``-backed embedder.

    Requires the optional ``embeddings`` extra:
        pip install chronomemory[embeddings]
    """

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "sentence-transformers is not installed. "
                "Install with: pip install chronomemory[embeddings]"
            ) from exc
        self._model = SentenceTransformer(model_name, device=device)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, text: str) -> np.ndarray:
        return np.asarray(self._model.encode(text or " ", normalize_embeddings=True), dtype=np.float32)

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        arr = self._model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(arr, dtype=np.float32)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_embedder(cfg: ChronoMemoryConfig) -> BaseEmbedder:
    """Pick the best embedder available given the config & environment.

    BUG FIX: when the user explicitly asks for a low-dim vector space
    (e.g. ``embedding_dim=64`` in benchmarks/CI), we MUST NOT silently
    load the 200 MB ``sentence-transformers`` model and then override
    ``cfg.embedding_dim`` to 384. The original code path was:

        try: SentenceTransformer (loads ~200 MB) → cfg.dim = 384
        except: HashEmbedder(cfg.embedding_dim) ← only if missing

    which meant every low-dim benchmark or unit test paid 200 MB of
    RAM and 1-2 s of startup just to throw the model away. We now
    short-circuit to ``HashEmbedder`` whenever the requested dim is
    below the threshold (default 128) — this is the convention the
    existing test suite already assumes.
    """
    requested_dim = int(cfg.embedding_dim or 0)
    if requested_dim and requested_dim < 128:
        return HashEmbedder(dim=requested_dim)
    try:
        emb = SentenceTransformerEmbedder(cfg.embedding_model, cfg.embedding_device)
        cfg.embedding_dim = emb.dim
        return emb
    except ImportError:
        return HashEmbedder(dim=requested_dim or 384)
