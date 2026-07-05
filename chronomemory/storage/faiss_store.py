"""FAISS vector index wrapper.

Keeps a parallel ``id_map`` so the caller can translate FAISS ordinal
indices back to memory IDs. The index is *append-only*: deleted IDs are
marked as tombstones in the map and physically reaped by ``rebuild()``.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Sequence

import numpy as np

# BUG FIX: lazy-import faiss (≈ 35 MB) so the package stays below
# 200 MB idle RSS.  We resolve it on first use inside the class below.
# The import is wrapped in a function that runs at instantiation time
# only, not at module import time.


class FAISSStore:
    """An inner-product FAISS index with persistent id-mapping."""

    def __init__(self, index_path: str, dim: int) -> None:
        # BUG FIX: lazy import faiss.  Loading it eagerly here would
        # push process RSS by ≈35 MB even for callers that never
        # reach this constructor.  Wrap in try/except to preserve
        # the same error semantics as the previous eager import.
        try:
            import faiss  # type: ignore  # noqa: PLC0415  (lazy)
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "faiss is required for ChronoMemory. "
                "Install with: pip install faiss-cpu"
            ) from exc
        self.index_path = index_path
        self.dim = dim
        self._lock = threading.RLock()
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        if os.path.exists(index_path):
            try:
                self._index = faiss.read_index(index_path)
                if self._index.d != dim:
                    # dimension changed → drop and rebuild
                    self._index = faiss.IndexFlatIP(dim)
                self._id_map: list[str | None] = self._load_id_map(index_path) or []
            except Exception:
                self._index = faiss.IndexFlatIP(dim)
                self._id_map = []
        else:
            self._index = faiss.IndexFlatIP(dim)
            self._id_map = []

        # extend the id map if the on-disk index was larger
        while len(self._id_map) < self._index.ntotal:
            self._id_map.append(None)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _id_map_path(self) -> str:
        return self.index_path + ".ids"

    def _load_id_map(self, index_path: str) -> list[str | None] | None:
        path = self._id_map_path()
        if not os.path.exists(path):
            return None
        try:
            import pickle

            with open(path, "rb") as f:
                data = pickle.load(f)
            if isinstance(data, list):
                return [d if d is None else str(d) for d in data]
        except Exception:
            return None
        return None

    def _save_id_map(self) -> None:
        import pickle

        with open(self._id_map_path(), "wb") as f:
            pickle.dump(self._id_map, f)

    def persist(self) -> None:
        with self._lock:
            import faiss  # type: ignore  # noqa: PLC0415  (lazy)
            faiss.write_index(self._index, self.index_path)
            self._save_id_map()

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def add(self, vec: np.ndarray, memory_id: str) -> int:
        if vec.ndim == 1:
            vec = vec.reshape(1, -1)
        vec = np.ascontiguousarray(vec, dtype=np.float32)
        with self._lock:
            self._index.add(vec)
            ordinal = self._index.ntotal - 1
            # pad map if needed
            while len(self._id_map) < self._index.ntotal:
                self._id_map.append(None)
            self._id_map[ordinal] = memory_id
            return ordinal

    def search(self, vec: np.ndarray, k: int = 10) -> list[tuple[str | None, float]]:
        if self._index.ntotal == 0:
            return []
        if vec.ndim == 1:
            vec = vec.reshape(1, -1)
        k = min(k, self._index.ntotal)
        vec = np.ascontiguousarray(vec, dtype=np.float32)
        with self._lock:
            scores, idxs = self._index.search(vec, k)
        out: list[tuple[str | None, float]] = []
        for s, i in zip(scores[0].tolist(), idxs[0].tolist()):
            if i < 0 or i >= len(self._id_map):
                continue
            out.append((self._id_map[i], float(s)))
        return out

    def remove(self, memory_id: str) -> bool:
        """Mark as tombstone. Returns True if found."""
        with self._lock:
            try:
                ordinal = self._id_map.index(memory_id)
            except ValueError:
                return False
            self._id_map[ordinal] = None
            return True

    def rebuild(self, vectors: Sequence[np.ndarray], ids: Sequence[str]) -> None:
        """Physically rebuild the index from a fresh set of vectors/ids."""
        with self._lock:
            import faiss  # type: ignore  # noqa: PLC0415  (lazy)
            self._index = faiss.IndexFlatIP(self.dim)
            self._id_map = []
            for v, mid in zip(vectors, ids):
                self.add(np.asarray(v, dtype=np.float32), mid)
            self.persist()

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def size(self) -> int:
        with self._lock:
            return self._index.ntotal

    def __len__(self) -> int:
        return self.size
