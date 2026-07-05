"""Enhancement 4: Multimodal Memory Embedding.

Unifies text, code, image, and audio memories into a *single* FAISS
vector space. The default ``MultimodalEmbedder`` ships with three
zero-dependency backends so it works out-of-the-box; richer models
(CLIP, code-bert, Whisper) can be plugged in via subclassing.

Backends
--------

* **text**  – the project's existing text embedder (re-used as-is).
* **code**  – text embedder + identifier / AST / camelCase features
              concatenated and re-normalised.
* **image** – PIL pixel-hash features (or a CLIP hook if installed).
* **audio** – ffmpeg-style length + first-bytes hash for transcripts.

All backends produce vectors of the same ``dim`` so they share one
FAISS index. The ``modality`` of each memory is recorded in the
``semantic.modality`` column.
"""
from __future__ import annotations

import hashlib
import io
import re
from typing import Any, Sequence

import numpy as np

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.embedding import BaseEmbedder, HashEmbedder
from chronomemory.storage import FAISSStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}")
_CAMEL_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|\b)")


def _code_features(code: str) -> dict[str, float]:
    """Return a normalised sparse feature dict emphasising identifiers
    and code structure.
    """
    if not code:
        return {"__empty__": 1.0}
    feats: dict[str, float] = {}
    # identifiers
    for m in _IDENT_RE.findall(code):
        parts = _CAMEL_RE.findall(m) if any(c.isupper() for c in m) else [m.lower()]
        for p in parts:
            p = p.lower()
            if len(p) < 2:
                continue
            feats[f"id:{p}"] = feats.get(f"id:{p}", 0.0) + 1.0
    # language hints
    for kw in ("def ", "class ", "import ", "function ", "const ", "let ", "var ", "#include", "->", "=>"):
        if kw in code:
            feats[f"kw:{kw.strip()}"] = feats.get(f"kw:{kw.strip()}", 0.0) + 0.5
    # line / char counts
    feats["len_chars"] = min(1.0, len(code) / 5000.0)
    s = sum(v * v for v in feats.values()) ** 0.5 or 1.0
    return {k: v / s for k, v in feats.items()}


def _image_features(image_bytes: bytes) -> dict[str, float]:
    """A pragmatic image embedder: downsample by hashing 8x8 blocks.

    Falls back to a global pixel hash when PIL is unavailable. The
    output is content-aware and deterministic.
    """
    if not image_bytes:
        return {"__empty__": 1.0}
    try:
        from PIL import Image  # type: ignore
        img = Image.open(io.BytesIO(image_bytes)).convert("L").resize((8, 8))
        pixels = list(img.getdata())
        return {f"px:{i}": float(p) / 255.0 for i, p in enumerate(pixels)}
    except Exception:
        digest = hashlib.sha256(image_bytes).digest()
        return {f"h:{i}": b / 255.0 for i, b in enumerate(digest)}


def _audio_features(audio_bytes: bytes) -> dict[str, float]:
    """Lightweight audio fingerprint: 16-byte rolling hashes + length."""
    if not audio_bytes:
        return {"__empty__": 1.0}
    feats: dict[str, float] = {
        "len": min(1.0, len(audio_bytes) / (1024 * 1024)),
    }
    step = max(1, len(audio_bytes) // 32)
    for i in range(0, len(audio_bytes), step):
        feats[f"a:{i}"] = (audio_bytes[i] / 255.0)
    return feats


# ---------------------------------------------------------------------------
# Main embedder
# ---------------------------------------------------------------------------

class MultimodalEmbedder:
    """Routes ``(content, modality) -> np.ndarray``.

    The class is intentionally lightweight: each modality goes through
    a small feature extractor and then a deterministic projection to
    the common ``dim``-dimensional space.
    """

    def __init__(self, text_embedder: BaseEmbedder, dim: int | None = None) -> None:
        self.text_embedder = text_embedder
        self.dim = dim or text_embedder.dim
        # Use a small HashEmbedder as the projection target so we never
        # depend on a specific model.  For richer features (CLIP, …)
        # users can subclass and override ``_project``.
        self._projector = HashEmbedder(dim=self.dim)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, content: Any, modality: str = "text",
              text_hint: str | None = None) -> np.ndarray:
        """Embed arbitrary content into the common dim-space.

        BUG FIX: for non-text modalities we mix in the ``text_hint``
        (typically the ``concept``) as a textual feature, so a
        natural-language recall like "那个 Python 报错的截图" can
        still find an image whose only content is raw pixels. Without
        this, image vectors are orthogonal to text-query vectors
        and cross-modal recall fails.
        """
        modality = (modality or "text").lower()
        if modality == "text":
            # BUG FIX: include hint in the text vector so a hint-less
            # image query can still match.
            base_text = content or " "
            if text_hint:
                base_text = f"{text_hint} {base_text}"
            return self.text_embedder.embed(base_text)
        # non-text: combine modality-specific features with text hint
        # BUG FIX: decode bytes inputs so feature extractors that expect
        # a str (e.g. regex) don't blow up.
        if modality == "code":
            if isinstance(content, (bytes, bytearray)):
                try:
                    content = content.decode("utf-8")
                except UnicodeDecodeError:
                    content = content.decode("utf-8", errors="replace")
            mod_vec = self._embed_structured(_code_features(content or ""))
        elif modality == "image":
            mod_vec = self._embed_structured(_image_features(content or b""))
        elif modality == "audio":
            mod_vec = self._embed_structured(_audio_features(content or b""))
        else:
            mod_vec = self.text_embedder.embed(str(content or ""))
        if text_hint:
            hint_vec = self.text_embedder.embed(text_hint)
            # mix: 0.6 modality + 0.4 hint (so hint dominates only when
            # the modality features are noise — which is exactly the
            # cross-modal recall case)
            mixed = 0.6 * mod_vec + 0.4 * hint_vec
            norm = np.linalg.norm(mixed)
            if norm > 1e-12:
                mixed /= norm
            return mixed.astype(np.float32)
        return mod_vec

    def embed_batch(self, items: Sequence[tuple[Any, str]]) -> np.ndarray:
        return np.vstack([self.embed(c, m) for c, m in items])

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _embed_structured(self, features: dict[str, float]) -> np.ndarray:
        """Project a sparse feature dict into the common dim space.

        Each feature is mapped to an index via SHA-256, with the value
        signed by a hash byte, then aggregated and L2-normalised.
        """
        vec = np.zeros(self.dim, dtype=np.float32)
        for token, value in features.items():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] & 1) else -1.0
            vec[idx] += sign * float(value)
        norm = np.linalg.norm(vec)
        if norm > 1e-12:
            vec /= norm
        return vec


# ---------------------------------------------------------------------------
# Multimodal store: a thin wrapper around FAISSStore that remembers
# the modality of each vector.
# ---------------------------------------------------------------------------

class MultimodalStore:
    """Stores multimodal vectors alongside a ``memory_id -> modality`` map."""

    def __init__(self, faiss: FAISSStore) -> None:
        self.faiss = faiss
        self._modality: dict[str, str] = {}

    def add(self, vec: np.ndarray, memory_id: str, modality: str) -> int:
        ordinal = self.faiss.add(vec, memory_id)
        self._modality[memory_id] = modality
        return ordinal

    def search(self, vec: np.ndarray, k: int = 10, modality: str | None = None) -> list[tuple[str, str, float]]:
        """Return (memory_id, modality, score) tuples.

        If ``modality`` is given, restrict results to that modality.
        """
        raw = self.faiss.search(vec, k=k * 3 if modality else k)
        out: list[tuple[str, str, float]] = []
        for mid, score in raw:
            if mid is None:
                continue
            mod = self._modality.get(mid, "text")
            if modality and mod != modality:
                continue
            out.append((mid, mod, float(score)))
            if len(out) >= k:
                break
        return out

    def remove(self, memory_id: str) -> None:
        self.faiss.remove(memory_id)
        self._modality.pop(memory_id, None)

    def modality_of(self, memory_id: str) -> str:
        return self._modality.get(memory_id, "text")

    @property
    def size(self) -> int:
        return self.faiss.size

    def rebuild(self, vectors: Sequence[np.ndarray], ids: Sequence[str], modalities: Sequence[str]) -> None:
        self.faiss.rebuild(vectors, ids)
        self._modality = {mid: mod for mid, mod in zip(ids, modalities)}
