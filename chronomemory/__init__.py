"""ChronoMemory: A multi-time-scale AI memory engine.

ChronoMemory is an open-source memory engine for AI Agents that mimics
human-like hierarchical, decaying, consolidating, and evolving memory.

Architecture:
    L0 - Working Memory     : 100-500 tokens, current session focus
    L1 - Episodic Memory    : 7-30 days, with time/scene/emotion tags
    L2 - Semantic Memory    : permanent, knowledge graph + concept versions
    L3 - Lifetime Memory    : compressed monthly snapshots, on-demand recall

Core engines:
    - Experience Replay   : K-Means clustering + LLM extraction to L2
    - Memory Decay        : Ebbinghaus curve R(t) = exp(-t / S)
    - Semantic Drift      : versioned concept chains

Retrieval is a four-way hybrid: FAISS semantic vector + SQLite FTS5 BM25 +
entity link + NetworkX graph traversal, fused via Reciprocal Rank Fusion (RRF)
and re-weighted by time decay.
"""

from chronomemory.core.config import ChronoMemoryConfig, set_global_config
from chronomemory.core.models import (
    EpisodicMemory,
    SemanticMemory,
    WorkingMemoryItem,
    LifetimeSnapshot,
    SearchResult,
    RetrievalHit,
)
from chronomemory.engine import ChronoMemoryEngine

__version__ = "0.1.0"
__all__ = [
    "ChronoMemoryEngine",
    "ChronoMemoryConfig",
    "set_global_config",
    "EpisodicMemory",
    "SemanticMemory",
    "WorkingMemoryItem",
    "LifetimeSnapshot",
    "SearchResult",
    "RetrievalHit",
    "__version__",
]
