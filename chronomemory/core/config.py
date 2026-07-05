"""Core configuration module for ChronoMemory."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ChronoMemoryConfig:
    """Global configuration for ChronoMemory.

    All paths are resolved relative to ``data_dir`` unless absolute.
    """

    data_dir: str = "./chronomemory_data"
    sqlite_path: str = ""  # auto-resolved
    faiss_path: str = ""   # auto-resolved
    graph_path: str = ""   # auto-resolved

    # L0 working memory
    l0_max_tokens: int = 500

    # L1 episodic memory
    l1_retention_days: int = 30   # older than this gets archived
    l1_decay_after_days: int = 7  # start decay after this many days
    l1_initial_stability: float = 1.0
    l1_stability_boost_on_retrieval: float = 1.5

    # L2 semantic memory
    l2_min_cluster_size: int = 5
    l2_min_clusters_for_replay: int = 2

    # L3 lifetime memory
    l3_archive_interval_days: int = 30

    # Decay / recall probability
    decay_archive_threshold: float = 0.1
    recall_archive_threshold: float = 0.1

    # Replay
    replay_idle_trigger_seconds: int = 600
    replay_min_episodes: int = 10

    # Retrieval
    retrieval_top_k: int = 10
    rrf_k: int = 60  # RRF constant k (standard = 60)

    # Embedding
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_dim: int = 384
    embedding_device: str = "cpu"

    # NER
    use_spacy: bool = False
    spacy_model: str = "zh_core_web_sm"

    # LLM (for replay and drift detection)
    llm_provider: str = "openai"   # openai | azure | ollama | custom
    llm_api_key: str = ""
    llm_base_url: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.2
    llm_max_tokens: int = 1024

    # Async / parallelism
    n_workers: int = 4

    # Misc
    extra: dict[str, Any] = field(default_factory=dict)

    # ---- Enhancement flags -------------------------------------------
    # 1) Adversarial Verification
    adversarial_scan_interval_seconds: int = 24 * 3600
    adversarial_sample_size: int = 100
    adversarial_auto_resolve_min_confidence: float = 0.9
    # 2) Predictive Preloading
    predictive_enabled: bool = True
    predictive_lead_seconds: int = 30
    predictive_min_weight: float = 0.3
    predictive_min_hit_rate: float = 0.6
    # 3) Memory Transfer Learning
    transfer_default_merge: bool = True
    # 4) Multimodal
    multimodal_code_dim_extra: int = 32
    # 5) Affective Coloring
    affective_ema_alpha: float = 0.3
    # 6) Neuro-Symbolic
    neurosym_min_rule_confidence: float = 0.4
    neurosym_max_rules: int = 500
    neurosym_auto_mine: bool = True

    # Misc
    extra: dict[str, Any] = field(default_factory=dict)

    # ---- i18n -----------------------------------------------------------
    #: User-facing language: ``"en"`` (default) or ``"zh"``.
    language: str = "en"

    def __post_init__(self) -> None:
        if not self.sqlite_path:
            self.sqlite_path = str(Path(self.data_dir) / "chronomemory.db")
        if not self.faiss_path:
            self.faiss_path = str(Path(self.data_dir) / "faiss.index")
        if not self.graph_path:
            self.graph_path = str(Path(self.data_dir) / "graph.gpickle")
        Path(self.data_dir).mkdir(parents=True, exist_ok=True)
        # Validate language
        if self.language not in ("en", "zh"):
            self.language = "en"
_GLOBAL_CONFIG: ChronoMemoryConfig | None = None


def get_global_config() -> ChronoMemoryConfig:
    """Return the process-wide default configuration."""
    global _GLOBAL_CONFIG
    if _GLOBAL_CONFIG is None:
        data_dir = os.environ.get("CHRONOMEMORY_DATA_DIR", "./chronomemory_data")
        _GLOBAL_CONFIG = ChronoMemoryConfig(data_dir=data_dir)
    return _GLOBAL_CONFIG


def set_global_config(cfg: ChronoMemoryConfig) -> None:
    """Override the process-wide default configuration."""
    global _GLOBAL_CONFIG
    _GLOBAL_CONFIG = cfg
