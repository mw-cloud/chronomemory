"""Shared pytest fixtures."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.engine import ChronoMemoryEngine


@pytest.fixture()
def tmp_data_dir() -> str:
    d = Path(tempfile.mkdtemp(prefix="chronomemory_test_"))
    yield str(d)
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture()
def config(tmp_data_dir: str) -> ChronoMemoryConfig:
    return ChronoMemoryConfig(
        data_dir=tmp_data_dir,
        embedding_dim=64,        # small for fast tests
        replay_min_episodes=3,
        l2_min_cluster_size=2,
        retrieval_top_k=5,
    )


@pytest.fixture()
def engine(config: ChronoMemoryConfig) -> ChronoMemoryEngine:
    eng = ChronoMemoryEngine(config=config)
    yield eng
    eng.close()
