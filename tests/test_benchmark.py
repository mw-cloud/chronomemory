"""性能基准 — 找瓶颈,验证优化效果。"""
from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path

import pytest

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.core.models import EpisodicMemory, SemanticMemory
from chronomemory.engine import ChronoMemoryEngine


def _new_engine(path, dim=64):
    cfg = ChronoMemoryConfig(data_dir=str(path), embedding_dim=dim)
    return ChronoMemoryEngine(config=cfg)


class TestBenchmark:
    """性能基准 — 不设硬阈值,只输出数据。"""

    def test_baseline(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            # 1) 单次 remember 延迟
            t0 = time.perf_counter()
            for _ in range(100):
                eng.remember("hello world benchmark test", importance=0.5)
            t_single = (time.perf_counter() - t0) / 100 * 1000
            print(f"\n[BENCH] 单次 remember 延迟: {t_single:.2f} ms")

            # 2) 单次 recall 延迟
            t0 = time.perf_counter()
            for _ in range(50):
                eng.recall("hello", k=5)
            t_recall = (time.perf_counter() - t0) / 50 * 1000
            print(f"[BENCH] 单次 recall(k=5) 延迟: {t_recall:.2f} ms")

            # 3) recall(k=20) 延迟
            t0 = time.perf_counter()
            for _ in range(50):
                eng.recall("hello", k=20)
            t_recall20 = (time.perf_counter() - t0) / 50 * 1000
            print(f"[BENCH] 单次 recall(k=20) 延迟: {t_recall20:.2f} ms")

            # 4) L2 add 延迟
            t0 = time.perf_counter()
            for i in range(100):
                eng.l2.add(SemanticMemory(concept=f"c{i}", content=f"content {i}",
                                          confidence=0.5))
            t_l2 = (time.perf_counter() - t0) / 100 * 1000
            print(f"[BENCH] L2 add 延迟: {t_l2:.2f} ms")
        finally:
            eng.close()

    def test_throughput_1000(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            # 1k 写入
            t0 = time.perf_counter()
            for i in range(1000):
                eng.remember(f"事件 {i} 内容", importance=0.5)
            t_write = time.perf_counter() - t0
            print(f"\n[BENCH] 1000 L1 写入: {t_write:.2f}s ({1000 / t_write:.0f} ops/s)")

            # 1k 检索
            t0 = time.perf_counter()
            for _ in range(1000):
                eng.recall("事件", k=5)
            t_search = time.perf_counter() - t0
            print(f"[BENCH] 1000 recall 检索: {t_search:.2f}s ({1000 / t_search:.0f} ops/s)")
        finally:
            eng.close()

    def test_throughput_5000(self, tmp_path):
        eng = _new_engine(tmp_path)
        try:
            # 5k 写入(规模压力)
            t0 = time.perf_counter()
            for i in range(5000):
                eng.remember(f"事件 {i} 内容", importance=0.5)
            t_write = time.perf_counter() - t0
            print(f"\n[BENCH] 5000 L1 写入: {t_write:.2f}s ({5000 / t_write:.0f} ops/s)")

            # 检索性能(随规模)
            t0 = time.perf_counter()
            for _ in range(100):
                eng.recall("事件", k=5)
            t_search = time.perf_counter() - t0
            print(f"[BENCH] 5000条库下 100 recall: {t_search:.2f}s ({100 / t_search:.0f} ops/s)")

            # 5k 时的内存占用
            import os
            import psutil
            process = psutil.Process(os.getpid())
            rss_mb = process.memory_info().rss / 1024 / 1024
            print(f"[BENCH] RSS: {rss_mb:.1f} MB")
        finally:
            eng.close()

    def test_5000_l2_with_graph_optimised(self, tmp_path):
        """BUG FIX: use l2.add_batch() to avoid N² graph persistence."""
        eng = _new_engine(tmp_path)
        try:
            t0 = time.perf_counter()
            batch = [SemanticMemory(
                concept=f"c{i}", content=f"内容 {i}",
                confidence=0.5, entities=[f"e{i}"],
            ) for i in range(5000)]
            eng.l2.add_batch(batch)  # ONE persist at the end
            t = time.perf_counter() - t0
            print(f"\n[BENCH] 5000 L2 (add_batch) 一次性持久化: {t:.2f}s")
            # 优化前 44.33s,优化后目标 < 10s
            assert t < 10, f"add_batch too slow: {t:.2f}s (was 44.33s before fix)"
        finally:
            eng.close()
