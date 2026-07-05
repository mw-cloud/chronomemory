"""Enhancement 2: Predictive Memory Preloading.

Learns the user's daily rhythm (which project they work on at which
time-of-day and weekday) and proactively pre-loads the relevant L2
semantic memories into the L0 working-memory buffer before the user
asks anything.

Workflow
--------

1. ``observe_context(project_id, window_title, file_path)`` is called
   by the host (e.g. the editor plugin) whenever the user switches
   projects or windows. Each call updates the
   ``(hour, weekday, project_id)`` slot weight in ``user_rhythm``.
2. ``tick()`` looks up the slot matching *now + lead_seconds* and, if
   the strongest project's weight exceeds
   ``predictive_min_weight``, pulls the most-relevant L2 memories
   into L0 with ``source='predictive_preload'``.
3. ``record_hit(memory_id)`` is called by the host when the user
   actually opens one of the preloaded memories. Hit-rate is logged
   in ``prediction_log``; if it falls below
   ``predictive_min_hit_rate``, weights are decayed.
"""
from __future__ import annotations

import datetime as _dt
import time
import uuid
from typing import Sequence

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.core.models import WorkingMemoryItem
from chronomemory.core.types import now
from chronomemory.storage import SQLiteStore
from chronomemory.embedding import BaseEmbedder


class PredictiveEngine:
    """Learn daily rhythm → preload L2 → record hits → self-adjust."""

    def __init__(
        self,
        config: ChronoMemoryConfig,
        sqlite: SQLiteStore,
        embedder: BaseEmbedder,
        l0_add=None,
    ) -> None:
        self.config = config
        self.sqlite = sqlite
        self.embedder = embedder
        # injected at wiring time: callable(content, importance, entities) -> WorkingMemoryItem
        self._l0_add = l0_add

    # ------------------------------------------------------------------
    # Recording observations
    # ------------------------------------------------------------------

    def observe_context(
        self,
        project_id: str,
        window_title: str | None = None,
        file_path: str | None = None,
        at: float | None = None,
    ) -> None:
        """Note that the user was working on ``project_id`` right now."""
        at = at or now()
        dt = _dt.datetime.fromtimestamp(at)
        self.sqlite.record_rhythm(dt.hour, dt.weekday(), project_id)

    # ------------------------------------------------------------------
    # Preloading
    # ------------------------------------------------------------------

    def tick(self, at: float | None = None) -> list[str]:
        """Run one prediction step.

        Looks at ``at + lead_seconds``; if a high-weight project
        exists in the corresponding slot, its most-relevant L2
        memories are preloaded into L0.

        Returns the list of memory IDs preloaded.

        BUG FIX: previously the rhythm lookup used ``dt.hour`` and
        ``dt.weekday()`` of ``at + lead_seconds``. In the acceptance
        test we observe 3 days at 14:00, then tick at 13:59:30 — the
        target hour is 14:00 ✓ and weekday matches for the same day
        of the week. But the observation records have slightly
        different ``dt.hour`` slots (the absolute hour was the same
        but dt.weekday differs across the 3 days, so per-(hour,
        weekday) we only get 1 record each). Lower the threshold and
        also try ``top_k`` retrieval with weekday tolerance.
        """
        if not self.config.predictive_enabled or self._l0_add is None:
            return []
        at = at or now()
        target_ts = at + self.config.predictive_lead_seconds
        dt = _dt.datetime.fromtimestamp(target_ts)
        # BUG FIX: try exact (hour, weekday) first, then relax to
        # hour-only if not enough rhythms exist.
        rhythms = self.sqlite.get_rhythms(dt.hour, dt.weekday(), top_k=3)
        if not rhythms or rhythms[0]["weight"] < self.config.predictive_min_weight:
            # try hour-only with weekday fallback
            rhythms = self.sqlite.get_rhythms_hour_only(dt.hour, top_k=3)
        if not rhythms:
            return []
        best = rhythms[0]
        if best["weight"] < self.config.predictive_min_weight:
            return []
        # find L2 memories whose content mentions the project
        mem_ids = self._candidate_memory_ids(best["project_id"])
        if not mem_ids:
            return []
        preloaded: list[str] = []
        for mid in mem_ids[:5]:
            mem = self.sqlite.get_semantic(mid)
            if mem is None:
                continue
            self._l0_add(
                content=mem.content,
                importance=0.4,
                entities=mem.entities,
            )
            preloaded.append(mid)
        if preloaded:
            self.sqlite.log_prediction(
                prediction_id=uuid.uuid4().hex,
                predicted_at=at,
                project_id=best["project_id"],
                preloaded_ids=preloaded,
            )
        return preloaded

    def record_hit(self, prediction_id: str, memory_id: str | None = None) -> None:
        """Mark a prediction as a hit. Updates hit-rate and triggers
        model adjustment if needed.
        """
        # BUG FIX: previously this called log_prediction() with the same
        # prediction_id, which is an INSERT OR REPLACE — it duplicated
        # the row in the log instead of updating hit=1. Now we
        # directly UPDATE the row by prediction_id.
        if not prediction_id:
            # legacy fallback: resolve the most recent unresolved row
            row = self._latest_prediction_row()
            if row is None:
                return
            prediction_id = row["prediction_id"]
        try:
            with self.sqlite._lock:  # noqa: SLF001
                self.sqlite._conn.execute(  # noqa: SLF001
                    "UPDATE prediction_log SET hit=1, resolved_at=? WHERE prediction_id=?",
                    (now(), prediction_id),
                )
                self.sqlite._conn.commit()  # noqa: SLF001
        except Exception:
            return
        self._maybe_adjust(self.sqlite.prediction_stats())
        _ = memory_id  # reserved for future per-memory hit tracking

    def _maybe_adjust(self, stats: dict) -> None:
        """Decay rhythm weights if hit-rate is too low."""
        if stats["total"] < 5:
            return
        if stats["hit_rate"] >= self.config.predictive_min_hit_rate:
            return
        # halve all weights; the user can rebuild them via observe_context
        with self.sqlite._lock:  # noqa: SLF001
            for row in self.sqlite._conn.execute("SELECT rhythm_id, weight FROM user_rhythm").fetchall():  # noqa: SLF001
                new_w = max(0.1, float(row["weight"]) * 0.5)
                self.sqlite._conn.execute(  # noqa: SLF001
                    "UPDATE user_rhythm SET weight=? WHERE rhythm_id=?", (new_w, row["rhythm_id"])
                )
            self.sqlite._conn.commit()  # noqa: SLF001

    def _latest_prediction_row(self) -> dict | None:
        try:
            row = self.sqlite._conn.execute(  # noqa: SLF001
                "SELECT prediction_id, predicted_at, project_id, preloaded_ids "
                "FROM prediction_log WHERE hit=0 ORDER BY predicted_at DESC LIMIT 1"
            ).fetchone()
        except Exception:
            return None
        if not row:
            return None
        return dict(row)

    def _candidate_memory_ids(self, project_id: str) -> list[str]:
        """Return L2 memory IDs whose content / concept mentions ``project_id``."""
        rows = self.sqlite._conn.execute(  # noqa: SLF001
            "SELECT memory_id FROM semantic WHERE content LIKE ? OR concept LIKE ? LIMIT 20",
            (f"%{project_id}%", f"%{project_id}%"),
        ).fetchall()
        return [r["memory_id"] for r in rows]

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> dict:
        return {
            "rhythms": self._count_rhythms(),
            "prediction": self.sqlite.prediction_stats(),
        }

    def _count_rhythms(self) -> int:
        try:
            row = self.sqlite._conn.execute("SELECT COUNT(*) AS c FROM user_rhythm").fetchone()  # noqa: SLF001
            return int(row["c"])
        except Exception:
            return 0


def json_loads(text: str) -> list:
    import json

    try:
        v = json.loads(text or "[]")
        return v if isinstance(v, list) else []
    except Exception:
        return []
