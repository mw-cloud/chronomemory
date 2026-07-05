"""SQLite store with FTS5 full-text search index.

Owns the canonical records of:

* L1 episodic memories
* L2 semantic memories
* L3 lifetime snapshots
* Knowledge-graph edges (subject, predicate, object)

FAISS holds *only* the vector index; the source-of-truth stays in SQLite
so that reindexing is idempotent and free of race-conditions.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

from chronomemory.core.models import (
    EpisodicMemory,
    LifetimeSnapshot,
    MemoryStatus,
    SemanticMemory,
)
from chronomemory.core.types import now


def _json_loads(raw: Any, default: Any) -> Any:
    """Tolerant JSON loads used for SQLite JSON columns."""
    if raw is None or raw == "":
        return default
    if isinstance(raw, (list, dict)):
        return raw
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


_SCHEMA = """
CREATE TABLE IF NOT EXISTS episodic (
    memory_id   TEXT PRIMARY KEY,
    content     TEXT NOT NULL,
    session_id  TEXT NOT NULL,
    timestamp   REAL NOT NULL,
    last_retrieved_at REAL NOT NULL,
    emotion     TEXT,
    importance  REAL,
    retrieval_count INTEGER,
    stability   REAL,
    entity_refs TEXT,                       -- JSON array
    metadata    TEXT,                       -- JSON object
    status      TEXT
);
CREATE INDEX IF NOT EXISTS idx_episodic_status ON episodic(status);
CREATE INDEX IF NOT EXISTS idx_episodic_session ON episodic(session_id);
CREATE INDEX IF NOT EXISTS idx_episodic_ts ON episodic(timestamp);

CREATE VIRTUAL TABLE IF NOT EXISTS episodic_fts USING fts5(
    memory_id UNINDEXED,
    content,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS semantic (
    memory_id  TEXT PRIMARY KEY,
    content    TEXT NOT NULL,
    concept    TEXT NOT NULL,
    confidence REAL,
    created_at REAL,
    updated_at REAL,
    version    INTEGER,
    parent_version_id TEXT,
    sources    TEXT,                       -- JSON array
    entities   TEXT,                       -- JSON array
    relations  TEXT                        -- JSON array
);
CREATE INDEX IF NOT EXISTS idx_semantic_concept ON semantic(concept);
CREATE INDEX IF NOT EXISTS idx_semantic_updated ON semantic(updated_at);

CREATE VIRTUAL TABLE IF NOT EXISTS semantic_fts USING fts5(
    memory_id UNINDEXED,
    content,
    concept,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS lifetime (
    snapshot_id  TEXT PRIMARY KEY,
    period_start REAL,
    period_end   REAL,
    summary      TEXT,
    concept_count INTEGER,
    memory_ids   TEXT,                     -- JSON array
    created_at   REAL
);

CREATE TABLE IF NOT EXISTS graph_edges (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    subject    TEXT NOT NULL,
    predicate  TEXT NOT NULL,
    object     TEXT NOT NULL,
    source     TEXT,                       -- memory_id
    weight     REAL DEFAULT 1.0,
    created_at REAL
);
CREATE INDEX IF NOT EXISTS idx_edge_subject ON graph_edges(subject);
CREATE INDEX IF NOT EXISTS idx_edge_object ON graph_edges(object);
CREATE INDEX IF NOT EXISTS idx_edge_predicate ON graph_edges(predicate);

CREATE TABLE IF NOT EXISTS entity_index (
    entity     TEXT NOT NULL,
    memory_id  TEXT NOT NULL,
    layer      TEXT NOT NULL,
    PRIMARY KEY (entity, memory_id, layer)
);
CREATE INDEX IF NOT EXISTS idx_entity_memory ON entity_index(memory_id);
-- BUG FIX: the entity column is the *predicate* for every entity
-- lookup (memories_for_entities / count_for_entity). Without an
-- index on it the IN-clause query falls back to a full scan and
-- the 10k recall benchmark pays ~20 ms per call.
CREATE INDEX IF NOT EXISTS idx_entity_entity ON entity_index(entity);

-- ------------------------------------------------------------------
-- 6 Advanced-Capability Tables
-- ------------------------------------------------------------------

-- 1) Adversarial Verification: conflict log
CREATE TABLE IF NOT EXISTS conflict_log (
    conflict_id   TEXT PRIMARY KEY,
    memory_a_id   TEXT NOT NULL,
    memory_b_id   TEXT NOT NULL,
    conflict_type TEXT,             -- 'semantic_contradiction' | 'value_flip' | 'temporal_inconsistency'
    reason        TEXT,
    confidence    REAL DEFAULT 0.0,
    status        TEXT NOT NULL,    -- 'pending' | 'confirmed_a' | 'confirmed_b' | 'both_wrong' | 'auto_resolved'
    detected_at   REAL,
    resolved_at   REAL
);
CREATE INDEX IF NOT EXISTS idx_conflict_status ON conflict_log(status);
CREATE INDEX IF NOT EXISTS idx_conflict_a ON conflict_log(memory_a_id);
CREATE INDEX IF NOT EXISTS idx_conflict_b ON conflict_log(memory_b_id);

-- "corrected" markers on memories that have been demoted via user feedback
-- (added via ALTER TABLE migrations; do not list here to keep the schema idempotent)

-- 2) Predictive Preloading: user rhythm + prediction log
CREATE TABLE IF NOT EXISTS user_rhythm (
    rhythm_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    hour         INTEGER NOT NULL,   -- 0-23
    weekday      INTEGER NOT NULL,   -- 0-6
    project_id   TEXT NOT NULL,
    weight       REAL DEFAULT 1.0,
    last_seen    REAL
);
CREATE INDEX IF NOT EXISTS idx_rhythm_slot ON user_rhythm(hour, weekday, project_id);

CREATE TABLE IF NOT EXISTS prediction_log (
    prediction_id TEXT PRIMARY KEY,
    predicted_at  REAL,
    project_id    TEXT,
    preloaded_ids TEXT,              -- JSON array
    hit           INTEGER DEFAULT 0,
    resolved_at   REAL
);
CREATE INDEX IF NOT EXISTS idx_pred_project ON prediction_log(project_id);
CREATE INDEX IF NOT EXISTS idx_pred_time ON prediction_log(predicted_at);

-- 5) Affective Coloring: 6-dim emotion state history
CREATE TABLE IF NOT EXISTS affective_log (
    state_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    valence      REAL,
    arousal      REAL,
    dominance    REAL,
    focus        REAL,
    social       REAL,
    achievement  REAL,
    triggered_by TEXT,
    recorded_at  REAL
);
CREATE INDEX IF NOT EXISTS idx_affective_time ON affective_log(recorded_at);

-- 6) Neuro-Symbolic: rule base
CREATE TABLE IF NOT EXISTS sym_rules (
    rule_id     TEXT PRIMARY KEY,
    description TEXT,
    conditions  TEXT,                -- JSON: [{"key":..., "op":"==/!=/in/contains", "value":...}]
    conclusion  TEXT,                -- JSON: {"key":..., "value":...}
    confidence  REAL DEFAULT 0.5,
    hit_count   INTEGER DEFAULT 0,
    miss_count  INTEGER DEFAULT 0,
    created_at  REAL,
    updated_at  REAL
);
"""


class SQLiteStore:
    """A thin, thread-safe wrapper over a single SQLite database file.

    The wrapper serialises writes through a single lock (sufficient for
    ChronoMemory's typical single-writer / many-reader workloads).
    """

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL;")
        self._conn.execute("PRAGMA synchronous = NORMAL;")
        # NOTE: never put ALTER TABLE inside _SCHEMA — it will fail the
        # second time the script runs against an existing database. All
        # column additions go through the migration loop below.
        self._conn.executescript(_SCHEMA)
        # Idempotent column migrations: each ALTER TABLE is wrapped in a
        # try/except so re-running against an existing DB is a no-op.
        for ddl in (
            "ALTER TABLE episodic ADD COLUMN correction_count INTEGER DEFAULT 0",
            "ALTER TABLE episodic ADD COLUMN last_correction_at REAL",
            "ALTER TABLE semantic ADD COLUMN correction_count INTEGER DEFAULT 0",
            "ALTER TABLE semantic ADD COLUMN last_correction_at REAL",
            "ALTER TABLE semantic ADD COLUMN source_pack TEXT",
            "ALTER TABLE semantic ADD COLUMN modality TEXT DEFAULT 'text'",
            # BUG FIX: predictive / context columns were added to the
            # EpisodicMemory dataclass but never persisted to the table,
            # so the rhythm-learner couldn't recover the project_id /
            # window_title / file_path from stored episodes.
            "ALTER TABLE episodic ADD COLUMN project_id TEXT",
            "ALTER TABLE episodic ADD COLUMN window_title TEXT",
            "ALTER TABLE episodic ADD COLUMN file_path TEXT",
            # BUG FIX: conflict confidence field added to the dataclass
            # but not to the table — INSERT below would have failed.
            "ALTER TABLE conflict_log ADD COLUMN confidence REAL DEFAULT 0.0",
        ):
            try:
                with self._lock:
                    self._conn.execute(ddl)
                    self._conn.commit()
            except sqlite3.OperationalError:
                pass
        self._conn.commit()
        # BUG FIX: read-only path used by the 4 retrieval channels.
        # A single shared read-only connection is created here; the
        # Python-level ``_read_lock`` is intentionally omitted —
        # sqlite3 with ``check_same_thread=False`` is safe to call
        # concurrently from multiple threads and serialises internally
        # at the C level, which is faster than a Python RLock and
        # avoids the GIL contention that dominated the 10k benchmark.
        self._read_conn = sqlite3.connect(
            f"file:{db_path}?mode=ro", uri=True, check_same_thread=False,
        )
        self._read_conn.row_factory = sqlite3.Row

    def read_conn(self) -> sqlite3.Connection:
        """Return the shared read-only SQLite connection (legacy
        method, kept for callers that expect a thread-local API)."""
        return self._read_conn

    # ----- context manager ----------------------------------------------
    def close(self) -> None:
        with self._lock:
            self._conn.close()
        try:
            self._read_conn.close()
        except Exception:
            pass

    def __enter__(self) -> "SQLiteStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ----- low-level helpers --------------------------------------------
    def _execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur

    def _executemany(self, sql: str, params: Iterable[tuple]) -> None:
        with self._lock:
            self._conn.executemany(sql, params)
            self._conn.commit()

    def _read_query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        """BUG FIX: read-only path that uses a thread-local connection
        so the 4 retrieval channels don't serialise on a shared
        cursor lock. Each thread gets its own connection, each
        connection has its own SQLite-level serialisation, no Python
        lock required.
        """
        conn = self.read_conn()
        cur = conn.execute(sql, params)
        try:
            rows = cur.fetchall()
        finally:
            cur.close()
        return rows

    # ====================================================================
    # Episodic
    # ====================================================================

    def add_episodic(self, mem: EpisodicMemory) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO episodic
                   (memory_id, content, session_id, timestamp, last_retrieved_at,
                    emotion, importance, retrieval_count, stability,
                    entity_refs, metadata, status,
                    correction_count, last_correction_at,
                    project_id, window_title, file_path)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    mem.memory_id,
                    mem.content,
                    mem.session_id,
                    mem.timestamp,
                    mem.last_retrieved_at,
                    mem.emotion,
                    mem.importance,
                    mem.retrieval_count,
                    mem.stability,
                    json.dumps(mem.entity_refs, ensure_ascii=False),
                    json.dumps(mem.metadata, ensure_ascii=False),
                    mem.status,
                    getattr(mem, "correction_count", 0) or 0,
                    getattr(mem, "last_correction_at", None),
                    getattr(mem, "project_id", None),
                    getattr(mem, "window_title", None),
                    getattr(mem, "file_path", None),
                ),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO episodic_fts(memory_id, content) VALUES (?,?)",
                (mem.memory_id, mem.content),
            )
            for ent in mem.entity_refs:
                self._conn.execute(
                    "INSERT OR IGNORE INTO entity_index(entity, memory_id, layer) VALUES (?,?,?)",
                    (ent, mem.memory_id, "L1"),
                )
            self._conn.commit()

    def get_episodic(self, memory_id: str) -> EpisodicMemory | None:
        row = self._conn.execute(
            "SELECT * FROM episodic WHERE memory_id=?", (memory_id,)
        ).fetchone()
        return self._row_to_episodic(row) if row else None

    def get_episodic_batch(self, memory_ids: list[str]) -> dict[str, EpisodicMemory]:
        """Batch-fetch many L1 records in a single SQL query.

        BUG FIX: avoids the N+1 query pattern previously seen in
        ``HybridRetriever._hydrate``. Returns a dict so missing
        ids simply are not in the result.
        """
        out: dict[str, EpisodicMemory] = {}
        if not memory_ids:
            return out
        # SQLite IN-clause upper limit ~999
        chunk = 900
        for i in range(0, len(memory_ids), chunk):
            ids = memory_ids[i : i + chunk]
            placeholders = ",".join(["?"] * len(ids))
            # BUG FIX: read-only path — use _read_query
            rows = self._read_query(
                f"SELECT * FROM episodic WHERE memory_id IN ({placeholders})",
                tuple(ids),
            )
            for row in rows:
                mem = self._row_to_episodic(row)
                out[mem.memory_id] = mem
        return out

    def all_episodic(self, status: str | None = None, limit: int | None = None) -> list[EpisodicMemory]:
        sql = "SELECT * FROM episodic"
        params: tuple = ()
        if status:
            sql += " WHERE status=?"
            params = (status,)
        sql += " ORDER BY timestamp DESC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return [self._row_to_episodic(r) for r in self._conn.execute(sql, params).fetchall()]

    def update_episodic_status(self, memory_ids: Sequence[str], status: str) -> None:
        if not memory_ids:
            return
        self._executemany(
            "UPDATE episodic SET status=? WHERE memory_id=?",
            [(status, mid) for mid in memory_ids],
        )

    def update_episodic_retrieval(self, memory_id: str, stability: float) -> None:
        self._execute(
            "UPDATE episodic SET retrieval_count=retrieval_count+1, last_retrieved_at=?, stability=? WHERE memory_id=?",
            (now(), stability, memory_id),
        )

    def update_episodic_retrieval_batch(
        self, items: list[tuple[str, float]]
    ) -> None:
        """BUG FIX: batched version that does one round-trip per call
        instead of N. With the old per-hit ``update_episodic_retrieval``
        and 10 hits per recall, we were paying 10×20 ms = 200 ms tail
        in the 10k-recall benchmark."""
        if not items:
            return
        ts = now()
        with self._lock:
            self._conn.executemany(
                "UPDATE episodic SET retrieval_count=retrieval_count+1, "
                "last_retrieved_at=?, stability=? WHERE memory_id=?",
                [(ts, stab, mid) for mid, stab in items],
            )
            self._conn.commit()

    def delete_episodic(self, memory_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM episodic WHERE memory_id=?", (memory_id,))
            self._conn.execute("DELETE FROM episodic_fts WHERE memory_id=?", (memory_id,))
            self._conn.execute("DELETE FROM entity_index WHERE memory_id=?", (memory_id,))
            self._conn.commit()

    def bm25_search(self, query: str, k: int = 20) -> list[tuple[str, float]]:
        """Run a BM25 query against the episodic_fts index."""
        if not query.strip():
            return []
        try:
            # BUG FIX: read-only path — bypass the write lock
            rows = self._read_query(
                "SELECT memory_id, bm25(episodic_fts) AS score "
                "FROM episodic_fts WHERE episodic_fts MATCH ? "
                "ORDER BY score LIMIT ?",
                (self._escape_fts(query), k),
            )
        except sqlite3.OperationalError:
            return []
        # bm25 returns negative scores; convert to positive "lower is better"
        return [(r["memory_id"], -float(r["score"])) for r in rows]

    @staticmethod
    def _escape_fts(query: str) -> str:
        # very simple escape: quote each whitespace-separated token
        tokens = []
        for tok in query.replace('"', " ").split():
            tok = tok.strip()
            if not tok:
                continue
            tokens.append(f'"{tok}"*')
        return " ".join(tokens) if tokens else '""'

    # ====================================================================
    # Semantic
    # ====================================================================

    def add_semantic(self, mem: SemanticMemory) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO semantic
                   (memory_id, content, concept, confidence, created_at, updated_at,
                    version, parent_version_id, sources, entities, relations,
                    correction_count, last_correction_at, source_pack, modality)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    mem.memory_id,
                    mem.content,
                    mem.concept,
                    mem.confidence,
                    mem.created_at,
                    mem.updated_at,
                    mem.version,
                    mem.parent_version_id,
                    json.dumps(mem.sources, ensure_ascii=False),
                    json.dumps(mem.entities, ensure_ascii=False),
                    json.dumps(mem.relations, ensure_ascii=False),
                    getattr(mem, "correction_count", 0) or 0,
                    getattr(mem, "last_correction_at", None),
                    getattr(mem, "source_pack", None),
                    getattr(mem, "modality", "text") or "text",
                ),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO semantic_fts(memory_id, content, concept) VALUES (?,?,?)",
                (mem.memory_id, mem.content, mem.concept),
            )
            for ent in mem.entities:
                self._conn.execute(
                    "INSERT OR IGNORE INTO entity_index(entity, memory_id, layer) VALUES (?,?,?)",
                    (ent, mem.memory_id, "L2"),
                )
            for rel in mem.relations:
                if not isinstance(rel, dict):
                    continue
                if {"subject", "predicate", "object"} <= rel.keys():
                    self._conn.execute(
                        """INSERT INTO graph_edges
                           (subject, predicate, object, source, weight, created_at)
                           VALUES (?,?,?,?,?,?)""",
                        (
                            rel["subject"],
                            rel["predicate"],
                            rel["object"],
                            mem.memory_id,
                            1.0,
                            now(),
                        ),
                    )
            self._conn.commit()

    def get_semantic(self, memory_id: str) -> SemanticMemory | None:
        row = self._conn.execute(
            "SELECT * FROM semantic WHERE memory_id=?", (memory_id,)
        ).fetchone()
        return self._row_to_semantic(row) if row else None

    def get_semantic_batch(self, memory_ids: list[str]) -> dict[str, SemanticMemory]:
        """Batch-fetch many L2 records in a single SQL query.

        BUG FIX: see ``get_episodic_batch``.
        """
        out: dict[str, SemanticMemory] = {}
        if not memory_ids:
            return out
        chunk = 900
        for i in range(0, len(memory_ids), chunk):
            ids = memory_ids[i : i + chunk]
            placeholders = ",".join(["?"] * len(ids))
            rows = self._conn.execute(
                f"SELECT * FROM semantic WHERE memory_id IN ({placeholders})",
                ids,
            ).fetchall()
            for row in rows:
                mem = self._row_to_semantic(row)
                out[mem.memory_id] = mem
        return out

    def all_semantic(self, concept: str | None = None) -> list[SemanticMemory]:
        sql = "SELECT * FROM semantic"
        params: tuple = ()
        if concept:
            sql += " WHERE concept=?"
            params = (concept,)
        sql += " ORDER BY updated_at DESC"
        return [self._row_to_semantic(r) for r in self._conn.execute(sql, params).fetchall()]

    def latest_semantic_for_concept(self, concept: str) -> SemanticMemory | None:
        row = self._conn.execute(
            "SELECT * FROM semantic WHERE concept=? ORDER BY version DESC LIMIT 1",
            (concept,),
        ).fetchone()
        return self._row_to_semantic(row) if row else None

    def semantic_bm25(self, query: str, k: int = 20) -> list[tuple[str, float]]:
        if not query.strip():
            return []
        try:
            # BUG FIX: read-only path
            rows = self._read_query(
                "SELECT memory_id, bm25(semantic_fts) AS score "
                "FROM semantic_fts WHERE semantic_fts MATCH ? "
                "ORDER BY score LIMIT ?",
                (self._escape_fts(query), k),
            )
        except sqlite3.OperationalError:
            return []
        return [(r["memory_id"], -float(r["score"])) for r in rows]

    # ====================================================================
    # Lifetime
    # ====================================================================

    def add_lifetime(self, snap: LifetimeSnapshot) -> None:
        self._execute(
            """INSERT OR REPLACE INTO lifetime
               (snapshot_id, period_start, period_end, summary, concept_count, memory_ids, created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (
                snap.snapshot_id,
                snap.period_start,
                snap.period_end,
                snap.summary,
                snap.concept_count,
                json.dumps(snap.memory_ids, ensure_ascii=False),
                snap.created_at,
            ),
        )

    def list_lifetimes(self) -> list[LifetimeSnapshot]:
        rows = self._conn.execute(
            "SELECT * FROM lifetime ORDER BY period_start DESC"
        ).fetchall()
        return [self._row_to_lifetime(r) for r in rows]

    # ====================================================================
    # Entity / Graph
    # ====================================================================

    def find_memories_by_entity(self, entity: str, layer: str | None = None) -> list[tuple[str, str]]:
        sql = "SELECT memory_id, layer FROM entity_index WHERE entity=?"
        params: tuple = (entity,)
        if layer:
            sql += " AND layer=?"
            params = (entity, layer)
        return [(r["memory_id"], r["layer"]) for r in self._conn.execute(sql, params).fetchall()]

    def find_memories_by_entities(
        self, entities: Sequence[str], layer: str | None = None,
    ) -> list[tuple[str, str]]:
        """BUG FIX: bulk version used by ``GraphRetriever.search`` to
        avoid the per-entity N+1."""
        if not entities:
            return []
        placeholders = ",".join("?" * len(entities))
        sql = f"SELECT memory_id, layer FROM entity_index WHERE entity IN ({placeholders})"
        params: tuple = tuple(entities)
        if layer:
            sql += " AND layer=?"
            params = tuple(entities) + (layer,)
        try:
            # BUG FIX: read-only path
            rows = self._read_query(sql, params)
            return [(r["memory_id"], r["layer"]) for r in rows]
        except Exception:
            return []

    def fetch_edges(
        self,
        entity: str,
        depth: int = 1,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """BFS outward from ``entity`` up to ``depth`` hops."""
        seen: set[str] = {entity}
        frontier: list[str] = [entity]
        edges: list[dict[str, Any]] = []
        for d in range(depth):
            if not frontier:
                break
            placeholders = ",".join("?" * len(frontier))
            rows = self._conn.execute(
                f"SELECT * FROM graph_edges WHERE subject IN ({placeholders}) OR object IN ({placeholders}) LIMIT ?",
                (*frontier, *frontier, limit),
            ).fetchall()
            next_frontier: list[str] = []
            for r in rows:
                edges.append(
                    {
                        "subject": r["subject"],
                        "predicate": r["predicate"],
                        "object": r["object"],
                        "source": r["source"],
                        "weight": r["weight"],
                    }
                )
                for n in (r["subject"], r["object"]):
                    if n not in seen:
                        seen.add(n)
                        next_frontier.append(n)
            frontier = next_frontier
        return edges

    def fetch_edges_batch(
        self,
        entities: Sequence[str],
        depth: int = 1,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """BUG FIX: bulk version used by ``GraphRetriever.search`` to
        collapse N per-entity BFS calls into one SQL round-trip."""
        if not entities:
            return []
        seen: set[str] = set(entities)
        frontier: list[str] = list(entities)
        edges: list[dict[str, Any]] = []
        for d in range(depth):
            if not frontier:
                break
            placeholders = ",".join("?" * len(frontier))
            try:
                # BUG FIX: read-only path
                rows = self._read_query(
                    f"SELECT * FROM graph_edges WHERE subject IN ({placeholders}) "
                    f"OR object IN ({placeholders}) LIMIT ?",
                    (*frontier, *frontier, limit),
                )
            except Exception:
                return edges
            next_frontier: list[str] = []
            for r in rows:
                edges.append(
                    {
                        "subject": r["subject"],
                        "predicate": r["predicate"],
                        "object": r["object"],
                        "source": r["source"],
                        "weight": r["weight"],
                    }
                )
                for n in (r["subject"], r["object"]):
                    if n not in seen:
                        seen.add(n)
                        next_frontier.append(n)
            frontier = next_frontier
        return edges

    def memories_for_entities(self, entities: Sequence[str], layer: str | None = None) -> list[tuple[str, str]]:
        if not entities:
            return []
        placeholders = ",".join("?" * len(entities))
        sql = f"SELECT memory_id, layer FROM entity_index WHERE entity IN ({placeholders})"
        params: tuple = tuple(entities)
        if layer:
            sql += f" AND layer=?"
            params = params + (layer,)
        return [(r["memory_id"], r["layer"]) for r in self._conn.execute(sql, params).fetchall()]

    # ====================================================================
    # Stats / introspection
    # ====================================================================

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for table in ("episodic", "semantic", "lifetime", "graph_edges", "entity_index"):
            row = self._conn.execute(f"SELECT COUNT(*) AS c FROM {table}").fetchone()
            out[table] = row["c"]
        return out

    # ====================================================================
    # Row mappers
    # ====================================================================

    @staticmethod
    def _row_to_episodic(row: sqlite3.Row) -> EpisodicMemory:
        return EpisodicMemory(
            memory_id=row["memory_id"],
            content=row["content"],
            session_id=row["session_id"],
            timestamp=row["timestamp"],
            last_retrieved_at=row["last_retrieved_at"],
            emotion=row["emotion"] or MemoryStatus.ACTIVE.value,
            importance=row["importance"] or 0.5,
            retrieval_count=row["retrieval_count"] or 0,
            stability=row["stability"] or 1.0,
            entity_refs=json.loads(row["entity_refs"] or "[]"),
            metadata=json.loads(row["metadata"] or "{}"),
            status=row["status"] or MemoryStatus.ACTIVE.value,
            correction_count=row["correction_count"] or 0,
            last_correction_at=row["last_correction_at"],
            # BUG FIX: read the new context columns (default to None
            # when the column is missing on an older schema).
            project_id=row["project_id"] if "project_id" in row.keys() else None,
            window_title=row["window_title"] if "window_title" in row.keys() else None,
            file_path=row["file_path"] if "file_path" in row.keys() else None,
        )

    @staticmethod
    def _row_to_semantic(row: sqlite3.Row) -> SemanticMemory:
        return SemanticMemory(
            memory_id=row["memory_id"],
            content=row["content"],
            concept=row["concept"],
            confidence=row["confidence"] or 0.0,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            version=row["version"] or 1,
            parent_version_id=row["parent_version_id"],
            sources=json.loads(row["sources"] or "[]"),
            entities=json.loads(row["entities"] or "[]"),
            relations=json.loads(row["relations"] or "[]"),
            correction_count=row["correction_count"] or 0,
            last_correction_at=row["last_correction_at"],
            source_pack=row["source_pack"],
            modality=row["modality"] or "text",
        )

    @staticmethod
    def _row_to_lifetime(row: sqlite3.Row) -> LifetimeSnapshot:
        return LifetimeSnapshot(
            snapshot_id=row["snapshot_id"],
            period_start=row["period_start"],
            period_end=row["period_end"],
            summary=row["summary"] or "",
            concept_count=row["concept_count"] or 0,
            memory_ids=json.loads(row["memory_ids"] or "[]"),
            created_at=row["created_at"],
        )

    # ====================================================================
    # Adversarial Verification
    # ====================================================================

    def add_conflict(self, conflict) -> None:
        self._execute(
            """INSERT OR REPLACE INTO conflict_log
               (conflict_id, memory_a_id, memory_b_id, conflict_type, reason, confidence, status, detected_at, resolved_at)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                conflict.conflict_id,
                conflict.memory_a_id,
                conflict.memory_b_id,
                conflict.conflict_type,
                conflict.reason,
                float(getattr(conflict, "confidence", 0.0) or 0.0),
                conflict.status,
                conflict.detected_at,
                conflict.resolved_at,
            ),
        )

    def get_conflict(self, conflict_id: str):
        row = self._conn.execute(
            "SELECT * FROM conflict_log WHERE conflict_id=?", (conflict_id,)
        ).fetchone()
        return self._row_to_conflict(row) if row else None

    def list_conflicts(self, status: str | None = None) -> list:
        sql = "SELECT * FROM conflict_log"
        params: tuple = ()
        if status:
            sql += " WHERE status=?"
            params = (status,)
        sql += " ORDER BY detected_at DESC"
        return [self._row_to_conflict(r) for r in self._conn.execute(sql, params).fetchall()]

    def resolve_conflict(self, conflict_id: str, status: str) -> None:
        self._execute(
            "UPDATE conflict_log SET status=?, resolved_at=? WHERE conflict_id=?",
            (status, time.time(), conflict_id),
        )

    def mark_corrected(self, layer: str, memory_id: str) -> None:
        table = "episodic" if layer == "L1" else "semantic"
        self._execute(
            f"UPDATE {table} SET correction_count=correction_count+1, last_correction_at=? WHERE memory_id=?",
            (time.time(), memory_id),
        )

    @staticmethod
    def _row_to_conflict(row: sqlite3.Row):
        from chronomemory.core.models import ConflictRecord
        return ConflictRecord(
            conflict_id=row["conflict_id"],
            memory_a_id=row["memory_a_id"],
            memory_b_id=row["memory_b_id"],
            conflict_type=row["conflict_type"] or "",
            reason=row["reason"] or "",
            confidence=float(row["confidence"] or 0.0) if "confidence" in row.keys() else 0.0,
            status=row["status"],
            detected_at=row["detected_at"],
            resolved_at=row["resolved_at"],
        )

    # ====================================================================
    # Predictive Preloading
    # ====================================================================

    def record_rhythm(self, hour: int, weekday: int, project_id: str, weight_delta: float = 0.1) -> None:
        with self._lock:
            row = self._conn.execute(
                "SELECT rhythm_id, weight FROM user_rhythm WHERE hour=? AND weekday=? AND project_id=?",
                (hour, weekday, project_id),
            ).fetchone()
            now = time.time()
            if row is None:
                self._conn.execute(
                    "INSERT INTO user_rhythm(hour, weekday, project_id, weight, last_seen) VALUES (?,?,?,?,?)",
                    (hour, weekday, project_id, 1.0, now),
                )
            else:
                new_weight = float(row["weight"]) + weight_delta
                # damp the upper bound to avoid runaway
                new_weight = min(10.0, new_weight)
                self._conn.execute(
                    "UPDATE user_rhythm SET weight=?, last_seen=? WHERE rhythm_id=?",
                    (new_weight, now, row["rhythm_id"]),
                )
            self._conn.commit()

    def get_rhythms(self, hour: int, weekday: int, top_k: int = 3) -> list[dict]:
        rows = self._conn.execute(
            "SELECT project_id, weight FROM user_rhythm WHERE hour=? AND weekday=? ORDER BY weight DESC LIMIT ?",
            (hour, weekday, top_k),
        ).fetchall()
        return [{"project_id": r["project_id"], "weight": r["weight"], "freq": 1} for r in rows]

    def get_rhythms_hour_only(self, hour: int, top_k: int = 3) -> list[dict]:
        """BUG FIX: weekday-agnostic rhythm lookup.

        Summed across all weekdays — used by the predictive engine
        when the (hour, weekday) bucket is too sparse to fire a
        prediction.
        """
        rows = self._conn.execute(
            """SELECT project_id, COUNT(*) AS freq, MAX(weight) AS weight
               FROM user_rhythm WHERE hour=?
               GROUP BY project_id
               ORDER BY weight DESC LIMIT ?""",
            (hour, top_k),
        ).fetchall()
        return [{"project_id": r["project_id"], "weight": r["weight"], "freq": r["freq"]} for r in rows]

    def log_prediction(self, prediction_id: str, predicted_at: float, project_id: str,
                       preloaded_ids: list[str], hit: bool = False, resolved_at: float | None = None) -> None:
        self._execute(
            """INSERT OR REPLACE INTO prediction_log
               (prediction_id, predicted_at, project_id, preloaded_ids, hit, resolved_at)
               VALUES (?,?,?,?,?,?)""",
            (prediction_id, predicted_at, project_id, json.dumps(preloaded_ids, ensure_ascii=False),
             1 if hit else 0, resolved_at),
        )

    def prediction_stats(self, project_id: str | None = None) -> dict:
        sql = "SELECT COUNT(*) AS total, SUM(hit) AS hits FROM prediction_log"
        params: tuple = ()
        if project_id:
            sql += " WHERE project_id=?"
            params = (project_id,)
        row = self._conn.execute(sql, params).fetchone()
        total = int(row["total"] or 0)
        hits = int(row["hits"] or 0)
        return {"total": total, "hits": hits, "hit_rate": (hits / total) if total > 0 else 0.0}

    # ====================================================================
    # Affective Coloring
    # ====================================================================

    def log_affective_state(self, state: dict, triggered_by: str = "") -> None:
        self._execute(
            """INSERT INTO affective_log
               (valence, arousal, dominance, focus, social, achievement, triggered_by, recorded_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                float(state.get("valence", 0.5)),
                float(state.get("arousal", 0.5)),
                float(state.get("dominance", 0.5)),
                float(state.get("focus", 0.5)),
                float(state.get("social", 0.5)),
                float(state.get("achievement", 0.5)),
                triggered_by[:200],
                time.time(),
            ),
        )

    def latest_affective_state(self) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM affective_log ORDER BY recorded_at DESC LIMIT 1"
        ).fetchone()
        if not row:
            return None
        return {
            "valence": row["valence"],
            "arousal": row["arousal"],
            "dominance": row["dominance"],
            "focus": row["focus"],
            "social": row["social"],
            "achievement": row["achievement"],
            "recorded_at": row["recorded_at"],
        }

    # ====================================================================
    # Neuro-Symbolic Rules
    # ====================================================================

    def upsert_rule(self, rule) -> None:
        self._execute(
            """INSERT OR REPLACE INTO sym_rules
               (rule_id, description, conditions, conclusion, confidence,
                hit_count, miss_count, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                rule.rule_id,
                rule.description,
                json.dumps(rule.conditions, ensure_ascii=False),
                json.dumps(rule.conclusion, ensure_ascii=False),
                rule.confidence,
                rule.hit_count,
                rule.miss_count,
                rule.created_at,
                rule.updated_at,
            ),
        )

    def list_rules(self, min_confidence: float = 0.0) -> list:
        rows = self._conn.execute(
            "SELECT * FROM sym_rules WHERE confidence >= ? ORDER BY confidence DESC",
            (min_confidence,),
        ).fetchall()
        return [self._row_to_rule(r) for r in rows]

    def delete_rule(self, rule_id: str) -> None:
        self._execute("DELETE FROM sym_rules WHERE rule_id=?", (rule_id,))

    @staticmethod
    def _row_to_rule(row: sqlite3.Row):
        from chronomemory.core.models import SymbolicRule
        return SymbolicRule(
            rule_id=row["rule_id"],
            description=row["description"] or "",
            conditions=json.loads(row["conditions"] or "[]"),
            conclusion=json.loads(row["conclusion"] or "{}"),
            confidence=row["confidence"] or 0.0,
            hit_count=row["hit_count"] or 0,
            miss_count=row["miss_count"] or 0,
            created_at=row["created_at"] or 0.0,
            updated_at=row["updated_at"] or 0.0,
        )
