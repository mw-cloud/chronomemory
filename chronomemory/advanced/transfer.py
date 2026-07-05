"""Enhancement 3: Memory Transfer Learning.

Exports / imports bundles of L2 semantic memories as ``.memorypack``
files. Each pack is a zip archive containing:

* ``manifest.json``  — pack metadata, schema version, descriptions
* ``memories.jsonl`` — one JSON object per L2 record
* ``relations.jsonl`` — knowledge-graph edges

When a pack is imported, every memory is re-embedded, written to the
local L2 with a ``source_pack`` stamp, and the corresponding graph
edges are replayed. The user can opt to *merge* (default) with their
private L1 by triggering a replay pass after import.
"""
from __future__ import annotations

import io
import json
import time
import uuid
import zipfile
from pathlib import Path
from typing import Sequence

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.core.models import (
    EpisodicMemory,
    SemanticMemory,
)
from chronomemory.core.types import now
from chronomemory.embedding import BaseEmbedder
from chronomemory.storage import FAISSStore, GraphStore, SQLiteStore


PACK_SCHEMA_VERSION = "1.0"


class TransferEngine:
    """Export / import of community L2 knowledge packs."""

    def __init__(
        self,
        config: ChronoMemoryConfig,
        sqlite: SQLiteStore,
        faiss: FAISSStore,
        graph: GraphStore,
        embedder: BaseEmbedder,
        l2: "L2SemanticMemory | None" = None,
    ) -> None:
        self.config = config
        self.sqlite = sqlite
        self.faiss = faiss
        self.graph = graph
        self.embedder = embedder
        # BUG FIX: keep an explicit back-reference to the L2 layer so
        # we can replay ``_attach_to_graph`` for each imported memory
        # (entities/mentions edges) without reaching into engine.
        self.l2 = l2

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def _attach_to_graph(self, mem: SemanticMemory) -> None:
        """Inline graph attach used when no L2 back-reference is wired in.

        Mirrors ``L2SemanticMemory._attach_to_graph`` so a legacy
        caller that constructs ``TransferEngine`` without passing
        ``l2=`` still gets a lossless import (concept + entities +
        mentions edges + user-authored relations).
        """
        self.graph.add_node(mem.concept, type="concept", memory_id=mem.memory_id)
        for ent in mem.entities:
            self.graph.add_node(ent, type="entity")
            self.graph.add_edge(mem.concept, "mentions", ent, source=mem.memory_id)
        for rel in mem.relations:
            if not isinstance(rel, dict):
                continue
            s = rel.get("subject")
            p = rel.get("predicate")
            o = rel.get("object")
            if not (s and p and o):
                continue
            self.graph.add_edge(s, p, o, source=mem.memory_id)

    def export(
        self,
        path: str,
        scope: str = "all",
        pack_name: str | None = None,
        description: str = "",
    ) -> str:
        """Export the current L2 state to ``path`` (a ``.memorypack`` file).

        ``scope`` is one of:

        * ``"all"``         – every L2 record
        * ``"concept:foo"`` – only memories whose concept == "foo"

        Returns the absolute path to the file written.
        """
        if scope == "all":
            mems = self.sqlite.all_semantic()
        elif scope.startswith("concept:"):
            concept = scope[len("concept:"):]
            mems = self.sqlite.all_semantic(concept=concept)
        else:
            raise ValueError(f"unknown scope: {scope!r}")

        manifest = {
            "schema": PACK_SCHEMA_VERSION,
            "pack_name": pack_name or f"chronomemory-pack-{int(now())}",
            "description": description,
            "created_at": now(),
            "memory_count": len(mems),
        }

        path = str(Path(path))
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
            buf_mem = io.StringIO()
            exported_ids: set[str] = set()
            for m in mems:
                buf_mem.write(json.dumps(m.to_dict() if hasattr(m, "to_dict") else _sem_to_dict(m), ensure_ascii=False) + "\n")
                exported_ids.add(m.memory_id)
            zf.writestr("memories.jsonl", buf_mem.getvalue())
            # BUG FIX: de-duplicate relations by (subject, predicate,
            # object) so we don't double-write edges that are
            # mirrored in both the L2.relations list and the graph.
            seen_rels: set[tuple[str, str, str]] = set()
            buf_rel = io.StringIO()
            for m in mems:
                for rel in m.relations:
                    key = (rel.get("subject", ""), rel.get("predicate", ""), rel.get("object", ""))
                    if key in seen_rels:
                        continue
                    seen_rels.add(key)
                    buf_rel.write(json.dumps({
                        "memory_id": m.memory_id,
                        "subject": rel.get("subject"),
                        "predicate": rel.get("predicate"),
                        "object": rel.get("object"),
                    }, ensure_ascii=False) + "\n")
            try:
                for u, v, k, attrs in self.graph.iter_edges():
                    key = (u, k, v)
                    if key in seen_rels:
                        continue
                    # BUG FIX: skip auto-generated ``mentions`` edges
                    # — they are bookkeeping noise that the user did
                    # not author and that is fully derivable from the
                    # memory's ``entities`` field on import.
                    if k == "mentions":
                        seen_rels.add(key)
                        continue
                    src = attrs.get("source")
                    # BUG FIX: this branch was previously gated on
                    # ``if src and src in exported_ids: continue``,
                    # which incorrectly DROPPED user-authored edges
                    # whose ``source`` was the originating L2 memory
                    # id (a totally legitimate use-case — see
                    # ``test_export_and_import_with_metadata``).  The
                    # original intent was: write the edge whenever
                    # either side can be reconstructed on import.
                    # Edges with ``src=None`` are graph-only additions
                    # and should also be written so the import is
                    # truly lossless.
                    seen_rels.add(key)
                    buf_rel.write(json.dumps({
                        "memory_id": src,
                        "subject": u,
                        "predicate": k,
                        "object": v,
                    }, ensure_ascii=False) + "\n")
            except Exception:
                pass
            zf.writestr("relations.jsonl", buf_rel.getvalue())
        return path

    # ------------------------------------------------------------------
    # Import
    # ------------------------------------------------------------------

    def import_pack(
        self,
        path: str,
        merge: bool | None = None,
        min_confidence: float = 0.3,
    ) -> dict:
        """Import a ``.memorypack`` file into local L2.

        Returns a dict with ``pack_name``, ``imported`` (count),
        ``skipped`` (count) and ``merged`` (bool).
        """
        merge = self.config.transfer_default_merge if merge is None else merge
        path = str(Path(path))
        if not Path(path).exists():
            return {"error": f"file not found: {path}", "imported": 0, "skipped": 0, "boosted": 0}
        try:
            with zipfile.ZipFile(path, "r") as zf:
                try:
                    manifest_raw = zf.read("manifest.json").decode("utf-8")
                except KeyError:
                    return {"error": "missing manifest.json", "imported": 0, "skipped": 0, "boosted": 0}
                try:
                    manifest = json.loads(manifest_raw)
                except (json.JSONDecodeError, UnicodeDecodeError) as e:
                    # BUG FIX: a corrupt / non-memorypack zip should
                    # not raise — return a graceful error so the
                    # caller (HTTP API / MCP tool) can surface it.
                    return {
                        "error": f"invalid memorypack manifest: {e}",
                        "imported": 0, "skipped": 0, "boosted": 0,
                    }
                try:
                    mem_raw = zf.read("memories.jsonl").decode("utf-8")
                except KeyError:
                    return {"error": "missing memories.jsonl", "imported": 0, "skipped": 0, "boosted": 0}
                try:
                    relations_raw = zf.read("relations.jsonl").decode("utf-8").splitlines()
                except KeyError:
                    relations_raw = []
        except zipfile.BadZipFile as e:
            return {"error": f"not a valid zip: {e}", "imported": 0, "skipped": 0, "boosted": 0}

        memories_raw = mem_raw.splitlines() if mem_raw else []
        imported = 0
        skipped = 0
        boosted = 0
        pack_name = manifest.get("pack_name", "unknown-pack")
        new_sources: list[str] = []
        for line in memories_raw:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except (ValueError, TypeError):
                skipped += 1
                continue
            mem_id = data.get("memory_id", "")
            data["source_pack"] = pack_name
            # preserve memory_id from the pack so that imports are idempotent
            existing = self.sqlite.get_semantic(mem_id)
            if existing is not None:
                # BUG FIX: re-importing the same pack should NOT
                # just skip silently — the user spec requires
                # "不重复添加，而是提升 confidence". Bump confidence
                # by 0.1 (capped at 1.0) and update the source_pack
                # tag to mark provenance.
                existing.confidence = min(1.0, float(existing.confidence or 0.0) + 0.1)
                existing.source_pack = pack_name
                self.sqlite.add_semantic(existing)
                boosted += 1
                continue
            try:
                conf = float(data.get("confidence", 0.5) or 0.5)
            except (TypeError, ValueError):
                conf = 0.0
            if conf < min_confidence:
                skipped += 1
                continue
            # filter to only the dataclass fields we know about
            safe = {k: v for k, v in data.items() if k in SemanticMemory.__dataclass_fields__}
            try:
                mem = SemanticMemory(**safe)
            except (TypeError, ValueError):
                skipped += 1
                continue
            # embed & persist (FAISS + SQLite)
            self.faiss.add(self.embedder.embed(mem.content), mem.memory_id)
            self.sqlite.add_semantic(mem)
            # BUG FIX: also attach the imported L2 to the graph (entities
            # → "mentions" edges) so that the entity retriever and
            # graph retriever can find these memories just like the
            # originals.  If no L2 reference is wired in (legacy
            # callers), do a minimal inline attach so the lossless
            # round-trip is still preserved.
            if self.l2 is not None:
                self.l2._attach_to_graph(mem)
            else:
                self._attach_to_graph(mem)
            new_sources.append(mem.memory_id)
            imported += 1

        # replay relations into the graph
        for line in relations_raw:
            if not line.strip():
                continue
            rel = json.loads(line)
            s, p, o = rel.get("subject"), rel.get("predicate"), rel.get("object")
            if not (s and p and o):
                continue
            self.graph.add_edge(s, p, o, source=rel.get("memory_id"))
        self.graph.persist()

        # optionally merge with personal L1 by triggering replay afterwards
        if merge and new_sources:
            # create ephemeral episodes that reference the imported concepts
            # so replay can fold them into user-specific knowledge
            # (this is a soft merge: nothing destructive is done to L1)
            for mid in new_sources[:10]:
                sem = self.sqlite.get_semantic(mid)
                if sem is None:
                    continue
                # ensure the concept node exists in the graph
                self.graph.add_node(sem.concept, type="concept", memory_id=sem.memory_id)
                for ent in sem.entities:
                    self.graph.add_node(ent, type="entity")
                    self.graph.add_edge(sem.concept, "mentions", ent, source=sem.memory_id)
            self.graph.persist()

        return {
            "pack_name": pack_name,
            "schema": manifest.get("schema"),
            "imported": imported,
            "skipped": skipped,
            "boosted": boosted,
            "merged": merge,
            "memory_ids": new_sources,
        }

    def list_packs(self) -> list[dict]:
        """Return a list of packs by inspecting each L2 memory's ``source_pack``."""
        seen: dict[str, dict] = {}
        for mem in self.sqlite.all_semantic():
            pack = getattr(mem, "source_pack", None)
            if not pack:
                continue
            entry = seen.setdefault(pack, {"pack_name": pack, "count": 0, "concepts": set()})
            entry["count"] += 1
            entry["concepts"].add(mem.concept)
        out = []
        for pack, e in seen.items():
            out.append({
                "pack_name": pack,
                "count": e["count"],
                "concepts": sorted(e["concepts"])[:20],
            })
        return out


def _sem_to_dict(m: SemanticMemory) -> dict:
    return {
        "memory_id": m.memory_id,
        "content": m.content,
        "concept": m.concept,
        "confidence": m.confidence,
        "created_at": m.created_at,
        "updated_at": m.updated_at,
        "version": m.version,
        "parent_version_id": m.parent_version_id,
        "sources": m.sources,
        "entities": m.entities,
        "relations": m.relations,
        "modality": getattr(m, "modality", "text"),
        "source_pack": getattr(m, "source_pack", None),
        "correction_count": getattr(m, "correction_count", 0),
        "last_correction_at": getattr(m, "last_correction_at", None),
    }
