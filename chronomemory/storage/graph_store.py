"""NetworkX knowledge-graph store.

A thin wrapper that adds persistent load/save.  The canonical edges still
live in SQLite (so they're queryable with SQL), but the *in-memory*
graph kept here powers the graph-traversal retriever.
"""
from __future__ import annotations

import os
import pickle
import threading
from pathlib import Path
from typing import Any, Iterable

import networkx as nx


class GraphStore:
    """A directed multi-graph with weighted edges."""

    def __init__(self, graph_path: str) -> None:
        self.graph_path = graph_path
        Path(graph_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        if os.path.exists(graph_path):
            try:
                with open(graph_path, "rb") as f:
                    self._graph = pickle.load(f)
                if not isinstance(self._graph, nx.MultiDiGraph):
                    self._graph = nx.MultiDiGraph()
            except Exception:
                self._graph = nx.MultiDiGraph()
        else:
            self._graph = nx.MultiDiGraph()

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def add_edge(
        self,
        subject: str,
        predicate: str,
        object_: str,
        source: str | None = None,
        weight: float = 1.0,
    ) -> None:
        with self._lock:
            self._graph.add_edge(
                subject,
                object_,
                key=predicate,
                predicate=predicate,
                source=source,
                weight=float(weight),
            )

    def add_node(self, node: str, **attrs: Any) -> None:
        with self._lock:
            if node not in self._graph:
                self._graph.add_node(node, **attrs)
            else:
                self._graph.nodes[node].update(attrs)

    def edges_from(self, node: str) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "subject": u,
                    "predicate": d.get("predicate", k),
                    "object": v,
                    "source": d.get("source"),
                    "weight": d.get("weight", 1.0),
                }
                for u, v, k, d in self._graph.out_edges(node, keys=True, data=True)
            ]

    def edges_to(self, node: str) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "subject": u,
                    "predicate": d.get("predicate", k),
                    "object": v,
                    "source": d.get("source"),
                    "weight": d.get("weight", 1.0),
                }
                for u, v, k, d in self._graph.in_edges(node, keys=True, data=True)
            ]

    def iter_edges(self) -> Iterable[tuple[str, str, str, dict[str, Any]]]:
        """Yield ``(subject, object, predicate, attrs)`` for every edge.

        BUG FIX: added so the memory-pack exporter can dump the full
        graph (not just the relations embedded in each SemanticMemory).
        """
        with self._lock:
            for u, v, k, d in self._graph.edges(keys=True, data=True):
                yield u, v, k, dict(d)

    def neighbors(self, node: str, depth: int = 1) -> list[str]:
        with self._lock:
            if node not in self._graph:
                return []
            seen = {node}
            frontier = {node}
            for _ in range(depth):
                new: set[str] = set()
                for n in frontier:
                    for _, v, _ in self._graph.out_edges(n, keys=True):
                        if v not in seen:
                            new.add(v)
                            seen.add(v)
                    for u, _, _ in self._graph.in_edges(n, keys=True):
                        if u not in seen:
                            new.add(u)
                            seen.add(u)
                frontier = new
            seen.discard(node)
            return list(seen)

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def persist(self) -> None:
        with self._lock:
            with open(self.graph_path, "wb") as f:
                pickle.dump(self._graph, f, protocol=pickle.HIGHEST_PROTOCOL)

    def load(self) -> None:
        if not os.path.exists(self.graph_path):
            return
        with self._lock:
            with open(self.graph_path, "rb") as f:
                self._graph = pickle.load(f)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def graph(self) -> nx.MultiDiGraph:
        with self._lock:
            return self._graph

    def __len__(self) -> int:
        with self._lock:
            return self._graph.number_of_nodes()
