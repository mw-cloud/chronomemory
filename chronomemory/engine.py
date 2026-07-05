"""ChronoMemoryEngine: the main user-facing API.

Wires together L0/L1/L2/L3, the three engines, the four-way
hybrid retriever, and the six advanced capability engines.
"""
from __future__ import annotations

import time
from typing import Any, Sequence

from chronomemory.advanced import (
    AdversarialVerifier,
    AffectiveEngine,
    MultimodalEmbedder,
    MultimodalStore,
    NeuroSymbolicEngine,
    PredictiveEngine,
    TransferEngine,
)
from chronomemory.core.config import ChronoMemoryConfig, get_global_config
from chronomemory.core.models import (
    EpisodicMemory,
    MemoryStatus,
    RetrievalHit,
    SearchResult,
    SemanticMemory,
    WorkingMemoryItem,
)
from chronomemory.core.types import now
from chronomemory.embedding import BaseEmbedder, build_embedder
from chronomemory.engines import DecayEngine, DriftEngine, ReplayEngine
from chronomemory.i18n import set_language
from chronomemory.layers import (
    L0WorkingMemory,
    L1EpisodicMemory,
    L2SemanticMemory,
    L3LifetimeMemory,
)
from chronomemory.llm import BaseLLMClient, build_llm_client
from chronomemory.ner import BaseEntityExtractor, build_extractor
from chronomemory.retrieval import HybridRetriever
from chronomemory.storage import FAISSStore, GraphStore, SQLiteStore


class ChronoMemoryEngine:
    """Top-level façade. One engine per data directory."""

    def __init__(self, config: ChronoMemoryConfig | None = None) -> None:
        self.config: ChronoMemoryConfig = config or get_global_config()

        # ---- i18n: sync the global language so all ``t()`` calls
        # downstream (advanced engines, demo, examples) speak the
        # language the user asked for.
        set_language(self.config.language)

        # ---- storage -------------------------------------------------
        self.sqlite = SQLiteStore(self.config.sqlite_path)
        self.faiss = FAISSStore(self.config.faiss_path, dim=self.config.embedding_dim)
        self.graph = GraphStore(self.config.graph_path)

        # ---- ML / NLP ------------------------------------------------
        self.embedder: BaseEmbedder = build_embedder(self.config)
        # if the actual embedder's dim differs from the config, rebuild the index
        if self.embedder.dim != self.config.embedding_dim and self.faiss.size == 0:
            self.config.embedding_dim = self.embedder.dim
            self.faiss = FAISSStore(self.config.faiss_path, dim=self.config.embedding_dim)
        self.extractor: BaseEntityExtractor = build_extractor(
            use_spacy=self.config.use_spacy,
            spacy_model=self.config.spacy_model,
        )
        self.llm: BaseLLMClient = build_llm_client(self.config)

        # ---- engines -------------------------------------------------
        self.replay_engine = ReplayEngine(self.config, self.embedder, self.llm)
        self.decay_engine = DecayEngine(self.config)
        self.drift_engine = DriftEngine(self.config, self.llm)

        # ---- layers --------------------------------------------------
        self.l0 = L0WorkingMemory(self.config)
        self.l1 = L1EpisodicMemory(self.config, self.sqlite, self.faiss, self.embedder, self.extractor)
        self.l2 = L2SemanticMemory(self.config, self.sqlite, self.faiss, self.graph, self.embedder)
        self.l3 = L3LifetimeMemory(self.config, self.sqlite, self.faiss, self.embedder)

        # ---- advanced (4) multimodal ---------------------------------
        self.multimodal_embedder = MultimodalEmbedder(self.embedder, dim=self.config.embedding_dim)
        self.multimodal_store = MultimodalStore(self.faiss)

        # ---- advanced (5) affective ----------------------------------
        self.affective = AffectiveEngine(self.config, self.sqlite)

        # ---- advanced (6) neuro-symbolic -----------------------------
        self.neurosym = NeuroSymbolicEngine(self.config, self.sqlite)

        # ---- advanced (2) predictive ---------------------------------
        self.predictive = PredictiveEngine(
            self.config, self.sqlite, self.embedder,
            l0_add=lambda content, importance=0.5, entities=None: self.l0.add(
                content, importance=importance, entities=entities,
            ),
        )

        # ---- advanced (1) adversarial --------------------------------
        self.adversarial = AdversarialVerifier(self.config, self.sqlite, self.llm)

        # ---- advanced (3) transfer -----------------------------------
        self.transfer = TransferEngine(
            self.config, self.sqlite, self.faiss, self.graph, self.embedder,
            l2=self.l2,
        )

        # ---- retrieval -----------------------------------------------
        self.retriever = HybridRetriever(
            self.config,
            self.sqlite,
            self.faiss,
            self.graph,
            self.embedder,
            self.extractor,
            decay_engine=self.decay_engine,
            affective_engine=self.affective,
            neurosym_engine=self.neurosym,
        )

        self._last_activity = now()

    # ==================================================================
    # Convenience: remember
    # ==================================================================

    def remember(
        self,
        content: str,
        session_id: str = "default",
        emotion: str = "neutral",
        importance: float = 0.5,
        entities: list[str] | None = None,
        metadata: dict | None = None,
        add_to_working: bool = True,
        project_id: str | None = None,
        window_title: str | None = None,
        file_path: str | None = None,
        modality: str = "text",
    ) -> EpisodicMemory:
        """Single-call convenience: write to L1 (+ L0 by default).

        The ``project_id`` / ``window_title`` / ``file_path`` are
        recorded on the episodic record so the predictive engine can
        later learn the user's daily rhythm.  ``modality`` defaults to
        ``text`` but can be ``code`` / ``image`` / ``audio`` for the
        multimodal embedding.
        """
        if add_to_working:
            ents = entities or self.extractor.extract(content)
            self.l0.add(content, importance=importance, entities=ents)
        # update affective state from the content
        self.affective.update_from_text(content)
        # record project context for predictive rhythm learning
        if project_id:
            self.predictive.observe_context(project_id, window_title, file_path)
        return self.l1.add(
            content=content,
            session_id=session_id,
            emotion=emotion,
            importance=importance,
            entities=entities,
            metadata=metadata,
            project_id=project_id,
            window_title=window_title,
            file_path=file_path,
        )

    # ==================================================================
    # Multimodal: remember an image / code / audio memory
    # ==================================================================

    def remember_multimodal(
        self,
        content: bytes | str,
        modality: str,
        concept: str,
        confidence: float = 0.7,
        entities: list[str] | None = None,
        relations: list[dict[str, str]] | None = None,
    ) -> SemanticMemory:
        """Store a non-text memory in L2 and the multimodal FAISS index."""
        # BUG FIX: pass the concept as a textual hint so a
        # natural-language recall can find this image / code / audio
        # even when the raw bytes don't share n-grams with the query.
        vec = self.multimodal_embedder.embed(content, modality=modality, text_hint=concept)
        sem = SemanticMemory(
            concept=concept,
            content=content if isinstance(content, str) else f"<{modality}:{len(content)} bytes>",
            confidence=confidence,
            entities=entities or [],
            relations=relations or [],
            modality=modality,
        )
        # BUG FIX: previously the multimodal_store.add() and l2.add()
        # both wrote to the shared FAISS index, creating 2+ vectors with
        # the same memory_id. Now we use multimodal_store as the
        # single source of truth for the vector, and l2.add() will
        # skip the FAISS write because the memory_id is already there.
        self.multimodal_store.add(vec, sem.memory_id, modality=modality)
        # write to SQLite + graph only (skip l2's internal faiss.add)
        self.sqlite.add_semantic(sem)
        self.graph.add_node(sem.concept, type="concept", memory_id=sem.memory_id)
        for ent in sem.entities:
            self.graph.add_node(ent, type="entity")
            self.graph.add_edge(sem.concept, "mentions", ent, source=sem.memory_id)
        for rel in sem.relations:
            if not isinstance(rel, dict):
                continue
            s = rel.get("subject")
            p = rel.get("predicate")
            o = rel.get("object")
            if s and p and o:
                self.graph.add_edge(s, p, o, source=sem.memory_id)
        self.graph.persist()
        return sem

    # ==================================================================
    # Predictive preloading
    # ==================================================================

    def preload_for_context(
        self,
        project_id: str,
        window_title: str | None = None,
        file_path: str | None = None,
    ) -> list[str]:
        """Observe current context + return the preloaded memory IDs."""
        self.predictive.observe_context(project_id, window_title, file_path)
        return self.predictive.tick()

    def record_preload_hit(self, prediction_id: str | None = None) -> None:
        """Tell the predictive engine that a preload was actually used."""
        self.predictive.record_hit(prediction_id or "")

    def predictive_stats(self) -> dict:
        return self.predictive.stats()

    # ==================================================================
    # Adversarial verification
    # ==================================================================

    def scan_for_conflicts(self, force: bool = False) -> list:
        """Run (or skip) the consistency scan if 24h have passed (unless ``force``)."""
        if not force and not self.adversarial.should_scan():
            return []
        return self.adversarial.scan()

    def list_conflicts(self, status: str | None = None) -> list:
        return self.adversarial.list_pending() if status == "pending" else self.sqlite.list_conflicts(status=status)

    def resolve_conflict(self, conflict_id: str, choice: str):
        return self.adversarial.resolve(conflict_id, choice)

    # ==================================================================
    # Memory transfer
    # ==================================================================

    def export_pack(self, path: str, scope: str = "all", pack_name: str | None = None, description: str = "") -> str:
        return self.transfer.export(path, scope=scope, pack_name=pack_name, description=description)

    def import_pack(self, path: str, merge: bool | None = None) -> dict:
        return self.transfer.import_pack(path, merge=merge)

    def list_packs(self) -> list[dict]:
        return self.transfer.list_packs()

    # ==================================================================
    # Affective
    # ==================================================================

    def update_affective(self, text: str) -> dict:
        state = self.affective.update_from_text(text)
        return state.as_dict()

    def affective_state(self) -> dict:
        return self.affective.state_dict()

    # ==================================================================
    # Neuro-symbolic
    # ==================================================================

    def mine_rules(self) -> list:
        return self.neurosym.mine_rules_from_semantic()

    def list_rules(self, min_confidence: float | None = None) -> list:
        return self.neurosym.list_rules(min_confidence=min_confidence)

    def delete_rule(self, rule_id: str) -> None:
        self.neurosym.delete_rule(rule_id)

    def infer_needs(self, query: str, project_id: str | None = None) -> list[dict]:
        ctx = self.neurosym.build_context(query, project_id=project_id, affective_state=self.affective.state_dict())
        return self.neurosym.infer(ctx)

    # ==================================================================
    # Retrieval
    # ==================================================================

    def recall(
        self,
        query: str,
        k: int | None = None,
        channels: Sequence[str] | None = None,
        apply_decay: bool = True,
        boost_retrieval: bool = True,
    ) -> SearchResult:
        """Hybrid four-channel retrieval with RRF + decay re-weighting."""
        self._last_activity = now()
        result = self.retriever.search(
            query, k=k, channels=channels, apply_decay=apply_decay
        )
        if boost_retrieval:
            self._boost_retrieved(result.hits)
        return result

    def _boost_retrieved(self, hits: list[RetrievalHit]) -> None:
        """Stability-boost L1 hits that were actually surfaced to the user.

        BUG FIX: was an N+1 (1 SQL get + 1 SQL update per hit), paying
        ~20 ms per hit → 200 ms tail at 10 hits in the 10k benchmark.
        Now: 1 batched get + 1 batched update.
        """
        l1_ids = [h.memory_id for h in hits if h.layer == "L1"]
        if not l1_ids:
            return
        mems = self.sqlite.get_episodic_batch(l1_ids)
        if not mems:
            return
        items: list[tuple[str, float]] = []
        for hit in hits:
            mem = mems.get(hit.memory_id)
            if mem is None:
                continue
            mem = self.decay_engine.boost(mem)
            items.append((mem.memory_id, mem.stability))
        if items:
            self.sqlite.update_episodic_retrieval_batch(items)

    # ==================================================================
    # Maintenance: decay, replay, drift, snapshot
    # ==================================================================

    def run_decay(self) -> dict[str, Any]:
        """Evaluate all active L1 memories and archive those below threshold."""
        active = self.l1.all_active()
        report = self.decay_engine.evaluate(active)
        if report.to_archive:
            self.l1.update_status(report.to_archive, MemoryStatus.ARCHIVED.value)
        return {
            "evaluated": report.evaluated,
            "archived": report.to_archive,
            "decayed": report.decayed,
        }

    def run_replay(
        self,
        k_clusters: int | None = None,
        auto_drift_check: bool = True,
    ) -> dict[str, Any]:
        """Run a single consolidation pass.

        Returns a dict with ``clusters``, ``new_concepts``, ``new_semantic_ids``,
        ``consolidated_ids``, and ``drifts`` (if auto_drift_check is True).
        """
        active = self.l1.all_active()
        new_sems, drift_results = self._replay_and_capture(
            active, k_clusters=k_clusters, auto_drift_check=auto_drift_check
        )
        for sem in new_sems:
            self.l2.add(sem)
        if new_sems:
            consolidated_ids = {sid for sem in new_sems for sid in sem.sources}
            if consolidated_ids:
                self.l1.update_status(list(consolidated_ids), MemoryStatus.CONSOLIDATED.value)
        return {
            "clusters": len({sem.concept for sem in new_sems}),
            "new_concepts": len(new_sems),
            "new_semantic_ids": [sem.memory_id for sem in new_sems],
            "consolidated_ids": sorted({sid for sem in new_sems for sid in sem.sources}),
            "drifts": drift_results,
        }

    def _replay_and_capture(
        self,
        episodes: Sequence[EpisodicMemory],
        k_clusters: int | None = None,
        auto_drift_check: bool = True,
    ) -> tuple[list[SemanticMemory], list[dict[str, Any]]]:
        from sklearn.cluster import KMeans

        if len(episodes) < self.config.replay_min_episodes:
            return [], []
        if len(episodes) < self.config.l2_min_cluster_size:
            return [], []

        texts = [ep.content for ep in episodes]
        embeddings = self.embedder.embed_batch(texts)
        k = k_clusters or self.replay_engine._choose_k(len(episodes))
        k = max(1, min(k, len(episodes)))
        km = KMeans(n_clusters=k, n_init=3, random_state=42)
        labels = km.fit_predict(embeddings)

        groups: dict[int, list[int]] = {}
        for idx, label in enumerate(labels):
            groups.setdefault(int(label), []).append(idx)

        new_sems: list[SemanticMemory] = []
        for indices in groups.values():
            cluster_eps = [episodes[i] for i in indices]
            if len(cluster_eps) < self.config.l2_min_cluster_size:
                continue
            patterns = self.llm.extract_patterns([ep.content for ep in cluster_eps])
            for p in patterns:
                sem = self.replay_engine._pattern_to_semantic(p, cluster_eps)
                if sem is None:
                    continue
                new_sems.append(sem)

        drifts: list[dict[str, Any]] = []
        if auto_drift_check:
            for sem in list(new_sems):
                existing = self.l2.latest(sem.concept)
                if existing is None:
                    continue
                drifted = self.drift_engine.maybe_drift(existing, episodes)
                if drifted is not None:
                    self.l2.add(drifted)
                    drifts.append(
                        {
                            "concept": sem.concept,
                            "old_memory_id": existing.memory_id,
                            "new_memory_id": drifted.memory_id,
                            "old_version": existing.version,
                            "new_version": drifted.version,
                        }
                    )
        return new_sems, drifts

    def monthly_snapshot(
        self,
        period_start: float | None = None,
        period_end: float | None = None,
        summary: str = "",
    ) -> str:
        """Archive the current L2 state into an L3 snapshot."""
        period_end = period_end or now()
        period_start = period_start or (period_end - 30 * 86400)
        sems = self.l2.all()
        snap = self.l3.archive_month(period_start, period_end, sems, summary=summary)
        return snap.snapshot_id

    # ==================================================================
    # System prompt composition
    # ==================================================================

    def compose_system_prompt(self, query: str | None = None, k: int = 5) -> str:
        """Build a system-prompt block combining L0 + relevant L1/L2 context."""
        parts: list[str] = []
        l0 = self.l0.to_system_prompt()
        if l0:
            parts.append(l0)
        if query:
            res = self.recall(query, k=k)
            if res.hits:
                ctx_lines = ["# Relevant Long-term Memory"]
                for i, h in enumerate(res.hits, 1):
                    tag = f"[{h.layer} | {h.channel} | rrf={h.rrf_score:.3f} | decay={h.decay_weight:.3f}]"
                    ctx_lines.append(f"{i}. {tag} {h.content}")
                parts.append("\n".join(ctx_lines))
        return "\n\n".join(parts)

    # ==================================================================
    # Lifecycle
    # ==================================================================

    def close(self) -> None:
        self.faiss.persist()
        self.graph.persist()
        self.sqlite.close()

    def __enter__(self) -> "ChronoMemoryEngine":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
