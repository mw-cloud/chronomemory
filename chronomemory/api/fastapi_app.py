"""FastAPI REST API for ChronoMemory.

Run with:
    uvicorn chronomemory.api.fastapi_app:app --reload
"""
from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.engine import ChronoMemoryEngine


# ---- Pydantic models ------------------------------------------------------

class ConfigIn(BaseModel):
    data_dir: str = "./chronomemory_data"
    embedding_model: str | None = None
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None


class RememberIn(BaseModel):
    content: str
    session_id: str = "default"
    emotion: str = "neutral"
    importance: float = 0.5
    entities: list[str] | None = None
    metadata: dict[str, Any] | None = None


class RecallIn(BaseModel):
    query: str
    k: int = 5
    channels: list[str] | None = None
    apply_decay: bool = True


class WorkingMemoryIn(BaseModel):
    content: str
    importance: float = 0.5
    entities: list[str] | None = None


class ReplayIn(BaseModel):
    k_clusters: int | None = None
    auto_drift_check: bool = True


class SemanticIn(BaseModel):
    concept: str
    content: str
    confidence: float = 0.8
    entities: list[str] = Field(default_factory=list)
    relations: list[dict[str, str]] = Field(default_factory=list)


# ---- Enhancement-related payloads -----------------------------------------

class MultimodalRememberIn(BaseModel):
    modality: str  # 'code' | 'image' | 'audio' | 'text'
    content: str | None = None      # for code/text
    image_b64: str | None = None    # for image (base64)
    audio_b64: str | None = None    # for audio (base64)
    concept: str
    confidence: float = 0.7
    entities: list[str] = Field(default_factory=list)
    relations: list[dict[str, str]] = Field(default_factory=list)


class PreloadIn(BaseModel):
    project_id: str
    window_title: str | None = None
    file_path: str | None = None


class ConflictResolveIn(BaseModel):
    choice: str  # 'confirm_a' | 'confirm_b' | 'both_wrong'


class PackExportIn(BaseModel):
    path: str
    scope: str = "all"
    pack_name: str | None = None
    description: str = ""


class PackImportIn(BaseModel):
    path: str
    merge: bool | None = None


class AffectiveIn(BaseModel):
    text: str


class RuleMineIn(BaseModel):
    # reserved for future filters
    pass


class InferIn(BaseModel):
    query: str
    project_id: str | None = None


class ConflictOut(BaseModel):
    conflict_id: str
    memory_a_id: str
    memory_b_id: str
    conflict_type: str
    reason: str
    status: str
    detected_at: float | None = None
    resolved_at: float | None = None


class RuleOut(BaseModel):
    rule_id: str
    description: str
    conditions: list[dict[str, Any]] = Field(default_factory=list)
    conclusion: dict[str, Any] = Field(default_factory=dict)
    confidence: float
    hit_count: int
    miss_count: int


class HitOut(BaseModel):
    memory_id: str
    layer: str
    content: str
    score: float
    channel: str
    rrf_score: float
    decay_weight: float
    final_score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResultOut(BaseModel):
    query: str
    hits: list[HitOut]
    took_ms: float
    channels_used: list[str]


# ---- App factory -----------------------------------------------------------

def create_app(config: ChronoMemoryConfig | None = None) -> FastAPI:
    app = FastAPI(
        title="ChronoMemory API",
        version="0.1.0",
        description="Multi-time-scale AI memory engine",
    )
    engine = ChronoMemoryEngine(config=config)

    @app.get("/")
    def root() -> dict[str, Any]:
        return {
            "name": "ChronoMemory",
            "version": "0.1.0",
            "status": "ok",
            "stats": engine.sqlite.stats(),
        }

    @app.get("/stats")
    def stats() -> dict[str, Any]:
        return {
            "sqlite": engine.sqlite.stats(),
            "faiss_size": engine.faiss.size,
            "graph_nodes": len(engine.graph),
            "l0_items": len(engine.l0),
            "l1_active": engine.l1.count_active(),
            "l2_total": engine.l2.count(),
            "l3_snapshots": len(engine.l3.list_snapshots()),
        }

    @app.post("/remember")
    def remember(payload: RememberIn) -> dict[str, Any]:
        mem = engine.remember(
            content=payload.content,
            session_id=payload.session_id,
            emotion=payload.emotion,
            importance=payload.importance,
            entities=payload.entities,
            metadata=payload.metadata,
        )
        return {"memory_id": mem.memory_id, "status": "stored"}

    @app.post("/recall", response_model=SearchResultOut)
    def recall(payload: RecallIn) -> SearchResultOut:
        result = engine.recall(
            query=payload.query,
            k=payload.k,
            channels=payload.channels,
            apply_decay=payload.apply_decay,
        )
        return SearchResultOut(
            query=result.query,
            hits=[
                HitOut(
                    memory_id=h.memory_id,
                    layer=h.layer,
                    content=h.content,
                    score=h.score,
                    channel=h.channel,
                    rrf_score=h.rrf_score,
                    decay_weight=h.decay_weight,
                    final_score=h.final_score(),
                    metadata=h.metadata,
                )
                for h in result.hits
            ],
            took_ms=result.took_ms,
            channels_used=result.channels_used,
        )

    @app.post("/working")
    def add_working(payload: WorkingMemoryIn) -> dict[str, Any]:
        item = engine.l0.add(
            content=payload.content,
            importance=payload.importance,
            entities=payload.entities,
        )
        return {"item_id": item.item_id}

    @app.get("/working")
    def list_working() -> list[dict[str, Any]]:
        return engine.l0.snapshot()

    @app.delete("/working")
    def clear_working() -> dict[str, str]:
        engine.l0.clear()
        return {"status": "cleared"}

    @app.post("/replay")
    def run_replay(payload: ReplayIn) -> dict[str, Any]:
        return engine.run_replay(
            k_clusters=payload.k_clusters,
            auto_drift_check=payload.auto_drift_check,
        )

    @app.post("/decay")
    def run_decay() -> dict[str, Any]:
        return engine.run_decay()

    @app.post("/snapshot")
    def take_snapshot() -> dict[str, str]:
        sid = engine.monthly_snapshot()
        return {"snapshot_id": sid}

    @app.post("/semantic")
    def add_semantic(payload: SemanticIn) -> dict[str, Any]:
        from chronomemory.core.models import SemanticMemory as _SM
        from chronomemory.core.types import now as _now

        mem = _SM(
            concept=payload.concept,
            content=payload.content,
            confidence=payload.confidence,
            entities=payload.entities,
            relations=payload.relations,
            created_at=_now(),
            updated_at=_now(),
        )
        stored = engine.l2.add(mem)
        return {"memory_id": stored.memory_id, "version": stored.version}

    @app.get("/semantic/{memory_id}")
    def get_semantic(memory_id: str) -> dict[str, Any]:
        mem = engine.l2.get(memory_id)
        if mem is None:
            raise HTTPException(status_code=404, detail="semantic memory not found")
        return {
            "memory_id": mem.memory_id,
            "concept": mem.concept,
            "content": mem.content,
            "version": mem.version,
            "confidence": mem.confidence,
            "entities": mem.entities,
            "relations": mem.relations,
            "sources": mem.sources,
        }

    @app.get("/system_prompt")
    def system_prompt(query: str | None = None, k: int = 5) -> dict[str, str]:
        return {"prompt": engine.compose_system_prompt(query=query, k=k)}

    # ==================================================================
    # Enhancement endpoints
    # ==================================================================

    @app.post("/multimodal/remember")
    def remember_multimodal(payload: MultimodalRememberIn) -> dict[str, Any]:
        import base64 as _b64

        if payload.modality == "text":
            content = payload.content or ""
        elif payload.modality == "code":
            content = payload.content or ""
        elif payload.modality == "image":
            if not payload.image_b64:
                raise HTTPException(status_code=400, detail="image_b64 required for image modality")
            content = _b64.b64decode(payload.image_b64)
        elif payload.modality == "audio":
            if not payload.audio_b64:
                raise HTTPException(status_code=400, detail="audio_b64 required for audio modality")
            content = _b64.b64decode(payload.audio_b64)
        else:
            raise HTTPException(status_code=400, detail=f"unknown modality: {payload.modality}")
        sem = engine.remember_multimodal(
            content=content,
            modality=payload.modality,
            concept=payload.concept,
            confidence=payload.confidence,
            entities=payload.entities,
            relations=payload.relations,
        )
        return {"memory_id": sem.memory_id, "modality": sem.modality}

    @app.post("/predictive/observe")
    def predictive_observe(payload: PreloadIn) -> dict[str, Any]:
        preloaded = engine.preload_for_context(
            project_id=payload.project_id,
            window_title=payload.window_title,
            file_path=payload.file_path,
        )
        return {"preloaded": preloaded, "stats": engine.predictive_stats()}

    @app.get("/predictive/stats")
    def predictive_stats() -> dict[str, Any]:
        return engine.predictive_stats()

    @app.post("/adversarial/scan")
    def adversarial_scan(force: bool = False) -> dict[str, Any]:
        conflicts = engine.scan_for_conflicts(force=force)
        return {
            "detected": len(conflicts),
            "conflicts": [
                ConflictOut(
                    conflict_id=c.conflict_id,
                    memory_a_id=c.memory_a_id,
                    memory_b_id=c.memory_b_id,
                    conflict_type=c.conflict_type,
                    reason=c.reason,
                    status=c.status,
                    detected_at=c.detected_at,
                    resolved_at=c.resolved_at,
                ).model_dump()
                for c in conflicts
            ],
        }

    @app.get("/adversarial/conflicts")
    def list_conflicts(status: str | None = None) -> list[ConflictOut]:
        items = engine.list_conflicts(status=status)
        return [
            ConflictOut(
                conflict_id=c.conflict_id,
                memory_a_id=c.memory_a_id,
                memory_b_id=c.memory_b_id,
                conflict_type=c.conflict_type,
                reason=c.reason,
                status=c.status,
                detected_at=c.detected_at,
                resolved_at=c.resolved_at,
            )
            for c in items
        ]

    @app.post("/adversarial/resolve/{conflict_id}")
    def resolve_conflict(conflict_id: str, payload: ConflictResolveIn) -> dict[str, Any]:
        c = engine.resolve_conflict(conflict_id, payload.choice)
        if c is None:
            raise HTTPException(status_code=404, detail="conflict not found")
        return {"status": c.status, "conflict_id": c.conflict_id}

    @app.post("/pack/export")
    def pack_export(payload: PackExportIn) -> dict[str, str]:
        path = engine.export_pack(
            path=payload.path, scope=payload.scope,
            pack_name=payload.pack_name, description=payload.description,
        )
        return {"path": path}

    @app.post("/pack/import")
    def pack_import(payload: PackImportIn) -> dict[str, Any]:
        return engine.import_pack(payload.path, merge=payload.merge)

    @app.get("/pack/list")
    def pack_list() -> list[dict[str, Any]]:
        return engine.list_packs()

    @app.post("/affective/update")
    def affective_update(payload: AffectiveIn) -> dict[str, Any]:
        return engine.update_affective(payload.text)

    @app.get("/affective/state")
    def affective_state() -> dict[str, Any]:
        return engine.affective_state()

    @app.post("/rules/mine")
    def rules_mine() -> dict[str, Any]:
        rules = engine.mine_rules()
        return {"count": len(rules)}

    @app.get("/rules")
    def list_rules(min_confidence: float | None = None) -> list[RuleOut]:
        items = engine.list_rules(min_confidence=min_confidence)
        return [
            RuleOut(
                rule_id=r.rule_id, description=r.description,
                conditions=r.conditions, conclusion=r.conclusion,
                confidence=r.confidence, hit_count=r.hit_count, miss_count=r.miss_count,
            )
            for r in items
        ]

    @app.post("/infer")
    def infer(payload: InferIn) -> list[dict[str, Any]]:
        return engine.infer_needs(payload.query, project_id=payload.project_id)

    @app.on_event("shutdown")
    def _shutdown() -> None:
        engine.close()

    # store engine on the app for inspection in tests
    app.state.engine = engine  # type: ignore[attr-defined]
    return app


# uvicorn entry-point
app = create_app()
