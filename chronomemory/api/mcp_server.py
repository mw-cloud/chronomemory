"""MCP (Model Context Protocol) server for ChronoMemory.

Run with:
    python -m chronomemory.api.mcp_server

Exposes the following MCP tools:

*   ``remember(content, importance, entities, session_id)``
*   ``recall(query, k)``           – returns JSON-serialisable SearchResult
*   ``add_working(content, importance)``
*   ``list_working()``
*   ``clear_working()``
*   ``run_replay()``
*   ``run_decay()``
*   ``take_snapshot()``
*   ``add_semantic(concept, content, confidence, entities, relations)``
*   ``system_prompt(query, k)``

This file uses the official ``mcp`` Python SDK (Anthropic, MIT
license) when available, otherwise it falls back to a small stdio
JSON-RPC shim so the project still works in restricted environments.
"""
from __future__ import annotations

import json
import sys
from typing import Any

from chronomemory.core.config import ChronoMemoryConfig
from chronomemory.engine import ChronoMemoryEngine


# ---------------------------------------------------------------------------
# Try the official SDK (mcp>=1.0)
# ---------------------------------------------------------------------------

try:
    from mcp.server import Server  # type: ignore
    from mcp.server.stdio import stdio_server  # type: ignore
    from mcp.types import Tool, TextContent  # type: ignore

    _HAS_MCP = True
except ImportError:  # pragma: no cover
    _HAS_MCP = False


# ---------------------------------------------------------------------------
# SDK-backed server
# ---------------------------------------------------------------------------

if _HAS_MCP:

    def build_server(config: ChronoMemoryConfig | None = None) -> Server:
        engine = ChronoMemoryEngine(config=config)
        server = Server("chronomemory")

        @server.list_tools()
        async def list_tools() -> list[Tool]:
            return [
                Tool(
                    name="remember",
                    description="Add a new episodic memory (L1).",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "content": {"type": "string"},
                            "session_id": {"type": "string", "default": "default"},
                            "importance": {"type": "number", "default": 0.5},
                            "entities": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["content"],
                    },
                ),
                Tool(
                    name="recall",
                    description="Six-channel hybrid retrieval with RRF + decay + affective + symbolic.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "k": {"type": "number", "default": 5},
                        },
                        "required": ["query"],
                    },
                ),
                Tool(
                    name="run_replay",
                    description="Run L1->L2 experience-replay consolidation.",
                    inputSchema={"type": "object", "properties": {}},
                ),
                Tool(
                    name="run_decay",
                    description="Run the Ebbinghaus decay pass.",
                    inputSchema={"type": "object", "properties": {}},
                ),
                Tool(
                    name="take_snapshot",
                    description="Archive the current L2 state to L3.",
                    inputSchema={"type": "object", "properties": {}},
                ),
                Tool(
                    name="add_working",
                    description="Add an item to L0 working memory.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "content": {"type": "string"},
                            "importance": {"type": "number", "default": 0.5},
                        },
                        "required": ["content"],
                    },
                ),
                Tool(
                    name="list_working",
                    description="List L0 working memory items.",
                    inputSchema={"type": "object", "properties": {}},
                ),
                Tool(
                    name="clear_working",
                    description="Clear the L0 working memory buffer.",
                    inputSchema={"type": "object", "properties": {}},
                ),
                Tool(
                    name="add_semantic",
                    description="Insert a semantic memory into L2.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "concept": {"type": "string"},
                            "content": {"type": "string"},
                            "confidence": {"type": "number", "default": 0.8},
                            "entities": {"type": "array", "items": {"type": "string"}},
                            "relations": {"type": "array"},
                        },
                        "required": ["concept", "content"],
                    },
                ),
                Tool(
                    name="system_prompt",
                    description="Compose a system prompt with L0 + relevant long-term context.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "k": {"type": "number", "default": 5},
                        },
                    },
                ),
                # Enhancement tools --------------------------------------------------
                Tool(
                    name="adversarial_scan",
                    description="Run a consistency scan and return detected conflicts.",
                    inputSchema={"type": "object", "properties": {"force": {"type": "boolean", "default": False}}},
                ),
                Tool(
                    name="resolve_conflict",
                    description="Resolve a conflict with one of confirm_a / confirm_b / both_wrong.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "conflict_id": {"type": "string"},
                            "choice": {"type": "string"},
                        },
                        "required": ["conflict_id", "choice"],
                    },
                ),
                Tool(
                    name="preload_for_context",
                    description="Observe project context and proactively preload L0.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "project_id": {"type": "string"},
                            "window_title": {"type": "string"},
                            "file_path": {"type": "string"},
                        },
                        "required": ["project_id"],
                    },
                ),
                Tool(
                    name="export_pack",
                    description="Export a .memorypack from current L2.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "scope": {"type": "string", "default": "all"},
                            "pack_name": {"type": "string"},
                        },
                        "required": ["path"],
                    },
                ),
                Tool(
                    name="import_pack",
                    description="Import a .memorypack file into local L2.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "merge": {"type": "boolean"},
                        },
                        "required": ["path"],
                    },
                ),
                Tool(
                    name="update_affective",
                    description="Update the 6-dim affective state from a piece of text.",
                    inputSchema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
                ),
                Tool(
                    name="mine_rules",
                    description="Mine IF-THEN rules from the L2 knowledge graph.",
                    inputSchema={"type": "object", "properties": {}},
                ),
                Tool(
                    name="infer_needs",
                    description="Infer what the user likely needs from a query and current state.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "project_id": {"type": "string"},
                        },
                        "required": ["query"],
                    },
                ),
                Tool(
                    name="remember_multimodal",
                    description="Store a code/image/audio memory in L2.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "modality": {"type": "string"},
                            "content": {"type": "string"},
                            "concept": {"type": "string"},
                            "confidence": {"type": "number", "default": 0.7},
                        },
                        "required": ["modality", "content", "concept"],
                    },
                ),
            ]

        @server.call_tool()
        async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
            if name == "remember":
                m = engine.remember(
                    content=arguments["content"],
                    session_id=arguments.get("session_id", "default"),
                    importance=float(arguments.get("importance", 0.5)),
                    entities=arguments.get("entities"),
                )
                return [TextContent(type="text", text=json.dumps(
                    {"memory_id": m.memory_id, "status": "stored"}, ensure_ascii=False))]
            if name == "recall":
                result = engine.recall(arguments["query"], k=int(arguments.get("k", 5)))
                payload = {
                    "query": result.query,
                    "took_ms": result.took_ms,
                    "channels_used": result.channels_used,
                    "inferred_needs": result.inferred_needs,
                    "affective_state": result.affective_state,
                    "hits": [
                        {
                            "memory_id": h.memory_id,
                            "layer": h.layer,
                            "content": h.content,
                            "channel": h.channel,
                            "rrf_score": h.rrf_score,
                            "decay_weight": h.decay_weight,
                            "affective_weight": h.affective_weight,
                            "symbolic_weight": h.symbolic_weight,
                            "final_score": h.final_score(),
                        }
                        for h in result.hits
                    ],
                }
                return [TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))]
            if name == "run_replay":
                return [TextContent(type="text", text=json.dumps(engine.run_replay(), ensure_ascii=False))]
            if name == "run_decay":
                return [TextContent(type="text", text=json.dumps(engine.run_decay(), ensure_ascii=False))]
            if name == "take_snapshot":
                sid = engine.monthly_snapshot()
                return [TextContent(type="text", text=json.dumps({"snapshot_id": sid}))]
            if name == "add_working":
                item = engine.l0.add(
                    content=arguments["content"],
                    importance=float(arguments.get("importance", 0.5)),
                )
                return [TextContent(type="text", text=json.dumps({"item_id": item.item_id}))]
            if name == "list_working":
                return [TextContent(type="text", text=json.dumps(engine.l0.snapshot(), ensure_ascii=False))]
            if name == "clear_working":
                engine.l0.clear()
                return [TextContent(type="text", text=json.dumps({"status": "cleared"}))]
            if name == "add_semantic":
                from chronomemory.core.models import SemanticMemory as _SM
                from chronomemory.core.types import now as _now

                mem = _SM(
                    concept=arguments["concept"],
                    content=arguments["content"],
                    confidence=float(arguments.get("confidence", 0.8)),
                    entities=arguments.get("entities", []),
                    relations=arguments.get("relations", []),
                    created_at=_now(),
                    updated_at=_now(),
                )
                stored = engine.l2.add(mem)
                return [TextContent(type="text", text=json.dumps(
                    {"memory_id": stored.memory_id, "version": stored.version}))]
            if name == "system_prompt":
                prompt = engine.compose_system_prompt(
                    query=arguments.get("query"),
                    k=int(arguments.get("k", 5)),
                )
                return [TextContent(type="text", text=prompt)]
            # Enhancement handlers ------------------------------------------------
            if name == "adversarial_scan":
                conflicts = engine.scan_for_conflicts(force=bool(arguments.get("force", False)))
                return [TextContent(type="text", text=json.dumps(
                    {"detected": len(conflicts), "ids": [c.conflict_id for c in conflicts]}, ensure_ascii=False))]
            if name == "resolve_conflict":
                c = engine.resolve_conflict(arguments["conflict_id"], arguments["choice"])
                if c is None:
                    return [TextContent(type="text", text=json.dumps({"error": "not found"}))]
                return [TextContent(type="text", text=json.dumps({"status": c.status}))]
            if name == "preload_for_context":
                preloaded = engine.preload_for_context(
                    project_id=arguments["project_id"],
                    window_title=arguments.get("window_title"),
                    file_path=arguments.get("file_path"),
                )
                return [TextContent(type="text", text=json.dumps({"preloaded": preloaded}))]
            if name == "export_pack":
                path = engine.export_pack(
                    path=arguments["path"],
                    scope=arguments.get("scope", "all"),
                    pack_name=arguments.get("pack_name"),
                )
                return [TextContent(type="text", text=json.dumps({"path": path}))]
            if name == "import_pack":
                return [TextContent(type="text", text=json.dumps(
                    engine.import_pack(arguments["path"], merge=arguments.get("merge")),
                    ensure_ascii=False))]
            if name == "update_affective":
                return [TextContent(type="text", text=json.dumps(
                    engine.update_affective(arguments["text"]), ensure_ascii=False))]
            if name == "mine_rules":
                rules = engine.mine_rules()
                return [TextContent(type="text", text=json.dumps({"count": len(rules)}))]
            if name == "infer_needs":
                return [TextContent(type="text", text=json.dumps(
                    engine.infer_needs(arguments["query"], project_id=arguments.get("project_id")),
                    ensure_ascii=False))]
            if name == "remember_multimodal":
                sem = engine.remember_multimodal(
                    content=arguments.get("content", ""),
                    modality=arguments["modality"],
                    concept=arguments["concept"],
                    confidence=float(arguments.get("confidence", 0.7)),
                )
                return [TextContent(type="text", text=json.dumps(
                    {"memory_id": sem.memory_id, "modality": sem.modality}))]
            return [TextContent(type="text", text=json.dumps({"error": f"unknown tool: {name}"}))]

        return server

    async def _main_async() -> None:  # pragma: no cover
        server = build_server()
        async with stdio_server() as (read_stream, write_stream):
            await server.run(
                read_stream, write_stream, server.create_initialization_options()
            )

    def main() -> None:  # pragma: no cover
        import asyncio
        asyncio.run(_main_async())


# ---------------------------------------------------------------------------
# Stdlib fallback (no MCP SDK installed)
# ---------------------------------------------------------------------------

else:  # pragma: no cover

    def _engine_call(engine: ChronoMemoryEngine, method: str, args: dict[str, Any]) -> dict[str, Any]:
        if method == "remember":
            m = engine.remember(**args)
            return {"memory_id": m.memory_id, "status": "stored"}
        if method == "recall":
            r = engine.recall(args["query"], k=int(args.get("k", 5)))
            return {
                "query": r.query,
                "took_ms": r.took_ms,
                "channels_used": r.channels_used,
                "hits": [
                    {
                        "memory_id": h.memory_id,
                        "layer": h.layer,
                        "content": h.content,
                        "channel": h.channel,
                        "rrf_score": h.rrf_score,
                        "decay_weight": h.decay_weight,
                        "final_score": h.final_score(),
                    }
                    for h in r.hits
                ],
            }
        if method == "run_replay":
            return engine.run_replay()
        if method == "run_decay":
            return engine.run_decay()
        if method == "take_snapshot":
            return {"snapshot_id": engine.monthly_snapshot()}
        if method == "system_prompt":
            return {"prompt": engine.compose_system_prompt(args.get("query"), int(args.get("k", 5)))}
        return {"error": f"unknown method: {method}"}

    def main() -> None:  # pragma: no cover
        engine = ChronoMemoryEngine()
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                sys.stdout.write(json.dumps({"error": "invalid json"}) + "\n")
                sys.stdout.flush()
                continue
            method = req.get("method")
            args = req.get("args", {}) or {}
            req_id = req.get("id")
            try:
                result = _engine_call(engine, method, args)
                sys.stdout.write(json.dumps({"id": req_id, "result": result}, ensure_ascii=False) + "\n")
            except Exception as exc:  # noqa: BLE001
                sys.stdout.write(json.dumps({"id": req_id, "error": str(exc)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":  # pragma: no cover
    main()
