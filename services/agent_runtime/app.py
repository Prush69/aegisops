from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any, Awaitable, Callable

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from services.agent_runtime.graph import MultiAgentOrchestrator
from services.agent_runtime.memory.manager import TieredMemoryManager
from services.agent_runtime.rag.pipeline import RagPipeline
from services.agent_runtime.tools.registry import CapabilityToolRegistry
from services.gateway.config import Settings, get_settings
from services.gateway.providers.gemini import GeminiProvider


class IngestDocRequest(BaseModel):
    tenant_id: str
    doc_id: str
    title: str
    text: str
    allowed_roles: list[str] = Field(default_factory=lambda: ["operator", "admin"])


class RagQueryRequest(BaseModel):
    tenant_id: str
    role: str = "operator"
    query: str
    top_k: int = 5


class AgentRunRequest(BaseModel):
    tenant_id: str
    role: str = "operator"
    entity_id: str = "default"
    query: str
    require_hitl_for_mutations: bool = True


class AgentResumeRequest(BaseModel):
    approved: bool
    reviewer_note: str = ""


def create_agent_app(
    *,
    settings: Settings | None = None,
    rag: RagPipeline | None = None,
    llm_fn: Callable[..., Awaitable[dict[str, Any]]] | None = None,
    gateway_url: str | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    gw_url = gateway_url or os.environ.get("AEGISOPS_GATEWAY_URL", "")

    async def _default_embed(text: str) -> list[float]:
        if cfg.gemini_api_key:
            gem = GeminiProvider(api_key=cfg.gemini_api_key)
            return await gem.embed(model=cfg.default_embedding_model, text=text)
        return [float((hash(w) % 100) / 100.0) for w in (text.split()[:8] or ["empty"])]

    async def _default_llm(messages: list[dict[str, Any]], **kwargs) -> dict[str, Any]:
        if gw_url and os.environ.get("AEGISOPS_GATEWAY_KEY"):
            async with httpx.AsyncClient(timeout=30.0) as client:
                r = await client.post(
                    f"{gw_url.rstrip('/')}/v1/chat/completions",
                    headers={"Authorization": f"Bearer {os.environ['AEGISOPS_GATEWAY_KEY']}"},
                    json={"messages": messages, "routing_policy": "auto"},
                )
                r.raise_for_status()
                d = r.json()
                return {
                    "text": d["choices"][0]["message"]["content"],
                    "cost_usd": d.get("aegisops", {}).get("cost_usd", 0.0),
                }
        if cfg.gemini_api_key:
            gem = GeminiProvider(api_key=cfg.gemini_api_key)
            res = await gem.complete(model=cfg.default_fast_model, messages=messages)
            return {"text": res.text, "cost_usd": 0.0}
        raise RuntimeError("No LLM backend configured for agent_runtime")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        memory = TieredMemoryManager()
        rag_engine = rag or RagPipeline(embed_fn=_default_embed)
        tools = CapabilityToolRegistry()
        orchestrator = MultiAgentOrchestrator(
            rag=rag_engine,
            memory=memory,
            tools=tools,
            llm_fn=llm_fn or _default_llm,
        )
        app.state.settings = cfg
        app.state.memory = memory
        app.state.rag = rag_engine
        app.state.tools = tools
        app.state.orchestrator = orchestrator
        yield

    app = FastAPI(title="AegisOps Agent & 11-Layer RAG Runtime", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "aegisops-agent-runtime"}

    @app.post("/v1/rag/ingest")
    async def rag_ingest(body: IngestDocRequest) -> dict[str, Any]:
        return await app.state.rag.ingest(
            tenant_id=body.tenant_id,
            doc_id=body.doc_id,
            title=body.title,
            text=body.text,
            allowed_roles=body.allowed_roles,
        )

    @app.delete("/v1/rag/documents/{tenant_id}/{doc_id}")
    async def rag_delete(tenant_id: str, doc_id: str) -> dict[str, Any]:
        deleted = await app.state.rag.delete_document(tenant_id=tenant_id, doc_id=doc_id)
        return {"deleted": deleted, "doc_id": doc_id}

    @app.post("/v1/rag/query")
    async def rag_query(body: RagQueryRequest) -> dict[str, Any]:
        return await app.state.rag.query(
            tenant_id=body.tenant_id,
            role=body.role,
            query=body.query,
            top_k=body.top_k,
        )

    @app.post("/v1/agent/run")
    async def agent_run(body: AgentRunRequest) -> dict[str, Any]:
        state = await app.state.orchestrator.run(
            tenant_id=body.tenant_id,
            role=body.role,
            entity_id=body.entity_id,
            query=body.query,
            require_hitl_for_mutations=body.require_hitl_for_mutations,
        )
        return {
            "thread_id": state["thread_id"],
            "status": state.get("status", "completed"),
            "answer": state.get("draft_answer", ""),
            "citations": state.get("citations", []),
            "steps": state.get("steps", []),
            "pending_action": state.get("pending_action"),
            "total_cost_usd": state.get("total_cost_usd", 0.0),
        }

    @app.post("/v1/agent/resume/{thread_id}")
    async def agent_resume(thread_id: str, body: AgentResumeRequest) -> dict[str, Any]:
        try:
            state = await app.state.orchestrator.resume(
                thread_id=thread_id,
                approved=body.approved,
                reviewer_note=body.reviewer_note,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "thread_id": state["thread_id"],
            "status": state.get("status"),
            "hitl_decision": state.get("hitl_decision"),
            "answer": state.get("draft_answer", ""),
            "steps": state.get("steps", []),
        }

    return app
