import pytest
from httpx import ASGITransport, AsyncClient

from services.agent_runtime.app import create_agent_app
from services.agent_runtime.rag.pipeline import RagPipeline
from services.gateway.config import Settings


@pytest.mark.asyncio
async def test_langgraph_multi_agent_rag_memory_and_hitl_resume(tmp_path):
    async def fake_embed(text: str) -> list[float]:
        t = text.lower()
        return [
            1.0 if "refund" in t else 0.1,
            1.0 if "invoice" in t else 0.1,
            0.2,
            0.2,
        ]

    async def fake_llm(messages: list[dict], **kwargs) -> dict:
        last = str(messages[-1].get("content", "")).lower()
        if "verify" in last or "critic" in last:
            return {"text": "VERIFIED: Supported by doc_policy.", "cost_usd": 0.0001}
        return {"text": "Refunds for enterprise accounts are processed within 30 days [doc_policy].", "cost_usd": 0.0002}

    rag = RagPipeline(embed_fn=fake_embed)
    await rag.ingest(
        tenant_id="ten_alpha",
        doc_id="doc_policy",
        title="Refund Policy",
        text="# Refunds\nRefunds for enterprise accounts are processed within 30 days.",
        allowed_roles=["operator", "admin"],
    )

    settings = Settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'agent_e2e.sqlite'}",
        redis_url="memory://",
        jwt_secret="agent-e2e-secret-at-least-32-bytes-long",
    )
    app = create_agent_app(settings=settings, rag=rag, llm_fn=fake_llm)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
            # 1. Normal RAG + Verification flow completes
            r1 = await client.post(
                "/v1/agent/run",
                json={
                    "tenant_id": "ten_alpha",
                    "role": "operator",
                    "entity_id": "cust_42",
                    "query": "What is the enterprise refund policy?",
                },
            )
            assert r1.status_code == 200, r1.text
            d1 = r1.json()
            assert d1["status"] == "completed"
            assert "30 days" in d1["answer"]
            assert len(d1["citations"]) >= 1

            # 2. High-stakes mutating action triggers HITL pause -> resume completes it
            r2 = await client.post(
                "/v1/agent/run",
                json={
                    "tenant_id": "ten_alpha",
                    "role": "operator",
                    "entity_id": "cust_42",
                    "query": "Issue a $2500 refund for invoice #99",
                    "require_hitl_for_mutations": True,
                },
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["status"] == "awaiting_human"
            thread_id = d2["thread_id"]

            res = await client.post(
                f"/v1/agent/resume/{thread_id}",
                json={"approved": True, "reviewer_note": "Approved by finance lead"},
            )
            assert res.status_code == 200
            d_res = res.json()
            assert d_res["status"] == "completed"
            assert d_res["hitl_decision"] == "approved"
