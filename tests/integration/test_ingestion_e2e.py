import base64
import json
import pytest
from httpx import ASGITransport, AsyncClient

from services.gateway.auth import Role, create_access_token
from services.ingestion.app import create_ingestion_app


@pytest.mark.asyncio
async def test_ingestion_e2e_webhook_ocr_hitl_and_rls_sql():
    app = create_ingestion_app(webhook_secret="e2e-secret", jwt_secret="test-jwt-secret")
    token_a = create_access_token(user_id="u1", tenant_id="tenant_a", role=Role.OPERATOR, secret="test-jwt-secret")
    headers_a = {"Authorization": f"Bearer {token_a}"}

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Signed webhook
        payload = json.dumps({"tenant_id": "tenant_a", "doc_id": "d1", "job_type": "ocr"}).encode("utf-8")
        sig, _ = app.state.verifier.sign(payload)
        wh = await client.post("/v1/webhooks/ingest", content=payload, headers={"X-Aegis-Signature": sig})
        assert wh.status_code == 200
        assert wh.json()["accepted"] == 1

        # 2. OCR low-confidence routes to HITL queue
        ocr_json = json.dumps(
            {"fields": [{"name": "amount", "value": "1200.0", "confidence": 0.61, "bbox": [10, 20, 30, 40], "page": 1}]}
        )
        ocr_resp = await client.post(
            "/v1/ocr/extract",
            headers=headers_a,
            json={
                "filename": "inv.png",
                "content_base64": base64.b64encode(b"img").decode("ascii"),
                "model_override_json": ocr_json,
            },
        )
        assert ocr_resp.status_code == 200
        assert ocr_resp.json()["needs_hitl"] is True

        # 3. HITL queue shows item for tenant_a
        q_resp = await client.get("/v1/hitl/queue", headers=headers_a)
        assert len(q_resp.json()["items"]) == 1

        # 4. SQL compile & execute enforces tenant_a RLS (only returns inv1, not inv2 from tenant_b)
        sql_resp = await client.post(
            "/v1/sql/compile-execute",
            headers=headers_a,
            json={"sql": "SELECT id, amount FROM invoices", "execute": True},
        )
        assert sql_resp.status_code == 200
        rows = sql_resp.json()["rows"]
        assert len(rows) == 1
        assert rows[0]["id"] == "inv1"

        # 5. Fan-out SQL is blocked
        bad_sql = await client.post(
            "/v1/sql/compile-execute",
            headers=headers_a,
            json={"sql": "SELECT SUM(i.amount) FROM invoices i JOIN invoice_items ii ON i.id = ii.invoice_id", "execute": False},
        )
        assert bad_sql.status_code == 400
