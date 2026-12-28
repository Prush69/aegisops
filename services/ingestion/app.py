from __future__ import annotations

import base64
import json
import os
import sqlite3
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from pydantic import BaseModel, Field

from services.gateway.auth import TokenClaims, decode_access_token
from services.ingestion.events import KafkaEventPipeline, WebhookSignatureError, WebhookVerifier
from services.ingestion.migrations import MigrationRehearsal
from services.ingestion.ocr import GeminiVisionOCR, HITLReviewQueue
from services.ingestion.repair import CSVRepairEngine
from services.ingestion.sql_policy import SQLPolicyCompiler, SQLPolicyError
from services.ingestion.worker import DurableJobQueue


class OCRRequest(BaseModel):
    filename: str
    content_base64: str
    mime_type: str = "image/png"
    model_override_json: str | None = None


class CSVRepairRequest(BaseModel):
    csv_base64: str
    expected_columns: list[str]
    numeric_columns: list[str] = Field(default_factory=list)
    required_columns: list[str] = Field(default_factory=list)


class SQLCompileExecuteRequest(BaseModel):
    sql: str
    execute: bool = False


class HITLResolveRequest(BaseModel):
    review_id: str
    approved: bool
    corrected_fields: dict[str, Any] = Field(default_factory=dict)


class MigrationRehearseRequest(BaseModel):
    seed_sql: str
    up_sql: str
    down_sql: str
    assertions: list[str]


def _seed_demo_sql_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE customers (id TEXT PRIMARY KEY, tenant_id TEXT, name TEXT, tier TEXT, created_at TEXT);
        CREATE TABLE invoices (id TEXT PRIMARY KEY, tenant_id TEXT, customer_id TEXT, amount REAL, status TEXT, issued_at TEXT);
        CREATE TABLE invoice_items (id TEXT PRIMARY KEY, tenant_id TEXT, invoice_id TEXT, sku TEXT, quantity INTEGER, line_total REAL);
        INSERT INTO customers VALUES ('c1', 'tenant_a', 'Acme Corp', 'enterprise', '2026-01-01');
        INSERT INTO customers VALUES ('c2', 'tenant_b', 'Beta LLC', 'starter', '2026-01-02');
        INSERT INTO invoices VALUES ('inv1', 'tenant_a', 'c1', 1200.0, 'paid', '2026-02-01');
        INSERT INTO invoices VALUES ('inv2', 'tenant_b', 'c2', 9900.0, 'paid', '2026-02-01');
        """
    )
    return conn


def create_ingestion_app(webhook_secret: str | None = None, jwt_secret: str | None = None) -> FastAPI:
    app = FastAPI(title="AegisOps Ingestion & SQL Engine", version="0.1.0")
    resolved_jwt_secret = jwt_secret or os.getenv("JWT_SECRET", "aegis-dev-jwt-secret")

    def _require_jwt(authorization: str | None = Header(default=None)) -> TokenClaims:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing bearer token")
        token = authorization.split(" ", 1)[1].strip()
        try:
            return decode_access_token(token, secret=resolved_jwt_secret)
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token") from exc
    queue = DurableJobQueue()
    kafka = KafkaEventPipeline(queue)
    verifier = WebhookVerifier(secret=webhook_secret or os.getenv("WEBHOOK_SECRET", "aegis-webhook-dev-secret"))
    hitl = HITLReviewQueue()
    ocr = GeminiVisionOCR(hitl_queue=hitl)
    compiler = SQLPolicyCompiler()
    rehearsal = MigrationRehearsal()
    demo_db = _seed_demo_sql_db()

    app.state.queue = queue
    app.state.kafka = kafka
    app.state.verifier = verifier
    app.state.hitl = hitl
    app.state.demo_db = demo_db

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "ingestion"}

    @app.post("/v1/webhooks/ingest")
    async def ingest_webhook(
        request: Request,
        x_aegis_signature: str | None = Header(default=None),
    ) -> dict[str, Any]:
        body = await request.body()
        try:
            verifier.verify(body, x_aegis_signature or "")
        except WebhookSignatureError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        payload = json.loads(body.decode("utf-8"))
        tenant_id = str(payload.get("tenant_id", "default"))
        job_type = str(payload.get("job_type", "ocr"))
        kafka.publish("document.uploaded", str(payload.get("doc_id", "doc")), {**payload, "tenant_id": tenant_id, "job_type": job_type})
        jobs = kafka.consume_batch()
        return {"accepted": len(jobs), "job_ids": [j.job_id for j in jobs]}

    @app.post("/v1/ocr/extract")
    async def extract_ocr(
        req: OCRRequest,
        auth: TokenClaims = Depends(_require_jwt),
    ) -> dict[str, Any]:
        raw_bytes = base64.b64decode(req.content_base64)
        res = await ocr.extract_document(
            tenant_id=auth.tenant_id,
            filename=req.filename,
            content_bytes=raw_bytes,
            mime_type=req.mime_type,
            model_override_json=req.model_override_json,
        )
        return {
            "doc_id": res.doc_id,
            "tenant_id": res.tenant_id,
            "artifact_path": res.artifact_path,
            "needs_hitl": res.needs_hitl,
            "low_confidence_fields": res.low_confidence_fields,
            "fields": [f.__dict__ for f in res.fields],
        }

    @app.post("/v1/data/repair")
    async def repair_csv(
        req: CSVRepairRequest,
        auth: TokenClaims = Depends(_require_jwt),
    ) -> dict[str, Any]:
        raw_bytes = base64.b64decode(req.csv_base64)
        engine = CSVRepairEngine(
            expected_columns=req.expected_columns,
            numeric_columns=set(req.numeric_columns),
            required_columns=set(req.required_columns),
        )
        res = engine.repair_and_validate(raw_bytes)
        return {
            "tenant_id": auth.tenant_id,
            "valid_rows": res.valid_rows,
            "repaired_count": res.repaired_count,
            "quarantined_rows": [q.__dict__ for q in res.quarantined_rows],
        }

    @app.post("/v1/sql/compile-execute")
    async def compile_execute_sql(
        req: SQLCompileExecuteRequest,
        auth: TokenClaims = Depends(_require_jwt),
    ) -> dict[str, Any]:
        try:
            compiled = compiler.compile(req.sql, tenant_id=auth.tenant_id)
        except SQLPolicyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        rows: list[dict[str, Any]] = []
        if req.execute:
            cur = demo_db.execute(compiled)
            rows = [dict(r) for r in cur.fetchall()]
        return {"compiled_sql": compiled, "rows": rows, "tenant_id": auth.tenant_id}

    @app.get("/v1/hitl/queue")
    async def list_hitl(auth: TokenClaims = Depends(_require_jwt)) -> dict[str, Any]:
        return {"items": hitl.list_pending(auth.tenant_id)}

    @app.post("/v1/hitl/resolve")
    async def resolve_hitl(
        req: HITLResolveRequest,
        auth: TokenClaims = Depends(_require_jwt),
    ) -> dict[str, Any]:
        try:
            return hitl.resolve(req.review_id, auth.tenant_id, req.approved, req.corrected_fields)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/v1/migrations/rehearse")
    async def rehearse_migration(
        req: MigrationRehearseRequest,
        auth: TokenClaims = Depends(_require_jwt),
    ) -> dict[str, Any]:
        receipt = rehearsal.rehearse(
            seed_sql=req.seed_sql,
            up_sql=req.up_sql,
            down_sql=req.down_sql,
            assertions=req.assertions,
        )
        return {"tenant_id": auth.tenant_id, **receipt.__dict__}

    return app
