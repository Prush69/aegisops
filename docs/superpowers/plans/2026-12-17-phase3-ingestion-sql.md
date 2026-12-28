# Phase 3: Durable Ingestion, Multimodal OCR & AST-Safe SQL Engine

> **For agentic workers:** Execute task-by-task with TDD, verify every unit and integration test with `pytest`, and commit + push to `origin master`.

**Goal:** Build `services/ingestion` covering durable async workers (heartbeat leases, idempotency, DLQ), HMAC webhooks & Kafka event consumer, Gemini Vision OCR with bounding-box extraction & HITL review queue, messy CSV repair & schema quarantine gates, Git-versioned YAML ontology + `sqlglot` AST policy-enforced Text-to-SQL (tenant RLS `WHERE` injection + fan-out prevention), and disposable DB migration rehearsal with rollback receipts.

## Task 1: Durable Worker Engine, Idempotency, Heartbeat Leases, DLQ, HMAC Webhooks & Kafka Consumer
- **Files:** `services/ingestion/__init__.py`, `services/ingestion/worker.py`, `services/ingestion/events.py`, `tests/unit/test_ingestion_worker.py`
- **Features:**
  - `DurableJobQueue`: Celery-compatible task abstraction backed by Redis or in-memory store, idempotency keys, heartbeat lease renewal & expired-lease reclamation, exponential backoff retries, and dead-letter queue (DLQ).
  - `WebhookVerifier`: HMAC-SHA256 signature verification (`X-Aegis-Signature`, timestamp replay window).
  - `KafkaEventPipeline`: Pluggable Kafka consumer (`confluent_kafka` / in-memory topic adapter) dispatching `document.uploaded` / `invoice.received` events into `DurableJobQueue`.

## Task 2: Multimodal Gemini Vision OCR with Bounding Boxes & HITL Confidence Queue
- **Files:** `services/ingestion/ocr.py`, `tests/unit/test_ocr_pipeline.py`
- **Features:**
  - `OCRField`: `name`, `value`, `confidence`, `bbox` (`[x1, y1, x2, y2]`), `page`.
  - `GeminiVisionOCR`: Uses `google-genai` (`gemini-3.8-flash`) structured JSON output for real image/PDF bytes when live, plus deterministic parser/validator.
  - Artifacts saved to local/S3-compatible artifact store; fields below `confidence_threshold` (default `0.85`) automatically route to an HITL review queue.

## Task 3: Messy CSV Repair, Schema Quarantine Gates & Disposable Migration Rehearsal
- **Files:** `services/ingestion/repair.py`, `services/ingestion/migrations.py`, `tests/unit/test_repair_and_migrations.py`
- **Features:**
  - `CSVRepairEngine`: Fixes ragged columns, mixed encodings, BOM/smart-quotes, date/currency normalization, and quarantines unrecoverable rows with structured error reasons (`quarantined_rows`).
  - `MigrationRehearsal`: Executes candidate DDL/DML migrations against a disposable SQLite/Postgres clone, runs row-count & schema integrity assertions, and produces a signed rollback receipt.

## Task 4: YAML Ontology, Fan-Out Prevention & `sqlglot` AST Policy-Enforced Text-to-SQL
- **Files:** `services/ingestion/ontology.py`, `services/ingestion/sql_policy.py`, `services/ingestion/ontology.yaml`, `tests/unit/test_sql_policy.py`
- **Features:**
  - `OntologyRegistry`: Loads Git-versioned `ontology.yaml` defining tables, allowed columns, join cardinality (`many_to_one`, `one_to_many`), and tenant RLS column (`tenant_id`).
  - `SQLPolicyCompiler`: Uses `sqlglot` AST parsing to enforce `SELECT`-only (reject `INSERT/UPDATE/DELETE/DROP/ALTER/UNION` injection), table/column allowlists, fan-out join detection (rejecting unaggregated joins across `one_to_many` metric tables), automatic `WHERE <alias>.tenant_id = '<tenant_id>'` RLS injection, and `LIMIT` clamping.

## Task 5: Ingestion FastAPI Service, End-to-End Integration Tests & `docker-compose.yml`
- **Files:** `services/ingestion/app.py`, `services/ingestion/main.py`, `tests/integration/test_ingestion_e2e.py`, `pyproject.toml`, `docker-compose.yml`
- **Features:**
  - FastAPI endpoints: `POST /v1/webhooks/ingest` (HMAC-verified), `POST /v1/ocr/extract`, `POST /v1/data/repair`, `POST /v1/sql/compile-execute` (JWT-authenticated tenant RLS), `GET /v1/hitl/queue`, `POST /v1/hitl/resolve`, `POST /v1/migrations/rehearse`, `GET /health`.
  - Wire `ingestion` service into `docker-compose.yml` and `pyproject.toml`.
