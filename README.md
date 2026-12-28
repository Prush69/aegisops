# AegisOps — Enterprise AI Operations & LLMOps Platform

AegisOps is a multi-tenant, production-grade AI Operations, LLMOps Gateway, Multi-Agent Runtime, 11-Layer RAG, AST-Safe Text-to-SQL, Real-Time Voice AI, and Eval/Drift Control Plane.

## Architecture

```mermaid
flowchart LR
  Web["Next.js Ops Console (:3000)"] --> GW["LLMOps Gateway (:8000)"]
  Voice["Voice AI WS (:8003)"] --> Agent["LangGraph Agent & 11-Layer RAG (:8001)"]
  Web --> Agent
  Web --> Ingest["Ingestion, OCR & sqlglot SQL (:8002)"]
  Agent --> GW
  GW --> Redis["Redis 7 (Budgets, RL, Semantic Cache)"]
  GW --> PG["PostgreSQL 16 (Tenants, Users, Traces)"]
  Agent --> Qdrant["Qdrant (Hybrid Dense + Sparse + ACL)"]
  GW --> Prom["Prometheus (:9090) & Grafana (:3001)"]
```

## Implemented Subsystems

1. **LLMOps Gateway & Observability (`services/gateway`, `:8000`)**
   - Real multi-tenant PostgreSQL auth (`tenants`, `users`, `virtual_keys`) with PBKDF2-SHA256, JWT RBAC (`admin`, `operator`, `analyst`, `viewer`), and atomic Redis `DECRBY` budget reservation + token-bucket RPM/TPM limits.
   - Prefix-order prompt caching + exact/semantic cache with numeric/polarity contradiction guards.
   - Complexity-aware model router (`gemini-3.5-flash-lite` vs `gemini-3.8-flash` vs `gemini-4-argon`), circuit breaker + provider failover + hedged requests, PII/secret redaction & prompt-injection guardrails, OpenTelemetry traces, and Prometheus metrics.

2. **LangGraph Multi-Agent Runtime & 11-Layer RAG (`services/agent_runtime`, `:8001`)**
   - 5-node Supervisor/Triage + RAG Researcher + Data/SQL + MCP Action + Verification Critic graph with Shared Blackboard and HITL pause/resume interrupts.
   - 11-Layer RAG: contextual hierarchical chunking, parent-child retrieval, Qdrant ACL pre-filtering, dense+BM25 RRF fusion, MMR diversity, query rewrite/HyDE, cross-encoder reranking, GraphRAG 1-2 hop traversal, Self-RAG abstention, and Recall@k/MRR/NDCG@k evaluation.
   - 3-tier bi-temporal memory (`t_valid`/`t_invalid` edge invalidation) and harness engineering (80% compaction, 40k-protected sliding window, $2n$ loop detector, depth-1 read-only subagents).

3. **Durable Ingestion, Gemini Vision OCR & AST-Safe SQL (`services/ingestion`, `:8002`)**
   - Durable async job queue (idempotency keys, heartbeat leases, exponential backoff, DLQ), HMAC-SHA256 webhooks, and Kafka event bridge.
   - Gemini Vision OCR with normalized bounding boxes `[x1, y1, x2, y2]` and automatic HITL escalation below confidence threshold.
   - Messy CSV repair & quarantine gates, disposable DB migration rehearsal with rollback receipts, and Git-versioned YAML ontology + `sqlglot` AST policy compiler (SELECT-only, allowlists, fan-out join prevention, automatic tenant RLS `WHERE` injection, and `LIMIT` clamping).

4. **Real-Time Voice AI & Next.js Ops Console (`services/voice` `:8003`, `apps/web` `:3000`)**
   - Streaming WebSocket pipeline: Silero-compatible VAD -> Gemini STT (`gemini-3.5-transcribe`) -> Semantic Backchannel/Turn Detector -> Agent -> Gemini TTS (`gemini-3.8-flash-tts`), with `<100ms` barge-in queue flush and warm HITL handoff briefs.
   - Next.js TypeScript Ops Console with JWT login/register, Agent/RAG runner, SQL Workbench, HITL Queue, Voice WS tester, and Grafana/Prometheus links.

5. **Offline Evals, Drift Monitor, Trace Replay & AWS ECS (`evals/`, `benchmarks/`, `infra/ecs/`)**
   - `evals/drift.py`: PSI, two-sample KS, embedding-centroid cosine drift, schema failure delta, refusal rate delta.
   - `evals/gates.py`: anti-leakage split verification, trajectory loop gates, paired bootstrap 95% CI promotion gate with rollback digest.
   - `evals/replay.py`: `driftgate replay <trace_id>` CLI for cost/latency/output diffing.
   - `infra/ecs/task-definitions.json`: AWS ECS Fargate task definitions for all 5 services.

## Verified Metrics & Test Results

- **Full Test Suite (`pytest tests/unit tests/integration -v`):** **46/46 passed** (unit + integration + live Gemini completion/embedding).
- **Phase 1 Live Gateway Benchmark (`benchmarks/phase1_results.json`):** 6 live requests, 1 cache hit, `$0.000232` total cost vs `$0.006157` frontier-only baseline (`96.23%` savings).
- **Frontend Build (`apps/web`):** `tsc --noEmit` & `next build` passed with 0 errors.

## Quick Start

```bash
cp .env.example .env
# Set GEMINI_API_KEY and JWT_SECRET in .env
docker compose up -d
```
