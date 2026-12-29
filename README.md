# AegisOps — Autonomous Enterprise Operations & LLMOps Platform

> **Multi-tenant B2B AI Operations, LLMOps Gateway, LangGraph + Google ADK Multi-Agent Runtime, 11-Layer SOTA RAG, AST-Safe Text-to-SQL, Real-Time Voice AI, and Offline Eval/Drift Control Plane.**

AegisOps solves the five production failure modes of enterprise AI systems—**runaway token costs, single-provider outages, undebuggable agent loops, stale/hallucinated RAG or unsafe Text-to-SQL, and silent prompt/model regressions**—inside one containerized, end-to-end platform anchored on **Enterprise Invoice/Contract Triage & Revenue Analytics**.

---

## Verified Results & Benchmarks

All metrics below are reproducible from `pytest` and the committed scripts in [`benchmarks/`](benchmarks/):

| Benchmark / Verification | Result | Source |
|---|---|---|
| **Full Automated Test Suite** | **49 / 49 passed** (`8.29s`) — unit, E2E, and live Gemini API tests | [`tests/`](tests/) |
| **LLMOps Gateway Cost Savings (Live Gemini)** | **96.23% cost reduction** (`$0.000232` vs `$0.006157` frontier baseline; `16.67%` cache hit rate across 6 live calls) | [`benchmarks/phase1_results.json`](benchmarks/phase1_results.json) |
| **11-Layer Hybrid RAG Evaluation** | **Recall@3 = 1.00**, **MRR = 1.00**, `abstained = false` | [`benchmarks/full_eval_results.json`](benchmarks/full_eval_results.json) |
| **AST-Safe SQL Injection & Fan-Out Gate** | **100% block rate** across `DELETE`, unauthorized columns, `UNION`, and `one_to_many` fan-out joins | [`benchmarks/full_eval_results.json`](benchmarks/full_eval_results.json) |
| **CI Promotion Gate (Paired Bootstrap 95% CI)** | **+0.27 mean improvement** (`0.63 → 0.90`, `promote: true`, `rollback_digest: rb_7bf44ffb74a82a6a`) | [`benchmarks/full_eval_results.json`](benchmarks/full_eval_results.json) |
| **Voice AI Barge-In Flush Latency** | **`<100ms` outbound TTS queue flush** verified in WebSocket E2E tests | [`tests/integration/test_voice_e2e.py`](tests/integration/test_voice_e2e.py) |
| **Next.js TypeScript Ops Console Build** | **`tsc --noEmit` & `next build` passed** with **0 errors** | [`apps/web/`](apps/web/) |

---

## System Architecture

```mermaid
flowchart LR
  Web["Next.js 15 Ops Console (:3000)"] --> GW["LLMOps Gateway (:8000)"]
  Voice["Voice AI WS (:8003)\nSilero VAD · Gemini STT/TTS"] --> Agent["Agent Runtime (:8001)\nLangGraph + ADK · 11-Layer RAG"]
  Web --> Agent
  Web --> Ingest["Ingestion & SQL (:8002)\nOCR · CSV Repair · sqlglot RLS"]
  Agent --> GW
  GW --> Redis["Redis 7\nToken Buckets · Budget Holds · Semantic Cache"]
  GW --> PG["PostgreSQL 16\nTenants · Users · Virtual Keys · Traces"]
  Agent --> Qdrant["Qdrant\nDense + BM25 Hybrid + ACL Filters"]
  Ingest --> dbt["dbt ELT Models\nstg_invoices → fct_tenant_revenue"]
  GW --> Prom["Prometheus (:9090) & Grafana (:3001)"]
  Evals["Offline Evals & Drift Monitor\ndriftgate replay · PSI/KS · Bootstrap CI"] -.-> GW
```

---

## Core Planes & Engineering Depth

### 1. LLMOps Gateway & Observability (`services/gateway`, `:8000`)
- **Real Multi-Tenant Auth & RBAC:** PostgreSQL `tenants`, `users` (PBKDF2-SHA256), and `virtual_keys` tables with JWT claims (`admin`, `operator`, `analyst`, `viewer`) propagated across all services ([`auth.py`](services/gateway/auth.py), [`db.py`](services/gateway/db.py)).
- **Two-Phase Cost Governance & Rate Limiting:** Atomic Redis `DECRBY` budget reservation (`reserve` → `settle`) prevents concurrent spend overruns alongside per-team RPM/TPM token buckets ([`budget.py`](services/gateway/budget.py), [`rate_limiter.py`](services/gateway/rate_limiter.py)).
- **2-Stage Caching & Routing:** Prefix-ordered prompt caching + semantic cache with numeric/polarity contradiction guards ([`cache.py`](services/gateway/cache.py)); complexity-based routing across `gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gemini-4-argon`, OpenAI/Azure, Anthropic, AWS Bedrock, and self-hosted `vLLM` ([`router.py`](services/gateway/router.py), [`vllm_adapter.py`](services/gateway/providers/vllm_adapter.py)).
- **Resilience & Guardrails:** Circuit breakers (`CLOSED → OPEN → HALF-OPEN`), hedged tail-latency requests, PII/secret redaction, prompt-injection screening, OpenTelemetry spans, Prometheus `/metrics`, and Governance Risk Registry ([`resilience.py`](services/gateway/resilience.py), [`guardrails.py`](services/gateway/guardrails.py), [`governance.py`](services/gateway/governance.py)).

### 2. Multi-Agent Runtime, 11-Layer RAG & Bi-Temporal Memory (`services/agent_runtime`, `:8001`)
- **LangGraph + Google ADK Orchestration:** 5-node Supervisor/Triage, RAG Researcher, Data/SQL, MCP Action (`fastmcp`), and Verification Critic graph with Shared Blackboard, HITL pause/resume interrupts, depth-1 read-only subagents, and an ADK-compatible `ADKAgentSpec` ([`graph.py`](services/agent_runtime/graph.py), [`adk_agent.py`](services/agent_runtime/adk_agent.py)).
- **11-Layer SOTA RAG:** Content-addressed SHA-256 ingestion, contextual hierarchical chunking, parent-child retrieval, Qdrant tenant ACL pre-filtering, dense+BM25 RRF fusion, MMR diversity, query rewrite/HyDE, cross-encoder reranking, GraphRAG 1–2 hop traversal, Self-RAG abstention, and Recall@k/MRR/NDCG@k evaluation ([`rag/pipeline.py`](services/agent_runtime/rag/pipeline.py)).
- **Memory & Harness Engineering:** MemGPT-style pinned working blocks + bi-temporal entity graph (`t_valid`/`t_invalid`), 80%-window 7-section compaction, 40k-protected sliding window, and $2n$ cycle loop detector ([`memory/bitemporal.py`](services/agent_runtime/memory/bitemporal.py), [`harness/loop_detector.py`](services/agent_runtime/harness/loop_detector.py)).

### 3. Durable Ingestion, Gemini Vision OCR, dbt & AST-Safe SQL (`services/ingestion`, `:8002`)
- **Durable Async Workers & Connectors:** Idempotent job queue with heartbeat leases and DLQ, HMAC-SHA256 webhooks, Kafka event bridge, Slack/Teams HITL cards, and an exportable n8n workflow ([`worker.py`](services/ingestion/worker.py), [`events.py`](services/ingestion/events.py), [`connectors.py`](services/ingestion/connectors.py), [`n8n_aegisops_hitl_workflow.json`](infra/connectors/n8n_aegisops_hitl_workflow.json)).
- **Multimodal Vision OCR & Messy Data:** Gemini Vision OCR extracting normalized `[x1, y1, x2, y2]` bounding boxes with automatic HITL escalation below `0.85` confidence; CSV repair/quarantine gates, dbt ELT models (`stg_invoices` → `fct_tenant_revenue`), and disposable DB migration rehearsal with rollback receipts ([`ocr.py`](services/ingestion/ocr.py), [`repair.py`](services/ingestion/repair.py), [`infra/dbt/`](infra/dbt/), [`migrations.py`](services/ingestion/migrations.py)).
- **AST-Verified Text-to-SQL:** Git-versioned YAML ontology + `sqlglot` AST compiler enforcing `SELECT`-only, table/column allowlists, `one_to_many` fan-out join prevention, automatic tenant RLS `WHERE` injection, and `LIMIT` clamping ([`sql_policy.py`](services/ingestion/sql_policy.py), [`ontology.yaml`](services/ingestion/ontology.yaml)).

### 4. Real-Time Voice AI (`services/voice`, `:8003`) & Next.js Ops Console (`apps/web`, `:3000`)
- **Voice AI Pipeline:** WebSocket streaming (`SileroVADAdapter` → `GeminiSTTAdapter` / Deepgram → `SemanticTurnDetector` backchannel vs. barge-in → `GeminiTTSAdapter` / ElevenLabs) with `<100ms` audio queue flush and warm HITL handoff briefs ([`pipeline.py`](services/voice/pipeline.py), [`vad.py`](services/voice/vad.py)).
- **Next.js 15 TypeScript Ops Console:** Real JWT login/register, Agent & RAG runner, `sqlglot` SQL Workbench, HITL Escalation Queue, Voice WebSocket tester, and Grafana/Prometheus links ([`page.tsx`](apps/web/src/app/page.tsx)).

### 5. Offline Evals, Drift Monitor, Trace Replay & Cloud Infra (`evals/`, `infra/`)
- **Eval & Drift Control Plane:** `driftgate replay <trace_id>` CLI for cost/latency/output diffing, PSI/KS/centroid-cosine drift monitor, anti-leakage checks, trajectory loop gates, and paired bootstrap 95% CI promotion gates ([`evals/replay.py`](evals/replay.py), [`evals/drift.py`](evals/drift.py), [`evals/gates.py`](evals/gates.py), [`evals/tuning.py`](evals/tuning.py)).
- **Deployment & Governance:** Docker Compose, AWS ECS Fargate task definitions ([`infra/ecs/`](infra/ecs/task-definitions.json)), Kubernetes manifests ([`infra/k8s/`](infra/k8s/aegisops-manifests.yaml)), CI workflow ([`infra/ci/ci.yml`](infra/ci/ci.yml)), OWASP LLM Top 10 threat model, and Model Card ([`docs/governance/`](docs/governance/)).

---

## Repository Structure

```text
aegisops/
├── apps/web/               # Next.js 15 TypeScript Ops Console
├── services/
│   ├── gateway/            # LLMOps Gateway, auth/RBAC, budget, cache, router, governance
│   ├── agent_runtime/      # LangGraph + ADK agents, 11-layer RAG, bi-temporal memory, harness
│   ├── ingestion/          # Durable worker, Gemini Vision OCR, CSV repair, sqlglot RLS, Slack/n8n
│   └── voice/              # WebSocket Voice AI (VAD, turn detection, STT/TTS, barge-in)
├── evals/                  # Drift monitor (PSI/KS), CI gates, SFT distillation, driftgate CLI
├── benchmarks/             # Reproducible live Gemini, Locust, and serving comparison benchmarks
├── infra/                  # Docker Compose, ECS, Kubernetes, dbt, n8n, Prometheus, Grafana, CI
├── docs/                   # Design specs, phase plans, OWASP LLM threat model, CV Master Guide
└── tests/                  # 49 unit + E2E integration tests
```

---

## Quick Start

### Run Full Test Suite Locally
```bash
python -m venv .venv
.venv\Scripts\activate      # or: source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/unit tests/integration -v
```

### Run Full Stack with Docker Compose
```bash
cp .env.example .env
# Set GEMINI_API_KEY and JWT_SECRET in .env
docker compose up -d
```

### Run Trace Replay & Eval Benchmarks
```bash
python -m evals.replay replay <trace_id> --model gemini-3.5-flash-lite
python -m benchmarks.run_full_eval
```
