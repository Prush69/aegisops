# AegisOps — Autonomous Enterprise Operations & LLMOps Platform

**AegisOps** is an end-to-end, Dockerized Enterprise AI Operations & LLMOps platform built in Python + TypeScript.

## Phase 1 (Implemented): DriftGate LLMOps Gateway & Observability Core

* **OpenAI-Compatible Gateway (`services/gateway`):** `/v1/chat/completions` (SSE + unary JSON), `/v1/embeddings`, `/v1/traces`, `/v1/budget`, `/metrics`.
* **Real Multi-Tenant Auth & RBAC:** PostgreSQL `tenants`, `users`, and SHA-256 `virtual_keys` with JWT (`admin`, `operator`, `analyst`, `viewer`).
* **Redis RPM/TPM Rate Limiting & Two-Phase Budgets:** Atomic Lua sliding-window limiters + `reserve` / `settle` cost ledger with async batched DB writes.
* **Pre/Post Guardrails:** Deterministic PII/API-key redaction, prompt-injection screening, and Pydantic schema validation with bounded repair.
* **L1/L2 Caching:** Static-prefix KV prompt ordering + 2-stage semantic cache (cosine similarity + Stage-2 entity/number/polarity equivalence gate).
* **Routing & Resilience:** Complexity Pareto router (`gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gemini-4-argon`), circuit breakers (`CLOSED`/`OPEN`/`HALF-OPEN`), hedged tail-latency requests, and pluggable Anthropic/OpenAI/Azure/Bedrock adapters.
* **Observability:** Non-blocking `asyncio.Queue` OTel span collector + Prometheus + pre-provisioned Grafana dashboard.

## Quick Start

```bash
cp .env.example .env
# Add GEMINI_API_KEY to .env
docker compose up --build
```

Run tests locally:

```bash
pytest tests/unit tests/integration -v
```
