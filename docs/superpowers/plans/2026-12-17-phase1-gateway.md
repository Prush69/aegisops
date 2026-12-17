# AegisOps Phase 1 — LLMOps Gateway & Observability Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify the production-ready, multi-tenant **DriftGate LLMOps Gateway** (`services/gateway`) with real PostgreSQL JWT/RBAC auth, Redis RPM/TPM rate limiting, two-phase `reserve`/`settle` cost governance, `pre/post_llm` guardrails, L1/L2 caching, complexity model routing, circuit-breaker failover, hedged retries, live Gemini multi-model execution (`google-genai`), OpenTelemetry spans, Prometheus/Grafana dashboards, Docker Compose, Locust load tests, and GitHub Actions CI.

**Architecture:** A modular async `FastAPI` service (`services/gateway`) sits behind `/auth/*`, `/v1/keys`, `/v1/chat/completions`, `/v1/embeddings`, and `/metrics`. PostgreSQL stores tenants, users, hashed virtual keys, spend ledgers, and trace spans; Redis handles atomic Lua token-bucket RPM/TPM limits, circuit-breaker state, and semantic/single-flight caches; Prometheus scrapes `/metrics` and Grafana visualizes latency, cost, cache hits, and error taxonomy.

**Tech Stack:** Python 3.11+, FastAPI, Uvicorn, Pydantic v2, `httpx`, `google-genai`, `asyncpg` / `SQLAlchemy[asyncio]`, `redis.asyncio`, `PyJWT`, `prometheus-client`, `opentelemetry-sdk`, `pytest`, `pytest-asyncio`, `locust`, Docker Compose, PostgreSQL 16, Redis 7, Prometheus, Grafana.

**Spec:** `docs/superpowers/specs/2026-12-17-aegisops-design.md`

## Global Constraints
- Python 3.11+ only; no Go, TypeScript, or Rust in `services/gateway`.
- Secrets live strictly in `.env` (gitignored); never commit `.env` or secret values.
- Real PostgreSQL + JWT/PBKDF2-SHA256 auth + RBAC (`admin`, `operator`, `analyst`, `viewer`); no fake single-token bypasses.
- Pure-logic unit tests run fast in-process; DB/Redis integration tests run against real Docker PostgreSQL 16 and Redis 7 (and GitHub Actions service containers).
- Live Gemini adapter uses `google-genai` (`gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gemini-4-argon`, `gemini-embedding-001` / `gemini-embedding-2`).

## Review Focus
- **Concurrent budget race condition:** 20 simultaneous `/v1/chat/completions` calls against a tight team budget must never overspend; `reserve` + `settle` must atomically lock holds and release unused amounts.
- **False-positive semantic cache collisions:** High-cosine queries with different entities, numbers, or negations (e.g., *"Approve invoice #102"* vs *"Reject invoice #102"*) must be rejected by Stage-2 verification.
- **Broken/rate-limited upstream failover:** A `5xx` storm or timeout on primary deployment must trip its Redis circuit breaker to `OPEN` and route subsequent requests to fallback without hanging.
- **Cross-tenant data isolation:** Tenant A's virtual key or JWT must never read Tenant B's traces, keys, or semantic cache entries.
- **Secret leakage in telemetry & guardrails:** API keys/PII in user prompts must be redacted before upstream dispatch and never written raw into OTel trace payloads.

---

### Task 1: Project Packaging, Settings, Pricing & Docker Observability Stack

**Files:**
- Create: `pyproject.toml`
- Create: `services/__init__.py`, `services/gateway/__init__.py`
- Create: `services/gateway/config.py`
- Create: `services/gateway/pricing.py`
- Create: `services/gateway/model_prices.json`
- Create: `Dockerfile`
- Create: `docker-compose.yml`
- Create: `infra/prometheus/prometheus.yml`
- Create: `infra/grafana/provisioning/datasources/prometheus.yml`
- Create: `infra/grafana/provisioning/dashboards/dashboards.yml`
- Create: `infra/grafana/dashboards/aegisops-gateway.json`
- Test: `tests/unit/test_pricing.py`

**Interfaces:**
- Produces: `Settings` (`get_settings()`), `ModelPricing` (`estimate_cost_usd(model, prompt_tokens, output_tokens, cached_tokens=0) -> float`).

- [ ] **Step 1: Write failing unit test `tests/unit/test_pricing.py`** verifying `estimate_cost_usd` computes input, cached-input discount, and output costs accurately and raises `KeyError` or falls back cleanly on unknown models.
- [ ] **Step 2: Run `pytest tests/unit/test_pricing.py -v`** -> Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement `pyproject.toml`, `config.py`, `model_prices.json`, `pricing.py`, `Dockerfile`, `docker-compose.yml`, and Prometheus/Grafana provisioning.**
- [ ] **Step 4: Run `pytest tests/unit/test_pricing.py -v`** -> Expected: PASS.
- [ ] **Step 5: Commit `chore: scaffold packaging, pricing, and observability docker stack`.**

---

### Task 2: PostgreSQL Schema, Real Multi-Tenant Auth (JWT + RBAC) & Virtual Keys

**Files:**
- Create: `services/gateway/db.py`
- Create: `services/gateway/auth.py`
- Test: `tests/unit/test_auth.py`
- Test: `tests/integration/test_auth_db.py`

**Interfaces:**
- Consumes: `Settings`
- Produces: SQLAlchemy async models (`Tenant`, `User`, `VirtualKey`, `SpendLedger`, `TraceSpan`), `init_db()`, `hash_password()`, `verify_password()`, `create_access_token()`, `decode_access_token()`, `authenticate_caller()` (supporting both `Bearer <jwt>` and `Bearer ags_<virtual_key>`), FastAPI router `/auth/register`, `/auth/login`, `/v1/keys`.

- [ ] **Step 1: Write failing tests (`tests/unit/test_auth.py`, `tests/integration/test_auth_db.py`)** covering password hashing, JWT claim round-trip, RBAC role enforcement (`viewer` cannot mint keys; `admin` can), and tenant isolation.
- [ ] **Step 2: Run `pytest tests/unit/test_auth.py -v`** -> Expected: FAIL.
- [ ] **Step 3: Implement `db.py` and `auth.py` using PBKDF2-HMAC-SHA256 + PyJWT + SHA-256 virtual-key digests.**
- [ ] **Step 4: Run unit & Postgres integration tests** -> Expected: PASS.
- [ ] **Step 5: Commit `feat(auth): add multi-tenant postgres schema, jwt rbac, and virtual keys`.**

---

### Task 3: Redis Atomic Rate Limiter & Two-Phase Cost Ledger (`reserve` → `settle`)

**Files:**
- Create: `services/gateway/rate_limiter.py`
- Create: `services/gateway/budget.py`
- Test: `tests/unit/test_budget.py`
- Test: `tests/integration/test_rate_limiter_redis.py`

**Interfaces:**
- Consumes: `redis.asyncio.Redis`, `SpendLedger`
- Produces: `RedisRateLimiter.check_and_consume(tenant_id, rpm_limit, tpm_limit, estimated_tokens) -> RateLimitResult`, `BudgetManager.reserve(tenant_id, request_id, amount_usd)`, `BudgetManager.settle(tenant_id, request_id, actual_usd)`, `BudgetManager.flush_loop()`.

- [ ] **Step 1: Write failing tests** for concurrent `reserve`/`settle` under tight caps (20 parallel tasks, 0 overruns), `actual > reserved` clamp/handling, and Redis Lua RPM/TPM burst rejection.
- [ ] **Step 2: Run `pytest tests/unit/test_budget.py -v`** -> Expected: FAIL.
- [ ] **Step 3: Implement `rate_limiter.py` (atomic Lua sliding-window/token-bucket) and `budget.py` (in-memory atomic lock + async batched Postgres flush).**
- [ ] **Step 4: Run unit & Redis integration tests** -> Expected: PASS.
- [ ] **Step 5: Commit `feat(gateway): add redis rpm/tpm limiter and two-phase budget ledger`.**

---

### Task 4: Pre/Post Guardrails & L1/L2 Caching (Semantic Gate + Prefix Optimizer)

**Files:**
- Create: `services/gateway/guardrails.py`
- Create: `services/gateway/cache.py`
- Test: `tests/unit/test_guardrails.py`
- Test: `tests/unit/test_cache.py`

**Interfaces:**
- Consumes: `redis.asyncio.Redis`
- Produces: `run_pre_llm_rails(messages) -> PreRailResult` (PII/secret redaction + injection screen), `run_post_llm_rails(text, response_schema, repair_fn) -> PostRailResult`, `optimize_prefix_order(messages, tools) -> list[dict]`, `SemanticCache.lookup(tenant_id, query, embedding) -> CacheHit | None`, `SemanticCache.store(...)` (with Stage-2 entity/number/negation equivalence gate + single-flight lock).

- [ ] **Step 1: Write failing tests** verifying PII/key redaction (`sk-...`, emails, phones), injection blocking, Stage-2 semantic cache rejection on mismatched numbers/negations (*"Approve #102"* vs *"Reject #102"*), and static-prefix ordering.
- [ ] **Step 2: Run `pytest tests/unit/test_guardrails.py tests/unit/test_cache.py -v`** -> Expected: FAIL.
- [ ] **Step 3: Implement `guardrails.py` and `cache.py`.**
- [ ] **Step 4: Run tests** -> Expected: PASS.
- [ ] **Step 5: Commit `feat(gateway): add pii/injection guardrails and two-stage semantic cache`.**

---

### Task 5: Complexity Model Router, Circuit Breakers, Hedged Retries & Live Providers

**Files:**
- Create: `services/gateway/router.py`
- Create: `services/gateway/resilience.py`
- Create: `services/gateway/providers/__init__.py`
- Create: `services/gateway/providers/base.py`
- Create: `services/gateway/providers/gemini.py`
- Create: `services/gateway/providers/openai_compat.py`
- Create: `services/gateway/providers/anthropic_adapter.py`
- Create: `services/gateway/providers/bedrock_adapter.py`
- Test: `tests/unit/test_router_resilience.py`
- Test: `tests/integration/test_gemini_live.py`

**Interfaces:**
- Consumes: `Settings`, `ModelPricing`
- Produces: `ComplexityRouter.select_route(messages, policy, alpha) -> RoutePlan`, `CircuitBreakerManager`, `execute_with_failover_and_hedge(...)`, `ProviderAdapter` (`complete`, `stream`, `embed`).

- [ ] **Step 1: Write failing unit tests** for deterministic fast-path, complexity scoring, Pareto threshold routing, circuit breaker `CLOSED → OPEN → HALF-OPEN` transitions, and hedged request winner selection.
- [ ] **Step 2: Run `pytest tests/unit/test_router_resilience.py -v`** -> Expected: FAIL.
- [ ] **Step 3: Implement `router.py`, `resilience.py`, and provider adapters (`gemini.py` using `google-genai` SDK).**
- [ ] **Step 4: Run unit tests + live Gemini multi-model smoke test (`gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gemini-embedding-001`)** -> Expected: PASS.
- [ ] **Step 5: Commit `feat(routing): add complexity router, circuit breakers, hedging, and live gemini adapters`.**

---

### Task 6: FastAPI Gateway Endpoints, Non-Blocking OTel Collector & Prometheus `/metrics`

**Files:**
- Create: `services/gateway/telemetry.py`
- Create: `services/gateway/app.py`
- Create: `services/gateway/main.py`
- Test: `tests/integration/test_gateway_e2e.py`

**Interfaces:**
- Consumes: All gateway components from Tasks 1–5
- Produces: `create_app() -> FastAPI` exposing `/health`, `/auth/register`, `/auth/login`, `/v1/keys`, `/v1/chat/completions` (streaming SSE + JSON), `/v1/embeddings`, `/v1/traces`, `/metrics`.

- [ ] **Step 1: Write failing E2E integration tests** covering auth -> key mint -> `/v1/chat/completions` -> cache hit -> budget deduction -> `/v1/traces` -> `/metrics` Prometheus exposition.
- [ ] **Step 2: Run `pytest tests/integration/test_gateway_e2e.py -v`** -> Expected: FAIL.
- [ ] **Step 3: Implement `telemetry.py` (async `asyncio.Queue` batch span writer + `prometheus_client` counters/histograms), `app.py`, and `main.py`.**
- [ ] **Step 4: Run full unit + Docker Compose integration tests** -> Expected: PASS.
- [ ] **Step 5: Commit `feat(gateway): wire fastapi endpoints, otel trace collector, and prometheus metrics`.**

---

### Task 7: Locust Load Suite, Live Benchmark Runner & GitHub Actions CI

**Files:**
- Create: `benchmarks/locustfile.py`
- Create: `benchmarks/run_phase1_eval.py`
- Create: `.github/workflows/ci.yml`
- Create: `README.md`

- [ ] **Step 1: Implement `locustfile.py` (20-RPS mixed workload + fault tests) and `run_phase1_eval.py` (measures real Gemini routing savings, cache hit rate, and latency).**
- [ ] **Step 2: Implement `.github/workflows/ci.yml` (Postgres 16 + Redis 7 service containers running `pytest`).**
- [ ] **Step 3: Bring up Docker Compose (`Postgres + Redis + Gateway + Prometheus + Grafana`), run full `pytest`, run live Gemini benchmark + Locust burst, and verify zero errors.**
- [ ] **Step 4: Commit & push Phase 1 to GitHub (`Prush69/aegisops`).**
