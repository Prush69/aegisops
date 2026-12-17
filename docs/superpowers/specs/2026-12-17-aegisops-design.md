# AegisOps — Autonomous Enterprise Operations & LLMOps Platform Design Spec

**Date:** 2026-12-17  
**Workspace:** `C:\Users\acer\.gemini\antigravity\scratch\aegisops`  
**Target Domain:** Multi-Tenant B2B Enterprise Operations, Support, Document Workflows & Revenue Analytics

---

## 1. Intent & Why

Product teams building AI features routinely fail in production across five seams: runaway token costs, single-provider outages, undebuggable agent loops, stale/hallucinated RAG or unsafe Text-to-SQL, and unvalidated prompt/model changes causing silent regressions.

**AegisOps** solves all five inside one cohesive, Dockerized platform built from first principles:
- Every LLM, embedding, and vision call routes through a custom **LLMOps Gateway** (rate limiting, two-phase `reserve`/`settle` cost governance, complexity model routing, static-prefix KV + 2-stage semantic caching, `pre/post_llm` guardrails, circuit-breaker failover, hedged tail-latency requests, and non-blocking OpenTelemetry + Prometheus/Grafana metrics).
- A **Stateful Multi-Agent & Real-Time Voice Runtime** (LangGraph supervisor + specialized workers + depth-1 subagents + MCP tools + 3-tier MemGPT/bi-temporal memory + 80% compaction/40k pruning + $2n$ loop detection + Silero VAD/STT/TTS barge-in + HITL escalation) executes customer workflows on top of the gateway.
- An **FDE Data, Multimodal & AST-SQL Ingestion Engine** (Celery + Redis durable jobs, Kafka event streams, HMAC webhooks, Gemini Vision OCR with bounding boxes, CSV quarantine gates, **11-layer SOTA RAG** in Qdrant, `sqlglot` AST-verified Text-to-SQL with tenant RLS, and disposable snapshot migration rehearsal) feeds clean knowledge and relational data into the agents.
- An **Offline Eval, Trace Replay & Drift CI Plane** (`trace_id` replay, PSI/KS + embedding-centroid drift monitoring, anti-leakage split checks, RAG + trajectory evals, paired bootstrap 95% CI promotion gates, Locust load tests, Pytest + GitHub Actions) continuously tests and gates deployments.
- A **Next.js (TypeScript) Ops Console** provides a live streaming chat/voice interface, HITL escalation queue, trace replay explorer, SQL workbench, and telemetry overview.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **End-to-End Closed Loop:** All 4 layers share real schemas, trace IDs, and data contracts in one monorepo runnable via `docker compose up` (and locally with SQLite fallback for fast unit/CI tests).
2. **Real Live Gemini Execution + Multi-Provider Abstraction:** Route live requests across multiple Gemini model tiers (`gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gemini-4-argon`, `gemini-embedding-001` / `gemini-embedding-2`) via `google-genai`, while providing pluggable HTTP adapters for OpenAI / Azure OpenAI, Anthropic Claude, and AWS Bedrock.
3. **Zero Unverified Claims:** Every CV/referral metric comes from reproducible benchmark scripts (`Pytest`, `Locust`, held-out RAG/agent eval datasets, injected drift/attack suites) committed in `benchmarks/`.
4. **Deployment-Ready:** Production `Dockerfile`s, `docker-compose.yml`, `.env.example`, GitHub Actions CI, and AWS ECS task definitions.

### Non-Goals
- Training/pre-training LLM weights from scratch or GPU cluster ZeRO sharding (pure software/FDE/LLMOps scope).
- Heavy Kubernetes Helm charts (Docker Compose + AWS ECS covers container orchestration cleanly).
- Multi-machine consensus (e.g., Raft/Paxos); Redis + PostgreSQL provide single-cluster coordination.

### Anti-Goals
- Never expose raw `.env` secrets or allow unauthenticated public proxy abuse in deployment configs.
- Never hide core routing, semantic cache verification, two-phase spend ledgers, AST SQL policy checks, or eval gates behind opaque black-box frameworks like `litellm`.
- Never allow raw LLM-generated SQL strings to touch PostgreSQL without `sqlglot` AST inspection and RLS predicate injection.

---

## 3. Architectural Approaches Considered

1. **Approach 1 (Selected): Modular Custom Python Core + Next.js Console in One Monorepo (`aegisops/`)**
   - Build the Gateway, Agent/Voice runtime, 11-layer RAG, AST-SQL engine, and Eval/Drift CI cleanly in Python (`FastAPI`, `LangGraph`, `httpx`, `sqlglot`, `Qdrant`, `Redis`, `PostgreSQL`, `Celery`, `Kafka`), plus a thin `Next.js` (TypeScript) Ops Console.
   - *Why:* Complete ownership of every algorithm for deep technical interviews, strict separation between online data plane and offline eval plane, and one-command Docker reproducibility.
2. **Approach 2: Off-the-Shelf Wrapper (`LiteLLM` + `Opik` + `DeepEval`)**
   - Rejected: hides routing, semantic cache gates, spend accounting, and drift detection behind third-party library internals.
3. **Approach 3: Micro-Repo Polyglot Split with Full Terraform EKS**
   - Rejected: slows local testing and breaks easy `docker compose up` reviewer onboarding.

---

## 4. Phased Delivery & Subsystem Boundaries

Because this is a full multi-plane platform, each phase is planned, built, and verified with its own test suite before moving to the next:

### Phase 1 — LLMOps Gateway & Observability Core (`services/gateway`)
- **OpenAI-Compatible Ingress (`POST /v1/chat/completions`, `POST /v1/embeddings`):** Assigns W3C `trace_id`/`span_id`, authenticates virtual team keys, supports SSE streaming and unary JSON.
- **Distributed Rate Limits (`Redis`):** Atomic per-team RPM/TPM token buckets (`429` + `Retry-After` on burst).
- **Two-Phase Cost Ledger (`reserve` → `settle`):** Estimates worst-case cost from `model_prices.json`, atomically locks a hold (`spent + sum(holds) + estimate <= limit`), settles actual cost post-call, and flushes ledger records asynchronously via background batch writer (SQLite in unit/local mode, PostgreSQL in Docker/prod).
- **Pre/Post Guardrails (`pre_llm`, `post_llm`):** Deterministic regex PII/secret redaction (`email`, `phone`, `API keys`) + prompt-injection screening prior to upstream calls; Pydantic schema validation + bounded repair (`max_retries=2`) post-response.
- **L1/L2 Caching:**
  - *L1 Semantic Cache:* Normalizes query, embeds, retrieves top candidates (`cosine >= threshold`), and runs a Stage-2 lexical/entity/negation equivalence gate (preventing false hits across distinct numbers/actions) backed by Redis/in-memory dual cache + single-flight coalescing.
  - *L2 Prefix KV Cache Optimizer:* Canonically orders static system prompt + tools first and dynamic turn context last to maximize provider-side `cached_tokens`.
- **Complexity Model Routing & Resilient Execution:**
  - Deterministic non-LLM fast path + heuristic/score router (`alpha` Pareto threshold) routing simple requests to fast/cheap tiers (`gemini-3.5-flash-lite`) and complex/tool-heavy requests to frontier tiers (`gemini-3.8-flash` / `gemini-4-argon`), with cascade escalation on low confidence/schema failure.
  - Per-deployment Circuit Breakers (`CLOSED` → `OPEN` → `HALF-OPEN`), failover chain across configured providers (`Gemini`, `Anthropic`, `OpenAI/Azure`, `AWS Bedrock`), exponential backoff + jitter on `429`/transient network faults, and hedged tail-latency requests (`asyncio.wait(..., FIRST_COMPLETED)` canceling loser).
- **Telemetry:** Non-blocking `asyncio.Queue` batching `gen_ai.*` OTel spans to trace store + Prometheus metrics (`/metrics`) + pre-provisioned Grafana dashboard (`infra/grafana/`).

### Phase 2 — Stateful Multi-Agent Runtime & 11-Layer SOTA RAG (`services/agent_runtime`)
- **All 11 RAG Layers:**
  1. Content-addressed ingestion (SHA-256 dedup, versioning, deletion tracking)
  2. Structural/contextual chunking (tables/headings/offsets + contextual document headers prepended pre-embedding)
  3. Parent-child (small-to-big) hierarchical indexing
  4. Tenant ACL & metadata pre-filtering in Qdrant
  5. Hybrid retrieval (dense + BM25 sparse) merged via Reciprocal Rank Fusion (RRF)
  6. MMR diversity & per-source caps
  7. Query rewriting, HyDE & multi-hop decomposition
  8. Cross-encoder reranking (`top-50 → top-5`)
  9. Hybrid GraphRAG traversal (1–2 hop over PostgreSQL bi-temporal entity graph)
  10. Self-RAG reflection & explicit abstention on low evidence
  11. Full RAG evaluation integration (Recall@k, MRR, NDCG@k, sentence citation support)
- **LangGraph Multi-Agent Orchestration:**
  - 5 specialized nodes (`Supervisor/Triage`, `RAG Researcher`, `Data/SQL Agent`, `MCP Action Agent`, `Verification Critic`) + PostgreSQL/SQLite checkpointer + **Shared Blackboard** + HITL pause/resume interrupts.
  - Depth-1 read-only subagents (`codebase_investigator`, `doc_auditor`) with cloned `allowed_tools` + timeouts.
  - **MCP Client & Registry:** `fastmcp` stdio/SSE connectors namespaced as `server__tool`.
  - **3-Tier Memory Architecture:** MemGPT-style pinned working blocks + Redis episodic cache + bi-temporal entity graph (`t_valid`/`t_invalid` edge invalidation).
  - **Harness Engineering:** 80%-window 7-section compaction, 40k-protected sliding-window tool pruning, $2n$ cycle loop detector, and capability allowlists.

### Phase 3 — FDE Data, Multimodal OCR & AST-Safe SQL Engine (`services/ingestion`)
- **Durable Async Workflows:** Celery + Redis workers (heartbeat leases, idempotency keys, DLQ), HMAC-signed webhook receiver, and Kafka consumer pipeline.
- **Multimodal Document AI:** Gemini Vision OCR extracting structured invoice/contract fields with bounding-box coordinates (`[x1, y1, x2, y2]`) + S3/local artifact storage + HITL low-confidence review queue.
- **Messy Data & AST-Verified SQL:** CSV repair & schema quarantine gates, Git-versioned YAML/JSON ontology + semantic join-graph (preventing fan-out double-counting), **`sqlglot` AST policy compiler** (`SELECT`-only, table/column allowlists, injected tenant RLS `WHERE`, `LIMIT`), and disposable snapshot DB migration rehearsal + rollback receipts.

### Phase 4 — Real-Time Voice Plane & Next.js Ops Console (`services/voice`, `apps/web`)
- **Voice AI Runtime:** WebSocket streaming pipeline (`Silero VAD → Streaming STT → Semantic Backchannel/Turn Detector → Agent Runtime → Streaming TTS`) with `<100ms` barge-in queue flush, declarative YAML flow specs, and warm HITL handoff briefs.
- **Next.js (TypeScript) Ops Console:** Live streaming chat & voice tester, HITL approval/escalation queue (for agent pauses, OCR low-confidence fields, and SQL results), OTel trace waterfall & replay view, RAG source-citation viewer, and embedded Prometheus/Grafana metrics link.

### Phase 5 — Offline Eval, Drift Monitor, CI/CD & Benchmarks (`evals/`, `benchmarks/`, `infra/`)
- **Trace Replay CLI (`driftgate replay <trace_id>`):** Replays captured production requests against candidate prompts/models and diffs cost, latency, and output.
- **Drift Monitor:** Detects PSI/KS latency & length shifts, embedding-centroid cosine drift, schema failure spikes, and refusal-rate changes against golden windows.
- **Eval-Driven CI Gates (`Pytest` + `GitHub Actions`):** Anti-leakage split verification, deterministic + schema checks, RAG Recall/MRR/NDCG + citation judge, agent trajectory/loop checks, paired bootstrap 95% CI promotion gate with rollback digest.
- **Load & Referral Package:** `Locust` load suite (`20+ RPS` + fault injection), reproducible benchmark runner populating real metrics, AWS ECS task definitions (`infra/ecs/`), and crisp `README.md` with architecture diagrams.

---

## 5. Security, Testing & Verification Contracts

- **Secrets:** Stored solely in `.env` (gitignored); `.env.example` documents placeholders. Never commit `.env` or secret tokens.
- **Real Multi-Tenant Auth & RBAC:** Real `tenants`, `users` (hashed passwords via Argon2/PBKDF2), and `virtual_keys` tables in PostgreSQL. JWT access tokens carry `(user_id, tenant_id, role)` claims across the Next.js Ops Console and all Python services, propagating into Gateway budgets/rate limits, Qdrant payload ACL filters, and `sqlglot` RLS `WHERE` predicates.
- **Voice STT/TTS:** Modular `Silero VAD → Streaming STT → Semantic Turn Detector → Agent Runtime → Streaming TTS` pipeline runs live out-of-the-box using `GEMINI_API_KEY` (`gemini-3.5-transcribe` + `gemini-3.8-flash-tts`), with `Deepgram` and `ElevenLabs` supported as pluggable adapters.
- **Trace Replay:** Persist redacted `/v1/chat/completions` payloads and non-mutating tool/RAG step snapshots so `driftgate replay` supports both single LLM-call replay and safe multi-agent trajectory replay without re-firing mutating tools.
- **Testing & CI:** Pure-logic unit tests (budget math, routing heuristics, AST rules, drift stats, bootstrap gates) run fast in-process with `pytest`; database/cache/vector/integration tests run against real containerized PostgreSQL, Redis, and Qdrant via `docker-compose.yml` and GitHub Actions service containers. Live benchmark scripts (`benchmarks/`) execute real calls through `GEMINI_API_KEY`.
- **Interface Stability:** Every phase produces runnable services, `Pytest` tests, and typed Pydantic/OpenAPI schemas before starting the next phase.
