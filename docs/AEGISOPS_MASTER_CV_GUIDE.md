# AegisOps — Master CV & Interview Reference Guide

Use this document to generate tailored, ATS-optimized CV bullet points and prepare for deep technical interviews across **AI Engineer**, **GenAI Engineer**, **Forward Deployed Engineer (FDE)**, **LLMOps / AI Platform Engineer**, and **Full-Stack AI Engineer** roles.

> **Golden Rule:** Every metric listed here is verified in [`benchmarks/`](../benchmarks/) or [`tests/`](../tests/). Never invent numbers—cite only the verified figures below.

---

## 1. Verified Metrics Bank (100% Reproducible)

- **Test Coverage & Reliability:** `49/49` automated Pytest unit + E2E integration tests passing in `8.29s` (including live `google-genai` completion & embedding calls), plus `0`-error Next.js 15 TypeScript production build (`tsc --noEmit` + `next build`).
- **Gateway Cost Optimization:** `96.23%` cost reduction (`$0.000232` vs `$0.006157` frontier baseline) with `16.67%` semantic/prefix cache hit rate in live Gemini benchmark (`benchmarks/phase1_results.json`).
- **11-Layer Hybrid RAG Accuracy:** `Recall@3 = 1.00`, `MRR = 1.00`, `abstained = false` on enterprise policy retrieval (`benchmarks/full_eval_results.json`).
- **Text-to-SQL Security:** `100%` block rate against `DELETE`, unauthorized column access, `UNION` injection, and `one_to_many` fan-out double-counting joins via `sqlglot` AST policy compilation (`benchmarks/full_eval_results.json`).
- **Eval-Driven Promotion Gate:** `+0.27` mean score improvement (`0.63 → 0.90`) verified via paired bootstrap 95% CI with deterministic rollback digest (`rb_7bf44ffb74a82a6a`).
- **Real-Time Voice AI:** `<100ms` outbound TTS queue flush on user barge-in verified in WebSocket E2E tests (`tests/integration/test_voice_e2e.py`).

---

## 2. Role-Tailored CV Bullet Banks (Copy, Mix & Tailor to Any JD)

### Track A: AI Engineer / GenAI Engineer
- Architected **AegisOps**, a multi-tenant LLMOps & Agentic AI platform (`FastAPI`, `LangGraph`, `Next.js`, `PostgreSQL`, `Redis`, `Qdrant`), reducing live inference spend by **96.23%** (`$0.000232` vs `$0.006157` baseline) via complexity routing and 2-stage semantic/prefix caching.
- Engineered an **11-layer SOTA RAG pipeline** (contextual hierarchical chunking, Qdrant tenant ACL pre-filtering, dense+BM25 RRF fusion, MMR, HyDE, cross-encoder reranking, GraphRAG, Self-RAG abstention), achieving **1.00 Recall@3** and **1.00 MRR**.
- Built stateful **LangGraph** & **Google ADK** multi-agent workflows with `fastmcp` tool isolation, bi-temporal entity memory (`t_valid`/`t_invalid`), 80%-window compaction, $2n$ loop detection, and human-in-the-loop (HITL) pause/resume interrupts.
- Implemented offline eval & drift CI gates (`PSI/KS`, centroid cosine drift, anti-leakage checks, `driftgate replay` CLI, and paired bootstrap 95% CI promotion gates catching regressions before release), backed by **49/49 passing Pytest suites**.

### Track B: Forward Deployed Engineer (FDE)
- Delivered an end-to-end **Enterprise Invoice Triage & Revenue Ops** platform integrating HMAC-SHA256 webhooks, Kafka event streams, `n8n` workflows, Slack/MS Teams HITL approval cards, and a **Next.js 15 (TypeScript)** Ops Console.
- Built a **Gemini Vision OCR** & messy CSV repair pipeline extracting normalized `[x1, y1, x2, y2]` bounding boxes, quarantining malformed rows, routing `<0.85` confidence fields to HITL review, and transforming clean data via **dbt** (`stg_invoices` → `fct_tenant_revenue`).
- Designed a **`sqlglot` AST policy compiler** over a Git-versioned YAML ontology that blocks **100%** of mutation/`UNION`/fan-out-join queries while automatically injecting tenant Row-Level Security (`WHERE tenant_id = ...`) predicates.
- Added disposable DB migration rehearsal with automated schema assertions and rollback receipts alongside Docker Compose, Kubernetes, and AWS ECS Fargate deployment manifests.

### Track C: LLMOps / AI Infrastructure Engineer
- Built a custom OpenAI-compatible **LLMOps Gateway** (`FastAPI`, `Redis`, `PostgreSQL`, `OpenTelemetry`, `Prometheus/Grafana`) supporting Gemini (`3.5-flash-lite`, `3.8-flash`, `4-argon`), Anthropic, OpenAI/Azure, AWS Bedrock, and self-hosted **vLLM**.
- Implemented atomic two-phase Redis `DECRBY` budget reservation (`reserve` → `settle`), per-team RPM/TPM token buckets, circuit breakers, hedged tail-latency requests, and PII/prompt-injection guardrails.
- Created a teacher-student **SFT/LoRA distillation pipeline** (`evals/tuning.py`) and statistical drift monitor (`PSI`, two-sample `KS`, embedding-centroid cosine drift) mapped to an **OWASP LLM Top 10** threat model and Governance Risk Registry.

### Track D: Voice AI / Full-Stack AI Engineer
- Built a real-time **WebSocket Voice AI** pipeline (`Silero VAD` → `Gemini STT` / Deepgram → `Semantic Turn/Backchannel Detector` → `LangGraph Agent` → `Gemini TTS` / ElevenLabs) with **`<100ms` barge-in queue flush** and warm HITL handoff briefs.
- Developed a **Next.js 15 (TypeScript)** Ops Console wired to real PBKDF2-SHA256 + JWT RBAC authentication (`admin`, `operator`, `analyst`, `viewer`), streaming agent chat, SQL Workbench, HITL approval queue, and Voice WebSocket tester.

---

## 3. Architecture & "Why This Tech?" Interview Cheat Sheet

| Component | Chosen Tech | Why Chosen Over Alternatives | Code Location |
|---|---|---|---|
| **LLMOps Gateway** | Custom `FastAPI` + `httpx` | Full control over two-phase Redis spend holds, Stage-2 numeric/polarity cache gates, and hedged requests (unlike black-box `LiteLLM`). | [`services/gateway/`](../services/gateway/) |
| **Agent Orchestration** | `LangGraph` + `ADKAgentSpec` | Explicit state machine, Shared Blackboard, deterministic HITL checkpoints, and `$2n$` loop guards. | [`services/agent_runtime/`](../services/agent_runtime/) |
| **Vector & Hybrid Search** | `Qdrant` + BM25 + RRF | Native payload ACL pre-filtering prevents cross-tenant leakage before scoring; RRF balances exact-keyword SKU/invoice IDs with dense semantics. | [`services/agent_runtime/rag/`](../services/agent_runtime/rag/) |
| **Text-to-SQL Safety** | `sqlglot` AST + YAML Ontology | Regex filters miss nested SQLi/fan-out joins; AST inspection guarantees `SELECT`-only, allowlisted columns, and injected tenant RLS `WHERE`. | [`services/ingestion/sql_policy.py`](../services/ingestion/sql_policy.py) |
| **ELT & Data Quality** | `CSVRepairEngine` + `dbt` | Quarantines ragged/dirty CSV rows before SQL modeling, preventing silent downstream revenue corruption. | [`services/ingestion/repair.py`](../services/ingestion/repair.py), [`infra/dbt/`](../infra/dbt/) |
| **Eval & Drift Gates** | `PSI/KS` + Paired Bootstrap CI | Single-run averages hide regressions; paired bootstrap 95% CI with rollback digests enforces statistically significant promotions. | [`evals/drift.py`](../evals/drift.py), [`evals/gates.py`](../evals/gates.py) |

---

## 4. 60-Second Elevator Pitch (For Cold Emails / Referrals / HR Calls)

> *"I built **AegisOps**, an open-source, multi-tenant Enterprise AI Operations & LLMOps platform. Instead of a toy chatbot wrapper, it models a real B2B invoice triage and revenue analytics workflow end-to-end: a custom FastAPI LLMOps Gateway with Redis two-phase budget holds and complexity routing (**96.23% cost reduction** on live Gemini calls), an 11-layer hybrid RAG + LangGraph multi-agent runtime (**1.00 Recall@3**), a `sqlglot` AST-enforced Text-to-SQL engine with tenant Row-Level Security (**100% attack block rate**), a real-time WebSocket Voice AI plane (`<100ms` barge-in), a Next.js TypeScript Ops Console, and an offline `driftgate` eval/drift CI pipeline—all verified by **49/49 passing Pytest tests** and ready to run with Docker Compose, Kubernetes, or AWS ECS."*
