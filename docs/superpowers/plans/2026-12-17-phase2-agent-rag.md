# AegisOps Phase 2 — Stateful Multi-Agent Runtime, 11-Layer SOTA RAG & Bi-Temporal Memory Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (Native) to implement this plan task-by-task with TDD.

**Goal:** Build `services/agent_runtime`—a LangGraph multi-agent orchestrator with PostgreSQL checkpoints, HITL pause/resume, Shared Blackboard, depth-1 subagents, MCP tool registry, 3-tier MemGPT/bi-temporal graph memory, 80% compaction / 40k pruning, $2n$ loop detection, and an 11-layer SOTA RAG engine in Qdrant—routing all LLM/embedding calls through Phase 1's DriftGate Gateway.

**Architecture:** `services/agent_runtime` exposes `/v1/rag/ingest`, `/v1/rag/documents/{doc_id}`, `/v1/rag/query`, `/v1/agent/run`, and `/v1/agent/resume/{thread_id}` backed by Qdrant (hybrid dense+BM25 vectors with tenant/role ACLs), PostgreSQL (bi-temporal entity graph + LangGraph checkpoints), Redis (episodic memory), and Phase 1's Gateway (`/v1/chat/completions`, `/v1/embeddings`).

**Tech Stack:** Python 3.11+, FastAPI, LangGraph, `qdrant-client`, `rank-bm25`, `fastmcp`, `httpx`, PostgreSQL 16, Redis 7, Qdrant, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-17-aegisops-design.md`

---

### Task 1: 11-Layer SOTA RAG Engine (`services/agent_runtime/rag/`)
- **Files:** `services/agent_runtime/__init__.py`, `services/agent_runtime/rag/chunker.py`, `services/agent_runtime/rag/store.py`, `services/agent_runtime/rag/pipeline.py`, `tests/unit/test_rag_11_layers.py`
- **Capabilities:** SHA-256 content-addressed ingestion + deletion tracking; structural heading/table chunking + contextual headers; parent-child small-to-big hierarchy; tenant+role ACL filtering; Qdrant dense + BM25 RRF fusion; MMR diversity + per-source caps; query rewriting/HyDE/multi-hop decomposition; cross-encoder/neural reranking; GraphRAG traversal hook; Self-RAG reflection + abstention; Recall@k/MRR/NDCG@k + citation support evaluation.

### Task 2: 3-Tier Memory Architecture (`services/agent_runtime/memory/`)
- **Files:** `services/agent_runtime/memory/bitemporal.py`, `services/agent_runtime/memory/manager.py`, `tests/unit/test_memory_bitemporal.py`
- **Capabilities:** MemGPT pinned `CoreMemory` blocks + Redis episodic buffer + PostgreSQL bi-temporal entity graph (`t_valid`, `t_invalid`, `t_created`, `t_expired`) invalidating superseded facts + 1–2 hop BFS traversal.

### Task 3: Agent Harness Internals — Compaction, Pruning & Loop Detection (`services/agent_runtime/harness/`)
- **Files:** `services/agent_runtime/harness/compaction.py`, `services/agent_runtime/harness/loop_detector.py`, `tests/unit/test_harness.py`
- **Capabilities:** 80%-window 7-section compaction, 40k-protected / 20k-min sliding-window tool-output pruning (`pruned_at` boundary), and $2n$ cycle action loop detector.

### Task 4: MCP Tool Registry & Depth-1 Subagents (`services/agent_runtime/tools/`)
- **Files:** `services/agent_runtime/tools/registry.py`, `services/agent_runtime/tools/mcp_client.py`, `services/agent_runtime/tools/subagents.py`, `tests/unit/test_tools_subagents.py`
- **Capabilities:** Capability-allowlisted tool registry, `fastmcp` stdio/SSE connector (`server__tool` namespacing), and isolated depth-1 read-only subagents (`doc_investigator`, `code_auditor`).

### Task 5: LangGraph 5-Node Multi-Agent Orchestrator, HITL & FastAPI Service (`services/agent_runtime/`)
- **Files:** `services/agent_runtime/graph.py`, `services/agent_runtime/app.py`, `services/agent_runtime/main.py`, `tests/integration/test_agent_runtime_e2e.py`, `docker-compose.yml` (add `qdrant` + `agent_runtime` services)
- **Capabilities:** 5-node LangGraph (`Supervisor`, `RAGResearcher`, `DataAgent`, `MCPActionAgent`, `VerificationCritic`) + Shared Blackboard + PostgreSQL checkpoints + HITL interrupt/resume + live Gemini + Qdrant verification.
