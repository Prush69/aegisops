# AegisOps OWASP LLM Top 10 Threat Model

| OWASP Risk | AegisOps Mitigation | Enforcement Module |
|---|---|---|
| LLM01 Prompt Injection | Pre-LLM regex/heuristic screening + system prompt isolation | `services/gateway/guardrails.py` |
| LLM02 Insecure Output Handling | Pydantic schema validation + bounded JSON repair + `sqlglot` AST | `services/gateway/guardrails.py`, `services/ingestion/sql_policy.py` |
| LLM04 Model Denial of Service | Redis RPM/TPM token buckets + two-phase budget reserve/settle | `services/gateway/rate_limiter.py`, `services/gateway/budget.py` |
| LLM06 Sensitive Info Disclosure | Pre-LLM PII/secret redaction + Qdrant ACL pre-filtering + tenant RLS | `services/gateway/guardrails.py`, `services/agent_runtime/rag/pipeline.py` |
| LLM08 Excessive Agency | Capability allowlists, depth-1 read-only subagents, HITL interrupts | `services/agent_runtime/tools/registry.py`, `services/agent_runtime/graph.py` |
| LLM09 Overreliance | Self-RAG abstention on low evidence + bounding-box OCR confidence HITL | `services/agent_runtime/rag/pipeline.py`, `services/ingestion/ocr.py` |
