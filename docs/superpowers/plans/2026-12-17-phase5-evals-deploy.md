# Phase 5: Offline Eval, Drift Monitor, Trace Replay CLI, Benchmarks & AWS ECS

1. **`evals/drift.py`:** Statistical drift monitor computing Population Stability Index (PSI), two-sample Kolmogorov-Smirnov (KS) statistic, embedding-centroid cosine drift, schema failure rate delta, and refusal rate delta.
2. **`evals/gates.py`:** Eval-driven CI gates:
   - Anti-leakage train/eval split verification (exact & near-duplicate hash/n-gram check)
   - Deterministic schema & refusal checks
   - RAG Recall@k / MRR / NDCG@k + citation support gate
   - Agent trajectory / loop-free gate
   - Paired bootstrap 95% confidence interval promotion gate with rollback digest.
3. **`evals/replay.py` (`driftgate` CLI):** Deterministic trace replay (`driftgate replay <trace_id>`) replaying captured requests against candidate prompt/model and diffing cost, latency, and output.
4. **`infra/ecs/task-definitions.json`:** AWS ECS Fargate task definitions for `gateway`, `agent-runtime`, `ingestion`, `voice`, and `web`.
5. **`benchmarks/run_full_eval.py` & `README.md`:** Reproducible live evaluation + Locust load test harness + final `README.md` with architecture diagrams and observed metrics.
6. **Tests:** `tests/unit/test_evals_drift_gates.py`.
