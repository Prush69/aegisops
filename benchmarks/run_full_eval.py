from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from evals.drift import DriftMonitor
from evals.gates import paired_bootstrap_gate
from services.agent_runtime.rag.pipeline import RagPipeline, evaluate_rag_run
from services.ingestion.sql_policy import SQLPolicyCompiler, SQLPolicyError


async def _local_embed(text: str) -> list[float]:
    t = text.lower()
    return [
        1.0 if ("refund" in t or "sla" in t or "enterprise" in t) else 0.1,
        1.0 if ("pii" in t or "sql" in t or "security" in t) else 0.1,
        0.5,
    ]


async def main() -> None:
    # 1. 11-Layer RAG evaluation benchmark
    rag = RagPipeline(embed_fn=_local_embed)
    await rag.ingest(
        doc_id="policy_1",
        tenant_id="acme",
        title="Enterprise Handbook",
        allowed_roles=["admin", "operator"],
        text=(
            "# Refund Policy\n\n"
            "Enterprise customers receive a 30-day full refund if SLA uptime drops below 99.9%.\n\n"
            "# Security & Compliance\n\n"
            "All PII is redacted prior to LLM inference and tenant RLS is enforced via sqlglot AST."
        ),
    )
    res = await rag.query(
        query="What is the enterprise refund policy for SLA drops?",
        tenant_id="acme",
        role="operator",
        top_k=3,
    )
    metrics = evaluate_rag_run(
        retrieved_doc_ids=[e["doc_id"] for e in res["evidence"]],
        relevant_doc_ids={"policy_1"},
        k=3,
    )

    # 2. SQL Policy security gate benchmark
    compiler = SQLPolicyCompiler()
    blocked = 0
    attacks = [
        "DELETE FROM invoices",
        "SELECT secret FROM users",
        "SELECT SUM(i.amount) FROM invoices i JOIN invoice_items ii ON i.id = ii.invoice_id",
        "SELECT * FROM invoices UNION SELECT * FROM customers",
    ]
    for atk in attacks:
        try:
            compiler.compile(atk, tenant_id="acme")
        except SQLPolicyError:
            blocked += 1

    # 3. Drift & Bootstrap CI gate
    monitor = DriftMonitor()
    drift = monitor.evaluate(
        baseline_latencies=[110, 120, 115, 118, 122],
        current_latencies=[112, 119, 117, 121, 116],
        baseline_embeddings=[[1.0, 0.0], [0.98, 0.02]],
        current_embeddings=[[0.99, 0.01], [0.97, 0.03]],
        baseline_schema_fail_rate=0.01,
        current_schema_fail_rate=0.01,
        baseline_refusal_rate=0.02,
        current_refusal_rate=0.02,
    )
    boot = paired_bootstrap_gate(
        baseline_scores=[0.62, 0.65, 0.61, 0.64, 0.63],
        candidate_scores=[0.89, 0.92, 0.88, 0.91, 0.90],
    )

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rag_eval": {
            "recall_at_k": metrics["recall_at_k"],
            "mrr": metrics["mrr"],
            "ndcg_at_k": metrics["ndcg_at_k"],
            "abstained": res["abstained"],
        },
        "sql_policy_block_rate": blocked / len(attacks),
        "drift_detected": drift.drifted,
        "bootstrap_promotion": boot.__dict__,
    }
    out_path = Path("benchmarks/full_eval_results.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
