import json
import pytest

from evals.drift import DriftMonitor
from evals.gates import check_anti_leakage, evaluate_trajectory_gate, paired_bootstrap_gate
from evals.replay import TraceReplayEngine


def test_drift_monitor_detects_latency_and_embedding_shift():
    monitor = DriftMonitor(psi_threshold=0.2, ks_threshold=0.25, cosine_drift_threshold=0.1)
    report = monitor.evaluate(
        baseline_latencies=[100, 110, 105, 115, 120, 108, 112, 102],
        current_latencies=[420, 450, 480, 500, 510, 490, 470, 530],
        baseline_embeddings=[[1.0, 0.0, 0.0], [0.95, 0.05, 0.0]],
        current_embeddings=[[0.0, 1.0, 0.0], [0.05, 0.95, 0.0]],
        baseline_schema_fail_rate=0.01,
        current_schema_fail_rate=0.09,
        baseline_refusal_rate=0.02,
        current_refusal_rate=0.02,
    )
    assert report.drifted is True
    assert report.latency_psi > 0.2
    assert report.latency_ks > 0.25
    assert report.embedding_cosine_drift > 0.5
    assert report.schema_failure_delta == 0.08


def test_anti_leakage_trajectory_and_paired_bootstrap_gate():
    leaks = check_anti_leakage(["What is refund policy?"], ["  what is refund policy? "])
    assert len(leaks) == 1

    ok, _ = evaluate_trajectory_gate(["supervisor->rag_researcher", "rag_researcher", "critic"])
    assert ok is True
    bad, _ = evaluate_trajectory_gate(["rag_researcher", "rag_researcher"])
    assert bad is False

    res = paired_bootstrap_gate(
        baseline_scores=[0.6, 0.65, 0.7, 0.62, 0.68, 0.64],
        candidate_scores=[0.85, 0.88, 0.9, 0.84, 0.87, 0.89],
    )
    assert res.promote is True
    assert res.ci_95_low > 0.0
    assert res.rollback_digest.startswith("rb_")


@pytest.mark.asyncio
async def test_trace_replay_engine_diffs_cost_and_output(tmp_path):
    store = tmp_path / "traces.jsonl"
    store.write_text(
        json.dumps(
            {
                "trace_id": "tr_001",
                "model": "gemini-4-argon",
                "messages": [{"role": "user", "content": "Summarize SLA"}],
                "prompt_tokens": 500,
                "completion_tokens": 200,
                "latency_ms": 640.0,
                "output": "SLA is 99.9%",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    engine = TraceReplayEngine(trace_store_path=store)
    diff = await engine.replay("tr_001", candidate_model="gemini-3.5-flash-lite")
    assert diff.trace_id == "tr_001"
    assert diff.candidate_cost_usd <= diff.baseline_cost_usd
    assert "gemini-3.5-flash-lite" in diff.candidate_output
