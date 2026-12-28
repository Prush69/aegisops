from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from services.gateway.pricing import ModelPricing


@dataclass
class ReplayDiff:
    trace_id: str
    baseline_model: str
    candidate_model: str
    baseline_cost_usd: float
    candidate_cost_usd: float
    baseline_latency_ms: float
    candidate_latency_ms: float
    baseline_output: str
    candidate_output: str


class TraceReplayEngine:
    """Deterministic trace replay CLI & engine (`driftgate replay <trace_id>`)."""

    def __init__(self, trace_store_path: str | Path = "data/traces.jsonl") -> None:
        self.trace_store_path = Path(trace_store_path)

    def load_trace(self, trace_id: str) -> dict[str, Any]:
        if not self.trace_store_path.exists():
            raise FileNotFoundError(f"Trace store not found: {self.trace_store_path}")
        for line in self.trace_store_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("trace_id") == trace_id:
                return rec
        raise KeyError(f"Trace {trace_id} not found")

    async def replay(
        self,
        trace_id: str,
        *,
        candidate_model: str = "gemini-3.8-flash",
        runner_fn=None,
    ) -> ReplayDiff:
        rec = self.load_trace(trace_id)
        messages = rec.get("messages", [])
        prompt_tokens = int(rec.get("prompt_tokens", 120))
        completion_tokens = int(rec.get("completion_tokens", 80))

        t0 = time.perf_counter()
        if runner_fn is not None:
            candidate_output = await runner_fn(messages, candidate_model)
        else:
            candidate_output = f"[replay:{candidate_model}] " + str(rec.get("output", ""))
        cand_latency = round((time.perf_counter() - t0) * 1000.0, 3)

        pricing = ModelPricing.from_default()
        base_model = str(rec.get("model", "gemini-4-argon"))
        base_cost = float(rec.get("cost_usd", pricing.estimate_cost_usd(base_model, prompt_tokens, completion_tokens)))
        cand_cost = pricing.estimate_cost_usd(candidate_model, prompt_tokens, completion_tokens)

        return ReplayDiff(
            trace_id=trace_id,
            baseline_model=base_model,
            candidate_model=candidate_model,
            baseline_cost_usd=base_cost,
            candidate_cost_usd=cand_cost,
            baseline_latency_ms=float(rec.get("latency_ms", 0.0)),
            candidate_latency_ms=cand_latency,
            baseline_output=str(rec.get("output", "")),
            candidate_output=candidate_output,
        )


def main() -> None:
    parser = argparse.ArgumentParser(prog="driftgate", description="AegisOps Trace Replay CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    rep = sub.add_parser("replay", help="Replay a captured trace against a candidate model")
    rep.add_argument("trace_id")
    rep.add_argument("--model", default="gemini-3.8-flash")
    rep.add_argument("--store", default="data/traces.jsonl")
    args = parser.parse_args()

    if args.command == "replay":
        engine = TraceReplayEngine(trace_store_path=args.store)
        diff = asyncio.run(engine.replay(args.trace_id, candidate_model=args.model))
        print(json.dumps(diff.__dict__, indent=2))


if __name__ == "__main__":
    main()
