from __future__ import annotations

import asyncio
import json
import os
import statistics
import time
from pathlib import Path

from dotenv import load_dotenv
from httpx import ASGITransport, AsyncClient

from services.gateway.app import create_app
from services.gateway.config import Settings

load_dotenv(".env")

WORKLOAD = [
    {"kind": "simple", "prompt": "What are your support hours?"},
    {"kind": "simple", "prompt": "What are your support hours?"},  # cache hit
    {"kind": "simple", "prompt": "How do I reset my password?"},
    {"kind": "simple", "prompt": "Please tell me how to reset my password?"},  # semantic cache
    {"kind": "medium", "prompt": "Summarize three best practices for REST API pagination."},
    {
        "kind": "hard",
        "prompt": "Analyze an async Python SQL deadlock across two PostgreSQL transactions and write a safe migration rollback plan.",
    },
]


async def main() -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("GEMINI_API_KEY must be set in .env to run live Phase 1 benchmark.")

    db_file = Path("data/phase1_bench.sqlite")
    if db_file.exists():
        db_file.unlink()

    settings = Settings(
        database_url=f"sqlite+aiosqlite:///{db_file}",
        redis_url="memory://",
        jwt_secret="benchmark-secret-key-at-least-32-bytes",
    )
    app = create_app(settings=settings)
    latencies_ms: list[float] = []
    cache_hits = 0
    total_cost = 0.0
    frontier_baseline_cost = 0.0
    tiers: dict[str, int] = {}

    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://bench") as client:
            reg = await client.post(
                "/auth/register",
                json={
                    "email": "bench@aegisops.local",
                    "password": "BenchPassword123!",
                    "tenant_name": "Benchmark Tenant",
                    "role": "admin",
                    "monthly_budget_usd": 20.0,
                },
            )
            reg.raise_for_status()
            jwt_tok = reg.json()["access_token"]
            key_res = await client.post(
                "/v1/keys",
                headers={"Authorization": f"Bearer {jwt_tok}"},
                json={"name": "bench-key", "rpm_limit": 120, "tpm_limit": 500_000, "budget_limit_usd": 20.0},
            )
            key_res.raise_for_status()
            api_key = key_res.json()["api_key"]

            for item in WORKLOAD:
                t0 = time.perf_counter()
                r = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "messages": [{"role": "user", "content": item["prompt"]}],
                        "routing_policy": "auto",
                        "alpha": 0.5,
                        "max_tokens": 128,
                    },
                )
                dt = (time.perf_counter() - t0) * 1000.0
                r.raise_for_status()
                data = r.json()
                meta = data["aegisops"]
                usage = data["usage"]
                latencies_ms.append(dt)
                total_cost += meta["cost_usd"]
                if meta["cache_status"] in ("exact", "semantic"):
                    cache_hits += 1
                tiers[meta["route_tier"]] = tiers.get(meta["route_tier"], 0) + 1
                frontier_baseline_cost += app.state.pricing.estimate_cost_usd(
                    model=settings.default_frontier_model,
                    prompt_tokens=usage["prompt_tokens"] or 20,
                    output_tokens=usage["completion_tokens"] or 30,
                )

    report = {
        "total_requests": len(WORKLOAD),
        "cache_hits": cache_hits,
        "cache_hit_rate": round(cache_hits / len(WORKLOAD), 4),
        "route_tiers": tiers,
        "total_cost_usd": round(total_cost, 6),
        "frontier_baseline_cost_usd": round(frontier_baseline_cost, 6),
        "cost_savings_pct": round((1.0 - (total_cost / max(frontier_baseline_cost, 1e-9))) * 100.0, 2),
        "p50_latency_ms": round(statistics.median(latencies_ms), 2),
        "p95_latency_ms": round(sorted(latencies_ms)[max(0, int(0.95 * len(latencies_ms)) - 1)], 2),
    }
    Path("benchmarks/phase1_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
