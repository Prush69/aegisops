from __future__ import annotations

import asyncio
import uuid
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from services.gateway.db import TraceSpan


class TelemetryManager:
    """Non-blocking asyncio span queue + per-app Prometheus metrics registry."""

    def __init__(self, max_queue_size: int = 5000) -> None:
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=max_queue_size)
        self.registry = CollectorRegistry()
        self.requests_total = Counter(
            "aegisops_llm_requests_total",
            "Total LLM gateway requests",
            ["tenant_id", "model", "cache_status", "status"],
            registry=self.registry,
        )
        self.cost_usd_total = Counter(
            "aegisops_llm_cost_usd_total",
            "Total LLM spend in USD",
            ["tenant_id", "model"],
            registry=self.registry,
        )
        self.cache_hits_total = Counter(
            "aegisops_llm_cache_hits_total",
            "Total L1/exact semantic cache hits",
            ["tenant_id", "cache_type"],
            registry=self.registry,
        )
        self.guardrail_blocks_total = Counter(
            "aegisops_guardrail_blocks_total",
            "Total requests blocked by guardrails",
            ["tenant_id", "reason"],
            registry=self.registry,
        )
        self.errors_total = Counter(
            "aegisops_llm_errors_total",
            "Total gateway errors by error_type",
            ["error_type"],
            registry=self.registry,
        )
        self.latency_seconds = Histogram(
            "aegisops_llm_latency_seconds",
            "End-to-end LLM gateway latency in seconds",
            ["model", "cache_status"],
            registry=self.registry,
        )

    @staticmethod
    def new_trace_context() -> tuple[str, str]:
        return uuid.uuid4().hex, uuid.uuid4().hex[:16]

    def record_request(
        self,
        *,
        trace_id: str,
        span_id: str,
        tenant_id: str,
        operation: str,
        provider: str,
        model: str,
        prompt_version: str,
        route_tier: str,
        cache_status: str,
        status: str,
        total_ms: float,
        ttft_ms: float = 0.0,
        prompt_tokens: int = 0,
        output_tokens: int = 0,
        cached_tokens: int = 0,
        cost_usd: float = 0.0,
        error_type: str | None = None,
        redacted_messages: list | dict | None = None,
        response_text: str | None = None,
    ) -> None:
        self.requests_total.labels(
            tenant_id=tenant_id,
            model=model,
            cache_status=cache_status,
            status=status,
        ).inc()
        self.latency_seconds.labels(model=model, cache_status=cache_status).observe(max(0.0, total_ms / 1000.0))
        if cost_usd > 0:
            self.cost_usd_total.labels(tenant_id=tenant_id, model=model).inc(cost_usd)
        if cache_status in ("exact", "semantic"):
            self.cache_hits_total.labels(tenant_id=tenant_id, cache_type=cache_status).inc()
        if error_type:
            self.errors_total.labels(error_type=error_type).inc()

        span_payload = {
            "trace_id": trace_id,
            "span_id": span_id,
            "tenant_id": tenant_id,
            "operation": operation,
            "provider": provider,
            "model": model,
            "prompt_version": prompt_version,
            "route_tier": route_tier,
            "cache_status": cache_status,
            "status": status,
            "error_type": error_type,
            "ttft_ms": ttft_ms,
            "total_ms": total_ms,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "cached_tokens": cached_tokens,
            "cost_usd": cost_usd,
            "redacted_messages": redacted_messages,
            "response_text": response_text,
        }
        try:
            self._queue.put_nowait(span_payload)
        except asyncio.QueueFull:
            pass

    def record_guardrail_block(self, tenant_id: str, reason: str) -> None:
        self.guardrail_blocks_total.labels(tenant_id=tenant_id, reason=reason).inc()
        self.errors_total.labels(error_type=reason).inc()

    async def flush_to_db(self, session_factory: async_sessionmaker[AsyncSession], max_batch: int = 100) -> int:
        batch: list[dict[str, Any]] = []
        while len(batch) < max_batch and not self._queue.empty():
            batch.append(self._queue.get_nowait())
        if not batch:
            return 0
        async with session_factory() as session:
            for item in batch:
                session.add(TraceSpan(**item))
            await session.commit()
        return len(batch)

    def render_prometheus(self) -> bytes:
        return generate_latest(self.registry)
