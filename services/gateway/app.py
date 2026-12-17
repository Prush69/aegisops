from __future__ import annotations

import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from redis.asyncio import Redis
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from services.gateway.auth import CallerContext, authenticate_caller, get_db_session, router as auth_router
from services.gateway.budget import BudgetExceededError, BudgetManager
from services.gateway.cache import SemanticCache, optimize_prefix_order
from services.gateway.config import Settings, get_settings
from services.gateway.db import TraceSpan, create_engine_and_sessionmaker, init_db
from services.gateway.guardrails import run_post_llm_rails, run_pre_llm_rails
from services.gateway.pricing import ModelPricing
from services.gateway.providers.anthropic_adapter import AnthropicProvider
from services.gateway.providers.base import ProviderAdapter, ProviderPermanentError, ProviderResponse
from services.gateway.providers.bedrock_adapter import BedrockProvider
from services.gateway.providers.gemini import GeminiProvider
from services.gateway.providers.openai_compat import OpenAICompatProvider
from services.gateway.rate_limiter import InMemoryRateLimiter, RedisRateLimiter
from services.gateway.resilience import CircuitBreakerManager, execute_with_failover_and_hedge
from services.gateway.router import ComplexityRouter
from services.gateway.telemetry import TelemetryManager


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[dict[str, Any]] = Field(..., min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=32768)
    stream: bool = False
    routing_policy: str = "auto"  # "auto" | "cost" | "quality" | "fixed"
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    prompt_version: str = "v1"
    response_schema: dict[str, Any] | None = None
    use_cache: bool = True


class EmbeddingRequest(BaseModel):
    model: str = "gemini-embedding-001"
    input: str


def _build_default_providers(cfg: Settings) -> dict[str, ProviderAdapter]:
    registry: dict[str, ProviderAdapter] = {}
    if cfg.gemini_api_key:
        gem = GeminiProvider(api_key=cfg.gemini_api_key)
        for m in (
            cfg.default_fast_model,
            cfg.default_balanced_model,
            cfg.default_frontier_model,
            "gemini-4-carbon",
            cfg.default_embedding_model,
            "gemini-embedding-2",
        ):
            registry[f"gemini:{m}"] = gem
    if cfg.openai_api_key:
        oai = OpenAICompatProvider(api_key=cfg.openai_api_key, name="openai")
        for m in ("gpt-4o-mini", "gpt-4o"):
            registry[f"openai:{m}"] = oai
    if cfg.azure_openai_api_key and cfg.azure_openai_endpoint:
        az = OpenAICompatProvider(
            api_key=cfg.azure_openai_api_key,
            base_url=cfg.azure_openai_endpoint,
            name="azure_openai",
            azure_api_version=cfg.azure_openai_api_version,
        )
        registry["azure_openai:gpt-4o"] = az
    if cfg.anthropic_api_key:
        ant = AnthropicProvider(api_key=cfg.anthropic_api_key)
        for m in ("claude-3-5-haiku", "claude-3-5-sonnet"):
            registry[f"anthropic:{m}"] = ant
    if cfg.aws_access_key_id:
        bed = BedrockProvider(region=cfg.aws_region)
        registry["bedrock:bedrock-claude-sonnet"] = bed
    return registry


def _resolve_targets(plan_models: list[str], providers: dict[str, ProviderAdapter]) -> list[str]:
    targets: list[str] = []
    for model in plan_models:
        if model in providers:
            targets.append(model)
            continue
        for key in providers:
            if key.endswith(f":{model}"):
                targets.append(key)
    return targets


def create_app(
    settings: Settings | None = None,
    providers: dict[str, ProviderAdapter] | None = None,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine, session_factory = create_engine_and_sessionmaker(cfg.database_url)
        await init_db(engine)

        redis_client = None
        if cfg.redis_url and not cfg.redis_url.startswith("memory://"):
            try:
                candidate = Redis.from_url(cfg.redis_url)
                await candidate.ping()
                redis_client = candidate
            except Exception:
                redis_client = None

        rate_limiter = RedisRateLimiter(redis_client) if redis_client is not None else InMemoryRateLimiter()
        budget_mgr = BudgetManager()
        async with session_factory() as session:
            await budget_mgr.load_from_db(session)

        telemetry = TelemetryManager()
        cache = SemanticCache(
            similarity_threshold=cfg.semantic_cache_threshold,
            ttl_seconds=cfg.semantic_cache_ttl_seconds,
            redis_client=redis_client,
        )
        router_engine = ComplexityRouter(
            fast_model=cfg.default_fast_model,
            balanced_model=cfg.default_balanced_model,
            frontier_model=cfg.default_frontier_model,
        )
        cb_mgr = CircuitBreakerManager(
            failure_threshold=cfg.circuit_failure_threshold,
            cooldown_seconds=cfg.circuit_cooldown_seconds,
        )
        provider_map = providers if providers is not None else _build_default_providers(cfg)

        stop_event = asyncio.Event()

        async def _flush_worker() -> None:
            while not stop_event.is_set():
                try:
                    await budget_mgr.flush_to_db(session_factory)
                    await telemetry.flush_to_db(session_factory)
                except Exception:
                    pass
                await asyncio.sleep(cfg.budget_flush_interval_seconds)

        flush_task = asyncio.create_task(_flush_worker())

        app.state.settings = cfg
        app.state.engine = engine
        app.state.session_factory = session_factory
        app.state.redis = redis_client
        app.state.rate_limiter = rate_limiter
        app.state.budget = budget_mgr
        app.state.telemetry = telemetry
        app.state.cache = cache
        app.state.pricing = ModelPricing.from_default()
        app.state.router = router_engine
        app.state.circuit_breaker = cb_mgr
        app.state.providers = provider_map

        try:
            yield
        finally:
            stop_event.set()
            flush_task.cancel()
            try:
                await flush_task
            except asyncio.CancelledError:
                pass
            await budget_mgr.flush_to_db(session_factory)
            await telemetry.flush_to_db(session_factory)
            if redis_client is not None:
                await redis_client.aclose()
            await engine.dispose()

    app = FastAPI(title="AegisOps DriftGate Gateway", version="0.1.0", lifespan=lifespan)
    app.include_router(auth_router)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "aegisops-gateway",
            "providers_loaded": len(app.state.providers),
            "redis_connected": app.state.redis is not None,
        }

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(content=app.state.telemetry.render_prometheus(), media_type="text/plain; version=0.0.4")

    @app.get("/v1/budget")
    async def get_budget(caller: CallerContext = Depends(authenticate_caller)) -> dict[str, Any]:
        app.state.budget.set_limit(caller.tenant_id, caller.budget_limit_usd)
        return app.state.budget.snapshot(caller.tenant_id)

    @app.get("/v1/traces")
    async def list_traces(
        caller: CallerContext = Depends(authenticate_caller),
        session: AsyncSession = Depends(get_db_session),
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        rows = (
            await session.execute(
                select(TraceSpan)
                .where(TraceSpan.tenant_id == caller.tenant_id)
                .order_by(desc(TraceSpan.id))
                .limit(min(limit, 200))
            )
        ).scalars().all()
        return [
            {
                "trace_id": r.trace_id,
                "span_id": r.span_id,
                "tenant_id": r.tenant_id,
                "provider": r.provider,
                "model": r.model,
                "prompt_version": r.prompt_version,
                "route_tier": r.route_tier,
                "cache_status": r.cache_status,
                "status": r.status,
                "error_type": r.error_type,
                "ttft_ms": r.ttft_ms,
                "total_ms": r.total_ms,
                "prompt_tokens": r.prompt_tokens,
                "output_tokens": r.output_tokens,
                "cached_tokens": r.cached_tokens,
                "cost_usd": r.cost_usd,
                "redacted_messages": r.redacted_messages,
                "response_text": r.response_text,
            }
            for r in rows
        ]

    @app.post("/v1/embeddings")
    async def create_embedding(
        body: EmbeddingRequest,
        caller: CallerContext = Depends(authenticate_caller),
    ) -> dict[str, Any]:
        targets = _resolve_targets([body.model, cfg.default_embedding_model], app.state.providers)
        if not targets:
            raise HTTPException(status_code=503, detail="No embedding provider configured")
        provider = app.state.providers[targets[0]]
        model_name = targets[0].split(":", 1)[-1]
        vec = await provider.embed(model=model_name, text=body.input)
        return {"object": "list", "data": [{"object": "embedding", "index": 0, "embedding": vec}], "model": model_name}

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionRequest,
        caller: CallerContext = Depends(authenticate_caller),
    ):
        t_start = time.perf_counter()
        trace_id, span_id = app.state.telemetry.new_trace_context()
        request_id = f"req_{uuid.uuid4().hex[:16]}"

        # 1. Pre-LLM Guardrails (PII redaction + prompt injection screening)
        pre_rail = run_pre_llm_rails(body.messages)
        if pre_rail.blocked:
            app.state.telemetry.record_guardrail_block(caller.tenant_id, pre_rail.reason or "blocked")
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=pre_rail.reason)

        ordered_messages = optimize_prefix_order(pre_rail.redacted_messages)
        est_input_tokens = max(1, sum(len(str(m.get("content", ""))) for m in ordered_messages) // 4)

        # 2. Redis/Atomic Rate Limit
        rl = await app.state.rate_limiter.check_and_consume(
            tenant_id=caller.tenant_id,
            rpm_limit=caller.rpm_limit,
            tpm_limit=caller.tpm_limit,
            estimated_tokens=est_input_tokens + body.max_tokens,
        )
        if not rl.allowed:
            app.state.telemetry.record_request(
                trace_id=trace_id,
                span_id=span_id,
                tenant_id=caller.tenant_id,
                operation="chat",
                provider="gateway",
                model=body.model or cfg.default_balanced_model,
                prompt_version=body.prompt_version,
                route_tier="none",
                cache_status="bypass",
                status="error",
                total_ms=(time.perf_counter() - t_start) * 1000.0,
                error_type=rl.reason,
            )
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=rl.reason,
                headers={"Retry-After": str(rl.retry_after_seconds)},
            )

        # 3. Complexity Model Routing
        plan = app.state.router.select_route(
            messages=ordered_messages,
            policy=body.routing_policy,
            alpha=body.alpha,
            has_schema=body.response_schema is not None,
            explicit_model=body.model,
        )
        targets = _resolve_targets([plan.primary_model, *plan.fallback_models], app.state.providers)
        if not targets:
            raise HTTPException(status_code=503, detail="No upstream LLM provider configured")

        query_text = "\n".join(
            str(m.get("content", "")) for m in ordered_messages if m.get("role") in ("user", "system")
        )

        # 4. L1 Semantic Cache (with single-flight coalescing)
        emb_vec: list[float] | None = None
        if body.use_cache and not body.stream:
            emb_targets = _resolve_targets([cfg.default_embedding_model], app.state.providers)
            if emb_targets:
                try:
                    emb_vec = await app.state.providers[emb_targets[0]].embed(
                        model=emb_targets[0].split(":", 1)[-1],
                        text=query_text[:2000],
                    )
                except Exception:
                    emb_vec = None

            hit = await app.state.cache.lookup(
                tenant_id=caller.tenant_id,
                model=plan.primary_model,
                query_text=query_text,
                embedding=emb_vec,
            )
            if hit is not None:
                total_ms = (time.perf_counter() - t_start) * 1000.0
                app.state.telemetry.record_request(
                    trace_id=trace_id,
                    span_id=span_id,
                    tenant_id=caller.tenant_id,
                    operation="chat",
                    provider="cache",
                    model=plan.primary_model,
                    prompt_version=body.prompt_version,
                    route_tier=plan.tier,
                    cache_status=hit.cache_type,
                    status="ok",
                    total_ms=total_ms,
                    redacted_messages=ordered_messages,
                    response_text=hit.response_text,
                )
                return {
                    "id": request_id,
                    "object": "chat.completion",
                    "model": plan.primary_model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": hit.response_text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cached_tokens": 0},
                    "aegisops": {
                        "trace_id": trace_id,
                        "route_tier": plan.tier,
                        "cache_status": hit.cache_type,
                        "cost_usd": 0.0,
                        "redactions": pre_rail.redaction_count,
                    },
                }

        # 5. Two-Phase Budget Reserve
        app.state.budget.set_limit(caller.tenant_id, caller.budget_limit_usd)
        est_cost = app.state.pricing.estimate_cost_usd(
            model=plan.primary_model,
            prompt_tokens=est_input_tokens,
            output_tokens=body.max_tokens,
        )
        try:
            await app.state.budget.reserve(caller.tenant_id, request_id, est_cost)
        except BudgetExceededError as exc:
            app.state.telemetry.record_request(
                trace_id=trace_id,
                span_id=span_id,
                tenant_id=caller.tenant_id,
                operation="chat",
                provider="budget",
                model=plan.primary_model,
                prompt_version=body.prompt_version,
                route_tier=plan.tier,
                cache_status="miss",
                status="error",
                total_ms=(time.perf_counter() - t_start) * 1000.0,
                error_type="budget_exceeded",
            )
            raise HTTPException(status_code=status.HTTP_402_PAYMENT_REQUIRED, detail=str(exc)) from exc

        # 6. Streaming SSE path
        if body.stream:
            target = targets[0]
            adapter = app.state.providers[target]
            model_name = target.split(":", 1)[-1]

            async def event_stream():
                prompt_toks = 0
                out_toks = 0
                cached_toks = 0
                chunks_text: list[str] = []
                ttft_ms = 0.0
                try:
                    async for chunk in adapter.stream(
                        model=model_name,
                        messages=ordered_messages,
                        temperature=body.temperature,
                        max_tokens=body.max_tokens,
                    ):
                        if chunk.delta:
                            if ttft_ms == 0.0:
                                ttft_ms = (time.perf_counter() - t_start) * 1000.0
                            chunks_text.append(chunk.delta)
                            sse_obj = {
                                "id": request_id,
                                "object": "chat.completion.chunk",
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {"content": chunk.delta}, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(sse_obj)}\n\n"
                        if chunk.done:
                            prompt_toks = chunk.prompt_tokens
                            out_toks = chunk.output_tokens
                            cached_toks = chunk.cached_tokens
                    yield "data: [DONE]\n\n"
                finally:
                    actual_cost = app.state.pricing.estimate_cost_usd(
                        model=model_name,
                        prompt_tokens=prompt_toks or est_input_tokens,
                        output_tokens=out_toks,
                        cached_tokens=cached_toks,
                    )
                    await app.state.budget.settle(
                        tenant_id=caller.tenant_id,
                        request_id=request_id,
                        actual_usd=actual_cost,
                        model=model_name,
                        provider=adapter.name,
                        prompt_tokens=prompt_toks,
                        output_tokens=out_toks,
                        cached_tokens=cached_toks,
                    )
                    app.state.telemetry.record_request(
                        trace_id=trace_id,
                        span_id=span_id,
                        tenant_id=caller.tenant_id,
                        operation="chat.stream",
                        provider=adapter.name,
                        model=model_name,
                        prompt_version=body.prompt_version,
                        route_tier=plan.tier,
                        cache_status="miss",
                        status="ok",
                        ttft_ms=ttft_ms,
                        total_ms=(time.perf_counter() - t_start) * 1000.0,
                        prompt_tokens=prompt_toks,
                        output_tokens=out_toks,
                        cached_tokens=cached_toks,
                        cost_usd=actual_cost,
                        redacted_messages=ordered_messages,
                        response_text="".join(chunks_text),
                    )

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        # 7. Unary Execution with Failover + Hedging
        async def _invoke_target(target_key: str) -> ProviderResponse:
            adapter = app.state.providers[target_key]
            m_name = target_key.split(":", 1)[-1]
            return await adapter.complete(
                model=m_name,
                messages=ordered_messages,
                temperature=body.temperature,
                max_tokens=body.max_tokens,
                response_schema=body.response_schema,
            )

        try:
            resp = await execute_with_failover_and_hedge(
                targets=targets,
                call_fn=_invoke_target,
                circuit_breaker=app.state.circuit_breaker,
                hedge_delay_seconds=cfg.hedge_delay_seconds if len(targets) > 1 else None,
                max_retries=1,
            )
        except ProviderPermanentError as exc:
            await app.state.budget.release(caller.tenant_id, request_id)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            await app.state.budget.release(caller.tenant_id, request_id)
            app.state.telemetry.record_request(
                trace_id=trace_id,
                span_id=span_id,
                tenant_id=caller.tenant_id,
                operation="chat",
                provider="upstream",
                model=plan.primary_model,
                prompt_version=body.prompt_version,
                route_tier=plan.tier,
                cache_status="miss",
                status="error",
                total_ms=(time.perf_counter() - t_start) * 1000.0,
                error_type=type(exc).__name__,
            )
            raise HTTPException(status_code=502, detail=f"Upstream failure: {exc}") from exc

        # 8. Post-LLM Structured Output Validation & Bounded Repair
        async def _repair_output(bad_text: str, err: str) -> str:
            repair_msgs = ordered_messages + [
                {"role": "assistant", "content": bad_text},
                {"role": "user", "content": f"Fix JSON to satisfy schema. Error: {err}"},
            ]
            repaired = await app.state.providers[targets[0]].complete(
                model=targets[0].split(":", 1)[-1],
                messages=repair_msgs,
                temperature=0.0,
                max_tokens=body.max_tokens,
                response_schema=body.response_schema,
            )
            return repaired.text

        post = await run_post_llm_rails(
            text=resp.text,
            response_schema=body.response_schema,
            repair_fn=_repair_output if body.response_schema else None,
        )
        if not post.valid:
            await app.state.budget.release(caller.tenant_id, request_id)
            app.state.telemetry.record_guardrail_block(caller.tenant_id, "schema_validation_failed")
            raise HTTPException(status_code=422, detail=post.error or "Schema validation failed")

        actual_cost = app.state.pricing.estimate_cost_usd(
            model=resp.model,
            prompt_tokens=resp.prompt_tokens,
            output_tokens=resp.output_tokens,
            cached_tokens=resp.cached_tokens,
        )
        await app.state.budget.settle(
            tenant_id=caller.tenant_id,
            request_id=request_id,
            actual_usd=actual_cost,
            model=resp.model,
            provider=resp.provider,
            prompt_tokens=resp.prompt_tokens,
            output_tokens=resp.output_tokens,
            cached_tokens=resp.cached_tokens,
        )

        if body.use_cache:
            await app.state.cache.store(
                tenant_id=caller.tenant_id,
                model=plan.primary_model,
                query_text=query_text,
                embedding=emb_vec,
                response_text=post.text,
            )

        total_ms = (time.perf_counter() - t_start) * 1000.0
        app.state.telemetry.record_request(
            trace_id=trace_id,
            span_id=span_id,
            tenant_id=caller.tenant_id,
            operation="chat",
            provider=resp.provider,
            model=resp.model,
            prompt_version=body.prompt_version,
            route_tier=plan.tier,
            cache_status="miss",
            status="ok",
            total_ms=total_ms,
            prompt_tokens=resp.prompt_tokens,
            output_tokens=resp.output_tokens,
            cached_tokens=resp.cached_tokens,
            cost_usd=actual_cost,
            redacted_messages=ordered_messages,
            response_text=post.text,
        )

        return {
            "id": request_id,
            "object": "chat.completion",
            "model": resp.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": post.text}, "finish_reason": resp.finish_reason}],
            "usage": {
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.output_tokens,
                "total_tokens": resp.prompt_tokens + resp.output_tokens,
                "cached_tokens": resp.cached_tokens,
            },
            "aegisops": {
                "trace_id": trace_id,
                "provider": resp.provider,
                "route_tier": plan.tier,
                "cache_status": "miss",
                "cost_usd": actual_cost,
                "redactions": pre_rail.redaction_count,
                "schema_repaired": post.repaired,
            },
        }

    return app
