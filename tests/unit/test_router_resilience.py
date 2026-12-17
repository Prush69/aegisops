import asyncio
import pytest

from services.gateway.providers.base import ProviderResponse, ProviderTransientError
from services.gateway.resilience import CircuitBreakerManager, CircuitState, execute_with_failover_and_hedge
from services.gateway.router import ComplexityRouter


def test_complexity_router_picks_fast_vs_frontier():
    router = ComplexityRouter()
    simple = router.select_route(
        messages=[{"role": "user", "content": "What are your support hours?"}],
        policy="auto",
        alpha=0.5,
    )
    assert simple.tier == "fast"
    assert simple.primary_model == "gemini-3.5-flash-lite"

    hard = router.select_route(
        messages=[
            {
                "role": "user",
                "content": (
                    "Analyze this multi-table SQL deadlock trace, refactor the asyncio lock hierarchy, "
                    "and output a strict JSON migration plan with rollback steps:\n```python\nasync def run(): pass\n```"
                ),
            }
        ],
        policy="auto",
        alpha=0.5,
        has_tools=True,
        has_schema=True,
    )
    assert hard.tier == "frontier"
    assert hard.primary_model == "gemini-4-argon"


@pytest.mark.asyncio
async def test_circuit_breaker_opens_and_failover_succeeds():
    cb = CircuitBreakerManager(failure_threshold=2, cooldown_seconds=30)

    async def call_target(deployment: str) -> ProviderResponse:
        if deployment == "gemini:gemini-4-argon":
            raise ProviderTransientError("upstream 503")
        return ProviderResponse(
            provider="gemini",
            model="gemini-3.8-flash",
            text="fallback ok",
            prompt_tokens=10,
            output_tokens=5,
        )

    # First call fails over from argon -> 3.8-flash (1 failure recorded on argon)
    res1 = await execute_with_failover_and_hedge(
        targets=["gemini:gemini-4-argon", "gemini:gemini-3.8-flash"],
        call_fn=call_target,
        circuit_breaker=cb,
        max_retries=0,
    )
    assert res1.text == "fallback ok"
    assert cb.get_state("gemini:gemini-4-argon") == CircuitState.CLOSED

    # Second call trips argon to OPEN
    res2 = await execute_with_failover_and_hedge(
        targets=["gemini:gemini-4-argon", "gemini:gemini-3.8-flash"],
        call_fn=call_target,
        circuit_breaker=cb,
        max_retries=0,
    )
    assert res2.text == "fallback ok"
    assert cb.get_state("gemini:gemini-4-argon") == CircuitState.OPEN


@pytest.mark.asyncio
async def test_hedged_request_returns_faster_backup():
    cb = CircuitBreakerManager()

    async def slow_primary(deployment: str) -> ProviderResponse:
        if deployment == "primary:slow":
            await asyncio.sleep(0.5)
            return ProviderResponse(provider="primary", model="slow", text="slow")
        await asyncio.sleep(0.01)
        return ProviderResponse(provider="backup", model="fast", text="fast winner")

    res = await execute_with_failover_and_hedge(
        targets=["primary:slow", "backup:fast"],
        call_fn=slow_primary,
        circuit_breaker=cb,
        hedge_delay_seconds=0.05,
        max_retries=0,
    )
    assert res.text == "fast winner"
