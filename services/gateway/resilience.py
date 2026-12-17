from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass
from enum import Enum
from typing import Awaitable, Callable, TypeVar

from services.gateway.providers.base import ProviderPermanentError, ProviderTransientError

T = TypeVar("T")


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class _CircuitEntry:
    failures: int = 0
    opened_at: float | None = None


class CircuitBreakerManager:
    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 30.0) -> None:
        self._threshold = failure_threshold
        self._cooldown = cooldown_seconds
        self._entries: dict[str, _CircuitEntry] = {}

    def get_state(self, target: str) -> CircuitState:
        entry = self._entries.get(target)
        if entry is None or entry.opened_at is None:
            return CircuitState.CLOSED
        if (time.time() - entry.opened_at) >= self._cooldown:
            return CircuitState.HALF_OPEN
        return CircuitState.OPEN

    def allow_request(self, target: str) -> bool:
        return self.get_state(target) != CircuitState.OPEN

    def record_success(self, target: str) -> None:
        self._entries[target] = _CircuitEntry(failures=0, opened_at=None)

    def record_failure(self, target: str) -> None:
        entry = self._entries.setdefault(target, _CircuitEntry())
        entry.failures += 1
        if entry.failures >= self._threshold:
            entry.opened_at = time.time()


async def _call_with_retry(
    target: str,
    call_fn: Callable[[str], Awaitable[T]],
    circuit_breaker: CircuitBreakerManager,
    max_retries: int,
    base_delay: float = 0.25,
) -> T:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            res = await call_fn(target)
            circuit_breaker.record_success(target)
            return res
        except ProviderPermanentError:
            raise
        except ProviderTransientError as exc:
            last_exc = exc
            if attempt < max_retries:
                jitter = random.uniform(0.0, 0.1)
                await asyncio.sleep(base_delay * (2**attempt) + jitter)
            else:
                circuit_breaker.record_failure(target)
    assert last_exc is not None
    raise last_exc


async def execute_with_failover_and_hedge(
    targets: list[str],
    call_fn: Callable[[str], Awaitable[T]],
    circuit_breaker: CircuitBreakerManager,
    hedge_delay_seconds: float | None = None,
    max_retries: int = 1,
) -> T:
    healthy = [t for t in targets if circuit_breaker.allow_request(t)]
    candidates = healthy or targets
    if not candidates:
        raise RuntimeError("No upstream targets configured")

    # Hedged execution when delay is configured and at least 2 candidates exist
    if hedge_delay_seconds is not None and len(candidates) >= 2:
        primary, secondary = candidates[0], candidates[1]
        t_primary = asyncio.create_task(_call_with_retry(primary, call_fn, circuit_breaker, max_retries=0))
        done, _ = await asyncio.wait({t_primary}, timeout=hedge_delay_seconds)
        if t_primary in done:
            try:
                return t_primary.result()
            except ProviderTransientError:
                pass
        else:
            t_secondary = asyncio.create_task(_call_with_retry(secondary, call_fn, circuit_breaker, max_retries=0))
            done2, pending2 = await asyncio.wait({t_primary, t_secondary}, return_when=asyncio.FIRST_COMPLETED)
            for finished in done2:
                try:
                    result = finished.result()
                    for p in pending2:
                        p.cancel()
                    return result
                except ProviderTransientError:
                    continue
            for p in pending2:
                try:
                    return await p
                except ProviderTransientError:
                    pass

    last_error: Exception | None = None
    for target in candidates:
        try:
            return await _call_with_retry(target, call_fn, circuit_breaker, max_retries=max_retries)
        except ProviderPermanentError:
            raise
        except ProviderTransientError as exc:
            last_error = exc
            continue

    raise last_error or RuntimeError("All upstream targets failed")
