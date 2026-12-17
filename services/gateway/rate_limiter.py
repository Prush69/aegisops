from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    reason: str | None = None
    retry_after_seconds: int = 0
    remaining_rpm: int = 0
    remaining_tpm: int = 0


class RateLimiter(Protocol):
    async def check_and_consume(
        self,
        tenant_id: str,
        rpm_limit: int,
        tpm_limit: int,
        estimated_tokens: int,
    ) -> RateLimitResult: ...


class InMemoryRateLimiter:
    """Fixed-minute window atomic rate limiter for unit/in-process runs."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._windows: dict[tuple[str, int], list[int]] = {}

    async def check_and_consume(
        self,
        tenant_id: str,
        rpm_limit: int,
        tpm_limit: int,
        estimated_tokens: int,
    ) -> RateLimitResult:
        now = int(time.time())
        bucket = now // 60
        retry_after = max(1, 60 - (now % 60))
        async with self._lock:
            key = (tenant_id, bucket)
            req_count, tok_count = self._windows.get(key, [0, 0])
            if req_count + 1 > rpm_limit:
                return RateLimitResult(
                    allowed=False,
                    reason="rpm_exceeded",
                    retry_after_seconds=retry_after,
                    remaining_rpm=0,
                    remaining_tpm=max(0, tpm_limit - tok_count),
                )
            if tok_count + estimated_tokens > tpm_limit:
                return RateLimitResult(
                    allowed=False,
                    reason="tpm_exceeded",
                    retry_after_seconds=retry_after,
                    remaining_rpm=max(0, rpm_limit - req_count),
                    remaining_tpm=max(0, tpm_limit - tok_count),
                )
            self._windows[key] = [req_count + 1, tok_count + estimated_tokens]
            return RateLimitResult(
                allowed=True,
                remaining_rpm=max(0, rpm_limit - (req_count + 1)),
                remaining_tpm=max(0, tpm_limit - (tok_count + estimated_tokens)),
            )


_LUA_LIMITER = """
local rpm_key = KEYS[1]
local tpm_key = KEYS[2]
local rpm_limit = tonumber(ARGV[1])
local tpm_limit = tonumber(ARGV[2])
local est_tokens = tonumber(ARGV[3])
local ttl = tonumber(ARGV[4])

local cur_rpm = tonumber(redis.call("GET", rpm_key) or "0")
if cur_rpm + 1 > rpm_limit then
  return {0, "rpm_exceeded", cur_rpm, tonumber(redis.call("GET", tpm_key) or "0")}
end

local cur_tpm = tonumber(redis.call("GET", tpm_key) or "0")
if cur_tpm + est_tokens > tpm_limit then
  return {0, "tpm_exceeded", cur_rpm, cur_tpm}
end

local new_rpm = redis.call("INCR", rpm_key)
if new_rpm == 1 then redis.call("EXPIRE", rpm_key, ttl) end
local new_tpm = redis.call("INCRBY", tpm_key, est_tokens)
if new_tpm == est_tokens then redis.call("EXPIRE", tpm_key, ttl) end
return {1, "ok", new_rpm, new_tpm}
"""


class RedisRateLimiter:
    """Atomic Redis Lua RPM/TPM rate limiter."""

    def __init__(self, redis_client) -> None:
        self._redis = redis_client
        self._script = self._redis.register_script(_LUA_LIMITER)

    async def check_and_consume(
        self,
        tenant_id: str,
        rpm_limit: int,
        tpm_limit: int,
        estimated_tokens: int,
    ) -> RateLimitResult:
        now = int(time.time())
        bucket = now // 60
        retry_after = max(1, 60 - (now % 60))
        rpm_key = f"aegisops:rl:{tenant_id}:rpm:{bucket}"
        tpm_key = f"aegisops:rl:{tenant_id}:tpm:{bucket}"
        allowed, reason, cur_rpm, cur_tpm = await self._script(
            keys=[rpm_key, tpm_key],
            args=[rpm_limit, tpm_limit, estimated_tokens, retry_after + 5],
        )
        reason_str = reason.decode("utf-8") if isinstance(reason, bytes) else str(reason)
        if int(allowed) == 0:
            return RateLimitResult(
                allowed=False,
                reason=reason_str,
                retry_after_seconds=retry_after,
                remaining_rpm=max(0, rpm_limit - int(cur_rpm)),
                remaining_tpm=max(0, tpm_limit - int(cur_tpm)),
            )
        return RateLimitResult(
            allowed=True,
            remaining_rpm=max(0, rpm_limit - int(cur_rpm)),
            remaining_tpm=max(0, tpm_limit - int(cur_tpm)),
        )
