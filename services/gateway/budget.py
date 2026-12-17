from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from services.gateway.db import SpendLedger


class BudgetExceededError(Exception):
    pass


@dataclass
class _TenantBudgetState:
    limit_usd: float = 50.0
    spent_usd: float = 0.0
    holds: dict[str, float] = field(default_factory=dict)


class BudgetManager:
    """Two-phase reserve/settle budget ledger with async batched DB flush."""

    def __init__(self, default_limit_usd: float = 50.0) -> None:
        self._default_limit = default_limit_usd
        self._lock = asyncio.Lock()
        self._tenants: dict[str, _TenantBudgetState] = {}
        self._pending_records: list[dict[str, Any]] = []

    def _get_or_create(self, tenant_id: str) -> _TenantBudgetState:
        state = self._tenants.get(tenant_id)
        if state is None:
            state = _TenantBudgetState(limit_usd=self._default_limit)
            self._tenants[tenant_id] = state
        return state

    def set_limit(self, tenant_id: str, limit_usd: float) -> None:
        state = self._get_or_create(tenant_id)
        state.limit_usd = max(0.0, limit_usd)

    async def load_from_db(self, session: AsyncSession) -> None:
        rows = (
            await session.execute(
                select(SpendLedger.tenant_id, func.coalesce(func.sum(SpendLedger.cost_usd), 0.0)).group_by(
                    SpendLedger.tenant_id
                )
            )
        ).all()
        async with self._lock:
            for tenant_id, spent in rows:
                state = self._get_or_create(tenant_id)
                state.spent_usd = float(spent or 0.0)

    async def reserve(self, tenant_id: str, request_id: str, amount_usd: float) -> None:
        if amount_usd < 0 or not request_id:
            raise ValueError("nonnegative amount and request_id required")
        async with self._lock:
            state = self._get_or_create(tenant_id)
            if request_id in state.holds:
                raise ValueError(f"Duplicate reservation for {request_id}")
            projected = state.spent_usd + sum(state.holds.values()) + amount_usd
            if projected > state.limit_usd + 1e-9:
                raise BudgetExceededError(
                    f"Tenant '{tenant_id}' budget exceeded: projected ${projected:.6f} > limit ${state.limit_usd:.2f}"
                )
            state.holds[request_id] = amount_usd

    async def settle(
        self,
        tenant_id: str,
        request_id: str,
        actual_usd: float,
        model: str,
        provider: str,
        prompt_tokens: int = 0,
        output_tokens: int = 0,
        cached_tokens: int = 0,
    ) -> None:
        if actual_usd < 0:
            raise ValueError("actual_usd must be non-negative")
        async with self._lock:
            state = self._get_or_create(tenant_id)
            if request_id not in state.holds:
                raise ValueError(f"Unknown reservation: {request_id}")
            state.holds.pop(request_id)
            state.spent_usd += actual_usd
            self._pending_records.append(
                {
                    "tenant_id": tenant_id,
                    "request_id": request_id,
                    "model": model,
                    "provider": provider,
                    "prompt_tokens": prompt_tokens,
                    "output_tokens": output_tokens,
                    "cached_tokens": cached_tokens,
                    "cost_usd": actual_usd,
                }
            )

    async def release(self, tenant_id: str, request_id: str) -> None:
        async with self._lock:
            state = self._get_or_create(tenant_id)
            state.holds.pop(request_id, None)

    def snapshot(self, tenant_id: str) -> dict[str, Any]:
        state = self._get_or_create(tenant_id)
        return {
            "tenant_id": tenant_id,
            "limit_usd": state.limit_usd,
            "spent_usd": state.spent_usd,
            "reserved_usd": sum(state.holds.values()),
            "active_holds": len(state.holds),
        }

    def drain_pending_records(self) -> list[dict[str, Any]]:
        if not self._pending_records:
            return []
        drained = list(self._pending_records)
        self._pending_records.clear()
        return drained

    async def flush_to_db(self, session_factory: async_sessionmaker[AsyncSession]) -> int:
        batch = self.drain_pending_records()
        if not batch:
            return 0
        async with session_factory() as session:
            for item in batch:
                session.add(SpendLedger(**item))
            await session.commit()
        return len(batch)
