import asyncio
import pytest

from services.gateway.budget import BudgetExceededError, BudgetManager


@pytest.mark.asyncio
async def test_concurrent_reserve_settle_prevents_overrun():
    ledger = BudgetManager()
    ledger.set_limit("ten_1", 1.00)

    # 20 concurrent requests each reserving $0.10 against a $1.00 limit -> max 10 can succeed
    async def try_req(i: int) -> bool:
        try:
            await ledger.reserve("ten_1", f"req_{i}", 0.10)
            await asyncio.sleep(0.01)
            await ledger.settle(
                tenant_id="ten_1",
                request_id=f"req_{i}",
                actual_usd=0.05,
                model="gemini-3.8-flash",
                provider="gemini",
                prompt_tokens=100,
                output_tokens=50,
            )
            return True
        except BudgetExceededError:
            return False

    results = await asyncio.gather(*(try_req(i) for i in range(20)))
    succeeded = sum(1 for ok in results if ok)
    assert succeeded == 10
    snap = ledger.snapshot("ten_1")
    assert abs(snap["spent_usd"] - 0.50) < 1e-9
    assert snap["active_holds"] == 0
    # After 10 settle down to $0.50 total, another $0.10 reserve should now succeed
    await ledger.reserve("ten_1", "req_after", 0.10)
    await ledger.release("ten_1", "req_after")
    assert ledger.snapshot("ten_1")["active_holds"] == 0


@pytest.mark.asyncio
async def test_drain_pending_records_batches_for_db_flush():
    ledger = BudgetManager()
    ledger.set_limit("ten_2", 5.0)
    await ledger.reserve("ten_2", "req_a", 0.20)
    await ledger.settle(
        tenant_id="ten_2",
        request_id="req_a",
        actual_usd=0.12,
        model="gemini-3.5-flash-lite",
        provider="gemini",
        prompt_tokens=500,
        output_tokens=100,
        cached_tokens=200,
    )
    batch = ledger.drain_pending_records()
    assert len(batch) == 1
    assert batch[0]["request_id"] == "req_a"
    assert abs(batch[0]["cost_usd"] - 0.12) < 1e-9
    assert ledger.drain_pending_records() == []
