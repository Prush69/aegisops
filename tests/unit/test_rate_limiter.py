import pytest

from services.gateway.rate_limiter import InMemoryRateLimiter


@pytest.mark.asyncio
async def test_rate_limiter_enforces_rpm_and_tpm():
    limiter = InMemoryRateLimiter()
    # Allow 2 RPM, 1000 TPM
    r1 = await limiter.check_and_consume("ten_1", rpm_limit=2, tpm_limit=1000, estimated_tokens=400)
    assert r1.allowed is True
    r2 = await limiter.check_and_consume("ten_1", rpm_limit=2, tpm_limit=1000, estimated_tokens=400)
    assert r2.allowed is True
    # 3rd request hits RPM limit
    r3 = await limiter.check_and_consume("ten_1", rpm_limit=2, tpm_limit=1000, estimated_tokens=100)
    assert r3.allowed is False
    assert r3.reason == "rpm_exceeded"
    assert r3.retry_after_seconds >= 1

    # Different tenant is isolated and hits TPM when tokens exceed 1000
    r4 = await limiter.check_and_consume("ten_2", rpm_limit=10, tpm_limit=1000, estimated_tokens=1200)
    assert r4.allowed is False
    assert r4.reason == "tpm_exceeded"
