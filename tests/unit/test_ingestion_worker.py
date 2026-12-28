import json
import pytest

from services.ingestion.events import KafkaEventPipeline, WebhookSignatureError, WebhookVerifier
from services.ingestion.worker import DurableJobQueue, JobStatus


@pytest.mark.asyncio
async def test_durable_queue_idempotency_lease_expiry_and_dlq():
    q = DurableJobQueue(lease_ttl_seconds=10.0, base_backoff_seconds=2.0)
    j1, created1 = q.enqueue(job_type="ocr", tenant_id="t1", payload={"doc": "inv1.pdf"}, max_attempts=2)
    j2, created2 = q.enqueue(job_type="ocr", tenant_id="t1", payload={"doc": "inv1.pdf"}, max_attempts=2)
    assert created1 is True
    assert created2 is False
    assert j1.job_id == j2.job_id

    # Worker 1 acquires lease at t=100, extends with heartbeat, then dies
    acquired = q.acquire_lease("worker-1", now=100.0)
    assert acquired is not None and acquired.attempts == 1
    assert q.heartbeat(acquired.job_id, "worker-1", now=105.0) is True

    # Before lease expires at t=114, worker-2 cannot steal it
    assert q.acquire_lease("worker-2", now=114.0) is None
    # After lease expires at t=116, worker-2 reclaims it
    reclaimed = q.acquire_lease("worker-2", now=116.0)
    assert reclaimed is not None and reclaimed.attempts == 2 and reclaimed.lease_owner == "worker-2"

    # Failing at max_attempts moves job to DLQ
    status = q.fail(reclaimed.job_id, "worker-2", "boom", now=117.0)
    assert status == JobStatus.DLQ
    assert len(q.dlq_items()) == 1


def test_webhook_hmac_verification_and_kafka_dispatch():
    verifier = WebhookVerifier(secret="top-secret", max_skew_seconds=60)
    body = json.dumps({"tenant_id": "t1", "doc": "a.pdf"}).encode("utf-8")
    sig, _ = verifier.sign(body, timestamp=1000)
    verifier.verify(body, sig, now=1030)

    with pytest.raises(WebhookSignatureError):
        verifier.verify(body, sig, now=1200)  # expired replay window
    with pytest.raises(WebhookSignatureError):
        verifier.verify(b"tampered", sig, now=1030)

    q = DurableJobQueue()
    kafka = KafkaEventPipeline(q)
    kafka.publish("document.uploaded", "doc-1", {"tenant_id": "t1", "job_type": "ocr", "uri": "s3://b/1.pdf"})
    jobs = kafka.consume_batch()
    assert len(jobs) == 1
    assert jobs[0].tenant_id == "t1"
