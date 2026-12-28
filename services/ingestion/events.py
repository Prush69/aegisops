from __future__ import annotations

import hashlib
import hmac
import time
from dataclasses import dataclass
from typing import Any

from services.ingestion.worker import DurableJob, DurableJobQueue


class WebhookSignatureError(ValueError):
    """Raised when an incoming webhook fails HMAC or replay-window validation."""


class WebhookVerifier:
    """HMAC-SHA256 webhook signature verifier with replay protection."""

    def __init__(self, secret: str, max_skew_seconds: int = 300) -> None:
        self.secret = secret.encode("utf-8")
        self.max_skew_seconds = max_skew_seconds

    def sign(self, body: bytes, timestamp: int | None = None) -> tuple[str, str]:
        ts = int(time.time()) if timestamp is None else timestamp
        signed_payload = f"{ts}.".encode("utf-8") + body
        digest = hmac.new(self.secret, signed_payload, hashlib.sha256).hexdigest()
        return f"t={ts},v1={digest}", str(ts)

    def verify(self, body: bytes, signature_header: str, now: int | None = None) -> None:
        if not signature_header:
            raise WebhookSignatureError("Missing X-Aegis-Signature header")
        parts: dict[str, str] = {}
        for item in signature_header.split(","):
            if "=" in item:
                k, v = item.strip().split("=", 1)
                parts[k] = v
        if "t" not in parts or "v1" not in parts:
            raise WebhookSignatureError("Malformed signature header")
        try:
            ts = int(parts["t"])
        except ValueError as exc:
            raise WebhookSignatureError("Invalid timestamp in signature") from exc

        current = int(time.time()) if now is None else now
        if abs(current - ts) > self.max_skew_seconds:
            raise WebhookSignatureError("Webhook timestamp outside replay window")

        signed_payload = f"{ts}.".encode("utf-8") + body
        expected = hmac.new(self.secret, signed_payload, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, parts["v1"]):
            raise WebhookSignatureError("HMAC signature mismatch")


@dataclass
class KafkaMessage:
    topic: str
    key: str
    value: dict[str, Any]


class KafkaEventPipeline:
    """Kafka consumer/producer bridge dispatching ingestion events into DurableJobQueue."""

    def __init__(self, queue: DurableJobQueue) -> None:
        self.queue = queue
        self._buffer: list[KafkaMessage] = []

    def publish(self, topic: str, key: str, value: dict[str, Any]) -> None:
        self._buffer.append(KafkaMessage(topic=topic, key=key, value=value))

    def consume_batch(self, max_messages: int = 50) -> list[DurableJob]:
        jobs: list[DurableJob] = []
        batch = self._buffer[:max_messages]
        self._buffer = self._buffer[max_messages:]
        for msg in batch:
            tenant_id = str(msg.value.get("tenant_id", "default"))
            job_type = str(msg.value.get("job_type", msg.topic))
            idem = msg.value.get("idempotency_key") or f"{msg.topic}:{msg.key}"
            job, _ = self.queue.enqueue(
                job_type=job_type,
                tenant_id=tenant_id,
                payload=msg.value,
                idempotency_key=idem,
            )
            jobs.append(job)
        return jobs
