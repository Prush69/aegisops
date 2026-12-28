from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    DLQ = "dlq"


@dataclass
class DurableJob:
    job_id: str
    job_type: str
    tenant_id: str
    idempotency_key: str
    payload: dict[str, Any]
    status: JobStatus = JobStatus.PENDING
    attempts: int = 0
    max_attempts: int = 3
    lease_owner: str | None = None
    lease_expires_at: float = 0.0
    next_retry_at: float = 0.0
    last_error: str | None = None
    result: dict[str, Any] | None = None
    created_at: float = field(default_factory=time.time)


class DurableJobQueue:
    """Celery-compatible durable job queue with idempotency, heartbeat leases, and DLQ."""

    def __init__(self, lease_ttl_seconds: float = 30.0, base_backoff_seconds: float = 1.0) -> None:
        self.lease_ttl_seconds = lease_ttl_seconds
        self.base_backoff_seconds = base_backoff_seconds
        self._jobs: dict[str, DurableJob] = {}
        self._idempotency_index: dict[str, str] = {}
        self._dlq: list[DurableJob] = []
        self._handlers: dict[str, Callable[[DurableJob], Awaitable[dict[str, Any]]]] = {}

    def register_handler(
        self,
        job_type: str,
        handler: Callable[[DurableJob], Awaitable[dict[str, Any]]],
    ) -> None:
        self._handlers[job_type] = handler

    @staticmethod
    def compute_idempotency_key(tenant_id: str, job_type: str, payload: dict[str, Any]) -> str:
        raw = json.dumps({"tenant_id": tenant_id, "job_type": job_type, "payload": payload}, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def enqueue(
        self,
        *,
        job_type: str,
        tenant_id: str,
        payload: dict[str, Any],
        idempotency_key: str | None = None,
        max_attempts: int = 3,
    ) -> tuple[DurableJob, bool]:
        """Enqueue a job idempotently. Returns (job, created_new)."""
        key = idempotency_key or self.compute_idempotency_key(tenant_id, job_type, payload)
        scoped_key = f"{tenant_id}:{key}"
        existing_id = self._idempotency_index.get(scoped_key)
        if existing_id and existing_id in self._jobs:
            return self._jobs[existing_id], False

        job = DurableJob(
            job_id=f"job_{uuid.uuid4().hex[:12]}",
            job_type=job_type,
            tenant_id=tenant_id,
            idempotency_key=key,
            payload=payload,
            max_attempts=max_attempts,
        )
        self._jobs[job.job_id] = job
        self._idempotency_index[scoped_key] = job.job_id
        return job, True

    def acquire_lease(self, worker_id: str, now: float | None = None) -> DurableJob | None:
        """Acquire a pending job or reclaim an expired running lease."""
        ts = time.time() if now is None else now
        for job in self._jobs.values():
            is_pending_ready = job.status == JobStatus.PENDING and ts >= job.next_retry_at
            is_expired_lease = job.status == JobStatus.RUNNING and ts > job.lease_expires_at
            if is_pending_ready or is_expired_lease:
                job.status = JobStatus.RUNNING
                job.attempts += 1
                job.lease_owner = worker_id
                job.lease_expires_at = ts + self.lease_ttl_seconds
                return job
        return None

    def heartbeat(self, job_id: str, worker_id: str, now: float | None = None) -> bool:
        ts = time.time() if now is None else now
        job = self._jobs.get(job_id)
        if not job or job.status != JobStatus.RUNNING or job.lease_owner != worker_id:
            return False
        job.lease_expires_at = ts + self.lease_ttl_seconds
        return True

    def complete(self, job_id: str, worker_id: str, result: dict[str, Any]) -> None:
        job = self._jobs[job_id]
        if job.lease_owner != worker_id:
            raise PermissionError(f"Worker {worker_id} does not hold lease for {job_id}")
        job.status = JobStatus.COMPLETED
        job.result = result
        job.lease_owner = None

    def fail(self, job_id: str, worker_id: str, error: str, now: float | None = None) -> JobStatus:
        ts = time.time() if now is None else now
        job = self._jobs[job_id]
        if job.lease_owner != worker_id:
            raise PermissionError(f"Worker {worker_id} does not hold lease for {job_id}")
        job.last_error = error
        job.lease_owner = None
        if job.attempts >= job.max_attempts:
            job.status = JobStatus.DLQ
            self._dlq.append(job)
        else:
            job.status = JobStatus.PENDING
            job.next_retry_at = ts + self.base_backoff_seconds * (2 ** (job.attempts - 1))
        return job.status

    async def process_next(self, worker_id: str, now: float | None = None) -> DurableJob | None:
        job = self.acquire_lease(worker_id, now=now)
        if not job:
            return None
        handler = self._handlers.get(job.job_type)
        if not handler:
            self.fail(job.job_id, worker_id, f"No handler for {job.job_type}", now=now)
            return job
        try:
            res = await handler(job)
            self.complete(job.job_id, worker_id, res)
        except Exception as exc:
            self.fail(job.job_id, worker_id, str(exc), now=now)
        return job

    def get_job(self, job_id: str) -> DurableJob | None:
        return self._jobs.get(job_id)

    def dlq_items(self) -> list[DurableJob]:
        return list(self._dlq)
