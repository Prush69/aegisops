from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass
from typing import Any

_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_POLARITY_WORDS = {
    "approve",
    "approved",
    "reject",
    "rejected",
    "enable",
    "enabled",
    "disable",
    "disabled",
    "allow",
    "block",
    "deny",
    "cancel",
    "create",
    "delete",
    "not",
    "never",
    "no",
    "without",
}


def optimize_prefix_order(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep static system/developer instructions first to maximize provider KV prefix caching."""
    system_msgs = [dict(m) for m in messages if m.get("role") == "system"]
    other_msgs = [dict(m) for m in messages if m.get("role") != "system"]
    return system_msgs + other_msgs


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _equivalence_gate(query_a: str, query_b: str) -> bool:
    """Stage-2 gate preventing false-positive semantic hits on mismatched numbers or polarity."""
    nums_a = _NUMBER_RE.findall(query_a)
    nums_b = _NUMBER_RE.findall(query_b)
    if nums_a != nums_b:
        return False
    words_a = {w.lower() for w in re.findall(r"[a-zA-Z]+", query_a)} & _POLARITY_WORDS
    words_b = {w.lower() for w in re.findall(r"[a-zA-Z]+", query_b)} & _POLARITY_WORDS
    if words_a != words_b:
        return False
    return True


@dataclass
class _CacheEntry:
    tenant_id: str
    model: str
    query_text: str
    embedding: list[float]
    response_text: str
    expires_at: float


@dataclass(frozen=True)
class CacheHit:
    response_text: str
    similarity: float
    cache_type: str  # "exact" | "semantic"


class SemanticCache:
    """2-stage semantic cache (cosine + Stage-2 entity/polarity gate) with single-flight coalescing."""

    def __init__(
        self,
        similarity_threshold: float = 0.88,
        ttl_seconds: int = 900,
        redis_client=None,
    ) -> None:
        self._threshold = similarity_threshold
        self._ttl = ttl_seconds
        self._redis = redis_client
        self._entries: dict[str, list[_CacheEntry]] = {}
        self._inflight: dict[str, asyncio.Lock] = {}

    def inflight_lock(self, tenant_id: str, model: str, query_text: str) -> asyncio.Lock:
        key = hashlib.sha256(f"{tenant_id}:{model}:{query_text.strip()}".encode("utf-8")).hexdigest()
        lock = self._inflight.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._inflight[key] = lock
        return lock

    async def lookup(
        self,
        tenant_id: str,
        model: str,
        query_text: str,
        embedding: list[float] | None,
    ) -> CacheHit | None:
        now = time.time()
        norm_query = " ".join(query_text.strip().lower().split())

        if self._redis is not None:
            exact_key = f"aegisops:sc:exact:{tenant_id}:{model}:{hashlib.sha256(norm_query.encode()).hexdigest()}"
            raw = await self._redis.get(exact_key)
            if raw:
                payload = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
                return CacheHit(response_text=payload["response_text"], similarity=1.0, cache_type="exact")

        bucket = self._entries.get(tenant_id, [])
        active = [e for e in bucket if e.expires_at > now]
        self._entries[tenant_id] = active

        best_entry: _CacheEntry | None = None
        best_sim = -1.0
        for entry in active:
            if entry.model != model:
                continue
            if " ".join(entry.query_text.strip().lower().split()) == norm_query:
                return CacheHit(response_text=entry.response_text, similarity=1.0, cache_type="exact")
            if embedding is not None and entry.embedding:
                sim = _cosine_similarity(embedding, entry.embedding)
                if sim >= self._threshold and sim > best_sim:
                    if _equivalence_gate(query_text, entry.query_text):
                        best_sim = sim
                        best_entry = entry

        if best_entry is not None:
            return CacheHit(
                response_text=best_entry.response_text,
                similarity=best_sim,
                cache_type="semantic",
            )
        return None

    async def store(
        self,
        tenant_id: str,
        model: str,
        query_text: str,
        embedding: list[float] | None,
        response_text: str,
    ) -> None:
        now = time.time()
        norm_query = " ".join(query_text.strip().lower().split())
        entry = _CacheEntry(
            tenant_id=tenant_id,
            model=model,
            query_text=query_text,
            embedding=embedding or [],
            response_text=response_text,
            expires_at=now + self._ttl,
        )
        self._entries.setdefault(tenant_id, []).append(entry)

        if self._redis is not None:
            exact_key = f"aegisops:sc:exact:{tenant_id}:{model}:{hashlib.sha256(norm_query.encode()).hexdigest()}"
            await self._redis.set(
                exact_key,
                json.dumps({"response_text": response_text}),
                ex=self._ttl,
            )
