from __future__ import annotations

from dataclasses import dataclass
from typing import Any, AsyncIterator, Protocol


class ProviderTransientError(Exception):
    """Retryable upstream failure (429, 5xx, timeout, network)."""


class ProviderPermanentError(Exception):
    """Non-retryable client/auth/schema failure (400, 401, 403)."""


@dataclass(frozen=True)
class ProviderResponse:
    provider: str
    model: str
    text: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    finish_reason: str = "stop"


@dataclass(frozen=True)
class ProviderStreamChunk:
    delta: str = ""
    done: bool = False
    prompt_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0


class ProviderAdapter(Protocol):
    name: str

    async def complete(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        response_schema: dict[str, Any] | None = None,
    ) -> ProviderResponse: ...

    async def stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> AsyncIterator[ProviderStreamChunk]: ...

    async def embed(self, model: str, text: str) -> list[float]: ...
