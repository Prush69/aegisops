from __future__ import annotations

from typing import Any, AsyncIterator

from services.gateway.providers.base import (
    ProviderPermanentError,
    ProviderResponse,
    ProviderStreamChunk,
)


class BedrockProvider:
    """AWS Bedrock Converse adapter (requires boto3 + AWS credentials)."""

    name = "bedrock"

    def __init__(self, region: str = "us-east-1") -> None:
        self._region = region

    async def complete(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        response_schema: dict[str, Any] | None = None,
    ) -> ProviderResponse:
        raise ProviderPermanentError(
            f"AWS Bedrock runtime requires boto3 & AWS credentials configured for region {self._region}"
        )

    async def stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> AsyncIterator[ProviderStreamChunk]:
        res = await self.complete(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
        yield ProviderStreamChunk(delta=res.text, done=True)

    async def embed(self, model: str, text: str) -> list[float]:
        raise ProviderPermanentError("AWS Bedrock embeddings require boto3 & AWS credentials")
