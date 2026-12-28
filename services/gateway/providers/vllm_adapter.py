from __future__ import annotations

import os
from typing import Any, AsyncIterator

import httpx

from services.gateway.providers.base import ProviderAdapter, ProviderResponse, ProviderStreamChunk


class VLLMProviderAdapter(ProviderAdapter):
    """OpenAI-compatible vLLM adapter for self-hosted open-weight models (e.g., Qwen/Llama)."""

    name = "vllm"

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.base_url = (base_url or os.getenv("VLLM_BASE_URL", "http://localhost:8004/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("VLLM_API_KEY", "EMPTY")
        self.timeout_seconds = timeout_seconds

    async def complete(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        response_schema: dict[str, Any] | None = None,
    ) -> ProviderResponse:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        choice = (data.get("choices") or [{}])[0]
        content = str(choice.get("message", {}).get("content", ""))
        usage = data.get("usage", {})
        return ProviderResponse(
            provider=self.name,
            model=str(data.get("model", model)),
            text=content,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            cached_tokens=0,
        )

    async def stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> AsyncIterator[ProviderStreamChunk]:
        res = await self.complete(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
        yield ProviderStreamChunk(
            delta=res.text,
            done=True,
            prompt_tokens=res.prompt_tokens,
            output_tokens=res.output_tokens,
            cached_tokens=res.cached_tokens,
        )
