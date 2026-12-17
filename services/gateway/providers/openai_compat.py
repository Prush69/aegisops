from __future__ import annotations

from typing import Any, AsyncIterator

import httpx

from services.gateway.providers.base import (
    ProviderPermanentError,
    ProviderResponse,
    ProviderStreamChunk,
    ProviderTransientError,
)


class OpenAICompatProvider:
    """Adapter supporting OpenAI and Azure OpenAI endpoints."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        name: str = "openai",
        azure_api_version: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.name = name
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._azure_api_version = azure_api_version
        self._timeout = timeout_seconds

    async def complete(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        response_schema: dict[str, Any] | None = None,
    ) -> ProviderResponse:
        headers = {"Content-Type": "application/json"}
        if self._azure_api_version:
            headers["api-key"] = self._api_key
            url = f"{self._base_url}/openai/deployments/{model}/chat/completions?api-version={self._azure_api_version}"
        else:
            headers["Authorization"] = f"Bearer {self._api_key}"
            url = f"{self._base_url}/chat/completions"

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_schema is not None:
            payload["response_format"] = {"type": "json_object"}

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(url, headers=headers, json=payload)
        except httpx.RequestError as exc:
            raise ProviderTransientError(str(exc)) from exc

        if resp.status_code in (429, 500, 502, 503, 504):
            raise ProviderTransientError(f"HTTP {resp.status_code}: {resp.text}")
        if resp.status_code >= 400:
            raise ProviderPermanentError(f"HTTP {resp.status_code}: {resp.text}")

        data = resp.json()
        usage = data.get("usage", {})
        cached = int(usage.get("prompt_tokens_details", {}).get("cached_tokens", 0))
        choice = data["choices"][0]
        return ProviderResponse(
            provider=self.name,
            model=model,
            text=choice["message"].get("content", "") or "",
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            cached_tokens=cached,
            finish_reason=choice.get("finish_reason", "stop"),
        )

    async def stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> AsyncIterator[ProviderStreamChunk]:
        res = await self.complete(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
        yield ProviderStreamChunk(delta=res.text)
        yield ProviderStreamChunk(
            done=True,
            prompt_tokens=res.prompt_tokens,
            output_tokens=res.output_tokens,
            cached_tokens=res.cached_tokens,
        )

    async def embed(self, model: str, text: str) -> list[float]:
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(f"{self._base_url}/embeddings", headers=headers, json={"model": model, "input": text})
        if resp.status_code >= 400:
            raise ProviderTransientError(f"HTTP {resp.status_code}: {resp.text}")
        return list(resp.json()["data"][0]["embedding"])
