from __future__ import annotations

from typing import Any, AsyncIterator

import httpx

from services.gateway.providers.base import (
    ProviderPermanentError,
    ProviderResponse,
    ProviderStreamChunk,
    ProviderTransientError,
)


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str, timeout_seconds: float = 30.0) -> None:
        self._api_key = api_key
        self._timeout = timeout_seconds

    async def complete(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        response_schema: dict[str, Any] | None = None,
    ) -> ProviderResponse:
        system_parts = [str(m["content"]) for m in messages if m.get("role") == "system"]
        chat_msgs = [
            {"role": m.get("role", "user"), "content": str(m.get("content", ""))}
            for m in messages
            if m.get("role") != "system"
        ]
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": chat_msgs or [{"role": "user", "content": ""}],
        }
        if system_parts:
            payload["system"] = [
                {"type": "text", "text": "\n\n".join(system_parts), "cache_control": {"type": "ephemeral"}}
            ]

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload)
        except httpx.RequestError as exc:
            raise ProviderTransientError(str(exc)) from exc

        if resp.status_code in (429, 500, 502, 503, 504, 529):
            raise ProviderTransientError(f"HTTP {resp.status_code}: {resp.text}")
        if resp.status_code >= 400:
            raise ProviderPermanentError(f"HTTP {resp.status_code}: {resp.text}")

        data = resp.json()
        usage = data.get("usage", {})
        text_blocks = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
        return ProviderResponse(
            provider=self.name,
            model=model,
            text="".join(text_blocks),
            prompt_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            cached_tokens=int(usage.get("cache_read_input_tokens", 0)),
            finish_reason=data.get("stop_reason", "end_turn"),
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
        raise ProviderPermanentError("Anthropic does not expose a native embeddings endpoint")
