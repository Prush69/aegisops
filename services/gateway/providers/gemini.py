from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator

from google import genai

from services.gateway.providers.base import (
    ProviderPermanentError,
    ProviderResponse,
    ProviderStreamChunk,
    ProviderTransientError,
)


def _split_system_and_turns(messages: list[dict[str, Any]]) -> tuple[str | None, list[dict[str, Any]]]:
    system_parts: list[str] = []
    turns: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = str(msg.get("content", ""))
        if role == "system":
            system_parts.append(content)
        else:
            mapped_role = "model" if role == "assistant" else "user"
            turns.append({"role": mapped_role, "content": content})
    system_instruction = "\n\n".join(system_parts) if system_parts else None
    if not turns:
        turns = [{"role": "user", "content": ""}]
    return system_instruction, turns


def _classify_genai_error(exc: Exception) -> Exception:
    msg = str(exc)
    lower = msg.lower()
    if any(code in lower for code in ("429", "500", "502", "503", "504", "timeout", "unavailable", "resource_exhausted")):
        return ProviderTransientError(msg)
    if any(code in lower for code in ("400", "401", "403", "invalid_argument", "permission_denied")):
        return ProviderPermanentError(msg)
    return ProviderTransientError(msg)


class GeminiProvider:
    name = "gemini"

    def __init__(self, api_key: str) -> None:
        self._client = genai.Client(api_key=api_key)

    async def complete(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        response_schema: dict[str, Any] | None = None,
    ) -> ProviderResponse:
        system_instruction, turns = _split_system_and_turns(messages)
        kwargs: dict[str, Any] = {
            "model": model.removeprefix("models/"),
            "input": turns if len(turns) > 1 else turns[0]["content"],
            "generation_config": {
                "temperature": temperature,
                "max_output_tokens": max_tokens,
            },
        }
        if system_instruction:
            kwargs["system_instruction"] = system_instruction
        if response_schema is not None:
            kwargs["response_format"] = {
                "type": "text",
                "mime_type": "application/json",
                "schema": response_schema,
            }

        def _run():
            return self._client.interactions.create(**kwargs)

        try:
            interaction = await asyncio.to_thread(_run)
        except Exception as exc:
            raise _classify_genai_error(exc) from exc

        usage = getattr(interaction, "usage", None)
        prompt_tokens = int(getattr(usage, "total_input_tokens", 0) or getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "total_output_tokens", 0) or getattr(usage, "output_tokens", 0) or 0)
        cached_tokens = int(getattr(usage, "total_cached_tokens", 0) or getattr(usage, "cached_tokens", 0) or 0)
        return ProviderResponse(
            provider=self.name,
            model=model,
            text=interaction.output_text or "",
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
        )

    async def stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> AsyncIterator[ProviderStreamChunk]:
        system_instruction, turns = _split_system_and_turns(messages)
        kwargs: dict[str, Any] = {
            "model": model.removeprefix("models/"),
            "input": turns if len(turns) > 1 else turns[0]["content"],
            "generation_config": {
                "temperature": temperature,
                "max_output_tokens": max_tokens,
            },
            "stream": True,
        }
        if system_instruction:
            kwargs["system_instruction"] = system_instruction

        def _collect_chunks() -> list[ProviderStreamChunk]:
            chunks: list[ProviderStreamChunk] = []
            stream = self._client.interactions.create(**kwargs)
            for event in stream:
                etype = getattr(event, "event_type", "")
                if etype == "step.delta":
                    delta = getattr(event, "delta", None)
                    if delta is not None and getattr(delta, "type", "") == "text":
                        chunks.append(ProviderStreamChunk(delta=getattr(delta, "text", "") or ""))
                elif etype == "interaction.completed":
                    interaction = getattr(event, "interaction", None)
                    usage = getattr(interaction, "usage", None)
                    chunks.append(
                        ProviderStreamChunk(
                            done=True,
                            prompt_tokens=int(getattr(usage, "total_input_tokens", 0) or getattr(usage, "input_tokens", 0) or 0),
                            output_tokens=int(getattr(usage, "total_output_tokens", 0) or getattr(usage, "output_tokens", 0) or 0),
                            cached_tokens=int(getattr(usage, "total_cached_tokens", 0) or getattr(usage, "cached_tokens", 0) or 0),
                        )
                    )
            return chunks

        try:
            chunks = await asyncio.to_thread(_collect_chunks)
        except Exception as exc:
            raise _classify_genai_error(exc) from exc

        for ch in chunks:
            yield ch

    async def embed(self, model: str, text: str) -> list[float]:
        def _run() -> list[float]:
            res = self._client.models.embed_content(model=model.removeprefix("models/"), contents=text)
            embeddings = getattr(res, "embeddings", None) or []
            if not embeddings:
                return []
            return list(embeddings[0].values)

        try:
            return await asyncio.to_thread(_run)
        except Exception as exc:
            raise _classify_genai_error(exc) from exc
