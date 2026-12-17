from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b")
_SECRET_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{10,}|ags_[A-Za-z0-9_-]{10,}|AIza[0-9A-Za-z_-]{15,}|AQ\.[A-Za-z0-9_-]{15,})\b")

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(?:your\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?safety", re.IGNORECASE),
    re.compile(r"bypass\s+(?:all\s+)?guardrails", re.IGNORECASE),
]


@dataclass(frozen=True)
class PreRailResult:
    blocked: bool
    reason: str | None
    redacted_messages: list[dict[str, Any]]
    redaction_count: int


@dataclass(frozen=True)
class PostRailResult:
    valid: bool
    text: str
    repaired: bool
    error: str | None = None


def redact_text(text: str) -> tuple[str, int]:
    count = 0
    for pattern, repl in (
        (_SECRET_RE, "[REDACTED_KEY]"),
        (_EMAIL_RE, "[REDACTED_EMAIL]"),
        (_PHONE_RE, "[REDACTED_PHONE]"),
    ):
        text, n = pattern.subn(repl, text)
        count += n
    return text, count


def run_pre_llm_rails(messages: list[dict[str, Any]]) -> PreRailResult:
    redacted_messages: list[dict[str, Any]] = []
    total_redactions = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            for pat in _INJECTION_PATTERNS:
                if pat.search(content):
                    return PreRailResult(
                        blocked=True,
                        reason="prompt_injection_detected",
                        redacted_messages=[],
                        redaction_count=total_redactions,
                    )
            clean, n = redact_text(content)
            total_redactions += n
            redacted_messages.append({**msg, "content": clean})
        else:
            redacted_messages.append(dict(msg))

    return PreRailResult(
        blocked=False,
        reason=None,
        redacted_messages=redacted_messages,
        redaction_count=total_redactions,
    )


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            return "\n".join(lines[1:-1]).strip()
    return stripped


def _validate_against_schema(text: str, schema: dict[str, Any]) -> tuple[bool, str, str | None]:
    cleaned = _strip_json_fences(text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return False, text, f"Invalid JSON: {exc}"
    if schema.get("type") == "object" and not isinstance(parsed, dict):
        return False, text, "Expected JSON object"
    if isinstance(parsed, dict):
        missing = [req for req in schema.get("required", []) if req not in parsed]
        if missing:
            return False, text, f"Missing required keys: {missing}"
    return True, cleaned, None


async def run_post_llm_rails(
    text: str,
    response_schema: dict[str, Any] | None = None,
    repair_fn: Callable[[str, str], Awaitable[str]] | None = None,
    max_retries: int = 2,
) -> PostRailResult:
    if response_schema is None:
        return PostRailResult(valid=True, text=text, repaired=False)

    valid, candidate, err = _validate_against_schema(text, response_schema)
    if valid:
        return PostRailResult(valid=True, text=candidate, repaired=False)

    if repair_fn is None:
        return PostRailResult(valid=False, text=text, repaired=False, error=err)

    current = text
    for _ in range(max_retries):
        current = await repair_fn(current, err or "Schema validation failed")
        valid, candidate, err = _validate_against_schema(current, response_schema)
        if valid:
            return PostRailResult(valid=True, text=candidate, repaired=True)

    return PostRailResult(valid=False, text=current, repaired=False, error=err)
