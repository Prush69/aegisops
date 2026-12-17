from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class MessageRecord:
    role: str
    content: str
    token_count: int = 0
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    pruned_at: datetime | None = None


def needs_compaction(latest_tokens: int, context_window: int, threshold: float = 0.80) -> bool:
    return context_window > 0 and latest_tokens >= int(context_window * threshold)


def prune_tool_outputs(
    messages: list[MessageRecord],
    *,
    protect_tokens: int = 40_000,
    min_reclaim_tokens: int = 20_000,
) -> int:
    user_turns = sum(1 for m in messages if m.role == "user")
    if user_turns < 2:
        return 0

    protected_seen = 0
    to_prune: list[MessageRecord] = []
    reclaimable = 0

    for msg in reversed(messages):
        if msg.role != "tool":
            continue
        if msg.pruned_at is not None:
            break
        if protected_seen < protect_tokens:
            protected_seen += msg.token_count
            continue
        to_prune.append(msg)
        reclaimable += msg.token_count

    if reclaimable < min_reclaim_tokens:
        return 0

    now = datetime.now(timezone.utc)
    actually_reclaimed = 0
    for msg in to_prune:
        old_tokens = msg.token_count
        msg.content = "old tool result content cleared"
        msg.token_count = max(1, len(msg.content) // 4)
        msg.pruned_at = now
        actually_reclaimed += max(0, old_tokens - msg.token_count)
    return actually_reclaimed


def build_compaction_prompt(messages: list[MessageRecord]) -> str:
    blocks: list[str] = []
    for msg in messages:
        if msg.role == "system":
            continue
        if msg.role == "tool":
            blocks.append(f"[tool:{msg.tool_call_id or ''}] {msg.content[:2000]}")
        elif msg.role == "assistant":
            blocks.append(f"[assistant] {msg.content[:3000]}")
        else:
            blocks.append(f"[user] {msg.content[:1500]}")

    history = "\n\n---\n\n".join(blocks)
    return (
        "Produce a structured continuation brief with these 7 sections:\n"
        "1. Original Goal\n2. Completed Actions\n3. Current State\n"
        "4. In-Progress Work\n5. Remaining Tasks\n6. Next Step\n7. Key Context\n\n"
        f"Conversation:\n{history}"
    )
