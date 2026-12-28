from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from services.agent_runtime.tools.registry import CapabilityToolRegistry


@dataclass(frozen=True)
class SubagentDefinition:
    name: str
    description: str
    allowed_tools: list[str] = field(default_factory=list)
    max_turns: int = 10
    timeout_seconds: float = 60.0


class SubagentRunner:
    """Executes isolated depth-1 read-only subagents with stripped recursive subagent_* tools."""

    def __init__(
        self,
        registry: CapabilityToolRegistry,
        step_fn: Callable[[SubagentDefinition, str, set[str]], Awaitable[str]] | None = None,
    ) -> None:
        self._registry = registry
        self._step_fn = step_fn

    async def run(self, definition: SubagentDefinition, goal: str) -> dict[str, Any]:
        # Depth-1 structural cap: strip any subagent_* tool
        safe_tools = {t for t in definition.allowed_tools if not t.startswith("subagent_")}
        available = [t for t in self._registry.list_names(safe_tools)]

        async def _exec() -> str:
            if self._step_fn is not None:
                return await self._step_fn(definition, goal, safe_tools)
            if not available:
                return f"[{definition.name}] No tools available for goal: {goal}"
            first_out = await self._registry.invoke(available[0], {"goal": goal}, allowed_tools=safe_tools)
            return f"[{definition.name}] Investigated via {available[0]}: {first_out}"

        try:
            summary = await asyncio.wait_for(_exec(), timeout=definition.timeout_seconds)
            return {
                "subagent": definition.name,
                "status": "completed",
                "allowed_tools": sorted(safe_tools),
                "summary": summary,
            }
        except asyncio.TimeoutError:
            return {
                "subagent": definition.name,
                "status": "timeout",
                "allowed_tools": sorted(safe_tools),
                "summary": f"Subagent timed out after {definition.timeout_seconds}s",
            }
