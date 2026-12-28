from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable


@dataclass
class ADKAgentSpec:
    """Google ADK-compatible sequential/tool agent specification alongside LangGraph."""

    name: str
    model: str
    instruction: str
    tools: dict[str, Callable[..., Awaitable[Any]]] = field(default_factory=dict)
    sub_agents: list[ADKAgentSpec] = field(default_factory=list)

    async def run(self, user_input: str, *, tool_name: str | None = None, tool_args: dict[str, Any] | None = None) -> dict[str, Any]:
        trace: list[str] = [f"adk:{self.name}:start"]
        tool_result: Any = None
        if tool_name and tool_name in self.tools:
            tool_result = await self.tools[tool_name](**(tool_args or {}))
            trace.append(f"adk:{self.name}:tool:{tool_name}")
        return {
            "agent": self.name,
            "model": self.model,
            "input": user_input,
            "tool_result": tool_result,
            "trace": trace,
        }
