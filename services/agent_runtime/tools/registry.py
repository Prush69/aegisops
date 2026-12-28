from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Awaitable, Callable


@dataclass
class ToolSpec:
    name: str
    description: str
    is_mutating: bool
    fn: Callable[[dict[str, Any]], Any | Awaitable[Any]]
    server_name: str | None = None


class CapabilityToolRegistry:
    """Tool registry with MCP server__tool namespacing and per-agent capability allowlists."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def register_mcp_tool(
        self,
        *,
        server_name: str,
        tool_name: str,
        description: str,
        fn: Callable[[dict[str, Any]], Any | Awaitable[Any]],
        is_mutating: bool = True,
    ) -> str:
        namespaced = f"{server_name}__{tool_name}"
        self._tools[namespaced] = ToolSpec(
            name=namespaced,
            description=description,
            is_mutating=is_mutating,
            fn=fn,
            server_name=server_name,
        )
        return namespaced

    def list_names(self, allowed_tools: set[str] | None = None) -> list[str]:
        if allowed_tools is None:
            return sorted(self._tools.keys())
        return sorted(name for name in self._tools if name in allowed_tools)

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    async def invoke(
        self,
        name: str,
        args: dict[str, Any],
        *,
        allowed_tools: set[str] | None = None,
    ) -> Any:
        if allowed_tools is not None and name not in allowed_tools:
            raise PermissionError(f"Tool '{name}' is not in caller/agent capability allowlist")
        spec = self._tools.get(name)
        if spec is None:
            raise KeyError(f"Unknown tool: {name}")
        result = spec.fn(args)
        if inspect.isawaitable(result):
            return await result
        return result
