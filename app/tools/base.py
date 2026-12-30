from __future__ import annotations

import asyncio
import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal

SideEffect = Literal["read", "write", "network"]
ToolHandler = Callable[[dict[str, Any]], Awaitable[Any] | Any]


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    side_effect: SideEffect = "read"
    requires_confirmation: bool = False
    max_output_chars: int = 8000
    enabled: bool = True

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolResult:
    tool_call_id: str
    name: str
    content: str
    is_error: bool = False
    truncated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_message(self) -> dict[str, str]:
        return {
            "role": "tool",
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "content": self.content,
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec, *, overwrite: bool = False) -> None:
        if spec.name in self._tools and not overwrite:
            raise ValueError(f"Tool '{spec.name}' is already registered")
        self._tools[spec.name] = spec

    def register_many(self, specs: list[ToolSpec], *, overwrite: bool = False) -> None:
        for spec in specs:
            self.register(spec, overwrite=overwrite)

    def unregister(self, name: str) -> bool:
        return self._tools.pop(name, None) is not None

    def set_enabled(self, name: str, enabled: bool) -> bool:
        spec = self._tools.get(name)
        if not spec:
            return False
        spec.enabled = enabled
        return True

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list_specs(self, *, include_disabled: bool = False) -> list[ToolSpec]:
        if include_disabled:
            return list(self._tools.values())
        return [s for s in self._tools.values() if s.enabled]

    def openai_schemas(self) -> list[dict[str, Any]]:
        return [s.to_openai_schema() for s in self.list_specs()]

    async def invoke(self, name: str, args: dict[str, Any]) -> Any:
        spec = self._tools.get(name)
        if not spec or not spec.enabled:
            raise KeyError(f"Tool '{name}' is not available")
        output = spec.handler(args)
        if inspect.isawaitable(output):
            return await output
        return output


def parse_tool_arguments(raw_args: str | dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if not raw_args or not raw_args.strip():
        return {}
    parsed = json.loads(raw_args)
    if not isinstance(parsed, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return parsed
