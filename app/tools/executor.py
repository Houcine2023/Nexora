from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from app.tools.base import ToolRegistry, ToolResult, parse_tool_arguments

ConfirmCallback = Callable[[str, dict[str, Any]], Awaitable[bool] | bool]


@dataclass
class ExecutorConfig:
    max_steps: int = 5
    default_max_output_chars: int = 8000


class ToolExecutor:
    def __init__(
        self,
        registry: ToolRegistry,
        config: ExecutorConfig | None = None,
        confirm_callback: ConfirmCallback | None = None,
    ) -> None:
        self.registry = registry
        self.config = config or ExecutorConfig()
        self.confirm_callback = confirm_callback

    async def execute_call(
        self,
        tool_call_id: str,
        name: str,
        raw_arguments: str | dict[str, Any] | None,
    ) -> ToolResult:
        spec = self.registry.get(name)
        if not spec or not spec.enabled:
            return ToolResult(
                tool_call_id=tool_call_id,
                name=name,
                content=json.dumps(
                    {"error": f"Tool '{name}' is not available"}),
                is_error=True,
            )

        try:
            args = parse_tool_arguments(raw_arguments)
        except Exception as exc:
            return ToolResult(
                tool_call_id=tool_call_id,
                name=name,
                content=json.dumps({"error": f"Invalid arguments: {exc}"}),
                is_error=True,
            )

        if spec.requires_confirmation:
            approved = False
            if self.confirm_callback is not None:
                res = self.confirm_callback(name, args)
                approved = await res if hasattr(res, "__await__") else bool(res)
            if not approved:
                return ToolResult(
                    tool_call_id=tool_call_id,
                    name=name,
                    content=json.dumps(
                        {"status": "denied", "reason": "User declined execution"}),
                    is_error=True,
                )

        try:
            raw_output = await self.registry.invoke(name, args)
        except Exception as exc:
            return ToolResult(
                tool_call_id=tool_call_id,
                name=name,
                content=json.dumps({"error": f"{type(exc).__name__}: {exc}"}),
                is_error=True,
            )

        serialized = (
            raw_output
            if isinstance(raw_output, str)
            else json.dumps(raw_output, ensure_ascii=False, default=str)
        )
        limit = spec.max_output_chars or self.config.default_max_output_chars
        truncated = False
        if len(serialized) > limit:
            serialized = serialized[:limit] + "\n... [truncated]"
            truncated = True

        return ToolResult(
            tool_call_id=tool_call_id,
            name=name,
            content=serialized,
            is_error=False,
            truncated=truncated,
        )
