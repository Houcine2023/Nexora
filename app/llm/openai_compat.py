from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

from openai import AsyncOpenAI

from app.llm.provider import LLMProvider


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            },
        }


@dataclass
class TurnStreamResult:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None


class OpenAICompatProvider(LLMProvider):
    def __init__(self, api_key: str, base_url: str | None = None) -> None:
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    async def complete(self, messages: list[dict[str, str]], model: str) -> str:
        res = await self.client.chat.completions.create(model=model, messages=messages)
        return res.choices[0].message.content or ""

    async def stream(self, messages: list[dict[str, str]], model: str) -> AsyncIterator[str]:
        res = await self.client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
        )
        async for chunk in res:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    async def stream_turn(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> TurnStreamResult:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"

        stream = await self.client.chat.completions.create(**kwargs)

        content_chunks: list[str] = []
        tool_builders: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None

        async for chunk in stream:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            if choice.finish_reason:
                finish_reason = choice.finish_reason

            delta = choice.delta
            if delta.content:
                content_chunks.append(delta.content)
                if on_text:
                    on_text(delta.content)

            for tc_delta in delta.tool_calls or []:
                idx = tc_delta.index
                entry = tool_builders.setdefault(
                    idx, {"id": "", "name": "", "arguments": ""}
                )
                if tc_delta.id:
                    entry["id"] += tc_delta.id
                if tc_delta.function:
                    if tc_delta.function.name:
                        entry["name"] += tc_delta.function.name
                    if tc_delta.function.arguments:
                        entry["arguments"] += tc_delta.function.arguments

        tool_calls = [
            ToolCall(
                id=tool_builders[i]["id"] or f"call_{i}",
                name=tool_builders[i]["name"],
                arguments=tool_builders[i]["arguments"] or "{}",
            )
            for i in sorted(tool_builders)
            if tool_builders[i]["name"]
        ]

        return TurnStreamResult(
            content="".join(content_chunks),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
        )

    async def close(self) -> None:
        await self.client.close()
