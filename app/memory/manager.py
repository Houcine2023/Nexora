from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from app.memory.base import MemoryRecord, MemoryStore


EXTRACTION_SYSTEM_PROMPT = """You extract durable user facts, preferences, constraints, and decisions from a conversation turn.
Return ONLY a JSON array of objects with keys "category" and "content".
Allowed categories: "preference", "fact", "project", "constraint".
Rules:
- Only include stable cross-session facts (e.g., stack choices, coding style, career goals, active projects).
- Ignore greetings, temporary questions, raw code blocks, and one-off commands.
- Keep each item concise (under 140 characters).
- If nothing durable was shared, return [].
"""


@dataclass
class MemoryConfig:
    namespace: str = "global"
    max_prompt_memories: int = 8
    auto_extract: bool = True


class MemoryManager:
    def __init__(self, store: MemoryStore, config: MemoryConfig | None = None) -> None:
        self.store = store
        self.config = config or MemoryConfig()

    def remember(self, content: str, category: str = "fact") -> MemoryRecord:
        return self.store.upsert_memory(
            namespace=self.config.namespace,
            content=content,
            category=category,
        )

    def list_memories(self, limit: int = 50) -> list[MemoryRecord]:
        return self.store.list_memories(
            namespace=self.config.namespace,
            limit=limit,
        )

    def forget(self, memory_id: str) -> bool:
        return self.store.delete_memory(
            namespace=self.config.namespace,
            memory_id=memory_id,
        )

    def build_prompt_block(self, query: str) -> str:
        records = self.store.search_memories(
            namespace=self.config.namespace,
            query=query,
            limit=self.config.max_prompt_memories,
        )
        if not records:
            records = self.list_memories(limit=self.config.max_prompt_memories)
        if not records:
            return ""

        lines = ["Long-term user memory (apply when relevant; do not force):"]
        for rec in records:
            lines.append(f"- [{rec.category}] {rec.content}")
        return "\n".join(lines)

    async def extract_from_turn(
        self,
        user_message: str,
        assistant_reply: str,
        provider: Any,
        model: str,
    ) -> list[MemoryRecord]:
        if not self.config.auto_extract:
            return []

        payload = (
            f"User: {user_message.strip()}\n"
            f"Assistant: {assistant_reply.strip()[:1200]}"
        )
        messages = [
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": payload},
        ]

        chunks: list[str] = []
        try:
            async for token in provider.stream(messages, model=model):
                chunks.append(token)
        except Exception:
            return []

        raw = "".join(chunks).strip()
        items = _parse_json_items(raw)
        saved: list[MemoryRecord] = []
        for item in items:
            content = str(item.get("content", "")).strip()
            if not content:
                continue
            category = str(item.get("category", "fact")).strip().lower()
            if category not in {"preference", "fact", "project", "constraint"}:
                category = "fact"
            saved.append(self.remember(content=content, category=category))
        return saved


def _parse_json_items(raw: str) -> list[dict[str, Any]]:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()

    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end < start:
        return []

    try:
        parsed = json.loads(text[start: end + 1])
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [obj for obj in parsed if isinstance(obj, dict)]
