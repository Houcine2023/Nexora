from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from app.memory.base import MemoryRecord, MemoryStore


CONSOLIDATION_SYSTEM_PROMPT = """You maintain a user's long-term memory across sessions.
Given the existing memories (with IDs) and the latest conversation turn, return ONLY a JSON array of memory operations.

Each object must have:
- "action": "ADD", "UPDATE", or "DELETE"
- "scope": "global" (user-wide preferences/constraints) or "project" (repo/app-specific facts)
- "category": "preference", "constraint", "fact", or "project"
- "content": concise fact under 140 chars (omit for DELETE)
- "target_id": existing memory ID (required for UPDATE and DELETE)

Rules:
- Only store durable cross-session facts, preferences, constraints, or project decisions.
- If a new statement replaces or contradicts an existing memory, emit UPDATE with its target_id.
- If a user explicitly retracts a memory, emit DELETE with its target_id.
- Ignore greetings, one-off questions, and raw code blocks.
- If nothing should change, return [].
"""


@dataclass
class MemoryConfig:
    global_namespace: str = "global"
    project_namespace: str | None = None
    max_pinned: int = 8
    max_contextual: int = 6
    max_prompt_chars: int = 1600
    auto_extract: bool = True


class MemoryManager:
    def __init__(self, store: MemoryStore, config: MemoryConfig | None = None) -> None:
        self.store = store
        self.config = config or MemoryConfig()

    def _resolve_namespace(self, scope: str) -> str:
        if scope == "project" and self.config.project_namespace:
            return self.config.project_namespace
        return self.config.global_namespace

    def _active_namespaces(self) -> list[str]:
        namespaces = [self.config.global_namespace]
        if (
            self.config.project_namespace
            and self.config.project_namespace != self.config.global_namespace
        ):
            namespaces.append(self.config.project_namespace)
        return namespaces

    def remember(
        self,
        content: str,
        category: str = "fact",
        *,
        scope: str = "global",
    ) -> MemoryRecord:
        ns = self._resolve_namespace(scope)
        return self.store.upsert_memory(
            namespace=ns,
            content=content,
            category=category,
        )

    def list_memories(
        self,
        limit: int = 50,
        *,
        scope: str | None = None,
    ) -> list[MemoryRecord]:
        if scope is not None:
            return self.store.list_memories(
                namespace=self._resolve_namespace(scope),
                limit=limit,
            )
        combined: list[MemoryRecord] = []
        for ns in self._active_namespaces():
            combined.extend(self.store.list_memories(
                namespace=ns, limit=limit))
        combined.sort(key=lambda r: r.updated_at, reverse=True)
        return combined[:limit]

    def forget(self, memory_id: str) -> bool:
        for ns in self._active_namespaces():
            if self.store.delete_memory(namespace=ns, memory_id=memory_id):
                return True
        return False

    def build_prompt_block(self, query: str) -> str:
        all_recent = self.list_memories(limit=30)
        if not all_recent:
            return ""

        pinned = [
            r for r in all_recent if r.category in {"preference", "constraint"}
        ][: self.config.max_pinned]
        pinned_ids = {r.id for r in pinned}

        contextual: list[MemoryRecord] = []
        for ns in self._active_namespaces():
            matches = self.store.search_memories(
                namespace=ns,
                query=query,
                limit=self.config.max_contextual,
            )
            for rec in matches:
                if rec.id not in pinned_ids and rec not in contextual:
                    contextual.append(rec)
        contextual = contextual[: self.config.max_contextual]

        lines: list[str] = []
        if pinned:
            lines.append("Pinned user preferences & constraints:")
            for r in pinned:
                lines.append(f"- [{r.namespace} | {r.category}] {r.content}")
        if contextual:
            lines.append("Relevant long-term context:")
            for r in contextual:
                lines.append(f"- [{r.namespace} | {r.category}] {r.content}")

        block = "\n".join(lines).strip()
        if len(block) > self.config.max_prompt_chars:
            block = block[: self.config.max_prompt_chars].rstrip() + "..."
        return block

    async def extract_from_turn(
        self,
        user_message: str,
        assistant_reply: str,
        provider: Any,
        model: str,
    ) -> list[str]:
        if not self.config.auto_extract:
            return []

        existing = self.list_memories(limit=25)
        existing_lines = [
            f"- {r.id} [{r.namespace} | {r.category}]: {r.content}" for r in existing
        ]
        existing_text = "\n".join(
            existing_lines) if existing_lines else "(none)"

        payload = (
            f"Existing memories:\n{existing_text}\n\n"
            f"Latest turn:\nUser: {user_message.strip()}\n"
            f"Assistant: {assistant_reply.strip()[:1200]}"
        )
        messages = [
            {"role": "system", "content": CONSOLIDATION_SYSTEM_PROMPT},
            {"role": "user", "content": payload},
        ]

        chunks: list[str] = []
        try:
            async for token in provider.stream(messages, model=model):
                chunks.append(token)
        except Exception:
            return []

        ops = _parse_json_items("".join(chunks))
        summary_log: list[str] = []

        for op in ops:
            action = str(op.get("action", "")).strip().upper()
            scope = str(op.get("scope", "global")).strip().lower()
            category = str(op.get("category", "fact")).strip().lower()
            if category not in {"preference", "constraint", "fact", "project"}:
                category = "fact"
            content = str(op.get("content", "")).strip()
            target_id = str(op.get("target_id", "")).strip()
            ns = self._resolve_namespace(scope)

            if action == "ADD" and content:
                rec = self.store.upsert_memory(
                    namespace=ns, content=content, category=category
                )
                summary_log.append(f"ADD {rec.id}")
            elif action == "UPDATE" and target_id and content:
                updated = self.store.update_memory(
                    namespace=ns,
                    memory_id=target_id,
                    content=content,
                    category=category,
                )
                if updated:
                    summary_log.append(f"UPDATE {updated.id}")
            elif action == "DELETE" and target_id:
                if self.forget(target_id):
                    summary_log.append(f"DELETE {target_id}")

        return summary_log


def _parse_json_items(raw: str) -> list[dict[str, Any]]:
    text = raw.strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines(
        ) if not ln.strip().startswith("```")]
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
