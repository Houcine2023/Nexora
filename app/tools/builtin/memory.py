from __future__ import annotations

from typing import Any

from app.memory.manager import MemoryManager
from app.tools.base import ToolSpec


def make_memory_tools(memory: MemoryManager) -> list[ToolSpec]:
    def search_memories(args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query", "")).strip()
        scope_raw = str(args.get("scope", "all")).strip().lower()
        limit = max(1, min(int(args.get("limit", 8)), 20))

        scope = None if scope_raw in {
            "", "all", "global+project"} else scope_raw
        records = memory.list_memories(limit=50, scope=scope)
        if query:
            q = query.lower()
            filtered = [r for r in records if q in r.content.lower()
                        or q in r.category.lower()]
            if filtered:
                records = filtered

        return {
            "count": min(len(records), limit),
            "memories": [
                {
                    "id": r.id,
                    "namespace": r.namespace,
                    "category": r.category,
                    "content": r.content,
                }
                for r in records[:limit]
            ],
        }

    return [
        ToolSpec(
            name="search_memories",
            description="Search saved global and/or project long-term memories.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "default": ""},
                    "scope": {
                        "type": "string",
                        "enum": ["all", "global", "project"],
                        "default": "all",
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 8},
                },
            },
            handler=search_memories,
            side_effect="read",
        ),
    ]
