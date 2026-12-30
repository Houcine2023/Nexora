from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class MemoryRecord:
    id: str
    namespace: str
    content: str
    category: str = "fact"
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)


class MemoryStore(Protocol):
    def upsert_memory(
        self,
        namespace: str,
        content: str,
        category: str = "fact",
    ) -> MemoryRecord: ...

    def list_memories(
        self,
        namespace: str = "global",
        limit: int = 50,
    ) -> list[MemoryRecord]: ...

    def search_memories(
        self,
        namespace: str,
        query: str,
        limit: int = 8,
    ) -> list[MemoryRecord]: ...

    def delete_memory(self, namespace: str, memory_id: str) -> bool: ...

    def clear_memories(self, namespace: str = "global") -> None: ...

    def update_memory(
        self,
        namespace: str,
        memory_id: str,
        content: str,
        category: str = "fact",
    ) -> MemoryRecord | None: ...
