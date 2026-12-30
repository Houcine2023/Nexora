from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import asdict
from pathlib import Path

from app.memory.base import MemoryRecord, utc_now_iso


def _normalize_content(content: str) -> str:
    return " ".join(content.strip().split())


def _content_hash(normalized: str) -> str:
    return hashlib.sha256(normalized.lower().encode("utf-8")).hexdigest()


class JsonMemoryStore:
    def __init__(self, base_dir: str | Path = ".data/memories") -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, namespace: str) -> Path:
        safe_ns = "".join(
            ch for ch in namespace if ch.isalnum() or ch in ("-", "_")
        )
        return self.base_dir / f"{safe_ns or 'global'}.json"

    def _read_records(self, namespace: str) -> list[dict]:
        path = self._path(namespace)
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_records(self, namespace: str, records: list[dict]) -> None:
        path = self._path(namespace)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(records, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp_path, path)

    def upsert_memory(
        self,
        namespace: str,
        content: str,
        category: str = "fact",
    ) -> MemoryRecord:
        normalized = _normalize_content(content)
        digest = _content_hash(normalized)
        now = utc_now_iso()
        records = self._read_records(namespace)

        for item in records:
            if item.get("content_hash") == digest:
                item["content"] = normalized
                item["category"] = category
                item["updated_at"] = now
                self._write_records(namespace, records)
                return MemoryRecord(
                    id=item["id"],
                    namespace=namespace,
                    content=item["content"],
                    category=item["category"],
                    created_at=item["created_at"],
                    updated_at=item["updated_at"],
                )

        record = MemoryRecord(
            id=f"mem_{uuid.uuid4().hex[:12]}",
            namespace=namespace,
            content=normalized,
            category=category,
            created_at=now,
            updated_at=now,
        )
        records.append({**asdict(record), "content_hash": digest})
        self._write_records(namespace, records)
        return record

    def list_memories(
        self,
        namespace: str = "global",
        limit: int = 50,
    ) -> list[MemoryRecord]:
        records = self._read_records(namespace)
        records.sort(key=lambda r: r.get("updated_at", ""), reverse=True)
        return [
            MemoryRecord(
                id=r["id"],
                namespace=r.get("namespace", namespace),
                content=r["content"],
                category=r.get("category", "fact"),
                created_at=r.get("created_at", ""),
                updated_at=r.get("updated_at", ""),
            )
            for r in records[:limit]
        ]

    def search_memories(
        self,
        namespace: str,
        query: str,
        limit: int = 8,
    ) -> list[MemoryRecord]:
        terms = [t.strip().lower()
                 for t in query.split() if len(t.strip()) >= 3]
        if not terms:
            return self.list_memories(namespace=namespace, limit=limit)

        matches = [
            r
            for r in self._read_records(namespace)
            if any(t in r.get("content", "").lower() for t in terms[:6])
        ]
        matches.sort(key=lambda r: r.get("updated_at", ""), reverse=True)
        return [
            MemoryRecord(
                id=r["id"],
                namespace=r.get("namespace", namespace),
                content=r["content"],
                category=r.get("category", "fact"),
                created_at=r.get("created_at", ""),
                updated_at=r.get("updated_at", ""),
            )
            for r in matches[:limit]
        ]

    def delete_memory(self, namespace: str, memory_id: str) -> bool:
        records = self._read_records(namespace)
        kept = [r for r in records if r.get("id") != memory_id]
        if len(kept) == len(records):
            return False
        self._write_records(namespace, kept)
        return True

    def clear_memories(self, namespace: str = "global") -> None:
        self._write_records(namespace, [])

    def update_memory(
        self,
        namespace: str,
        memory_id: str,
        content: str,
        category: str = "fact",
    ) -> MemoryRecord | None:
        normalized = _normalize_content(content)
        digest = _content_hash(normalized)
        now = utc_now_iso()
        records = self._read_records(namespace)
        for item in records:
            if item.get("id") == memory_id:
                item["content"] = normalized
                item["content_hash"] = digest
                item["category"] = category
                item["updated_at"] = now
                self._write_records(namespace, records)
                return MemoryRecord(
                    id=item["id"],
                    namespace=namespace,
                    content=item["content"],
                    category=item["category"],
                    created_at=item["created_at"],
                    updated_at=item["updated_at"],
                )
        return None
