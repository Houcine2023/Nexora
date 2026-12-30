from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Any

import psycopg

from app.memory.base import MemoryRecord

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "storage" / "schema.sql"


def _normalize_content(content: str) -> str:
    return " ".join(content.strip().split())


def _content_hash(normalized: str) -> str:
    return hashlib.sha256(normalized.lower().encode("utf-8")).hexdigest()


def _to_iso(value: Any) -> str:
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


class PostgresMemoryStore:
    def __init__(self, dsn: str, *, auto_init_schema: bool = True) -> None:
        self.dsn = dsn
        self._conn = psycopg.connect(dsn, autocommit=False)
        if auto_init_schema:
            self.init_schema()

    def init_schema(self) -> None:
        sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self._conn.cursor() as cur:
            cur.execute(sql)
        self._conn.commit()

    def upsert_memory(
        self,
        namespace: str,
        content: str,
        category: str = "fact",
    ) -> MemoryRecord:
        normalized = _normalize_content(content)
        digest = _content_hash(normalized)
        new_id = f"mem_{uuid.uuid4().hex[:12]}"

        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO user_memories (
                    id, namespace, content, content_hash, category, created_at, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, NOW(), NOW())
                ON CONFLICT (namespace, content_hash) DO UPDATE SET
                    content = EXCLUDED.content,
                    category = EXCLUDED.category,
                    updated_at = NOW()
                RETURNING id, namespace, content, category, created_at, updated_at
                """,
                (new_id, namespace, normalized, digest, category),
            )
            row = cur.fetchone()
        self._conn.commit()

        return MemoryRecord(
            id=row[0],
            namespace=row[1],
            content=row[2],
            category=row[3],
            created_at=_to_iso(row[4]),
            updated_at=_to_iso(row[5]),
        )

    def list_memories(
        self,
        namespace: str = "global",
        limit: int = 50,
    ) -> list[MemoryRecord]:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, namespace, content, category, created_at, updated_at
                FROM user_memories
                WHERE namespace = %s
                ORDER BY updated_at DESC
                LIMIT %s
                """,
                (namespace, limit),
            )
            rows = cur.fetchall()
        return [
            MemoryRecord(
                id=r[0],
                namespace=r[1],
                content=r[2],
                category=r[3],
                created_at=_to_iso(r[4]),
                updated_at=_to_iso(r[5]),
            )
            for r in rows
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

        patterns = [f"%{t}%" for t in terms[:6]]
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, namespace, content, category, created_at, updated_at
                FROM user_memories
                WHERE namespace = %s
                  AND LOWER(content) LIKE ANY(%s)
                ORDER BY updated_at DESC
                LIMIT %s
                """,
                (namespace, patterns, limit),
            )
            rows = cur.fetchall()
        return [
            MemoryRecord(
                id=r[0],
                namespace=r[1],
                content=r[2],
                category=r[3],
                created_at=_to_iso(r[4]),
                updated_at=_to_iso(r[5]),
            )
            for r in rows
        ]

    def delete_memory(self, namespace: str, memory_id: str) -> bool:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                DELETE FROM user_memories
                WHERE namespace = %s AND id = %s
                """,
                (namespace, memory_id),
            )
            deleted = cur.rowcount > 0
        self._conn.commit()
        return deleted

    def clear_memories(self, namespace: str = "global") -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                "DELETE FROM user_memories WHERE namespace = %s",
                (namespace,),
            )
        self._conn.commit()

    def close(self) -> None:
        if not self._conn.closed:
            self._conn.close()

    def update_memory(
        self,
        namespace: str,
        memory_id: str,
        content: str,
        category: str = "fact",
    ) -> MemoryRecord | None:
        normalized = _normalize_content(content)
        digest = _content_hash(normalized)
        with self._conn.cursor() as cur:
            cur.execute(
                """
                UPDATE user_memories
                SET content = %s,
                    content_hash = %s,
                    category = %s,
                    updated_at = NOW()
                WHERE namespace = %s AND id = %s
                RETURNING id, namespace, content, category, created_at, updated_at
                """,
                (normalized, digest, category, namespace, memory_id),
            )
            row = cur.fetchone()
        self._conn.commit()
        if not row:
            return None
        return MemoryRecord(
            id=row[0],
            namespace=row[1],
            content=row[2],
            category=row[3],
            created_at=_to_iso(row[4]),
            updated_at=_to_iso(row[5]),
        )
