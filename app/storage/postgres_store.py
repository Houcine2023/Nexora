from __future__ import annotations

from pathlib import Path
from typing import Any

import psycopg

from app.storage.base import SessionTelemetry

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


class PostgresChatStore:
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

    def _ensure_session(self, cur: psycopg.Cursor[Any], session_id: str) -> None:
        cur.execute(
            """
            INSERT INTO chat_sessions (session_id)
            VALUES (%s)
            ON CONFLICT (session_id) DO NOTHING
            """,
            (session_id,),
        )

    def append_turn(self, session_id: str, role: str, content: str) -> None:
        with self._conn.cursor() as cur:
            self._ensure_session(cur, session_id)
            cur.execute(
                """
                INSERT INTO chat_messages (session_id, seq, role, content)
                VALUES (
                    %s,
                    COALESCE(
                        (SELECT MAX(seq) + 1 FROM chat_messages WHERE session_id = %s),
                        1
                    ),
                    %s,
                    %s
                )
                """,
                (session_id, session_id, role, content),
            )
            cur.execute(
                """
                UPDATE chat_sessions
                SET total_turns = total_turns + 1,
                    updated_at = NOW()
                WHERE session_id = %s
                """,
                (session_id,),
            )
        self._conn.commit()

    def load_turns(self, session_id: str) -> list[dict[str, str]]:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT role, content
                FROM chat_messages
                WHERE session_id = %s
                ORDER BY seq ASC
                """,
                (session_id,),
            )
            rows = cur.fetchall()
        return [{"role": row[0], "content": row[1]} for row in rows]

    def load_compaction(self, session_id: str) -> tuple[str, int, int]:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT summary, compacted_turns, compaction_count
                FROM chat_compactions
                WHERE session_id = %s
                """,
                (session_id,),
            )
            row = cur.fetchone()
        if not row:
            return "", 0, 0
        return row[0] or "", int(row[1] or 0), int(row[2] or 0)

    def save_compaction(
        self,
        session_id: str,
        summary: str,
        compacted_turns: int,
        compaction_count: int,
    ) -> None:
        with self._conn.cursor() as cur:
            self._ensure_session(cur, session_id)
            cur.execute(
                """
                INSERT INTO chat_compactions (
                    session_id, summary, compacted_turns, compaction_count, updated_at
                )
                VALUES (%s, %s, %s, %s, NOW())
                ON CONFLICT (session_id) DO UPDATE SET
                    summary = EXCLUDED.summary,
                    compacted_turns = EXCLUDED.compacted_turns,
                    compaction_count = EXCLUDED.compaction_count,
                    updated_at = NOW()
                """,
                (session_id, summary, compacted_turns, compaction_count),
            )
            cur.execute(
                """
                UPDATE chat_sessions
                SET compacted_turns = %s,
                    compaction_count = %s,
                    has_summary = %s,
                    summary_chars = %s,
                    updated_at = NOW()
                WHERE session_id = %s
                """,
                (
                    compacted_turns,
                    compaction_count,
                    bool(summary),
                    len(summary),
                    session_id,
                ),
            )
        self._conn.commit()

    def save_telemetry(self, telemetry: SessionTelemetry) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO chat_sessions (
                    session_id, vendor, model, summary_model,
                    estimated_tokens, total_turns, compacted_turns,
                    compaction_count, has_summary, summary_chars, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT (session_id) DO UPDATE SET
                    vendor = EXCLUDED.vendor,
                    model = EXCLUDED.model,
                    summary_model = EXCLUDED.summary_model,
                    estimated_tokens = EXCLUDED.estimated_tokens,
                    total_turns = EXCLUDED.total_turns,
                    compacted_turns = EXCLUDED.compacted_turns,
                    compaction_count = EXCLUDED.compaction_count,
                    has_summary = EXCLUDED.has_summary,
                    summary_chars = EXCLUDED.summary_chars,
                    updated_at = NOW()
                """,
                (
                    telemetry.session_id,
                    telemetry.vendor,
                    telemetry.model,
                    telemetry.summary_model,
                    telemetry.estimated_tokens,
                    telemetry.total_turns,
                    telemetry.compacted_turns,
                    telemetry.compaction_count,
                    telemetry.has_summary,
                    telemetry.summary_chars,
                ),
            )
        self._conn.commit()

    def load_telemetry(self, session_id: str) -> SessionTelemetry | None:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    session_id, vendor, model, summary_model,
                    estimated_tokens, total_turns, compacted_turns,
                    compaction_count, has_summary, summary_chars, updated_at
                FROM chat_sessions
                WHERE session_id = %s
                """,
                (session_id,),
            )
            row = cur.fetchone()
        if not row:
            return None
        updated_at = (
            row[10].isoformat() if hasattr(
                row[10], "isoformat") else str(row[10])
        )
        return SessionTelemetry(
            session_id=row[0],
            vendor=row[1] or "",
            model=row[2] or "",
            summary_model=row[3],
            estimated_tokens=int(row[4] or 0),
            total_turns=int(row[5] or 0),
            compacted_turns=int(row[6] or 0),
            compaction_count=int(row[7] or 0),
            has_summary=bool(row[8]),
            summary_chars=int(row[9] or 0),
            updated_at=updated_at,
        )

    def list_sessions(self) -> list[SessionTelemetry]:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    session_id, vendor, model, summary_model,
                    estimated_tokens, total_turns, compacted_turns,
                    compaction_count, has_summary, summary_chars, updated_at
                FROM chat_sessions
                ORDER BY updated_at DESC
                """
            )
            rows = cur.fetchall()
        sessions: list[SessionTelemetry] = []
        for row in rows:
            updated_at = (
                row[10].isoformat() if hasattr(
                    row[10], "isoformat") else str(row[10])
            )
            sessions.append(
                SessionTelemetry(
                    session_id=row[0],
                    vendor=row[1] or "",
                    model=row[2] or "",
                    summary_model=row[3],
                    estimated_tokens=int(row[4] or 0),
                    total_turns=int(row[5] or 0),
                    compacted_turns=int(row[6] or 0),
                    compaction_count=int(row[7] or 0),
                    has_summary=bool(row[8]),
                    summary_chars=int(row[9] or 0),
                    updated_at=updated_at,
                )
            )
        return sessions

    def clear_session(self, session_id: str) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                "DELETE FROM chat_sessions WHERE session_id = %s",
                (session_id,),
            )
        self._conn.commit()

    def close(self) -> None:
        if not self._conn.closed:
            self._conn.close()
