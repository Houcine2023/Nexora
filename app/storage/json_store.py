from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from app.storage.base import SessionTelemetry, utc_now_iso


class JsonChatStore:
    def __init__(self, base_dir: str | Path = ".data/sessions") -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str) -> Path:
        safe_id = "".join(
            ch for ch in session_id if ch.isalnum() or ch in ("-", "_"))
        return self.base_dir / f"{safe_id or 'default'}.json"

    def _read_doc(self, session_id: str) -> dict[str, Any]:
        path = self._path(session_id)
        if not path.exists():
            return {
                "session_id": session_id,
                "turns": [],
                "compaction": {
                    "summary": "",
                    "compacted_turns": 0,
                    "compaction_count": 0,
                },
                "telemetry": None,
            }
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_doc(self, session_id: str, doc: dict[str, Any]) -> None:
        path = self._path(session_id)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(
            doc, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, path)

    def append_turn(self, session_id: str, role: str, content: str) -> None:
        doc = self._read_doc(session_id)
        doc["turns"].append(
            {"role": role, "content": content, "created_at": utc_now_iso()}
        )
        self._write_doc(session_id, doc)

    def load_turns(self, session_id: str) -> list[dict[str, str]]:
        doc = self._read_doc(session_id)
        return [
            {"role": t["role"], "content": t["content"]}
            for t in doc.get("turns", [])
        ]

    def save_compaction(
        self,
        session_id: str,
        summary: str,
        compacted_turns: int,
        compaction_count: int,
    ) -> None:
        doc = self._read_doc(session_id)
        doc["compaction"] = {
            "summary": summary,
            "compacted_turns": compacted_turns,
            "compaction_count": compaction_count,
            "updated_at": utc_now_iso(),
        }
        self._write_doc(session_id, doc)

    def load_compaction(self, session_id: str) -> tuple[str, int, int]:
        comp = self._read_doc(session_id).get("compaction") or {}
        return (
            comp.get("summary", ""),
            int(comp.get("compacted_turns", 0)),
            int(comp.get("compaction_count", 0)),
        )

    def save_telemetry(self, telemetry: SessionTelemetry) -> None:
        doc = self._read_doc(telemetry.session_id)
        doc["telemetry"] = telemetry.to_dict()
        self._write_doc(telemetry.session_id, doc)

    def load_telemetry(self, session_id: str) -> SessionTelemetry | None:
        raw = self._read_doc(session_id).get("telemetry")
        if not raw:
            return None
        return SessionTelemetry(**raw)

    def clear_session(self, session_id: str) -> None:
        doc = self._read_doc(session_id)
        doc["turns"] = []
        doc["compaction"] = {
            "summary": "",
            "compacted_turns": 0,
            "compaction_count": 0,
            "updated_at": utc_now_iso(),
        }
        if doc.get("telemetry") is not None:
            doc["telemetry"]["estimated_tokens"] = 0
            doc["telemetry"]["total_turns"] = 0
            doc["telemetry"]["compacted_turns"] = 0
            doc["telemetry"]["has_summary"] = False
            doc["telemetry"]["summary_chars"] = 0
            doc["telemetry"]["updated_at"] = utc_now_iso()
        self._write_doc(session_id, doc)

    def list_sessions(self) -> list[SessionTelemetry]:
        sessions: list[SessionTelemetry] = []
        for path in sorted(self.base_dir.glob("*.json")):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            raw = doc.get("telemetry")
            if raw:
                sessions.append(SessionTelemetry(**raw))
            else:
                sessions.append(
                    SessionTelemetry(
                        session_id=doc.get("session_id") or path.stem,
                        vendor="",
                        model="",
                        total_turns=len(doc.get("turns", [])),
                    )
                )
        sessions.sort(key=lambda s: s.updated_at, reverse=True)
        return sessions
