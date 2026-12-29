from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Protocol


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class SessionTelemetry:
    session_id: str
    vendor: str
    model: str
    summary_model: str | None = None
    estimated_tokens: int = 0
    total_turns: int = 0
    compacted_turns: int = 0
    compaction_count: int = 0
    has_summary: bool = False
    summary_chars: int = 0
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict:
        return asdict(self)


class ChatStore(Protocol):
    def append_turn(self, session_id: str, role: str,
                    content: str) -> None: ...

    def load_turns(self, session_id: str) -> list[dict[str, str]]: ...

    def save_compaction(
        self,
        session_id: str,
        summary: str,
        compacted_turns: int,
        compaction_count: int,
    ) -> None: ...
    def load_compaction(self, session_id: str) -> tuple[str, int, int]: ...
    def save_telemetry(self, telemetry: SessionTelemetry) -> None: ...
    def load_telemetry(self, session_id: str) -> SessionTelemetry | None: ...
    def clear_session(self, session_id: str) -> None: ...
    def list_sessions(self) -> list[SessionTelemetry]: ...
