from dataclasses import dataclass


@dataclass
class Turn:
    role: str
    content: str


class ConversationManager:
    def __init__(self) -> None:
        self._turns: list[Turn] = []

    def add_user(self, content: str) -> None:
        self._turns.append(Turn(role="user", content=content))

    def add_assistant(self, content: str) -> None:
        self._turns.append(Turn(role="assistant", content=content))

    def load_turns(self, turns: list[dict[str, str]]) -> None:
        self._turns = [
            Turn(role=item["role"], content=item["content"])
            for item in turns
            if item.get("role") and item.get("content") is not None
        ]

    def turns(self) -> list[Turn]:
        return list(self._turns)

    def clear(self) -> None:
        self._turns.clear()
