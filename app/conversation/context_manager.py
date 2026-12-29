from __future__ import annotations

from dataclasses import dataclass

from app.conversation.manager import Turn
from app.conversation.tokens import TokenCounter, build_default_counter
from app.llm.provider import LLMProvider

SUMMARIZER_SYSTEM_PROMPT = (
    "You maintain a concise, factual rolling summary of a technical conversation. "
    "Preserve decisions, constraints, file paths, errors, and open tasks. "
    "Drop filler and greetings. Update the previous summary in place."
)

MODEL_CONTEXT_WINDOWS: dict[str, int] = {
    "openai/gpt-oss-20b": 131_072,
    "openai/gpt-oss-120b": 131_072,
    "nvidia/nemotron-3-ultra-550b-a55b:free": 1_000_000,
}

PREFIX_CONTEXT_WINDOWS: tuple[tuple[str, int], ...] = (
    ("nvidia/nemotron", 1_000_000),
    ("nemotron", 1_000_000),
    ("openai/gpt-oss", 131_072),
    ("gpt-oss", 131_072),
)


def resolve_context_window(model: str, fallback: int = 131_072) -> int:
    normalized = model.strip().lower()
    if normalized in MODEL_CONTEXT_WINDOWS:
        return MODEL_CONTEXT_WINDOWS[normalized]
    for prefix, window in PREFIX_CONTEXT_WINDOWS:
        if normalized.startswith(prefix):
            return window
    return fallback


@dataclass
class CompactionConfig:
    context_window: int | None = None
    reserve_output_tokens: int = 4_096
    trigger_ratio: float = 0.75
    keep_recent_turns: int = 8
    summary_model: str | None = None

    @classmethod
    def for_model(
        cls,
        model: str,
        *,
        summary_model: str | None = None,
        override_window: int | None = None,
        trigger_ratio: float = 0.75,
        keep_recent_turns: int = 8,
        reserve_output_tokens: int = 4_096,
    ) -> CompactionConfig:
        window = (
            override_window
            if override_window is not None
            else resolve_context_window(model)
        )
        return cls(
            context_window=window,
            reserve_output_tokens=reserve_output_tokens,
            trigger_ratio=trigger_ratio,
            keep_recent_turns=keep_recent_turns,
            summary_model=summary_model,
        )

    @property
    def effective_context_window(self) -> int:
        return self.context_window if self.context_window is not None else 131_072

    @property
    def input_budget(self) -> int:
        return max(1_024, self.effective_context_window - self.reserve_output_tokens)

    @property
    def trigger_tokens(self) -> int:
        return int(self.input_budget * self.trigger_ratio)


class ContextManager:
    def __init__(
        self,
        system_prompt: str,
        compaction: CompactionConfig | None = None,
        token_counter: TokenCounter | None = None,
    ) -> None:
        self.system_prompt = system_prompt
        self.compaction = compaction or CompactionConfig()
        self.token_counter = token_counter or build_default_counter()
        self.summary: str = ""
        self.compacted_turns: int = 0
        self.compaction_count: int = 0

    def sync_model(self, model: str, override_window: int | None = None) -> None:
        self.compaction.context_window = (
            override_window
            if override_window is not None
            else resolve_context_window(model)
        )

    def reset(self) -> None:
        self.summary = ""
        self.compacted_turns = 0
        self.compaction_count = 0

    def _active_turns(self, turns: list[Turn]) -> list[Turn]:
        if self.compacted_turns >= len(turns):
            return []
        return turns[self.compacted_turns:]

    def build_messages(self, turns: list[Turn]) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.system_prompt}
        ]
        if self.summary:
            messages.append(
                {
                    "role": "system",
                    "content": f"Conversation summary so far:\n{self.summary}",
                }
            )
        for turn in self._active_turns(turns):
            messages.append({"role": turn.role, "content": turn.content})
        return messages

    def estimate_tokens(self, turns: list[Turn], model: str) -> int:
        return self.token_counter.count_messages(self.build_messages(turns), model=model)

    async def maybe_compact(
        self,
        turns: list[Turn],
        provider: LLMProvider,
        model: str,
        summary_provider: LLMProvider | None = None,
    ) -> bool:
        # Ensure the active window tracks the model passed in at runtime
        if self.compaction.context_window is None:
            self.sync_model(model)

        if self.estimate_tokens(turns, model=model) < self.compaction.trigger_tokens:
            return False

        keep_recent = self.compaction.keep_recent_turns
        cutoff = max(self.compacted_turns, len(turns) - keep_recent)
        to_summarize = turns[self.compacted_turns: cutoff]
        if not to_summarize:
            return False

        transcript = "\n".join(
            f"{t.role.upper()}: {t.content}" for t in to_summarize
        )
        prompt_messages = [
            {"role": "system", "content": SUMMARIZER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Previous summary:\n{self.summary or '(none)'}\n\n"
                    f"New turns to fold in:\n{transcript}"
                ),
            },
        ]

        active_provider = summary_provider or provider
        summarizer_model = self.compaction.summary_model or model
        updated_summary = await active_provider.complete(
            prompt_messages, model=summarizer_model
        )

        cleaned = updated_summary.strip()
        if not cleaned:
            return False

        self.summary = cleaned
        self.compacted_turns = cutoff
        self.compaction_count += 1
        return True
