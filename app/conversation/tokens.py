from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable


class TokenCounter(ABC):
    @abstractmethod
    def count_text(self, text: str, model: str) -> int:
        ...

    def count_messages(self, messages: list[dict[str, str]], model: str) -> int:
        # Standard chat-overhead baseline (~4 tokens per message + 2 for reply priming)
        total = 2
        for msg in messages:
            total += 4
            total += self.count_text(msg.get("role", ""), model)
            total += self.count_text(msg.get("content", ""), model)
        return total


class HeuristicTokenCounter(TokenCounter):
    """Fallback when no model-specific tokenizer is registered."""

    def __init__(self, chars_per_token: float = 3.5) -> None:
        self.chars_per_token = chars_per_token

    def count_text(self, text: str, model: str) -> int:
        if not text:
            return 0
        return max(1, int(len(text) / self.chars_per_token) + 1)


class TiktokenCounter(TokenCounter):
    """Optional tiktoken adapter for OpenAI / compatible models."""

    def __init__(self, fallback_encoding: str = "cl100k_base") -> None:
        self.fallback_encoding = fallback_encoding
        self._encodings: dict[str, object] = {}

    def _get_encoding(self, model: str):
        import tiktoken

        cache_key = model
        if cache_key in self._encodings:
            return self._encodings[cache_key]

        try:
            enc = tiktoken.encoding_for_model(model)
        except KeyError:
            enc = tiktoken.get_encoding(self.fallback_encoding)

        self._encodings[cache_key] = enc
        return enc

    def count_text(self, text: str, model: str) -> int:
        if not text:
            return 0
        enc = self._get_encoding(model)
        return len(enc.encode(text))


CounterResolver = Callable[[str], TokenCounter | None]


class TokenCounterRegistry(TokenCounter):
    """Routes model names to compatible counters without changing callers."""

    def __init__(self, default: TokenCounter | None = None) -> None:
        self.default = default or HeuristicTokenCounter()
        self._resolvers: list[CounterResolver] = []

    def register_resolver(self, resolver: CounterResolver) -> None:
        self._resolvers.insert(0, resolver)

    def resolve(self, model: str) -> TokenCounter:
        for resolver in self._resolvers:
            counter = resolver(model)
            if counter is not None:
                return counter
        return self.default

    def count_text(self, text: str, model: str) -> int:
        return self.resolve(model).count_text(text, model)

    def count_messages(self, messages: list[dict[str, str]], model: str) -> int:
        return self.resolve(model).count_messages(messages, model)


def build_default_counter() -> TokenCounterRegistry:
    registry = TokenCounterRegistry(
        default=HeuristicTokenCounter(chars_per_token=3.5))

    try:
        import tiktoken  # noqa: F401

        tiktoken_counter = TiktokenCounter(fallback_encoding="cl100k_base")

        def openai_resolver(model: str) -> TokenCounter | None:
            m = model.lower()
            if m.startswith(("gpt-", "o1", "o3", "o4", "openai/")):
                return tiktoken_counter
            return None

        registry.register_resolver(openai_resolver)
    except ImportError:
        pass

    return registry
