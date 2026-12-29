from collections.abc import AsyncIterator
from openai import AsyncOpenAI
from app.llm.provider import LLMProvider


class OpenAICompatProvider(LLMProvider):
    def __init__(self, api_key: str, base_url: str | None = None) -> None:
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    async def complete(self, messages: list[dict[str, str]], model: str) -> str:
        res = await self.client.chat.completions.create(model=model, messages=messages)
        return res.choices[0].message.content or ""

    async def stream(self, messages: list[dict[str, str]], model: str) -> AsyncIterator[str]:
        res = await self.client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
        )
        async for chunk in res:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
