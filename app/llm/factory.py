import os
from app.llm.openai_compat import OpenAICompatProvider
from app.llm.provider import LLMProvider


def get_provider(vendor: str | None = None) -> LLMProvider:
    name = (vendor or os.getenv("LLM_VENDOR", "groq")).lower()

    if name == "groq":
        return OpenAICompatProvider(
            api_key=os.environ["GROQ_API_KEY"],
            base_url="https://api.groq.com/openai/v1",
        )
    if name == "openai":
        return OpenAICompatProvider(api_key=os.environ["OPENAI_API_KEY"])
    if name == "openrouter":
        return OpenAICompatProvider(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url="https://openrouter.ai/api/v1",
        )

    raise ValueError(f"Unsupported LLM_VENDOR: {name}")
