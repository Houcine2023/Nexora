# llm/factory.py
import os
from llm.openai_compat import OpenAICompatProvider
from llm.provider import LLMProvider


def get_provider() -> LLMProvider:
    vendor = os.getenv("LLM_VENDOR", "groq")

    if vendor == "groq":
        return OpenAICompatProvider(
            api_key=os.environ["GROQ_API_KEY"],
            base_url="https://api.groq.com/openai/v1",
        )
    if vendor == "openai":
        return OpenAICompatProvider(api_key=os.environ["OPENAI_API_KEY"])

    # Later: add elif vendor == "anthropic": return AnthropicProvider(...)
    raise ValueError(f"Unsupported LLM_VENDOR: {vendor}")
