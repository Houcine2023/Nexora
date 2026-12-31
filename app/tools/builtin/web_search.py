from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlparse

import httpx

from app.tools.base import ToolSpec


def _is_safe_http_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def make_web_search_tools(
    *,
    api_key: str | None = None,
    timeout_seconds: float = 10.0,
) -> list[ToolSpec]:
    key = api_key if api_key is not None else os.getenv(
        "TAVILY_API_KEY", "").strip()

    async def web_search(args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query", "")).strip()
        if not query:
            raise ValueError("query is required")
        max_results = max(1, min(int(args.get("max_results", 5)), 8))

        if not key:
            raise RuntimeError("TAVILY_API_KEY is not configured")

        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            resp = await client.post(
                "https://api.tavily.com/search",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "query": query,
                    "max_results": max_results,
                    "search_depth": "basic",
                    "include_answer": False,
                },
            )
            resp.raise_for_status()
            data = resp.json()

        results: list[dict[str, str]] = []
        for item in data.get("results") or []:
            url = str(item.get("url", "")).strip()
            if not _is_safe_http_url(url):
                continue
            results.append(
                {
                    "title": str(item.get("title", "")).strip()[:160],
                    "url": url,
                    "snippet": " ".join(str(item.get("content", "")).split())[:400],
                }
            )
            if len(results) >= max_results:
                break

        return {"query": query, "count": len(results), "results": results}

    return [
        ToolSpec(
            name="web_search",
            description="Search the web for current documentation, error messages, or technical references.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 8, "default": 5},
                },
                "required": ["query"],
            },
            handler=web_search,
            side_effect="read",
            requires_confirmation=False,
            max_output_chars=12000,
        )
    ]
