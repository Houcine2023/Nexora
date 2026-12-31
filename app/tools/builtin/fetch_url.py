from __future__ import annotations

from html.parser import HTMLParser
import ipaddress
import re
from typing import Any
from urllib.parse import urlparse

import httpx

from app.tools.base import ToolSpec


_BLOCKED_HOSTS = {"localhost", "0.0.0.0", "::1"}
_SKIP_TAGS = {"script", "style", "noscript", "svg", "head"}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lowered = tag.lower()
        if lowered in _SKIP_TAGS:
            self._skip_depth += 1
        elif lowered in {"p", "br", "hr", "li", "tr", "h1", "h2", "h3", "h4", "pre", "code"}:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        lowered = tag.lower()
        if lowered in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif lowered in {"p", "div", "section", "article", "li", "tr", "pre"}:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._chunks.append(data)

    def text(self) -> str:
        raw = "".join(self._chunks)
        raw = re.sub(r"[ \t\r\f\v]+", " ", raw)
        raw = re.sub(r"\n[ \t]*\n+", "\n\n", raw)
        return raw.strip()


def _validate_url(url: str) -> str | None:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return "Only http and https URLs with a valid host are allowed."

    host = (parsed.hostname or "").lower().strip(".")
    if not host or host in _BLOCKED_HOSTS or host.endswith(".local"):
        return f"Blocked host '{host}' for safety."

    try:
        addr = ipaddress.ip_address(host)
        if addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_reserved:
            return f"Blocked private/local IP '{host}'."
    except ValueError:
        pass

    return None


def _html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    return parser.text()


async def fetch_url(url: str, max_chars: int = 6000) -> dict[str, Any]:
    error = _validate_url(url)
    if error:
        return {"ok": False, "url": url, "error": error}

    bounded_chars = max(500, min(int(max_chars), 20000))
    timeout = httpx.Timeout(connect=5.0, read=20.0, write=10.0, pool=5.0)
    headers = {"User-Agent": "NexoraAgent/1.0 (+https://example.local)"}

    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=timeout, headers=headers) as client:
            resp = await client.get(url)
            resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        return {
            "ok": False,
            "url": url,
            "status_code": exc.response.status_code,
            "error": f"HTTP {exc.response.status_code} while fetching URL.",
        }
    except httpx.HTTPError as exc:
        return {"ok": False, "url": url, "error": f"Request failed: {type(exc).__name__}: {exc}"}

    content_type = resp.headers.get("content-type", "").lower()
    body = resp.text
    if "html" in content_type or body.lstrip().lower().startswith(("<!doctype html", "<html")):
        content = _html_to_text(body)
    else:
        content = body.strip()

    truncated = len(content) > bounded_chars
    if truncated:
        content = content[:bounded_chars] + "\n...[truncated]"

    return {
        "ok": True,
        "url": str(resp.url),
        "status_code": resp.status_code,
        "content_type": content_type,
        "truncated": truncated,
        "content": content,
    }


async def _fetch_url_handler(args: dict[str, Any]) -> dict[str, Any]:
    url = str(args.get("url", "")).strip()
    if not url:
        return {"ok": False, "error": "Missing required 'url' argument."}

    raw_max_chars = args.get("max_chars", 6000)
    try:
        max_chars = int(raw_max_chars)
    except (TypeError, ValueError):
        max_chars = 6000

    return await fetch_url(url=url, max_chars=max_chars)


def make_fetch_url_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="fetch_url",
            description="Fetch and extract readable text from an HTTP/HTTPS URL.",
            parameters={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Target http or https URL to fetch.",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum characters to return (500-20000, default 6000).",
                        "default": 6000,
                    },
                },
                "required": ["url"],
            },
            handler=_fetch_url_handler,
            side_effect="network",
            max_output_chars=8000,
        )
    ]
