from __future__ import annotations

from pathlib import Path

from app.memory.manager import MemoryManager
from app.tools.base import ToolRegistry
from app.tools.builtin.filesystem import make_filesystem_tools
from app.tools.builtin.math_tool import make_math_tools
from app.tools.builtin.memory import make_memory_tools
from app.tools.executor import ExecutorConfig, ToolExecutor
from app.tools.builtin.web_search import make_web_search_tools
from app.tools.builtin.fetch_url import make_fetch_url_tools


def build_default_tool_executor(
    memory: MemoryManager,
    *,
    workspace_root: str | Path = ".",
    max_steps: int = 5,
    confirm_callback=None,
) -> ToolExecutor:
    registry = ToolRegistry()
    registry.register_many(make_filesystem_tools(workspace_root))
    registry.register_many(make_memory_tools(memory))
    registry.register_many(make_math_tools())
    registry.register_many(make_web_search_tools())
    registry.register_many(make_fetch_url_tools())
    return ToolExecutor(
        registry=registry,
        config=ExecutorConfig(max_steps=max_steps),
        confirm_callback=confirm_callback,
    )
