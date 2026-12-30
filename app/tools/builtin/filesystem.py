from __future__ import annotations

from pathlib import Path
from typing import Any

from app.tools.base import ToolSpec

IGNORED_DIRS = {".git", ".venv", "venv",
                "__pycache__", "node_modules", ".data"}


def _resolve_safe_path(root: Path, rel_path: str) -> Path:
    root_resolved = root.resolve()
    candidate = (root_resolved / (rel_path or ".")).resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise ValueError(f"Path '{rel_path}' escapes workspace root")
    return candidate


def make_filesystem_tools(workspace_root: str | Path = ".") -> list[ToolSpec]:
    root = Path(workspace_root)

    def list_files(args: dict[str, Any]) -> dict[str, Any]:
        rel = str(args.get("path", ".") or ".")
        max_depth = max(1, min(int(args.get("max_depth", 3)), 6))
        target = _resolve_safe_path(root, rel)
        if not target.exists():
            raise FileNotFoundError(f"Directory not found: {rel}")
        if target.is_file():
            return {"files": [str(target.relative_to(root.resolve()))]}

        root_resolved = root.resolve()
        entries: list[str] = []

        def walk(current: Path, depth: int) -> None:
            if depth > max_depth or len(entries) >= 200:
                return
            for child in sorted(current.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
                if child.name in IGNORED_DIRS:
                    continue
                rel_entry = str(child.relative_to(root_resolved))
                if child.is_dir():
                    entries.append(rel_entry + "/")
                    walk(child, depth + 1)
                else:
                    entries.append(rel_entry)
                if len(entries) >= 200:
                    break

        walk(target, 1)
        return {"root": rel, "count": len(entries), "entries": entries}

    def read_file(args: dict[str, Any]) -> dict[str, Any]:
        rel = str(args.get("path", "")).strip()
        if not rel:
            raise ValueError("path is required")
        start_line = max(1, int(args.get("start_line", 1)))
        end_line = max(start_line, min(
            int(args.get("end_line", start_line + 199)), start_line + 400))

        target = _resolve_safe_path(root, rel)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"File not found: {rel}")

        lines = target.read_text(
            encoding="utf-8", errors="replace").splitlines()
        sliced = lines[start_line - 1: end_line]
        numbered = [f"{start_line + i}: {line}" for i,
                    line in enumerate(sliced)]
        return {
            "path": rel,
            "total_lines": len(lines),
            "start_line": start_line,
            "end_line": min(end_line, len(lines)),
            "content": "\n".join(numbered),
        }

    return [
        ToolSpec(
            name="list_files",
            description="List files and subdirectories inside the workspace (ignores build/cache dirs).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "."},
                    "max_depth": {"type": "integer", "minimum": 1, "maximum": 6, "default": 3},
                },
            },
            handler=list_files,
            side_effect="read",
        ),
        ToolSpec(
            name="read_file",
            description="Read a bounded line range from a workspace file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1, "default": 1},
                    "end_line": {"type": "integer", "minimum": 1, "default": 200},
                },
                "required": ["path"],
            },
            handler=read_file,
            side_effect="read",
            max_output_chars=12000,
        ),
    ]
