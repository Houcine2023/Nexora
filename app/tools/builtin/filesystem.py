from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any

from app.tools.base import ToolSpec

IGNORED_DIRS = {".git", ".venv", "venv",
                "__pycache__", "node_modules", ".data"}
IGNORED_SUFFIXES = {".pyc", ".pyo", ".pyd",
                    ".db", ".sqlite", ".sqlite3", ".lock"}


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
        max_depth = max(1, min(int(args.get("max_depth", 20)), 50))
        max_entries = max(50, min(int(args.get("max_entries", 2000)), 5000))
        target = _resolve_safe_path(root, rel)
        if not target.exists():
            raise FileNotFoundError(f"Directory not found: {rel}")
        if target.is_file():
            return {"files": [str(target.relative_to(root.resolve()))]}

        root_resolved = root.resolve()
        entries: list[str] = []
        truncated = False

        def walk(current: Path, depth: int) -> None:
            nonlocal truncated
            if depth > max_depth:
                return
            for child in sorted(
                current.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())
            ):
                if child.name in IGNORED_DIRS:
                    continue
                if len(entries) >= max_entries:
                    truncated = True
                    return
                rel_entry = child.relative_to(root_resolved).as_posix()
                if child.is_dir():
                    entries.append(rel_entry + "/")
                    walk(child, depth + 1)
                else:
                    entries.append(rel_entry)

        walk(target, 1)
        return {
            "root": rel,
            "count": len(entries),
            "truncated": truncated,
            "entries": entries,
        }

    def read_file(args: dict[str, Any]) -> dict[str, Any]:
        rel = str(args.get("path", "")).strip()
        if not rel:
            raise ValueError("path is required")
        start_line = max(1, int(args.get("start_line", 1)))
        end_line = max(
            start_line, min(
                int(args.get("end_line", start_line + 299)), start_line + 800)
        )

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

    def grep_search(args: dict[str, Any]) -> dict[str, Any]:
        pattern = str(args.get("pattern", "")).strip()
        if not pattern:
            raise ValueError("pattern is required")
        rel = str(args.get("path", ".") or ".")
        use_regex = bool(args.get("regex", False))
        max_matches = max(1, min(int(args.get("max_matches", 100)), 300))

        target = _resolve_safe_path(root, rel)
        if not target.exists():
            raise FileNotFoundError(f"Path not found: {rel}")

        regex = re.compile(
            pattern if use_regex else re.escape(pattern), re.IGNORECASE)
        root_resolved = root.resolve()
        matches: list[dict[str, Any]] = []

        candidates = (
            [target]
            if target.is_file()
            else [
                p
                for p in sorted(target.rglob("*"))
                if p.is_file()
                and not (set(p.parts) & IGNORED_DIRS)
                and p.suffix.lower() not in IGNORED_SUFFIXES
            ]
        )

        for file_path in candidates:
            if len(matches) >= max_matches:
                break
            try:
                lines = file_path.read_text(
                    encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            rel_file = file_path.relative_to(root_resolved).as_posix()
            for idx, line in enumerate(lines, start=1):
                if regex.search(line):
                    matches.append(
                        {"path": rel_file, "line": idx, "text": line[:240]}
                    )
                    if len(matches) >= max_matches:
                        break

        return {
            "pattern": pattern,
            "count": len(matches),
            "truncated": len(matches) >= max_matches,
            "matches": matches,
        }

    def edit_file(args: dict[str, Any]) -> dict[str, Any]:
        rel = str(args.get("path", "")).strip()
        old_text = args.get("old_text")
        new_text = args.get("new_text")
        if not rel or not isinstance(old_text, str) or not isinstance(new_text, str):
            raise ValueError("path, old_text, and new_text are required")
        if not old_text:
            raise ValueError("old_text must be non-empty")

        target = _resolve_safe_path(root, rel)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"File not found: {rel}")

        original = target.read_text(encoding="utf-8")
        occurrences = original.count(old_text)
        if occurrences == 0:
            raise ValueError("old_text not found in file")
        if occurrences > 1 and not bool(args.get("replace_all", False)):
            raise ValueError(
                f"old_text matched {occurrences} times; pass replace_all=true or include more context"
            )

        updated = (
            original.replace(old_text, new_text)
            if args.get("replace_all", False)
            else original.replace(old_text, new_text, 1)
        )
        target.write_text(updated, encoding="utf-8")

        diff = "\n".join(
            difflib.unified_diff(
                original.splitlines(),
                updated.splitlines(),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                lineterm="",
                n=2,
            )
        )
        return {
            "path": rel,
            "replacements": occurrences if args.get("replace_all", False) else 1,
            "diff": diff[:4000],
        }

    def write_file(args: dict[str, Any]) -> dict[str, Any]:
        rel = str(args.get("path", "")).strip()
        content = args.get("content")
        if not rel or not isinstance(content, str):
            raise ValueError("path and content are required")

        target = _resolve_safe_path(root, rel)
        existed = target.exists()
        previous = target.read_text(
            encoding="utf-8") if existed and target.is_file() else ""

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

        diff = "\n".join(
            difflib.unified_diff(
                previous.splitlines(),
                content.splitlines(),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                lineterm="",
                n=2,
            )
        )
        return {
            "path": rel,
            "created": not existed,
            "bytes": len(content.encode("utf-8")),
            "diff": diff[:4000],
        }

    return [
        ToolSpec(
            name="list_files",
            description="List files and subdirectories across the workspace (ignores build/cache dirs).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "."},
                    "max_depth": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20},
                    "max_entries": {"type": "integer", "minimum": 50, "maximum": 5000, "default": 2000},
                },
            },
            handler=list_files,
            side_effect="read",
            max_output_chars=24000,
        ),
        ToolSpec(
            name="read_file",
            description="Read a bounded line range from a workspace file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1, "default": 1},
                    "end_line": {"type": "integer", "minimum": 1, "default": 300},
                },
                "required": ["path"],
            },
            handler=read_file,
            side_effect="read",
            max_output_chars=16000,
        ),
        ToolSpec(
            name="grep_search",
            description="Search for text or a regex pattern across workspace files.",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "default": "."},
                    "regex": {"type": "boolean", "default": False},
                    "max_matches": {"type": "integer", "minimum": 1, "maximum": 300, "default": 100},
                },
                "required": ["pattern"],
            },
            handler=grep_search,
            side_effect="read",
            max_output_chars=16000,
        ),
        ToolSpec(
            name="edit_file",
            description="Replace an exact snippet in a workspace file. Requires user confirmation.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                    "replace_all": {"type": "boolean", "default": False},
                },
                "required": ["path", "old_text", "new_text"],
            },
            handler=edit_file,
            side_effect="write",
            requires_confirmation=True,
        ),
        ToolSpec(
            name="write_file",
            description="Create or overwrite a workspace file. Requires user confirmation.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
            handler=write_file,
            side_effect="write",
            requires_confirmation=True,
        ),
    ]
