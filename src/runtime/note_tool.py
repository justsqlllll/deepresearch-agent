"""Structured markdown notes on the local filesystem.

Replaces ``hello_agents.tools.builtin.note_tool.NoteTool``. The storage format
is byte-compatible with the notes already on disk (YAML front-matter, ``# title``
heading, a sibling ``notes_index.json``), so an existing ``notes/`` workspace
stays readable.

Three behaviours of the original are deliberately preserved because downstream
code depends on them:

* ``run({"action": ...})`` returns a string; failures start with ``❌``
  (``DeepResearchAgent._persist_final_report`` branches on that prefix).
* a successful ``create`` embeds ``ID: <note_id>`` in its response, which is how
  ``ToolCallTracker`` and ``DeepResearchAgent`` recover the note id by regex.
* notes live at ``<workspace>/<note_id>.md``.

One behaviour is fixed: every read-modify-write of the index is serialised, and
ids are made collision-proof. The original could hand two concurrent tasks the
same id (same second + same note count) and interleave index writes.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from runtime.tools import AgentTool

logger = logging.getLogger(__name__)

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)

NOTE_TYPES = ("task_state", "conclusion", "blocker", "action", "reference", "general")


def valid_note_id(value: Any) -> bool:
    """Accept a single portable filename in the note namespace."""
    return isinstance(value, str) and re.fullmatch(r"note_[A-Za-z0-9_-]{1,100}", value) is not None


def _atomic_text(path: Path, content: str) -> None:
    """Publish complete UTF-8 files to concurrent readers."""
    pending = None
    try:
        with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as temp:
            pending = Path(temp.name)
            temp.write(content)
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


class NoteTool(AgentTool):
    """Create/read/update/delete structured notes under a workspace directory."""

    name = "note"
    description = (
        "笔记工具 - 创建、读取、更新结构化笔记，支持 task_state / conclusion 等类型"
    )

    def __init__(self, workspace: str = "./notes", max_notes: int = 1000) -> None:
        """Bind to ``workspace`` and load its ``notes_index.json``."""
        self.workspace = Path(workspace)
        self.max_notes = max_notes
        self.index_file = self.workspace / "notes_index.json"
        self._lock = threading.RLock()
        self._index = self._load_index()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def run(self, parameters: dict[str, Any]) -> str:
        """Dispatch one note action. Always returns a string, never raises."""
        if not isinstance(parameters, dict):
            return "❌ 参数必须是对象"

        action = str(parameters.get("action") or "").strip().lower()

        try:
            if action == "create":
                return self._create_note(
                    title=str(parameters.get("title") or ""),
                    content=str(parameters.get("content") or ""),
                    note_type=str(parameters.get("note_type") or "general"),
                    tags=parameters.get("tags"),
                )
            if action == "read":
                return self._read_note(parameters.get("note_id"))
            if action == "update":
                return self._update_note(
                    note_id=parameters.get("note_id"),
                    title=parameters.get("title"),
                    content=parameters.get("content"),
                    note_type=parameters.get("note_type"),
                    tags=parameters.get("tags"),
                )
            if action == "list":
                return self._list_notes(note_type=parameters.get("note_type"))
            if action == "delete":
                return self._delete_note(parameters.get("note_id"))
        except (OSError, ValueError):
            logger.exception("Note action %s failed", action)
            return "❌ 笔记操作失败，请检查笔记编号和存储目录"

        return f"❌ 不支持的操作: {action or '(空)'}"

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _create_note(
        self,
        title: str,
        content: str,
        note_type: str = "general",
        tags: Any = None,
    ) -> str:
        if not title or not content:
            return "❌ 创建笔记需要提供 title 和 content"

        normalized_tags = tags if isinstance(tags, list) else []

        with self._lock:
            if len(self._index["notes"]) >= self.max_notes:
                return f"❌ 笔记数量已达上限 ({self.max_notes})"

            note_id = self._generate_note_id()
            now = datetime.now().isoformat()
            note = {
                "id": note_id,
                "title": title,
                "content": content,
                "type": note_type,
                "tags": normalized_tags,
                "created_at": now,
                "updated_at": now,
            }

            self._write_note(note)
            self._index["notes"].append(
                {
                    "id": note_id,
                    "title": title,
                    "type": note_type,
                    "tags": normalized_tags,
                    "created_at": now,
                }
            )
            self._touch_index()

        logger.info("Note created: %s (%s)", note_id, title)
        return f"✅ 笔记创建成功\nID: {note_id}\n标题: {title}\n类型: {note_type}"

    def _read_note(self, note_id: Any) -> str:
        if not note_id:
            return "❌ 读取笔记需要提供 note_id"

        path = self._note_path(str(note_id))
        if not path.exists():
            return f"❌ 笔记不存在: {note_id}"

        try:
            note = self._parse_note(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return f"❌ 笔记解析失败: {exc}"

        tags = ", ".join(str(tag) for tag in note.get("tags") or []) or "无"
        return (
            f"笔记 ID: {note.get('id')}\n"
            f"标题: {note.get('title')}\n"
            f"类型: {note.get('type')}\n"
            f"标签: {tags}\n"
            f"更新时间: {note.get('updated_at')}\n\n"
            f"{note.get('content', '')}"
        )

    def _update_note(
        self,
        note_id: Any,
        title: Any = None,
        content: Any = None,
        note_type: Any = None,
        tags: Any = None,
    ) -> str:
        if not note_id:
            return "❌ 更新笔记需要提供 note_id"

        with self._lock:
            path = self._note_path(str(note_id))
            if not path.exists():
                return f"❌ 笔记不存在: {note_id}"

            try:
                note = self._parse_note(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                return f"❌ 笔记解析失败: {exc}"

            if note.get("id") != note_id:
                return "❌ 笔记编号与文件不匹配"
            if title:
                note["title"] = str(title)
            if content:
                note["content"] = str(content)
            if note_type:
                note["type"] = str(note_type)
            if tags is not None:
                note["tags"] = tags if isinstance(tags, list) else []
            note["updated_at"] = datetime.now().isoformat()

            self._write_note(note)

            for entry in self._index["notes"]:
                if entry.get("id") == note_id:
                    entry["title"] = note["title"]
                    entry["type"] = note["type"]
                    entry["tags"] = note["tags"]
                    break
            self._touch_index()

        logger.info("Note updated: %s", note_id)
        return f"✅ 笔记更新成功: {note_id}"

    def _list_notes(self, note_type: Any = None) -> str:
        with self._lock:
            entries = list(self._index["notes"])

        if note_type:
            entries = [item for item in entries if item.get("type") == note_type]
        if not entries:
            return "暂无笔记"

        lines = [f"共 {len(entries)} 条笔记："]
        for item in entries[-20:]:
            lines.append(f"- {item.get('id')} | {item.get('type')} | {item.get('title')}")
        return "\n".join(lines)

    def _delete_note(self, note_id: Any) -> str:
        if not note_id:
            return "❌ 删除笔记需要提供 note_id"

        with self._lock:
            path = self._note_path(str(note_id))
            if not path.exists():
                return f"❌ 笔记不存在: {note_id}"

            path.unlink()
            self._index["notes"] = [
                entry for entry in self._index["notes"] if entry.get("id") != note_id
            ]
            self._touch_index()

        return f"✅ 笔记已删除: {note_id}"

    # ------------------------------------------------------------------
    # Storage helpers
    # ------------------------------------------------------------------
    def _note_path(self, note_id: str) -> Path:
        if not valid_note_id(note_id):
            raise ValueError("Invalid note ID")
        path = self.workspace / f"{note_id}.md"
        if path.is_symlink() or path.resolve().parent != self.workspace.resolve():
            raise ValueError("Note must belong to the active workspace")
        return path

    def _generate_note_id(self) -> str:
        """``note_<timestamp>_<seq>``, bumping ``seq`` until the path is free."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        sequence = len(self._index["notes"])
        note_id = f"note_{timestamp}_{sequence}"
        while self._note_path(note_id).exists():
            sequence += 1
            note_id = f"note_{timestamp}_{sequence}"
        return note_id

    def _render_note(self, note: dict[str, Any]) -> str:
        frontmatter = ["---"]
        frontmatter.append(f"id: {note['id']}")
        frontmatter.append(f"title: {' '.join(note['title'].splitlines())}")
        frontmatter.append(f"type: {' '.join(note['type'].splitlines())}")
        if note.get("tags"):
            frontmatter.append(f"tags: {json.dumps(note['tags'])}")
        frontmatter.append(f"created_at: {note['created_at']}")
        frontmatter.append(f"updated_at: {note['updated_at']}")
        frontmatter.append("---")
        body = f"# {note['title']}\n\n{note['content']}"
        return "\n".join(frontmatter) + "\n\n" + body

    def _parse_note(self, markdown_text: str) -> dict[str, Any]:
        match = _FRONTMATTER_RE.match(markdown_text)
        if not match:
            raise ValueError("无效的笔记格式：缺少 YAML 前置元数据")

        note: dict[str, Any] = {}
        for line in match.group(1).split("\n"):
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            key, value = key.strip(), value.strip()
            if key == "tags":
                try:
                    note[key] = json.loads(value)
                except (json.JSONDecodeError, ValueError):
                    note[key] = []
            else:
                note[key] = value

        body = markdown_text[match.end() :].strip()
        lines = body.split("\n")
        if lines and lines[0].startswith("# "):
            body = "\n".join(lines[1:]).strip()
        note["content"] = body
        return note

    def _write_note(self, note: dict[str, Any]) -> None:
        self.workspace.mkdir(parents=True, exist_ok=True)
        _atomic_text(self._note_path(note["id"]), self._render_note(note))

    def _load_index(self) -> dict[str, Any]:
        if not self.index_file.exists():
            return {"notes": [], "metadata": {}}
        try:
            data = json.loads(self.index_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to load notes index %s: %s", self.index_file, exc)
            return {"notes": [], "metadata": {}}
        if not isinstance(data, dict) or not isinstance(data.get("notes"), list):
            return {"notes": [], "metadata": {}}
        return data

    def _touch_index(self) -> None:
        """Persist the index. Caller must already hold ``_lock``."""
        self.workspace.mkdir(parents=True, exist_ok=True)
        self._index.setdefault("metadata", {})
        self._index["metadata"]["total_notes"] = len(self._index["notes"])
        self._index["metadata"].setdefault("created_at", datetime.now().isoformat())
        _atomic_text(self.index_file, json.dumps(self._index, ensure_ascii=False, indent=2))


__all__ = ["NoteTool", "NOTE_TYPES"]
