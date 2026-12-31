"""Failure-learning memory store for NaviAgent (Stretch goal)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class FailureLesson:
    task: str
    error: str
    lesson: str
    keywords: list[str]
    created_at: str


class FailureMemory:
    """Persists lessons learned from failed runs and retrieves relevant hints for new tasks."""

    def __init__(self, path: Path | str = "memory/failures.json") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lessons: list[FailureLesson] = self._load()

    def _load(self) -> list[FailureLesson]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return [FailureLesson(**item) for item in raw]
        except Exception:
            return []

    def _save(self) -> None:
        self.path.write_text(
            json.dumps([asdict(item) for item in self.lessons], indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _extract_keywords(text: str) -> list[str]:
        words = re.findall(r"[a-z0-9]{3,}", text.lower())
        stop = {"the", "and", "for", "with", "that", "this", "from", "into", "page", "find"}
        return sorted({w for w in words if w not in stop})

    def record_failure(
        self,
        task: str,
        error: str,
        last_tool: str = "",
        custom_lesson: str | None = None,
    ) -> FailureLesson:
        """Store a concise lesson derived from a failed task attempt."""
        lesson = custom_lesson or (
            f"Previous attempt for '{task}' failed ({error}). "
            + (f"Last tool used: {last_tool}. " if last_tool else "")
            + "Call read_page() to inspect exact element_id/selectors before clicking or typing, and verify filter/search buttons are clicked."
        )
        entry = FailureLesson(
            task=task,
            error=error,
            lesson=lesson,
            keywords=self._extract_keywords(f"{task} {error}"),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self.lessons.append(entry)
        self._save()
        return entry

    def retrieve_hints(self, task: str, limit: int = 3) -> list[str]:
        """Return up to `limit` relevant lessons based on keyword overlap."""
        if not self.lessons:
            return []
        query_kw = set(self._extract_keywords(task))
        scored: list[tuple[int, FailureLesson]] = []
        for entry in self.lessons:
            overlap = len(query_kw.intersection(entry.keywords))
            if overlap > 0:
                scored.append((overlap, entry))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [entry.lesson for _, entry in scored[:limit]]
