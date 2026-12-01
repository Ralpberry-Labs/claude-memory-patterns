"""Pattern: episodic memory as an append-only log.

Record what happened in each session (task, outcome, lessons) as JSON lines.
Append-only files are easy to inspect, diff, back up and delete, and they never
lose history to a bad update. Retrieve the last few episodes, or search them.
"""
from __future__ import annotations

import json
import time
from pathlib import Path


class EpisodeLog:
    def __init__(self, path: str | Path, clock=time.time):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock

    def record(self, task: str, outcome: str, *, lessons: list[str] | None = None,
               success: bool | None = None, **extra) -> dict:
        entry = {"ts": self.clock(), "task": task, "outcome": outcome,
                 "lessons": lessons or [], "success": success, **extra}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def all(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # a torn write from a crash should not break reads
        return out

    def recent(self, n: int = 5) -> list[dict]:
        return self.all()[-n:]

    def search(self, words: str) -> list[dict]:
        terms = [w.lower() for w in words.split() if w]
        hits = []
        for e in self.all():
            blob = " ".join([e.get("task", ""), e.get("outcome", ""), *e.get("lessons", [])]).lower()
            if all(t in blob for t in terms):
                hits.append(e)
        return hits

    def lessons(self, n: int = 10) -> list[str]:
        """Most recent distinct lessons, newest first: cheap 'reflection' input."""
        seen, out = set(), []
        for e in reversed(self.all()):
            for lesson in e.get("lessons", []):
                key = lesson.strip().lower()
                if key and key not in seen:
                    seen.add(key)
                    out.append(lesson.strip())
                    if len(out) == n:
                        return out
        return out
