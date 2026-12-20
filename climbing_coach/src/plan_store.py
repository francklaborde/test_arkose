"""
plan_store.py
-------------
PlanStore — training plans persisted as a JSON list. Every operation reads
the file first, so several sessions can share it without erasing each
other's plans.
"""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

from ._utils import write_json
from .coaching_prompts import SessionPlan

# One lock for all stores: several sessions may point at the same file.
_lock = threading.Lock()


class PlanStore:
    """A corrupt file raises json.JSONDecodeError instead of reading as empty,
    so the next write can't wipe plans that may still be recoverable."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> list[SessionPlan]:
        with _lock:
            return self._read()

    def add(self, plan: SessionPlan) -> int:
        """Append a plan. Returns the new number of plans."""
        with _lock:
            plans = [*self._read(), plan]
            self._write(plans)
            return len(plans)

    def update(self, plan_id: str, **changes: Any) -> Optional[SessionPlan]:
        """Change the given fields. Returns the new plan, or None if unknown."""
        with _lock:
            plans = self._read()
            current = next((p for p in plans if p.id == plan_id), None)
            if current is None:
                return None
            updated = replace(current, **changes)
            self._write([updated if p.id == plan_id else p for p in plans])
            return updated

    def delete(self, plan_id: str) -> bool:
        """Returns False if the plan is unknown."""
        with _lock:
            plans = self._read()
            kept = [p for p in plans if p.id != plan_id]
            if len(kept) == len(plans):
                return False
            self._write(kept)
            return True

    def _read(self) -> list[SessionPlan]:
        if not self.path.exists():
            return []
        return [SessionPlan.from_dict(d) for d in json.loads(self.path.read_text(encoding="utf-8"))]

    def _write(self, plans: list[SessionPlan]) -> None:
        write_json(self.path, [p.to_dict() for p in plans])
