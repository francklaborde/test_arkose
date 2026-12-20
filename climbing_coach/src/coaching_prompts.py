"""
coaching_prompts.py
--------------------
PlanBlock/SessionPlan — structured training-session plans, saved by the
agent's save_plan tool (coach_tools.py) and persisted to coach_plans.json.
The agent's system prompt itself lives in coach_tools.py.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Optional

from ._utils import _now_iso

# ---------------------------------------------------------------------------
# Session plan (warm-up / exercises / rest)
# ---------------------------------------------------------------------------

@dataclass
class PlanBlock:
    """A single item within a session plan (warmup exercise, main block, cooldown)."""
    name: str
    sets: Optional[int] = None
    reps: Optional[str] = None          # free text, e.g. "8-10" or "max"
    duration_min: Optional[int] = None
    rest_sec: Optional[int] = None
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "sets": self.sets,
            "reps": self.reps,
            "duration_min": self.duration_min,
            "rest_sec": self.rest_sec,
            "notes": self.notes,
        }


@dataclass
class SessionPlan:
    """A structured training session plan, saved by the agent via the save_plan tool."""
    title: str
    warmup: list[PlanBlock] = field(default_factory=list)
    blocks: list[PlanBlock] = field(default_factory=list)
    cooldown: list[PlanBlock] = field(default_factory=list)
    total_duration_min: Optional[int] = None
    equipment_used: list[str] = field(default_factory=list)
    # Set when this plan is one session of a multi-session program
    # (e.g. a 3-session build-up toward a specific project).
    program_title: Optional[str] = None
    session_index: Optional[int] = None
    session_total: Optional[int] = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    generated_at: str = field(default_factory=_now_iso)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "program_title": self.program_title,
            "session_index": self.session_index,
            "session_total": self.session_total,
            "warmup": [b.to_dict() for b in self.warmup],
            "blocks": [b.to_dict() for b in self.blocks],
            "cooldown": [b.to_dict() for b in self.cooldown],
            "total_duration_min": self.total_duration_min,
            "equipment_used": self.equipment_used,
            "generated_at": self.generated_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SessionPlan":
        def _blocks(key: str) -> list[PlanBlock]:
            return [PlanBlock(**b) for b in (data.get(key) or [])]
        # Saved plans keep their identity; new ones get the dataclass defaults.
        saved = {k: data[k] for k in ("id", "generated_at") if data.get(k)}
        return cls(
            **saved,
            title=data.get("title") or "Séance",
            program_title=data.get("program_title") or None,
            session_index=data.get("session_index"),
            session_total=data.get("session_total"),
            warmup=_blocks("warmup"),
            blocks=_blocks("blocks"),
            cooldown=_blocks("cooldown"),
            total_duration_min=data.get("total_duration_min"),
            equipment_used=data.get("equipment_used") or [],
        )
