"""
models.py
---------
Typed records for what sboulder.com sends (Boulder, BoulderComment) and
for the outcome of one sync run (SyncResult, SyncError).
"""

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from ._utils import _now_iso
from .grades import ROUTE_TYPES_BY_ID, RouteTypeInfo, decode_route_types


def _parse_date(raw) -> Optional[str]:
    """Turn a Meteor $date (ms epoch) or ISO string into an ISO-8601 string."""
    if raw is None:
        return None
    if isinstance(raw, dict) and "$date" in raw:
        ts = raw["$date"] / 1000
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    if isinstance(raw, str):
        return raw
    return None


# ---------------------------------------------------------------------------
# Dataclass for a single boulder (typed, easy to inspect)
# ---------------------------------------------------------------------------

@dataclass
class Boulder:
    boulder_id: str                    # Meteor document _id
    gym: str
    grade: Optional[str] = None
    label: Optional[int] = None
    boulder_num: Optional[int] = None
    zone: Optional[int] = None
    holds_color: Optional[int] = None
    route_setter: list[str] = field(default_factory=list)
    route_types: list[int] = field(default_factory=list)
    created_at: Optional[str] = None
    closed_at: Optional[str] = None
    sents_count: int = 0
    flashes_count: int = 0
    sents_list: list[str] = field(default_factory=list)
    flashes_list: list[str] = field(default_factory=list)

    @classmethod
    def from_ddp(cls, doc_id: str, fields: dict) -> "Boulder":
        return cls(
            boulder_id=doc_id,
            gym=fields.get("gym", ""),
            grade=fields.get("grade"),
            label=fields.get("label"),
            boulder_num=fields.get("boulderNum"),
            zone=fields.get("zone"),
            holds_color=fields.get("holdsColor"),
            route_setter=fields.get("routeSetter") or [],
            route_types=fields.get("routeTypes") or [],
            created_at=_parse_date(fields.get("createdAt")),
            closed_at=_parse_date(fields.get("closedAt")),
            sents_count=fields.get("sentsCount") or 0,
            flashes_count=fields.get("flashesCount") or 0,
            sents_list=fields.get("sentsList") or [],
            flashes_list=fields.get("flashesList") or [],
        )

    def decode_route_types(self, lang: str = "en") -> list[str]:
        return decode_route_types(self.route_types, lang=lang)

    def leaf_route_types(self) -> list["RouteTypeInfo"]:
        """Return only non-category route type entries (useful for coaching stats)."""
        return [
            ROUTE_TYPES_BY_ID[i] for i in self.route_types
            if i in ROUTE_TYPES_BY_ID and not ROUTE_TYPES_BY_ID[i].is_category
        ]

    @property
    def is_currently_closed(self) -> bool:
        """True only if closed_at is set AND already in the past."""
        if not self.closed_at:
            return False
        return self.closed_at <= _now_iso()

    def is_sent_by(self, user_id: str) -> bool:
        return user_id in self.sents_list

    def is_flashed_by(self, user_id: str) -> bool:
        return user_id in self.flashes_list


# ---------------------------------------------------------------------------
# BoulderComment — a single community comment on a boulder
# ---------------------------------------------------------------------------

@dataclass
class BoulderComment:
    comment_id: str
    boulder_id: str
    user_id: str
    user_name: str
    user_level: Optional[int]   # label score at the gym (e.g. 7 = grade 7 climber)
    text: str
    has_video: bool
    date: Optional[str]

    @classmethod
    def from_ddp(cls, comment_id: str, fields: dict) -> "BoulderComment":
        # Parse nested userProfile Astronomy object
        user_name = ""
        user_level = None
        try:
            up = fields.get("userProfile", {})
            values_str = up.get("$value", {}).get("values", "{}")
            values = json.loads(values_str)
            user_name = values.get("name", "")
            # scores is a dict of gym_slug -> {label: int}
            scores = values.get("scores", {})
            gym = fields.get("boulder", {}).get("gym", "")
            if gym and gym in scores:
                user_level = scores[gym].get("label")
        except Exception:
            pass

        return cls(
            comment_id=comment_id,
            boulder_id=fields.get("boulderId", ""),
            user_id=fields.get("userId", ""),
            user_name=user_name,
            user_level=user_level,
            text=fields.get("text", "").strip(),
            has_video=bool(fields.get("videoId")),
            date=_parse_date(fields.get("date")),
        )

    @property
    def is_meaningful(self) -> bool:
        """True if the comment has actual text (not just a video post)."""
        return bool(self.text)


# ---------------------------------------------------------------------------
# SyncResult: what changed during one run
# ---------------------------------------------------------------------------

class SyncError(RuntimeError):
    """A sync got nothing, or only part of the data, from sboulder."""


@dataclass
class SyncResult:
    gym: str
    synced_at: str
    total_fetched: int = 0
    new_boulders: list[Boulder] = field(default_factory=list)
    newly_sent: list[Boulder] = field(default_factory=list)
    newly_flashed: list[Boulder] = field(default_factory=list)
    newly_closed: list[Boulder] = field(default_factory=list)
    complete: bool = True   # False if the feed was cut or suspiciously short

    def summary(self, user_id: Optional[str] = None) -> str:
        lines = [
            f"=== Sync summary for {self.gym} @ {self.synced_at} ===",
            f"  Boulders fetched : {self.total_fetched}",
            f"  New boulders     : {len(self.new_boulders)}",
            f"  Newly closed     : {len(self.newly_closed)}",
        ]
        if user_id:
            lines += [
                f"  Newly sent       : {len(self.newly_sent)}",
                f"  Newly flashed    : {len(self.newly_flashed)}",
            ]
        if not self.complete:
            lines.append("  WARNING          : partial data")
        return "\n".join(lines)
