"""
climbing_stats.py
------------------
Queries SQLite (boulders/ascents/sync_log) and returns structured
ClimbingStats. Split out of climbing_coach.py so DB/stats logic can
be iterated on without touching prompts or the LLM client.
"""

from __future__ import annotations

import logging
import sqlite3
import json
from datetime import datetime, timezone, timedelta
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from ._utils import _now_iso
from .grades import (
    ROUTE_TYPES_BY_ID,
    ROUTE_TYPE_LEAF_IDS,
    decode_grade,
    sboulder_url,
)

log = logging.getLogger("climbing_coach")
log.addHandler(logging.NullHandler())

# ---------------------------------------------------------------------------
# Data structures returned by StatsBuilder
# ---------------------------------------------------------------------------

@dataclass
class RouteTypeStat:
    """Send rate for a single route type."""
    type_id: int
    label_fr: str
    sent: int       # boulders of this type the user has sent
    total: int      # total boulders of this type in the DB (for this gym)

    @property
    def rate(self) -> float:
        return self.sent / self.total if self.total else 0.0

    def __str__(self) -> str:
        pct = f"{self.rate * 100:.0f}%"
        return f"{self.label_fr}: {self.sent}/{self.total} ({pct})"


@dataclass
class RecentAscent:
    """A single recent send/flash, enriched with boulder metadata."""
    boulder_id: str
    grade: Optional[str]
    ascent_type: str        # "send" or "flash"
    detected_at: str
    route_type_labels: list[str] = field(default_factory=list)
    gym: str = ""
    holds_color: Optional[int] = None
    sents_count: int = 0        # gym-wide send count — rarity signal
    flashes_count: int = 0
    comments: list[str] = field(default_factory=list)
    # meaningful text comments from the community (empty-text filtered out)

    def __str__(self) -> str:
        kind = "flashé" if self.ascent_type == "flash" else "envoyé"
        label = decode_grade(self.holds_color, self.grade) if self.holds_color else (self.grade or "?")
        types = f" [{', '.join(self.route_type_labels)}]" if self.route_type_labels else ""
        rarity = f"réussie par {self.sents_count} grimpeur(s) en salle" if self.sents_count else "aucun envoi salle enregistré"
        return f"{label} {kind}{types}{rarity} ({self.detected_at[:10]})"


@dataclass
class ClimbingStats:
    """
    All computed stats for one climber, ready to be rendered into a prompt.
    Built by StatsBuilder, consumed by the agent tools (coach_tools.py) and the API.
    """
    user_id: str
    gyms: list[str]

    # Volume
    total_sends: int = 0
    total_flashes: int = 0

    # Grade distribution — {grade_str: count}
    sends_by_grade: dict[str, int] = field(default_factory=dict)
    flashes_by_grade: dict[str, int] = field(default_factory=dict)

    # Route type analysis (leaf types only, sorted by rate desc)
    route_type_stats: list[RouteTypeStat] = field(default_factory=list)

    # Recent activity (last N ascents)
    recent_ascents: list[RecentAscent] = field(default_factory=list)

    # Last sync timestamp per gym
    last_sync: dict[str, Optional[str]] = field(default_factory=dict)

    # Individual open, unsent boulders with full detail (for direct recommendations)
    unsent_boulders: list[dict] = field(default_factory=list)

    current_level: Optional[str] = None
    current_flash_level: Optional[str] = None

    # Timestamp (ISO) of the single most recent ascent across all gyms —
    # used to surface how long it's been since the climber last climbed.
    last_ascent_at: Optional[str] = None

    @property
    def days_since_last_ascent(self) -> Optional[int]:
        """Whole days elapsed since the last recorded ascent, or None if unknown."""
        if not self.last_ascent_at:
            return None
        try:
            last = datetime.fromisoformat(self.last_ascent_at)
        except ValueError:
            return None
        if last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - last).days

    @property
    def weakest_route_types(self) -> list[RouteTypeStat]:
        """Leaf types with at least 3 total boulders, sorted by send rate asc."""
        return sorted(
            [s for s in self.route_type_stats if s.total >= 3],
            key=lambda s: s.rate,
        )

    @property
    def strongest_route_types(self) -> list[RouteTypeStat]:
        """Leaf types with at least 3 total boulders, sorted by send rate desc."""
        return sorted(
            [s for s in self.route_type_stats if s.total >= 3],
            key=lambda s: s.rate,
            reverse=True,
        )

    def to_llm_context(self, max_recent: int = 10) -> str:
        """Render stats as a compact markdown block for prompt injection."""
        return "\n".join([
            "## Statistiques de grimpe",
            f"- **Total envois** : {self.total_sends} blocs ({self.total_flashes} flashés)",
            *self._last_session_lines(),
            *self._grade_lines("Envois par grade", self.sends_by_grade),
            *self._grade_lines("Flashs par grade", self.flashes_by_grade),
            *self._route_type_lines("Types de bloc les moins envoyés", self.weakest_route_types),
            *self._route_type_lines("Types de bloc les mieux maîtrisés", self.strongest_route_types),
            *self._unsent_lines(),
            *self._recent_lines(max_recent),
            *(f"- **Dernière sync {gym}** : {ts[:10] if ts else 'jamais'}"
              for gym, ts in self.last_sync.items()),
        ])

    def _last_session_lines(self) -> list[str]:
        # Important signal for how the coach should open the conversation
        # (long break vs. active streak).
        days = self.days_since_last_ascent
        if days is None:
            return []
        when = {0: "aujourd'hui", 1: "hier"}.get(days, f"il y a {days} jours")
        return [f"- **Dernière séance** : {when}"]

    @staticmethod
    def _grade_lines(title: str, by_grade: dict[str, int]) -> list[str]:
        if not by_grade:
            return []
        return [f"- **{title}** : " + ", ".join(f"{g}: {c}" for g, c in sorted(by_grade.items()))]

    @staticmethod
    def _route_type_lines(title: str, stats: list[RouteTypeStat]) -> list[str]:
        if not stats:
            return []
        return [f"- **{title}** :", *(f"  - {s}" for s in stats[:3])]

    def _unsent_lines(self) -> list[str]:
        """Individual unsent boulders with links (candidates for recommendations)."""
        if not self.unsent_boulders:
            return []
        lines = ["- **Voies ouvertes non envoyées (détail)** :"]
        for b in self.unsent_boulders[:25]:
            types = f" [{', '.join(b['route_types'])}]" if b['route_types'] else ""
            rarity = f"réussie par {b['sents_count']} grimpeur(s) en salle" if b['sents_count'] else "aucun envoi salle enregistré"
            lines.append(f"  - {b['grade']}{types} — {b['url']} ({rarity})")
        return lines

    def _recent_lines(self, max_recent: int) -> list[str]:
        """Recent ascents, each with at most 2 community comments."""
        if not self.recent_ascents:
            return []
        lines = ["- **Derniers envois** :"]
        for a in self.recent_ascents[:max_recent]:
            lines.append(f"  - {a}")
            lines += [f'    > commentaire communauté : "{comment}"' for comment in a.comments[:2]]
        return lines


# ---------------------------------------------------------------------------
# StatsBuilder
# ---------------------------------------------------------------------------

class StatsBuilder:
    """
    Queries the SQLite database and builds a ClimbingStats object.
    Read-only — never writes to the DB.
    """

    def __init__(self, db_path: str | Path = "climbing.db"):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found: {self.db_path}")
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row

    def build(
        self,
        user_id: str,
        gyms: Optional[list[str]] = None,
        recent_n: int = 10,
        min_level: Optional[tuple[int, int]] = None,
    ) -> ClimbingStats:
        """
        Build a full ClimbingStats for user_id.
        If gyms is None, includes all gyms found in the DB.
        """
        if not gyms:
            gyms = self.all_gyms()

        sent_ids = self._sent_ids(user_id)
        flashed_ids = self._flashed_ids(user_id)
        recent = self._recent_ascents(user_id, recent_n)
        for ascent in recent:
            self._enrich(ascent)

        stats = ClimbingStats(
            user_id=user_id,
            gyms=gyms,
            total_sends=len(sent_ids),
            total_flashes=len(flashed_ids),
            sends_by_grade=self._grade_distribution(sent_ids),
            flashes_by_grade=self._grade_distribution(flashed_ids),
            route_type_stats=self._route_type_stats(sent_ids, gyms),
            recent_ascents=recent,
            # Ordered newest first, so index 0 is the latest whatever recent_n is.
            last_ascent_at=recent[0].detected_at if recent else None,
            unsent_boulders=self._unsent_boulders(sent_ids, gyms, min_level=min_level),
            current_level=self._current_level_arkose(user_id, "send"),
            current_flash_level=self._current_level_arkose(user_id, "flash"),
            last_sync={gym: self._last_sync(gym) for gym in gyms},
        )
        log.debug("Stats built: %d sends, %d flashes for user %s",
                  stats.total_sends, stats.total_flashes, user_id)
        return stats

    def _enrich(self, ascent: RecentAscent) -> None:
        """Add the gym-wide counts and community comments to an ascent."""
        row = self._boulder_meta(ascent.boulder_id)
        if row:
            ascent.sents_count = row["sents_count"] or 0
            ascent.flashes_count = row["flashes_count"] or 0
            ascent.holds_color = row["holds_color"]
        ascent.comments = self._boulder_comments(ascent.boulder_id)

    def query(self, sql: str, params: Sequence = ()) -> list[sqlite3.Row]:
        """Run a read query on the shared connection (used by the agent tools)."""
        return self._conn.execute(sql, params).fetchall()

    def all_gyms(self) -> list[str]:
        """Gym slugs present in the DB, sorted."""
        return [r["gym"] for r in self.query("SELECT DISTINCT gym FROM boulders ORDER BY gym")]

    # ------------------------------------------------------------------
    # Private query helpers
    # ------------------------------------------------------------------

    def _sent_ids(self, user_id: str) -> set[str]:
        rows = self._conn.execute(
            "SELECT boulder_id FROM ascents WHERE user_id=? AND ascent_type='send'",
            (user_id,),
        ).fetchall()
        return {r["boulder_id"] for r in rows}

    def _flashed_ids(self, user_id: str) -> set[str]:
        rows = self._conn.execute(
            "SELECT boulder_id FROM ascents WHERE user_id=? AND ascent_type='flash'",
            (user_id,),
        ).fetchall()
        return {r["boulder_id"] for r in rows}

    def _grade_distribution(self, boulder_ids: set[str]) -> dict[str, int]:
        if not boulder_ids:
            return {}
        placeholders = ",".join("?" * len(boulder_ids))
        rows = self._conn.execute(
            f"SELECT holds_color, grade, COUNT(*) as c FROM boulders "
            f"WHERE boulder_id IN ({placeholders}) AND grade IS NOT NULL AND holds_color IS NOT NULL "
            f"GROUP BY holds_color, grade ORDER BY holds_color, grade",
            list(boulder_ids),
        ).fetchall()
        return {
            decode_grade(r["holds_color"], r["grade"]): r["c"]
            for r in rows
        }

    def _route_type_stats(
        self, sent_ids: set[str], gyms: list[str]
    ) -> list[RouteTypeStat]:
        """
        For each leaf route type, count how many boulders exist (total)
        and how many the user has sent.
        """
        gym_placeholders = ",".join("?" * len(gyms))
        all_boulders = self._conn.execute(
            f"SELECT boulder_id, route_types FROM boulders "
            f"WHERE gym IN ({gym_placeholders})",
            gyms,
        ).fetchall()

        # Accumulate counts
        total_by_type: dict[int, int] = {}
        sent_by_type:  dict[int, int] = {}

        for row in all_boulders:
            try:
                type_ids: list[int] = json.loads(row["route_types"] or "[]")
            except (json.JSONDecodeError, TypeError):
                continue

            # Only leaf types
            leaf_ids = [t for t in type_ids if t in ROUTE_TYPE_LEAF_IDS]
            for tid in leaf_ids:
                total_by_type[tid] = total_by_type.get(tid, 0) + 1
                if row["boulder_id"] in sent_ids:
                    sent_by_type[tid] = sent_by_type.get(tid, 0) + 1

        result = []
        for tid, total in total_by_type.items():
            rt = ROUTE_TYPES_BY_ID.get(tid)
            label = rt.label_fr if rt else f"Type {tid}"
            result.append(RouteTypeStat(
                type_id=tid,
                label_fr=label,
                sent=sent_by_type.get(tid, 0),
                total=total,
            ))

        return result

    def _recent_ascents(self, user_id: str, n: int) -> list[RecentAscent]:
        rows = self._conn.execute(
            """SELECT a.boulder_id, a.ascent_type, a.detected_at,
                      b.grade, b.route_types, b.gym
               FROM ascents a
               JOIN boulders b ON a.boulder_id = b.boulder_id
               WHERE a.user_id = ?
               ORDER BY a.detected_at DESC
               LIMIT ?""",
            (user_id, n),
        ).fetchall()

        ascents = []
        for r in rows:
            try:
                type_ids: list[int] = json.loads(r["route_types"] or "[]")
            except (json.JSONDecodeError, TypeError):
                type_ids = []

            labels = [
                ROUTE_TYPES_BY_ID[t].label_fr
                for t in type_ids
                if t in ROUTE_TYPES_BY_ID and not ROUTE_TYPES_BY_ID[t].is_category
            ]
            ascents.append(RecentAscent(
                boulder_id=r["boulder_id"],
                grade=r["grade"],
                ascent_type=r["ascent_type"],
                detected_at=r["detected_at"],
                route_type_labels=labels,
                gym=r["gym"],
            ))
        return ascents

    def _boulder_meta(self, boulder_id: str) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT sents_count, flashes_count, holds_color FROM boulders WHERE boulder_id=?",
            (boulder_id,),
        ).fetchone()

    def _boulder_comments(self, boulder_id: str, max_comments: int = 5) -> list[str]:
        """Return meaningful text comments for a boulder, newest first."""
        tables = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='comments'"
        ).fetchone()
        if not tables:
            return []
        rows = self._conn.execute(
            """SELECT text FROM comments
               WHERE boulder_id=? AND text != '' AND text IS NOT NULL
               ORDER BY date DESC LIMIT ?""",
            (boulder_id, max_comments),
        ).fetchall()
        return [r["text"] for r in rows]

    def _unsent_boulders(
        self, sent_ids: set[str], gyms: list[str],
        min_level: Optional[tuple[int, int]] = None,
        limit: int = 25
    ) -> list[dict]:
        gym_placeholders = ",".join("?" * len(gyms))
        rows = self._conn.execute(
            f"""SELECT b.boulder_id, b.gym, b.holds_color, b.grade,
                       b.route_types, b.sents_count, b.flashes_count
               FROM boulders b
               WHERE b.gym IN ({gym_placeholders})
                 AND (closed_at IS NULL OR closed_at > ?)
                 AND b.grade IS NOT NULL AND b.holds_color IS NOT NULL
               ORDER BY b.sents_count DESC""",
            (*gyms, _now_iso()),
        ).fetchall()

        result = []
        for r in rows:
            if r["boulder_id"] in sent_ids:
                continue
            if min_level:
                color, grade = r["holds_color"], int(r["grade"])
                if (color, grade) < min_level:
                    continue

            try:
                type_ids: list[int] = json.loads(r["route_types"] or "[]")
            except (json.JSONDecodeError, TypeError):
                type_ids = []
            labels = [
                ROUTE_TYPES_BY_ID[t].label_fr
                for t in type_ids
                if t in ROUTE_TYPES_BY_ID and not ROUTE_TYPES_BY_ID[t].is_category
            ]

            result.append({
                "boulder_id":    r["boulder_id"],
                "grade":         decode_grade(r["holds_color"], r["grade"]),
                "url":           sboulder_url(r["gym"], r["boulder_id"]),
                "route_types":   labels,
                "sents_count":   r["sents_count"] or 0,
                "flashes_count": r["flashes_count"] or 0,
            })
            if len(result) >= limit:
                break
        return result

    def _current_level_arkose(
        self, user_id: str, ascent_type: str, top_n: int = 5, months: int = 12
    ) -> Optional[str]:
        """
        Among the top_n hardest boulders of ascent_type ('send' or 'flash')
        completed in the last `months` months, return the easiest one (decoded).
        """
        cutoff = (datetime.now(timezone.utc) - timedelta(days=30 * months)).isoformat()
        rows = self._conn.execute(
            """SELECT b.holds_color, b.grade
               FROM ascents a
               JOIN boulders b ON a.boulder_id = b.boulder_id
               WHERE a.user_id = ? AND a.ascent_type = ? AND a.detected_at >= ?
                 AND b.grade IS NOT NULL AND b.holds_color IS NOT NULL""",
            (user_id, ascent_type, cutoff),
        ).fetchall()

        if not rows:
            return None

        graded = sorted(
            [(r["holds_color"], int(r["grade"])) for r in rows],
            reverse=True,
        )
        top = graded[:top_n]
        easiest_color, easiest_grade = top[-1]
        return decode_grade(easiest_color, str(easiest_grade))
    
    def _last_sync(self, gym: str) -> Optional[str]:
        row = self._conn.execute(
            "SELECT synced_at FROM sync_log WHERE gym=? ORDER BY id DESC LIMIT 1",
            (gym,),
        ).fetchone()
        return row["synced_at"] if row else None

    def close(self):
        self._conn.close()


