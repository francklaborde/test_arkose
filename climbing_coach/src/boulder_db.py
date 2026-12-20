"""
boulder_db.py
-------------
BoulderDB — the SQLite store the sync writes to (schema + upserts).
Read-side statistics live in climbing_stats.py.
"""

import json
import logging
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

from .models import Boulder, BoulderComment

log = logging.getLogger("sboulder")
log.addHandler(logging.NullHandler())


class BoulderDB:
    """
    SQLite-backed store for boulders and sync history.

    Schema
    ------
    boulders          — one row per boulder (upserted on each sync)
    ascents           — one row per (boulder_id, user_id) for sends/flashes
    sync_log          — one row per sync run (gym + timestamp)
    """

    def __init__(self, db_path: str | Path = "climbing.db"):
        self.db_path = Path(db_path)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_schema()
        log.info("Database ready at %s", self.db_path.resolve())

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def _create_schema(self):
        log.info("Initializing database schema...")
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS boulders (
                boulder_id      TEXT PRIMARY KEY,
                gym             TEXT NOT NULL,
                grade           TEXT,
                label           INTEGER,
                boulder_num     INTEGER,
                zone            INTEGER,
                holds_color     INTEGER,
                route_setter    TEXT,        -- JSON list
                route_types     TEXT,        -- JSON list of ints
                created_at      TEXT,
                closed_at       TEXT,
                sents_count     INTEGER DEFAULT 0,
                flashes_count   INTEGER DEFAULT 0,
                first_seen_at   TEXT NOT NULL,
                last_updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ascents (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                boulder_id      TEXT NOT NULL,
                user_id         TEXT NOT NULL,
                ascent_type     TEXT NOT NULL CHECK(ascent_type IN ('send','flash')),
                detected_at     TEXT NOT NULL,
                UNIQUE(boulder_id, user_id, ascent_type)
            );

            CREATE TABLE IF NOT EXISTS sync_log (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                gym         TEXT NOT NULL,
                synced_at   TEXT NOT NULL,
                fetched     INTEGER DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS comments (
                comment_id      TEXT PRIMARY KEY,
                boulder_id      TEXT NOT NULL,
                user_id         TEXT NOT NULL,
                user_name       TEXT,
                user_level      INTEGER,        -- commenter's grade label at the gym
                text            TEXT,
                has_video       INTEGER DEFAULT 0,
                date            TEXT,
                first_seen_at   TEXT NOT NULL,
                FOREIGN KEY(boulder_id) REFERENCES boulders(boulder_id)
            );

            CREATE INDEX IF NOT EXISTS idx_boulders_gym ON boulders(gym);
            CREATE INDEX IF NOT EXISTS idx_ascents_user ON ascents(user_id);
            CREATE INDEX IF NOT EXISTS idx_comments_boulder ON comments(boulder_id);
        """)
        self._conn.commit()
        log.info("Schema ready (tables: boulders, ascents, comments, sync_log)")

    # ------------------------------------------------------------------
    # Context manager for transactions
    # ------------------------------------------------------------------

    @contextmanager
    def _tx(self):
        cur = self._conn.cursor()
        try:
            yield cur
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    # ------------------------------------------------------------------
    # Public write methods
    # ------------------------------------------------------------------

    def upsert_boulder(self, b: Boulder, now: str) -> bool:
        """
        Insert or update a boulder. Returns True if this is a *new* boulder
        (not seen before).
        """
        existing = self._conn.execute(
            "SELECT boulder_id FROM boulders WHERE boulder_id = ?", (b.boulder_id,)
        ).fetchone()

        is_new = existing is None

        with self._tx() as cur:
            if is_new:
                cur.execute("""
                    INSERT INTO boulders (
                        boulder_id, gym, grade, label, boulder_num, zone,
                        holds_color, route_setter, route_types,
                        created_at, closed_at, sents_count, flashes_count,
                        first_seen_at, last_updated_at
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, (
                    b.boulder_id, b.gym, b.grade, b.label, b.boulder_num,
                    b.zone, b.holds_color,
                    json.dumps(b.route_setter),
                    json.dumps(b.route_types),
                    b.created_at, b.closed_at,
                    b.sents_count, b.flashes_count,
                    now, now,
                ))
            else:
                cur.execute("""
                    UPDATE boulders SET
                        grade=?, label=?, boulder_num=?, zone=?,
                        holds_color=?, route_setter=?, route_types=?,
                        created_at=?, closed_at=?,
                        sents_count=?, flashes_count=?,
                        last_updated_at=?
                    WHERE boulder_id=?
                """, (
                    b.grade, b.label, b.boulder_num, b.zone,
                    b.holds_color,
                    json.dumps(b.route_setter),
                    json.dumps(b.route_types),
                    b.created_at, b.closed_at,
                    b.sents_count, b.flashes_count,
                    now, b.boulder_id,
                ))

        return is_new

    def close_boulders(self, boulder_ids: list[str], now: str) -> int:
        """Mark specific boulders as closed (only those still open)."""
        if not boulder_ids:
            return 0
        placeholders = ",".join("?" for _ in boulder_ids)
        with self._tx() as cur:
            cur.execute(f"""
                UPDATE boulders
                SET closed_at = ?, last_updated_at = ?
                WHERE boulder_id IN ({placeholders})
                AND closed_at IS NULL
            """, (now, now, *boulder_ids))
            return cur.rowcount

    def record_ascent(self, boulder_id: str, user_id: str,
                      ascent_type: str, now: str) -> bool:
        """
        Insert a send/flash record. Returns True if this is newly detected
        (not already in the DB). Silently ignores duplicates.
        """
        try:
            with self._tx() as cur:
                cur.execute("""
                    INSERT INTO ascents (boulder_id, user_id, ascent_type, detected_at)
                    VALUES (?,?,?,?)
                """, (boulder_id, user_id, ascent_type, now))
            return True
        except sqlite3.IntegrityError:
            return False  # already recorded

    def upsert_comment(self, c: "BoulderComment", now: str) -> bool:
        """Insert a comment if not already stored. Returns True if new."""
        existing = self._conn.execute(
            "SELECT comment_id FROM comments WHERE comment_id=?", (c.comment_id,)
        ).fetchone()
        if existing:
            return False
        with self._tx() as cur:
            cur.execute("""
                INSERT INTO comments
                    (comment_id, boulder_id, user_id, user_name, user_level,
                     text, has_video, date, first_seen_at)
                VALUES (?,?,?,?,?,?,?,?,?)
            """, (
                c.comment_id, c.boulder_id, c.user_id, c.user_name,
                c.user_level, c.text, int(c.has_video), c.date, now,
            ))
        return True

    def get_comments_for_boulder(self, boulder_id: str) -> list[sqlite3.Row]:
        return self._conn.execute(
            """SELECT * FROM comments WHERE boulder_id=?
               ORDER BY date DESC""",
            (boulder_id,),
        ).fetchall()

    def get_comments_for_gym(self, gym: str, meaningful_only: bool = True) -> list[sqlite3.Row]:
        """Return all comments for boulders belonging to a gym."""
        query = """
            SELECT c.* FROM comments c
            JOIN boulders b ON c.boulder_id = b.boulder_id
            WHERE b.gym = ?
        """
        if meaningful_only:
            query += " AND c.text != '' AND c.text IS NOT NULL"
        query += " ORDER BY c.date DESC"
        return self._conn.execute(query, (gym,)).fetchall()

    def log_sync(self, gym: str, synced_at: str, fetched: int):
        with self._tx() as cur:
            cur.execute(
                "INSERT INTO sync_log (gym, synced_at, fetched) VALUES (?,?,?)",
                (gym, synced_at, fetched),
            )

    # ------------------------------------------------------------------
    # Public read helpers
    # ------------------------------------------------------------------

    def get_boulders_for_gym(self, gym: str) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM boulders WHERE gym=? ORDER BY created_at DESC", (gym,)
        ).fetchall()

    def get_ascents_for_user(self, user_id: str) -> list[sqlite3.Row]:
        return self._conn.execute(
            """SELECT a.*, b.grade, b.gym, b.route_types
               FROM ascents a JOIN boulders b ON a.boulder_id=b.boulder_id
               WHERE a.user_id=?
               ORDER BY a.detected_at DESC""",
            (user_id,),
        ).fetchall()

    def last_sync(self, gym: str) -> Optional[str]:
        row = self._conn.execute(
            "SELECT synced_at FROM sync_log WHERE gym=? ORDER BY id DESC LIMIT 1",
            (gym,),
        ).fetchone()
        return row["synced_at"] if row else None

    def last_fetched(self, gym: str) -> int:
        """Number of boulders the previous sync of this gym received."""
        row = self._conn.execute(
            "SELECT fetched FROM sync_log WHERE gym=? ORDER BY id DESC LIMIT 1",
            (gym,),
        ).fetchone()
        return (row["fetched"] or 0) if row else 0

    def close(self):
        self._conn.close()
