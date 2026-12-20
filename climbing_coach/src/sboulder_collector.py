"""
SBoulderCollector
-----------------
Connects to sboulder.com via WebSocket (DDP/SockJS), fetches all boulders
for a given gym, and persists them to a local SQLite database.

Features:
  - Full boulder fetch with pagination guard (configurable limit)
  - Snapshot-aware: each sync run is timestamped; boulders are never
    deleted, only marked closed when `closedAt` is set
  - Detects NEW boulders (not seen in previous sync) and NEWLY COMPLETED
    ones (your userId appeared in sentsList / flashesList since last sync)
  - Exposes a clean summary after each sync

The parts it builds on live next door: grades.py (labels), models.py
(typed records) and boulder_db.py (SQLite store).

Dependencies:
    pip install websocket-client
"""

import json
import random
import string
import threading
import time
import logging
from pathlib import Path
from typing import Optional

import websocket  # websocket-client

from ._utils import _now_iso
from .boulder_db import BoulderDB
from .climber_profile import ClimberProfile
# Re-exported: the notebooks import these names from this module.
from .grades import (  # noqa: F401
    ROUTE_TYPE_LEAF_IDS,
    ROUTE_TYPES_FR,
    decode_grade,
    decode_route_types,
    encode_grade_level,
    sboulder_url,
)
from .models import Boulder, BoulderComment, SyncError, SyncResult

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
# We do NOT call basicConfig here — that's the entry point's job.
# Instead we add a NullHandler so log calls are silently dropped if the
# caller hasn't configured logging (standard library best practice).
log = logging.getLogger("sboulder")
log.addHandler(logging.NullHandler())


def setup_logging(level: int = logging.INFO) -> None:
    """
    Call this once from your server startup or notebook to activate logs
    for all arkose modules (sboulder, climbing_coach, sboulder.profile).

    Works correctly whether uvicorn/Jupyter has already configured the
    root logger or not — attaches directly to each module logger so it
    never fights with the host framework.

    Example
    -------
    from sboulder_collector import setup_logging
    setup_logging()               # INFO by default
    setup_logging(logging.DEBUG)  # verbose, shows per-boulder inserts
    """
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    handler = logging.StreamHandler()
    handler.setFormatter(fmt)

    # Apply to every arkose logger explicitly — this works even when
    # uvicorn or Jupyter already owns the root logger.
    for name in ("sboulder", "sboulder.profile", "climbing_coach"):
        logger = logging.getLogger(name)
        # Remove the NullHandler that was added at import time
        logger.handlers = [h for h in logger.handlers
                           if not isinstance(h, logging.NullHandler)]
        if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
            logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False   # don't double-print via the root logger

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SOCKJS_INFO_URL = "https://www.sboulder.com/sockjs/info"
WS_URL_TEMPLATE = "wss://www.sboulder.com/sockjs/{server}/{session}/websocket"
ORIGIN_HEADER = "https://www.sboulder.com"

# Below this share of the boulders expected, a batch is considered incomplete.
MIN_EXPECTED_RATIO = 0.5


def _random_id(length: int = 17) -> str:
    return "".join(random.choices(string.ascii_letters + string.digits, k=length))


# ---------------------------------------------------------------------------
# Main collector class
# ---------------------------------------------------------------------------

class SBoulderCollector:
    """
    Fetches boulder data from sboulder.com and persists it to SQLite.

    Usage
    -----
    collector = SBoulderCollector(
        user_id="qQFsxQKYvqRqYJNKa",  # your Meteor user ID
        db_path="climbing.db",
    )
    result = collector.sync(gym="arkose/montmartre", limit=500)
    print(result.summary(collector.user_id))
    """

    # Give up after this many seconds without any progress from the server
    READY_TIMEOUT = 30

    def __init__(
        self,
        user_id: Optional[str] = None,
        db_path: str | Path = "climbing.db",
    ):
        self.user_id = user_id
        self.db = BoulderDB(db_path)

        self._reset_run()

    def _reset_run(self) -> None:
        """Internal state, reset on each sync() call."""
        self._raw_boulders: dict[str, dict] = {}
        self._raw_comments: dict[str, dict] = {}
        self._sub_id = _random_id()
        self._comment_sub_ids: set[str] = set()
        self._ready_subs: set[str] = set()
        self._boulders_ready = False    # the full boulder list was received
        self._ready = False             # nothing left to wait for
        self._last_progress = time.time()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def sync(self, gym: str, limit: int = 500) -> SyncResult:
        """
        Connect to sboulder.com, pull up to `limit` boulders for `gym`,
        persist to DB, and return a SyncResult describing what changed.
        Raises SyncError if nothing was received.
        """
        log.info("=" * 60)
        log.info("Starting sync | gym=%s | limit=%d", gym, limit)
        log.info("=" * 60)

        self._reset_run()
        self._collect(gym, limit)

        boulders = [
            Boulder.from_ddp(doc_id, fields)
            for doc_id, fields in self._raw_boulders.items()
        ]
        comments = [
            BoulderComment.from_ddp(cid, fields)
            for cid, fields in self._raw_comments.items()
        ]
        log.info("Fetched %d boulders, %d comments from WebSocket",
                 len(boulders), len(comments))
        if not boulders:
            raise SyncError(f"{gym} : aucun bloc reçu (sboulder injoignable ?)")

        return self._persist(gym, boulders, comments, feed_complete=self._boulders_ready)

    def _collect(self, gym: str, limit: int) -> None:
        """Fill the raw boulders/comments; returns when everything arrived,
        the connection ended, or the server went silent."""
        ws_url = self._build_ws_url()
        log.info("WebSocket URL: %s", ws_url)
        ws = websocket.WebSocketApp(
            ws_url,
            on_open=lambda ws: self._on_open(ws, gym, limit),
            on_message=self._on_message,
            on_error=self._on_error,
            on_close=self._on_close,
            header={"Origin": ORIGIN_HEADER},
        )
        thread = threading.Thread(target=ws.run_forever, daemon=True)
        thread.start()
        while (thread.is_alive() and not self._ready
               and time.time() - self._last_progress < self.READY_TIMEOUT):
            time.sleep(0.2)
        ws.close()
        thread.join(timeout=5)

        if self._ready:
            log.info("Data collection complete")
        else:
            log.warning("Collection stopped early — partial data (%d boulders, %d comments)",
                        len(self._raw_boulders), len(self._raw_comments))

    def sync_multiple(self, gyms: list[str], limit: int = 500) -> list[SyncResult]:
        """Convenience wrapper: sync several gyms in sequence."""
        return [self.sync(gym, limit) for gym in gyms]

    def sync_from_profile(self, profile: "ClimberProfile", limit: int = 500) -> list[SyncResult]:
        """
        Sync all gyms listed in the climber's profile.

        The profile is the source of truth for sboulder_user_id — always
        adopt it here (even if a user_id was already passed to __init__),
        so a stale/missing id set at construction time can never silently
        skip ascent detection while boulders keep syncing normally.

        Every gym is attempted; raises SyncError at the end if any of them
        failed or came back partial.
        """
        self.user_id = profile.sboulder_user_id or None
        if not self.user_id:
            log.warning("Profile has no sboulder_user_id — ascents will not be tracked")
        if not profile.gyms:
            raise SyncError("aucune salle dans le profil, rien à synchroniser")
        results: list[SyncResult] = []
        problems: list[str] = []
        for gym in profile.gyms:
            try:
                result = self.sync(gym, limit)
            except SyncError as e:
                log.warning("Sync failed: %s", e)
                problems.append(str(e))
                continue
            results.append(result)
            if not result.complete:
                problems.append(f"{gym} : données partielles ({result.total_fetched} blocs reçus)")
        if problems:
            raise SyncError(" ; ".join(problems))
        return results

    def close(self):
        self.db.close()

    # ------------------------------------------------------------------
    # WebSocket callbacks
    # ------------------------------------------------------------------

    def _build_ws_url(self) -> str:
        server = str(random.randint(0, 999))
        session = _random_id(8)
        return WS_URL_TEMPLATE.format(server=server, session=session)

    def _on_open(self, ws, gym: str, limit: int):
        log.info("WebSocket connected → %s", ws.url)
        log.info("Sending DDP handshake...")
        # 1. DDP connect handshake
        ws.send(json.dumps([json.dumps({
            "msg": "connect",
            "version": "1",
            "support": ["1", "pre2", "pre1"],
        })]))
        time.sleep(0.8)

        log.info("Subscribing to boulders (gym=%s, limit=%d)", gym, limit)
        # 2. Subscribe to boulders list
        ws.send(json.dumps([json.dumps({
            "msg": "sub",
            "id": self._sub_id,
            "name": "_boulders.list",
            "params": [
                {"gym": gym, "isClosed": None},
                {
                    "isClosed": 1,
                    "createdAt": -1,
                    "boulderNum": -1,
                    "label": -1,
                    "holdsColor": -1,
                },
                limit,
                None,
            ],
        })]))

    def _on_message(self, ws, message: str):
        # SockJS heartbeat
        if message in ("o", "h"):
            return

        if not message.startswith("a["):
            return

        try:
            frames = json.loads(message[1:])  # strip the leading 'a'
        except json.JSONDecodeError:
            log.warning("Could not parse SockJS frame: %s", message[:120])
            return

        for frame in frames:
            try:
                data = json.loads(frame)
            except json.JSONDecodeError:
                continue
            self._handle_ddp(ws, data)

    def _handle_ddp(self, ws, data: dict) -> None:
        msg_type = data.get("msg")
        collection = data.get("collection")

        if msg_type == "added" and collection == "boulders":
            self._raw_boulders[data["id"]] = data.get("fields", {})
            n = len(self._raw_boulders)
            if n % 50 == 0:
                log.info("  ... %d boulders received so far", n)
        elif msg_type == "changed" and collection == "boulders":
            self._raw_boulders.setdefault(data["id"], {}).update(data.get("fields", {}))
        elif msg_type == "added" and collection == "comments":
            self._raw_comments.setdefault(data["id"], data.get("fields", {}))
            n = len(self._raw_comments)
            if n % 100 == 0:
                log.info("  ... %d comments received so far", n)
        elif msg_type == "ready":
            self._on_subs_done(ws, data.get("subs", []))
        elif msg_type == "nosub":
            log.warning("Subscription refused: %s", data)
            if data.get("id") == self._sub_id:
                self._ready = True  # no boulder list will come
            else:
                self._on_subs_done(ws, [data.get("id")])
        elif msg_type == "error":
            log.error("DDP error: %s", data)
            return
        else:
            return  # handshake, pings: not progress
        self._last_progress = time.time()

    def _on_subs_done(self, ws, subs: list[str]) -> None:
        """The server confirms subscriptions one by one, so accumulate them."""
        self._ready_subs.update(subs)
        if self._sub_id in self._ready_subs and not self._boulders_ready:
            self._boulders_ready = True
            log.info("Boulder subscription ready — %d boulders received",
                     len(self._raw_boulders))
            self._fetch_comments(ws, list(self._raw_boulders))
        if self._boulders_ready and self._comment_sub_ids <= self._ready_subs:
            log.info("All subscriptions ready — %d comments received", len(self._raw_comments))
            self._ready = True

    def _fetch_comments(self, ws, boulder_ids: list[str], delay: float = 0.15):
        """Subscribe to comments for each boulder individually."""
        log.info("Sending %d comment subscriptions (delay=%.2fs each)...",
                 len(boulder_ids), delay)
        for i, bid in enumerate(boulder_ids, 1):
            sub_id = _random_id()
            self._comment_sub_ids.add(sub_id)
            ws.send(json.dumps([json.dumps({
                "msg": "sub",
                "id": sub_id,
                "name": "_boulders.comments",
                "params": [bid],
            })]))
            self._last_progress = time.time()
            if i % 50 == 0:
                log.info("  ... %d/%d comment subs sent", i, len(boulder_ids))
            time.sleep(delay)
        log.info("All comment subscriptions sent — waiting for ready signal")

    def _on_error(self, ws, error):
        log.error("WebSocket error: %s", error)

    def _on_close(self, ws, close_status_code, close_msg):
        log.info("WebSocket closed (status=%s, msg=%s)", close_status_code, close_msg)

    # ------------------------------------------------------------------
    # Persistence + diff logic
    # ------------------------------------------------------------------

    def _persist(
        self,
        gym: str,
        boulders: list[Boulder],
        comments: list["BoulderComment"],
        feed_complete: bool = True,
    ) -> SyncResult:
        now = _now_iso()
        result = SyncResult(
            gym=gym,
            synced_at=now,
            total_fetched=len(boulders),
            complete=feed_complete
            and len(boulders) >= self.db.last_fetched(gym) * MIN_EXPECTED_RATIO,
        )
        # Existing closed_at values, to detect newly-closed routes
        existing_closed: dict[str, Optional[str]] = {
            row["boulder_id"]: row["closed_at"]
            for row in self.db.get_boulders_for_gym(gym)
        }

        log.info("Persisting %d boulders to database...", len(boulders))
        for b in boulders:
            self._save_boulder(b, existing_closed.get(b.boulder_id), now, result)
            self._record_ascent(b, now, result)
        if feed_complete:
            self._close_missing(boulders, existing_closed, now)
        new_comments = sum(1 for c in comments if self.db.upsert_comment(c, now))
        log.info("Comments persisted: %d new, %d duplicates skipped",
                 new_comments, len(comments) - new_comments)

        # A feed that was cut doesn't count as a sync: "last sync" must not move.
        if feed_complete:
            self.db.log_sync(gym=gym, synced_at=now, fetched=len(boulders))

        log.info(result.summary(self.user_id))
        return result

    def _save_boulder(self, b: Boulder, prev_closed: Optional[str], now: str,
                      result: SyncResult) -> None:
        if self.db.upsert_boulder(b, now):
            log.debug("  [NEW]    %s grade=%s", b.boulder_id, b.grade)
            result.new_boulders.append(b)
        elif b.is_currently_closed and not prev_closed:
            log.debug("  [CLOSED] %s grade=%s closedAt=%s",
                      b.boulder_id, b.grade, b.closed_at[:10])
            result.newly_closed.append(b)

    def _record_ascent(self, b: Boulder, now: str, result: SyncResult) -> None:
        """Track personal ascents if a user_id is configured."""
        if not self.user_id:
            return
        if b.is_flashed_by(self.user_id):
            if self.db.record_ascent(b.boulder_id, self.user_id, "flash", now):
                log.info("  [FLASH]  %s grade=%s (newly detected)", b.boulder_id, b.grade)
                result.newly_flashed.append(b)
        elif b.is_sent_by(self.user_id):
            if self.db.record_ascent(b.boulder_id, self.user_id, "send", now):
                log.info("  [SEND]   %s grade=%s (newly detected)", b.boulder_id, b.grade)
                result.newly_sent.append(b)

    def _close_missing(self, boulders: list[Boulder],
                       existing_closed: dict[str, Optional[str]], now: str) -> None:
        """Close boulders that were open in the DB but absent from this batch,
        unless the batch looks too small to be trusted."""
        if len(boulders) < len(existing_closed) * MIN_EXPECTED_RATIO:
            log.warning(
                "Sync fetched only %d boulders vs %d known — skipping closure "
                "logic (likely partial/incomplete sync)",
                len(boulders), len(existing_closed)
            )
            return
        fetched_ids = {b.boulder_id for b in boulders}
        missing_ids = [
            bid for bid, closed_at in existing_closed.items()
            if closed_at is None and bid not in fetched_ids
        ]
        if missing_ids:
            closed_count = self.db.close_boulders(missing_ids, now)
            log.info("Closed %d boulder(s) no longer present in gym feed: %s",
                     closed_count, missing_ids)


# ---------------------------------------------------------------------------
# Quick CLI entrypoint  (python sboulder_collector.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Sync Arkose/SBoulder data to SQLite")
    parser.add_argument("--gym", default="arkose/montmartre", help="Gym slug")
    parser.add_argument("--user-id", default=None, help="Your SBoulder user ID")
    parser.add_argument("--db", default="climbing.db", help="SQLite file path")
    parser.add_argument("--limit", type=int, default=500, help="Max boulders to fetch")
    parser.add_argument("--profile", default="climber_profile.json", help="Profile JSON path")
    args = parser.parse_args()

    profile = ClimberProfile.load_or_create(args.profile)
    user_id = args.user_id or profile.sboulder_user_id or None

    collector = SBoulderCollector(user_id=user_id, db_path=args.db)
    try:
        result = collector.sync(gym=args.gym, limit=args.limit)
        print(result.summary(user_id))
        if profile.name:
            print(f"\n--- LLM context preview for {profile.name} ---")
            print(profile.to_llm_context())
    except SyncError as e:
        raise SystemExit(f"Sync failed: {e}")
    finally:
        collector.close()
