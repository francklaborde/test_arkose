"""
Tests for the sboulder sync: what counts as complete, partial or failed.

FakeSboulder replaces the WebSocket and answers like the real server does:
one "ready" message per subscription, boulders first, then their comments.
"""
import json
import sqlite3
import threading
import time
from types import SimpleNamespace

import pytest

from climbing_coach.src import sboulder_collector
from climbing_coach.src.climber_profile import ClimberProfile
from climbing_coach.src.coach import ClimbingCoach
from climbing_coach.src.models import Boulder, SyncError
from climbing_coach.src.sboulder_collector import SBoulderCollector

USER = "u1"
NATION, MASSY = "arkose/nation", "arkose/massy"


def boulder_fields(gym, **extra):
    return {"gym": gym, "grade": "3", "holdsColor": 6, **extra}


class FakeSboulder:
    """gyms: {slug: {boulder_id: fields}}. A gym in `cut` loses its connection
    before the list is confirmed; one in `refused` gets a "nosub"."""

    def __init__(self, gyms, cut=(), refused=()):
        self.gyms, self.cut, self.refused = gyms, cut, refused

    def __call__(self, url, on_open, on_message, **_kwargs):
        sent = []
        app = SimpleNamespace(url=url, close=lambda: None)
        app.send = lambda raw: sent.append(json.loads(json.loads(raw)[0]))

        def emit(**msg):
            on_message(app, "a" + json.dumps([json.dumps(msg)]))

        def run_forever():
            on_message(app, "o")
            on_open(app)
            sub = next(m for m in sent if m.get("name") == "_boulders.list")
            gym = sub["params"][0]["gym"]
            if gym in self.refused:
                emit(msg="nosub", id=sub["id"])
                return
            for boulder_id, fields in self.gyms.get(gym, {}).items():
                emit(msg="added", collection="boulders", id=boulder_id, fields=fields)
            if gym in self.cut or gym not in self.gyms:
                return
            emit(msg="ready", subs=[sub["id"]])
            for m in [m for m in sent if m.get("name") == "_boulders.comments"]:
                boulder_id = m["params"][0]
                emit(msg="added", collection="comments", id=f"c-{boulder_id}",
                     fields={"boulderId": boulder_id, "userId": "x", "text": " top "})
                emit(msg="ready", subs=[m["id"]])

        app.run_forever = run_forever
        return app


@pytest.fixture
def serve(monkeypatch):
    real_sleep = time.sleep
    monkeypatch.setattr(sboulder_collector.time, "sleep", lambda _s: real_sleep(0.001))
    return lambda *args, **kwargs: monkeypatch.setattr(
        sboulder_collector.websocket, "WebSocketApp", FakeSboulder(*args, **kwargs))


@pytest.fixture
def collector(tmp_path):
    c = SBoulderCollector(user_id=USER, db_path=tmp_path / "climbing.db")
    yield c
    c.close()


def many(n, gym=NATION):
    return {f"b{i}": boulder_fields(gym) for i in range(n)}


def test_full_sync_stores_boulders_ascents_and_comments(serve, collector):
    serve({NATION: {
        "b1": boulder_fields(NATION, flashesList=[USER]),
        "b2": boulder_fields(NATION, sentsList=[USER]),
        "b3": boulder_fields(NATION),
    }})

    result = collector.sync(NATION)

    assert result.complete
    assert [b.boulder_id for b in result.newly_flashed] == ["b1"]
    assert [b.boulder_id for b in result.newly_sent] == ["b2"]
    assert len(collector.db.get_comments_for_gym(NATION)) == 3
    assert collector.db.last_fetched(NATION) == 3
    assert collector._ready  # ended on the last "ready", not on a timeout


@pytest.mark.parametrize("options", [{}, {"refused": [NATION]}])
def test_nothing_received_is_an_error_not_a_sync(serve, collector, options):
    serve({}, **options)
    with pytest.raises(SyncError, match="aucun bloc"):
        collector.sync(NATION)
    assert collector.db.last_sync(NATION) is None


def test_cut_feed_keeps_the_data_but_closes_nothing_and_is_not_logged(serve, collector):
    serve({NATION: many(4)})
    collector.sync(NATION)
    first_sync = collector.db.last_sync(NATION)

    serve({NATION: {**many(3), "new": boulder_fields(NATION)}}, cut=[NATION])
    result = collector.sync(NATION)

    assert not result.complete
    assert "partial data" in result.summary()
    rows = {r["boulder_id"]: r["closed_at"] for r in collector.db.get_boulders_for_gym(NATION)}
    assert "new" in rows and rows["b3"] is None
    assert collector.db.last_sync(NATION) == first_sync


def test_sudden_drop_is_flagged_once(serve, collector):
    serve({NATION: many(10)})
    assert collector.sync(NATION).complete
    serve({NATION: many(4)})
    assert not collector.sync(NATION).complete
    assert collector.sync(NATION).complete  # the gym really has 4 boulders now


def test_complete_sync_closes_missing_boulders(serve, collector):
    serve({NATION: many(4)})
    collector.sync(NATION)
    serve({NATION: many(3)})
    collector.sync(NATION)
    closed = [r["boulder_id"] for r in collector.db.get_boulders_for_gym(NATION) if r["closed_at"]]
    assert closed == ["b3"]


def test_one_failing_gym_does_not_stop_the_others(serve, collector):
    serve({MASSY: many(2, MASSY)})
    profile = ClimberProfile(sboulder_user_id=USER, gyms=[NATION, MASSY])

    with pytest.raises(SyncError, match=NATION) as error:
        collector.sync_from_profile(profile)

    assert MASSY not in str(error.value)
    assert collector.db.last_fetched(MASSY) == 2


def test_profile_without_gym_is_an_error(collector):
    with pytest.raises(SyncError, match="aucune salle"):
        collector.sync_from_profile(ClimberProfile(sboulder_user_id=USER))


# --- ClimbingCoach.sync_now ----------------------------------------------

@pytest.fixture
def make_coach(tmp_path):
    db_path = tmp_path / "climbing.db"
    sqlite3.connect(db_path).close()
    coaches = []

    def make():
        profile = ClimberProfile(sboulder_user_id=USER, gyms=[NATION, MASSY])
        coach = ClimbingCoach(llm=None, profile=profile, db_path=db_path,
                              profile_path=tmp_path / "profile.json")
        coaches.append(coach)
        return coach

    yield make
    for coach in coaches:
        coach.close()


def test_partial_sync_still_updates_the_level(serve, make_coach):
    serve({NATION: {"b1": boulder_fields(NATION, sentsList=[USER])}})
    coach = make_coach()
    with pytest.raises(SyncError, match=MASSY):
        coach.sync_now()
    assert coach.profile.current_redpoint_level_arkose == "rouge 3 barres"


def test_sync_returns_fresh_stats(serve, make_coach):
    serve({NATION: many(2), MASSY: {"m1": boulder_fields(MASSY, flashesList=[USER])}})
    stats = make_coach().sync_now()
    assert stats.total_flashes == 1
    assert all(stats.last_sync.values())


def test_closing_during_a_sync_waits_for_it_and_blocks_a_second_one(make_coach):
    old, new = make_coach(), make_coach()
    started, finish = threading.Event(), threading.Event()

    def slow_sync(_profile):
        old.collector.db.upsert_boulder(Boulder("b1", NATION, "3", holds_color=6), "2026-01-01")
        old.collector.db.record_ascent("b1", USER, "send", "2999-01-01")
        started.set()
        assert finish.wait(5)
        old.collector.db.log_sync(NATION, "2026-01-01", 1)  # still open

    old.collector.sync_from_profile = slow_sync
    results = []
    thread = threading.Thread(target=lambda: results.append(old.sync_now()))
    thread.start()
    assert started.wait(5)

    old.close()  # returns at once: a new session must not wait for the sync
    with pytest.raises(RuntimeError, match="déjà en cours"):
        new.sync_now()
    finish.set()
    thread.join(5)

    assert results[0].last_sync[NATION] == "2026-01-01"
    assert not old.profile_path.exists()  # the profile now belongs to `new`
    with pytest.raises(sqlite3.ProgrammingError):
        old.available_gyms()
    with pytest.raises(RuntimeError, match="fermée"):
        old.sync_now()
