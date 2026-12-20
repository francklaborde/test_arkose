"""
Tests for the error-handling paths in server.py.

A fake ClimbingCoach is injected directly into server.sessions so these run
with no real DB, no LLM call, and no sboulder connection — cheap and
fast, focused on "does the API behave correctly when something fails"
rather than the coaching logic itself.
"""
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import climbing_coach.server as server
from climbing_coach.src.climbing_coach import ClimbingStats
from climbing_coach.src.climber_profile import ClimberProfile
from climbing_coach.src.coaching_prompts import PlanBlock, SessionPlan
from climbing_coach.src.plan_store import PlanStore


class FakeCoach:
    """Minimal stand-in for ClimbingCoach, implementing just what server.py
    touches. Tests override individual attributes/methods as needed."""

    def __init__(self, profile=None, plans=None):
        self.profile = profile
        self.plans = plans
        self.closed = False
        self._sync_error = None

    def close(self):
        self.closed = True

    def sync_now(self):
        if self._sync_error:
            raise self._sync_error
        return self.get_stats()

    def get_stats(self):
        return ClimbingStats(user_id="u1", gyms=["arkose/nation"], last_sync={"arkose/nation": None})

    def start_session_stream(self):
        yield "Bonjour"
        yield " !"

    def chat_stream(self, message):
        yield "Réponse"

    def available_gyms(self):
        return ["arkose/nation", "arkose/montmartre"]

    def save_profile(self, path=None):
        pass


def failing_stream(*_args, **_kwargs):
    yield "partiel"
    raise RuntimeError("LLM API unreachable")


@pytest.fixture
def client():
    return TestClient(server.app)


@pytest.fixture(autouse=True)
def clear_sessions():
    # server.sessions is a module-level dict shared across tests — reset it
    # so tests can't leak state into each other.
    server.sessions.clear()
    yield
    server.sessions.clear()


def register_session(coach) -> str:
    session_id = str(uuid.uuid4())
    server.sessions[session_id] = coach
    return session_id


# --- /session/sync -----------------------------------------------------

def test_sync_unknown_session_returns_404(client):
    res = client.post("/session/sync", json={"session_id": "does-not-exist"})
    assert res.status_code == 404


def test_sync_success_returns_last_sync(client):
    session_id = register_session(FakeCoach())
    res = client.post("/session/sync", json={"session_id": session_id})
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_sync_failure_returns_502_with_detail(client):
    coach = FakeCoach()
    coach._sync_error = ConnectionError("sboulder websocket closed")
    session_id = register_session(coach)

    res = client.post("/session/sync", json={"session_id": session_id})

    assert res.status_code == 502
    assert "sboulder websocket closed" in res.json()["detail"]


# --- /session/start & /session/chat/stream ------------------------------

def test_start_session_streams_normally(client, monkeypatch):
    coach = FakeCoach()
    monkeypatch.setattr(server.ClimbingCoach, "from_openrouter", classmethod(lambda cls, **kw: coach))
    monkeypatch.setattr(
        server.ClimberProfile, "load_or_create",
        classmethod(lambda cls, path: ClimberProfile(sboulder_user_id="u1")),
    )

    res = client.post("/session/start")

    assert res.status_code == 200
    assert res.text == "Bonjour !"
    assert server.STREAM_ERROR_MARKER not in res.text


def test_start_session_stream_crash_emits_error_marker(client, monkeypatch):
    coach = FakeCoach()
    coach.start_session_stream = failing_stream
    monkeypatch.setattr(server.ClimbingCoach, "from_openrouter", classmethod(lambda cls, **kw: coach))
    monkeypatch.setattr(
        server.ClimberProfile, "load_or_create",
        classmethod(lambda cls, path: ClimberProfile(sboulder_user_id="u1")),
    )

    res = client.post("/session/start")

    # The connection must not just cut out silently — the client needs a
    # detectable signal that something broke mid-stream.
    assert res.status_code == 200
    assert "partiel" in res.text
    assert server.STREAM_ERROR_MARKER in res.text


def test_start_session_closes_and_drops_previous_sessions(client, monkeypatch):
    old = FakeCoach()
    old_id = register_session(old)
    new = FakeCoach()
    monkeypatch.setattr(server.ClimbingCoach, "from_openrouter", classmethod(lambda cls, **kw: new))
    monkeypatch.setattr(
        server.ClimberProfile, "load_or_create",
        classmethod(lambda cls, path: ClimberProfile(sboulder_user_id="u1")),
    )

    res = client.post("/session/start")

    assert old.closed and not new.closed
    assert old_id not in server.sessions
    assert server.sessions == {res.headers["X-Session-Id"]: new}


def test_failed_start_keeps_the_current_session(client, monkeypatch):
    old = FakeCoach()
    old_id = register_session(old)
    new = FakeCoach()

    def broken_profile(cls, path):
        raise ValueError("profil illisible")

    monkeypatch.setattr(server.ClimbingCoach, "from_openrouter", classmethod(lambda cls, **kw: new))
    monkeypatch.setattr(server.ClimberProfile, "load_or_create", classmethod(broken_profile))

    with pytest.raises(ValueError):
        client.post("/session/start")

    assert server.sessions == {old_id: old}
    assert not old.closed
    assert new.closed


def test_chat_stream_unknown_session_returns_404(client):
    res = client.post("/session/chat/stream", json={"session_id": "nope", "message": "salut"})
    assert res.status_code == 404


def test_chat_stream_crash_emits_error_marker(client):
    coach = FakeCoach()
    coach.chat_stream = failing_stream
    session_id = register_session(coach)

    res = client.post("/session/chat/stream", json={"session_id": session_id, "message": "salut"})

    assert res.status_code == 200
    assert server.STREAM_ERROR_MARKER in res.text


# --- Other unknown-session 404s -----------------------------------------

def test_get_stats_unknown_session_returns_404(client):
    res = client.get("/session/stats", params={"session_id": "nope"})
    assert res.status_code == 404


def test_delete_plan_not_found_returns_404(client, tmp_path):
    session_id = register_session(FakeCoach(plans=PlanStore(tmp_path / "plans.json")))
    res = client.delete("/session/plan/does-not-exist", params={"session_id": session_id})
    assert res.status_code == 404


# --- /session/plan -------------------------------------------------------

def test_plan_edit_list_and_delete(client, tmp_path):
    store = PlanStore(tmp_path / "plans.json")
    plan = SessionPlan(title="Force", blocks=[PlanBlock(name="Tractions")])
    store.add(plan)
    params = {"session_id": register_session(FakeCoach(plans=store))}

    res = client.patch(f"/session/plan/{plan.id}", params=params,
                       json={"title": "Puissance", "warmup": [{"name": "Mobilité"}]})
    assert res.status_code == 200
    listed = client.get("/session/plan", params=params).json()["plans"]
    assert listed == [res.json()["plan"]]
    assert listed[0]["title"] == "Puissance"
    assert listed[0]["warmup"][0]["name"] == "Mobilité"
    assert listed[0]["blocks"][0]["name"] == "Tractions"

    assert client.delete(f"/session/plan/{plan.id}", params=params).status_code == 200
    assert store.load() == []


def test_edit_plan_not_found_returns_404(client, tmp_path):
    session_id = register_session(FakeCoach(plans=PlanStore(tmp_path / "plans.json")))
    res = client.patch("/session/plan/nope", params={"session_id": session_id}, json={"title": "x"})
    assert res.status_code == 404


# --- /session/profile gym validation ------------------------------------

def test_update_profile_rejects_unknown_gym(client):
    profile = ClimberProfile(sboulder_user_id="u1", gyms=["arkose/nation"])
    session_id = register_session(FakeCoach(profile=profile))

    res = client.put("/session/profile", json={
        "session_id": session_id,
        "profile": {**profile.to_dict(), "gyms": ["arkose/not-a-real-gym"]},
    })

    assert res.status_code == 400
    assert "not-a-real-gym" in res.json()["detail"]


def test_update_profile_preserves_sboulder_user_id(client):
    profile = ClimberProfile(sboulder_user_id="original-id", gyms=["arkose/nation"])
    session_id = register_session(FakeCoach(profile=profile))

    incoming = {**profile.to_dict(), "sboulder_user_id": "tampered-id"}
    res = client.put("/session/profile", json={"session_id": session_id, "profile": incoming})

    assert res.status_code == 200
    coach = server.sessions[session_id]
    assert coach.profile.sboulder_user_id == "original-id"


# --- Expired sessions and cross-site requests -----------------------------

@pytest.mark.parametrize("method, path, body", [
    ("POST", "/session/chat/stream", {"session_id": "nope", "message": "x"}),
    ("POST", "/session/sync", {"session_id": "nope"}),
    ("GET", "/session/stats?session_id=nope", None),
    ("GET", "/session/plan?session_id=nope", None),
    ("DELETE", "/session/plan/p1?session_id=nope", None),
    ("PATCH", "/session/plan/p1?session_id=nope", {}),
    ("GET", "/session/profile?session_id=nope", None),
    ("GET", "/session/gyms?session_id=nope", None),
    ("PUT", "/session/profile", {"session_id": "nope", "profile": {}}),
    ("PUT", "/session/profile/sboulder-id", {"session_id": "nope", "sboulder_user_id": "x"}),
])
def test_expired_session_is_recognisable_everywhere(client, method, path, body):
    """chat.html offers a restart on this exact detail."""
    res = client.request(method, path, json=body)
    assert (res.status_code, res.json()["detail"]) == (404, server.SESSION_NOT_FOUND)
    assert f'"{server.SESSION_NOT_FOUND}"' in (Path(server.__file__).parent / "chat.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("headers, status", [
    ({"Sec-Fetch-Site": "cross-site"}, 403),
    ({"Sec-Fetch-Site": "same-site"}, 403),
    ({"Origin": "https://evil.example"}, 403),
    ({"Origin": "null"}, 403),
    ({"Sec-Fetch-Site": "same-origin"}, 200),
    ({"Origin": "http://testserver"}, 200),
    ({}, 200),
])
def test_other_websites_cannot_trigger_actions(client, headers, status):
    session_id = register_session(FakeCoach())
    res = client.post("/session/sync", json={"session_id": session_id}, headers=headers)
    assert res.status_code == status


def test_chat_works_while_a_sync_is_running(client):
    coach = FakeCoach()
    started, finish = threading.Event(), threading.Event()

    def slow_sync():
        started.set()
        assert finish.wait(5)

    coach.sync_now = slow_sync
    session_id = register_session(coach)
    with client, ThreadPoolExecutor(1) as pool:  # `with client`: one shared event loop
        sync = pool.submit(client.post, "/session/sync", json={"session_id": session_id})
        assert started.wait(5)
        res = client.post("/session/chat/stream", json={"session_id": session_id, "message": "salut"})
        assert res.text == "Réponse"
        assert not sync.done()
        finish.set()
        assert sync.result(5).status_code == 200


def test_set_sboulder_id_and_read_profile_and_gyms(client):
    session_id = register_session(FakeCoach(profile=ClimberProfile()))
    res = client.put("/session/profile/sboulder-id",
                     json={"session_id": session_id, "sboulder_user_id": " abc "})
    assert res.status_code == 200
    params = {"session_id": session_id}
    assert client.get("/session/profile", params=params).json()["sboulder_user_id"] == "abc"
    assert "arkose/nation" in client.get("/session/gyms", params=params).json()["gyms"]
    assert client.get("/session/stats", params=params).json()["total_sends"] == 0
