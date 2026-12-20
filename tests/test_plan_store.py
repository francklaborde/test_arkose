"""Tests for PlanStore, the JSON-backed storage of training plans."""
import json

import pytest

from climbing_coach.src.coaching_prompts import PlanBlock, SessionPlan
from climbing_coach.src.plan_store import PlanStore


def make_plan(title="Séance force"):
    return SessionPlan(title=title, blocks=[PlanBlock(name="Tractions", sets=3)])


@pytest.fixture
def path(tmp_path):
    return tmp_path / "coach_plans.json"


def test_load_returns_empty_list_when_file_is_missing(path):
    assert PlanStore(path).load() == []


def test_plans_survive_a_reload_unchanged(path):
    plan = make_plan()
    PlanStore(path).add(plan)

    assert PlanStore(path).load() == [plan]  # ids and timestamps included


def test_two_stores_do_not_erase_each_others_plans(path):
    """Two open tabs: each has its own store on the same file."""
    first, second = PlanStore(path), PlanStore(path)
    first.load()
    second.load()

    first.add(make_plan("A"))
    second.add(make_plan("B"))

    assert [p.title for p in first.load()] == ["A", "B"]


def test_update_changes_only_the_given_fields(path):
    store = PlanStore(path)
    plan = make_plan()
    store.add(plan)

    updated = store.update(plan.id, title="Nouveau titre")

    assert updated.title == "Nouveau titre"
    assert updated.blocks == plan.blocks
    assert store.load() == [updated]


def test_update_unknown_plan_returns_none(path):
    assert PlanStore(path).update("nope", title="x") is None


def test_delete_removes_only_the_given_plan(path):
    store = PlanStore(path)
    kept, removed = make_plan("A"), make_plan("B")
    store.add(kept)
    store.add(removed)

    assert store.delete(removed.id) is True
    assert store.delete(removed.id) is False
    assert store.load() == [kept]


def test_corrupt_file_is_never_overwritten(path):
    path.write_text("{oops", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        PlanStore(path).add(make_plan())

    assert path.read_text(encoding="utf-8") == "{oops"


def test_interrupted_write_keeps_the_existing_plans(path, monkeypatch):
    store = PlanStore(path)
    plan = make_plan()
    store.add(plan)

    def truncate_then_crash(self, *args, **kwargs):
        self.write_bytes(b"[{")
        raise OSError("disk full")

    monkeypatch.setattr(type(path), "write_text", truncate_then_crash)
    with pytest.raises(OSError):
        store.add(make_plan("B"))

    assert store.load() == [plan]
