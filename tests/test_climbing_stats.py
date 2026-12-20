"""Tests for StatsBuilder and the text block it renders, on a small real database."""
from datetime import datetime, timedelta, timezone

import pytest

from climbing_coach.src.boulder_db import BoulderDB
from climbing_coach.src.climbing_stats import ClimbingStats, StatsBuilder
from climbing_coach.src.models import Boulder, BoulderComment

USER, GYM = "u1", "arkose/nation"
CRIMP, CORE = 28, 38


def days_ago(n):
    return (datetime.now(timezone.utc) - timedelta(days=n)).isoformat()


@pytest.fixture
def builder(tmp_path):
    path = tmp_path / "climbing.db"
    db = BoulderDB(path)
    for i in range(6):
        db.upsert_boulder(Boulder(
            boulder_id=f"b{i}", gym=GYM, grade=str(i + 1), holds_color=6,
            route_types=[CRIMP] if i < 3 else [CORE], sents_count=i,
        ), days_ago(30))
    db.upsert_boulder(Boulder("old", GYM, "1", holds_color=6, closed_at=days_ago(5)), days_ago(30))
    db.record_ascent("b0", USER, "send", days_ago(400))
    db.record_ascent("b1", USER, "send", days_ago(10))
    db.record_ascent("b2", USER, "flash", days_ago(3))
    db.upsert_comment(BoulderComment("c1", "b2", "x", "X", None, "super", False, days_ago(4)), days_ago(4))
    db.log_sync(GYM, "2026-01-02T00:00:00+00:00", 7)
    db.close()
    stats_builder = StatsBuilder(path)
    yield stats_builder
    stats_builder.close()


def test_build_counts_levels_and_recent_activity(builder):
    stats = builder.build(USER)

    assert (stats.gyms, stats.total_sends, stats.total_flashes) == ([GYM], 2, 1)
    assert stats.sends_by_grade == {"rouge 1 barre": 1, "rouge 2 barres": 1}
    assert stats.current_level == "rouge 2 barres"  # the 400-day-old send is out
    assert stats.current_flash_level == "rouge 3 barres"
    assert stats.days_since_last_ascent == 3
    assert stats.recent_ascents[0].comments == ["super"]
    assert stats.last_sync == {GYM: "2026-01-02T00:00:00+00:00"}


def test_unsent_boulders_are_open_and_at_least_min_level(builder):
    stats = builder.build(USER, [GYM], min_level=(6, 5))
    assert [b["boulder_id"] for b in stats.unsent_boulders] == ["b5", "b4"]


def test_context_has_every_section(builder):
    text = builder.build(USER).to_llm_context()
    for expected in (
        "**Total envois** : 2 blocs (1 flashés)",
        "**Dernière séance** : il y a 3 jours",
        "**Envois par grade** : rouge 1 barre: 1, rouge 2 barres: 1",
        "**Types de bloc les moins envoyés** :\n  - Gainage: 0/3 (0%)",
        "**Voies ouvertes non envoyées (détail)** :",
        "https://plus.arkose.com/nation?b=b5",
        '> commentaire communauté : "super"',
        "**Dernière sync arkose/nation** : 2026-01-02",
    ):
        assert expected in text


@pytest.mark.parametrize("days, expected", [(0, "aujourd'hui"), (1, "hier")])
def test_context_names_recent_days(days, expected):
    stats = ClimbingStats(user_id=USER, gyms=[], last_ascent_at=days_ago(days))
    assert f"**Dernière séance** : {expected}" in stats.to_llm_context()


def test_empty_stats_render_only_the_totals():
    text = ClimbingStats(user_id=USER, gyms=[]).to_llm_context()
    assert text.splitlines() == ["## Statistiques de grimpe", "- **Total envois** : 0 blocs (0 flashés)"]
