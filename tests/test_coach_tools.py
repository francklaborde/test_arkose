"""Tests for CoachTools and coach cleanup against a small real SQLite database."""
import json
import sqlite3

import pytest

from climbing_coach.src._utils import _now_iso
from climbing_coach.src.boulder_db import BoulderDB
from climbing_coach.src.climber_profile import ClimberProfile
from climbing_coach.src.coach import ClimbingCoach
from climbing_coach.src.coach_tools import CoachTools
from climbing_coach.src.models import Boulder

USER = "u1"
CRIMP, CORE = 28, 38
ASCENT_LIMIT = 25


def make_coach(tmp_path, db_path=None):
    return ClimbingCoach(
        llm=None,
        profile=ClimberProfile(sboulder_user_id=USER),
        db_path=db_path,
        profile_path=tmp_path / "profile.json",
    )


@pytest.fixture
def coach(tmp_path):
    db_path = tmp_path / "climbing.db"
    db = BoulderDB(db_path)
    now = _now_iso()
    for i in range(ASCENT_LIMIT + 5):
        gym = "arkose/nation" if i % 2 else "arkose/montmartre"
        db.upsert_boulder(Boulder(
            boulder_id=f"b{i}", gym=gym, grade="3", holds_color=6,
            route_types=[CRIMP, CORE], route_setter=["Léa"],
        ), now)
        db.record_ascent(f"b{i}", USER, "flash" if i == 0 else "send", now)
    db.close()
    coach = make_coach(tmp_path, db_path)
    yield coach
    coach.close()


def test_gyms_come_from_one_sorted_source(coach):
    expected = ["arkose/montmartre", "arkose/nation"]
    assert coach.available_gyms() == expected
    assert CoachTools(coach).gyms == expected


def test_recent_ascents_are_capped(coach):
    out = CoachTools(coach).get_recent_ascents()
    assert out.count("\n- ") == ASCENT_LIMIT
    assert "rouge 3 barres" in out


def test_recent_ascents_filter_by_gym_and_reject_unknown_gym(coach):
    tools = CoachTools(coach)
    assert "montmartre" not in tools.get_recent_ascents(gym="arkose/nation")
    assert "Gym inconnue" in tools.get_recent_ascents(gym="arkose/nope")


def test_pyramid_style_and_boulder_detail(coach):
    tools = CoachTools(coach)
    assert "29 envoi(s), 1 flash" in tools.get_grade_pyramid()
    assert "Gainage : 30" in tools.get_style_breakdown()
    assert "1 ascension(s), dont 1 flash" in tools.get_boulder("b0")
    assert "Aucun bloc" in tools.get_boulder("nope")


def test_data_tools_explain_when_there_is_no_database(tmp_path):
    tools = CoachTools(make_coach(tmp_path))
    for out in (tools.get_recent_ascents(), tools.get_grade_pyramid(),
                tools.get_style_breakdown(), tools.get_boulder("b0")):
        assert out == "Pas de base de données configurée."


def test_save_plan_persists_and_read_plan_shows_it(tmp_path):
    coach = make_coach(tmp_path)
    tools = CoachTools(coach)

    out = tools.save_plan(title="Force", blocks=[{"name": "Tractions", "sets": "3", "reps": "5"}])

    assert "Total : 1 plans" in out
    assert "Tractions · 3x · 5" in tools.read_plan()
    assert [p.title for p in make_coach(tmp_path).plans.load()] == ["Force"]


@pytest.mark.parametrize("kwargs", [
    {"title": "", "blocks": [{"name": "Tractions"}]},
    {"title": "Force", "blocks": []},
    {"title": "Force", "blocks": [{"sets": 3}]},
])
def test_save_plan_rejects_invalid_plans(tmp_path, kwargs):
    coach = make_coach(tmp_path)
    assert "Plan invalide" in CoachTools(coach).save_plan(**kwargs)
    assert coach.plans.load() == []


def test_close_releases_both_database_connections(coach):
    coach.close()
    with pytest.raises(sqlite3.ProgrammingError):
        coach.available_gyms()
    with pytest.raises(sqlite3.ProgrammingError):
        coach.collector.db.last_sync("arkose/nation")


def test_close_works_without_a_database(tmp_path):
    make_coach(tmp_path).close()


def test_pyramid_keeps_the_hardest_grades(tmp_path):
    db_path = tmp_path / "climbing.db"
    db = BoulderDB(db_path)
    now = _now_iso()
    for i in range(18):  # 3 colours x 6 grades, from jaune 1 to bleu 6
        db.upsert_boulder(Boulder(f"b{i}", "arkose/nation", str(i % 6 + 1), holds_color=3 + i // 6), now)
        db.record_ascent(f"b{i}", USER, "send", now)
    db.close()
    coach = make_coach(tmp_path, db_path)

    out = CoachTools(coach).get_grade_pyramid()
    coach.close()

    assert out.splitlines()[-1].startswith("- bleu 6 barres")
    assert "3 grades plus faciles" in out
    assert "jaune 3" not in out and "jaune 4" in out


def test_notes_round_trip_and_erase(tmp_path):
    tools = CoachTools(make_coach(tmp_path))
    tools.write_notes("blessures", "doigt")
    tools.write_notes("memo", "ok")
    assert "doigt" in tools.read_notes() and "doigt" not in tools.read_notes("memo")
    tools.write_notes("blessures", "")
    assert "doigt" not in tools.read_notes()


def test_corrupt_notes_are_never_overwritten(tmp_path):
    tools = CoachTools(make_coach(tmp_path))
    tools.notes_path.write_text('{"blessures": "doi', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        tools.write_notes("memo", "x")
    assert tools.notes_path.read_text(encoding="utf-8") == '{"blessures": "doi'


def test_save_plan_turns_numbers_into_text(tmp_path):
    coach = make_coach(tmp_path)
    CoachTools(coach).save_plan(title="Force", blocks=[{"name": "Tractions", "reps": 5, "sets": 3}])
    block = coach.plans.load()[0].blocks[0]
    assert (block.reps, block.sets, block.notes) == ("5", 3, "")


PINCH = 13
FUTURE, PAST = "2999-01-01T00:00:00+00:00", "2000-01-01T00:00:00+00:00"


@pytest.fixture
def wall(tmp_path):
    """Boulders on and off the wall, one already sent by the user."""
    db_path = tmp_path / "climbing.db"
    db = BoulderDB(db_path)
    now = _now_iso()
    for bid, gym, color, types, closed in [
        ("open_pinch", "arkose/nation", 6, [PINCH], FUTURE),
        ("nodate_pinch", "arkose/montmartre", 7, [PINCH, CORE], None),
        ("closed_pinch", "arkose/nation", 6, [PINCH], PAST),
        ("sent_pinch", "arkose/nation", 6, [PINCH], FUTURE),
        ("open_crimp", "arkose/nation", 6, [CRIMP], FUTURE),
    ]:
        db.upsert_boulder(Boulder(bid, gym, "2", holds_color=color, boulder_num=12,
                                  route_types=types, closed_at=closed), now)
    db.record_ascent("sent_pinch", USER, "send", now)
    db.close()
    coach = make_coach(tmp_path, db_path)
    yield coach
    coach.close()


def test_find_boulders_lists_open_unsent_boulders_of_a_type(wall):
    out = CoachTools(wall).find_boulders(route_type="Pince")
    assert "open_pinch" in out and "nodate_pinch" in out
    assert "closed_pinch" not in out and "sent_pinch" not in out and "open_crimp" not in out
    assert "plus.arkose.com/nation?b=open_pinch" in out


def test_find_boulders_filters_by_gym_color_and_can_include_sent(wall):
    tools = CoachTools(wall)
    assert "nodate_pinch" not in tools.find_boulders(route_type="Pince", gym="arkose/nation")
    assert "open_pinch" not in tools.find_boulders(route_type="Pince", color="noir")
    assert "sent_pinch" in tools.find_boulders(route_type="Pince", include_sent=True)


def test_find_boulders_rejects_unknown_values(wall):
    tools = CoachTools(wall)
    assert "Type inconnu" in tools.find_boulders(route_type="Réglette")
    assert "Gym inconnue" in tools.find_boulders(route_type="Pince", gym="arkose/nope")
    assert "Couleur inconnue" in tools.find_boulders(route_type="Pince", color="rose")
    assert "Aucun bloc" in tools.find_boulders(route_type="Souplesse")


def test_find_boulders_is_exposed_to_the_agent(wall):
    tools = CoachTools(wall)
    names = [s["function"]["name"] for s in tools.schemas]
    assert "find_boulders" in names and "find_boulders" in tools.tool_map
    assert "find_boulders" in tools.system_prompt()


def test_gym_info_reads_a_hand_written_file(coach):
    tools = CoachTools(coach)
    tools.gym_info_path.write_text(json.dumps({
        "arkose/nation": {"equipement": ["Moonboard 40°", "poutre"], "poids": "haltères 2-30 kg", "notes": ""},
        "arkose/montmartre": {"notes": "petite salle"},
    }), encoding="utf-8")

    one = tools.get_gym_info("arkose/nation")
    assert "Moonboard 40°, poutre" in one and "haltères 2-30 kg" in one
    assert "montmartre" not in one and "notes" not in one  # empty fields are hidden
    assert "petite salle" in tools.get_gym_info()


def test_gym_info_round_trip_through_the_agent(coach):
    tools = CoachTools(coach)
    assert "Aucune info" in tools.get_gym_info("arkose/nation")

    tools.update_gym_info("arkose/nation", "equipement", "Kilterboard, TRX")
    tools.update_gym_info("arkose/nation", "poids", "kettlebells 8-24 kg")
    tools.update_gym_info("arkose/nation", "poids", "")  # empty erases the field

    data = json.loads(tools.gym_info_path.read_text(encoding="utf-8"))
    assert data == {"arkose/nation": {"equipement": "Kilterboard, TRX"}}


def test_gym_info_rejects_unknown_gym_and_field(coach):
    tools = CoachTools(coach)
    assert "Gym inconnue" in tools.get_gym_info("arkose/nope")
    assert "Gym inconnue" in tools.update_gym_info("arkose/nope", "notes", "x")
    assert "Champ inconnu" in tools.update_gym_info("arkose/nation", "piscine", "x")
    assert not tools.gym_info_path.exists()


def test_corrupt_gym_info_is_never_overwritten(coach):
    tools = CoachTools(coach)
    tools.gym_info_path.write_text('{"arkose/nation": {"equi', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        tools.update_gym_info("arkose/nation", "notes", "x")
    assert tools.gym_info_path.read_text(encoding="utf-8") == '{"arkose/nation": {"equi'


@pytest.mark.parametrize("content", [
    '{"arkose/nation": "Moonboard"}',
    '["arkose/nation"]',
])
def test_badly_shaped_gym_info_gives_a_clear_error_and_is_kept(coach, content):
    tools = CoachTools(coach)
    tools.gym_info_path.write_text(content, encoding="utf-8")
    for call in (lambda: tools.get_gym_info(),
                 lambda: tools.update_gym_info("arkose/nation", "notes", "x")):
        with pytest.raises(ValueError, match="gym_info.json mal formé"):
            call()
    assert tools.gym_info_path.read_text(encoding="utf-8") == content


def test_gym_info_tools_are_exposed_to_the_agent(coach):
    tools = CoachTools(coach)
    names = [s["function"]["name"] for s in tools.schemas]
    for name in ("get_gym_info", "update_gym_info"):
        assert name in names and name in tools.tool_map and name in tools.system_prompt()


def test_get_profile_lists_active_injuries_only(tmp_path):
    coach = make_coach(tmp_path)
    coach.profile = ClimberProfile.from_dict({
        "gyms": ["arkose/nation"], "age": 30, "current_redpoint_level_arkose": "rouge 3 barres",
        "injuries": [{"description": "doigt", "active": True, "avoid": ["crimps"]},
                     {"description": "genou", "active": False}],
    })
    out = CoachTools(coach).get_profile()
    assert "doigt (éviter : crimps)" in out and "redpoint rouge 3 barres" in out
    assert "genou" not in out
