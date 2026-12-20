"""
Tests for ClimbingCoach.chat_agent (the tool loop).

The real LLMClient is used with only its network client faked, so these
check the history that would actually be sent to the API. The key rule:
every assistant tool call must be answered by a tool message, otherwise
providers reject every later message of the session.
"""
from types import SimpleNamespace

import pytest

from climbing_coach.src.climber_profile import ClimberProfile
from climbing_coach.src.coach import ClimbingCoach
from climbing_coach.src.llm_client import LLMClient

TOOLS = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}]
MAX_ROUNDS = 2


class ScriptedCompletions:
    """Returns scripted replies and records each request."""

    def __init__(self, script):
        self._script = script
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        message = self._script(len(self.requests), kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def text_reply(content):
    return SimpleNamespace(content=content, tool_calls=None)


def tool_reply(*calls):
    return SimpleNamespace(content="", tool_calls=[
        SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))
        for call_id, name, arguments in calls
    ])


def make_coach(tmp_path, script):
    llm = LLMClient(api_key="test", base_url="http://unused.invalid", model="fake")
    completions = ScriptedCompletions(script)
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    coach = ClimbingCoach(llm=llm, profile=ClimberProfile(), profile_path=tmp_path / "profile.json")
    return coach, completions


def unanswered_calls(history):
    asked = {tc["id"] for m in history for tc in m.get("tool_calls", [])}
    answered = {m["tool_call_id"] for m in history if m["role"] == "tool"}
    return asked - answered


def test_round_limit_still_gives_a_text_answer_and_valid_history(tmp_path):
    def always_calls_tools(n, request):
        if request.get("tools"):
            return tool_reply((f"call-{n}", "ping", "{}"))
        return text_reply("Réponse finale")

    coach, completions = make_coach(tmp_path, always_calls_tools)

    out = coach.chat_agent("salut", TOOLS, {"ping": lambda: "pong"}, max_rounds=MAX_ROUNDS)

    assert out["reply"] == "Réponse finale"
    assert [r["tool"] for r in out["rounds"]] == ["ping"] * MAX_ROUNDS
    assert unanswered_calls(coach.llm.history) == set()
    assert "tools" not in completions.requests[-1]


def test_round_limit_ignores_tool_calls_made_without_tools(tmp_path):
    """Some models emit tool calls even when none are offered."""
    coach, _ = make_coach(tmp_path, lambda n, _req: tool_reply((f"call-{n}", "ping", "{}")))

    out = coach.chat_agent("salut", TOOLS, {"ping": lambda: "pong"}, max_rounds=MAX_ROUNDS)

    assert out["reply"]
    assert unanswered_calls(coach.llm.history) == set()


@pytest.mark.parametrize("name, arguments, expected", [
    ("ping", "", "pong"),
    ("ping", "null", "pong"),
    ("ping", "[1]", "Arguments invalides"),
    ("ping", "{oops", "Arguments JSON invalides"),
    ("ping", '{"nope": 1}', "Arguments invalides"),
    ("missing", "{}", "Outil inconnu"),
    ("boom", "{}", "Échec de l'outil"),
])
def test_every_tool_call_gets_an_answer(tmp_path, name, arguments, expected):
    def boom():
        raise RuntimeError("cassé")

    coach, _ = make_coach(
        tmp_path,
        lambda n, _req: tool_reply(("call-1", name, arguments)) if n == 1 else text_reply("ok"),
    )

    out = coach.chat_agent("salut", TOOLS, {"ping": lambda: "pong", "boom": boom})

    assert out["reply"] == "ok"
    assert expected in out["rounds"][0]["result"]
    assert unanswered_calls(coach.llm.history) == set()
